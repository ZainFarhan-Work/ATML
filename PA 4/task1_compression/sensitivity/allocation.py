"""Sensitivity probes and constrained allocation rules for P3 (sparsity) and Q3 (bit-width).

Allocation unit = ONE PROJECTION (196 units = 28 blocks x 7 projections), so the rule can distinguish e.g. k_proj from down_proj.

P3 rule  s_u = clip(c - alpha * (log d_u - mean_w log d), 0.10, 0.85)   (d_u = sensitivity, mean weighted by #weights)
         c found by bisection so that sum_u n_u s_u hits the budget; then integer rounding + +/-1 repairs make the total number of
         zeroed eligible weights EXACTLY equal to the P2 count.  alpha=0 is the uniform (P2) allocation.
Q3 rule  multiple-choice knapsack: minimise sum_u cost_u(b_u) s.t. packed bytes <= Q2 budget, solved by greedy upgrades along each
         unit's lower convex hull (marginal cost reduction per extra byte) from the all-2-bit start.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from ..calibration import ProbeRunner, PROJ_NAMES, layer_output_errors
from ..modelio import eligible_linears
from ..pruning.prune import scores, row_mask, per_row_counts, uniform_zeroed
from ..quantization.quantizer import quant_dequant
from ..resources import bytes_for_bits


def unit_table(model, cfg):
    return [dict(name=n, rows=l.weight.shape[0], din=l.weight.shape[1], n=l.weight.numel(),
                 block=int(n.split(".")[2]), proj=n.split(".")[-1]) for n, l in eligible_linears(model, cfg)]


# ------------------------------------------------------------------ probes (calibration data only)
@torch.no_grad()
def probe_prune_dnll(model, cfg, units, norms, ids, sparsity, log=print):
    """Isolated removal: prune ONE projection with Wanda at `sparsity`, measure the NLL increase on calibration sequences."""
    runner = ProbeRunner(model, ids, cfg["sensitivity"]["probe_batch"])
    base = runner.nll(0)
    lin = dict(eligible_linears(model, cfg))
    d = {}
    for u in units:
        W = lin[u["name"]].weight
        W0 = W.data.clone()
        sc = scores(W0, norms[f"{u['block']}.{u['proj']}"])
        W.data.masked_fill_(row_mask(sc, int(round(sparsity * u["din"]))), 0)
        d[u["name"]] = runner.nll(u["block"]) - base
        W.data.copy_(W0)
        log(f"[probe-prune] {u['name']} dNLL={d[u['name']]:.5f}")
    return base, d


@torch.no_grad()
def probe_quant_dnll(model, cfg, units, ids, bits_list, log=print):
    """Isolated quantization (RTN, same quantizer as Q1): quantize ONE projection to b bits, measure the NLL increase."""
    runner = ProbeRunner(model, ids, cfg["sensitivity"]["probe_batch"])
    base = runner.nll(0)
    lin = dict(eligible_linears(model, cfg))
    gs = cfg["quant"]["group_size"]
    d = {}
    for u in units:
        W = lin[u["name"]].weight
        W0 = W.data.clone()
        for b in bits_list:
            W.data = quant_dequant(W0, b, gs).half()
            d[(u["name"], b)] = runner.nll(u["block"]) - base
            W.data = W0.clone()
        log(f"[probe-quant] {u['name']} " + " ".join(f"b{b}:{d[(u['name'], b)]:.4f}" for b in bits_list))
    return base, d


@torch.no_grad()
def gram_quant_errors(model, cfg, snapshot, bits_list, device="cuda"):
    """Cheap alternative sensitivity: relative layer-output error of RTN-b on calibration activations (exact, via Gram)."""
    from ..calibration import gram_path, INPUT_OF
    gs = cfg["quant"]["group_size"]
    res = {}
    for i in range(len(model.model.layers)):
        G = {k: v.to(device) for k, v in torch.load(gram_path(i)).items()}
        for p in PROJ_NAMES:
            sub = "self_attn" if p in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            name = f"model.layers.{i}.{sub}.{p}"
            W0 = snapshot.w[name].to(device).float()
            g = G[INPUT_OF[p]]
            den = ((W0 @ g) * W0).sum().item()
            for b in bits_list:
                d = quant_dequant(W0, b, gs) - W0
                res[(name, b)] = ((d @ g) * d).sum().item() / den
        del G
    return res


# ------------------------------------------------------------------ P3 allocation
def _alloc_float(units, d, alpha, target_zeros, smin, smax):
    n = np.array([u["n"] for u in units], float)
    ld = np.log(np.maximum(np.array([d[u["name"]] for u in units]), 1e-8))
    ld = ld - (ld * n).sum() / n.sum()

    def total(c):
        return (n * np.clip(c - alpha * ld, smin, smax)).sum()
    lo, hi = -2.0, 3.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if total(mid) < target_zeros else (lo, mid)
    return np.clip((lo + hi) / 2 - alpha * ld, smin, smax)


def allocate_sparsity(units, d, alpha, s_uniform, smin=0.10, smax=0.85):
    """Returns {name: zeroed weights} with sum EXACTLY equal to the uniform (P2) count rows*round(s*din)."""
    T = sum(uniform_zeroed(u["rows"], u["din"], s_uniform) for u in units)
    s = _alloc_float(units, d, alpha, T, smin, smax)
    z = np.array([int(round(si * u["n"])) for si, u in zip(s, units)])
    lo = np.array([math.ceil(smin * u["n"]) for u in units]); hi = np.array([math.floor(smax * u["n"]) for u in units])
    z = np.clip(z, lo, hi)
    r = T - z.sum()  # integer repair: move one weight at a time among units that still have slack (largest-fractional first)
    order = np.argsort(-(s * np.array([u["n"] for u in units]) - z)) if r > 0 else np.argsort(s * np.array([u["n"] for u in units]) - z)
    j = 0
    while r != 0:
        i = order[j % len(order)]
        if r > 0 and z[i] < hi[i]:
            z[i] += 1; r -= 1
        elif r < 0 and z[i] > lo[i]:
            z[i] -= 1; r += 1
        j += 1
    assert z.sum() == T
    return {u["name"]: int(zi) for u, zi in zip(units, z)}, T


# ------------------------------------------------------------------ Q3 allocation
def allocate_bits(units, cost, cfg, budget_eligible_bytes, bits_allowed=(2, 3, 4, 8)):
    """cost[(name,b)] -> additive loss proxy. Greedy hull upgrades from all-lowest-bit until the byte budget is exhausted."""
    bits_allowed = sorted(bits_allowed)
    cost = dict(cost)
    for u in units:  # measured costs are noisy; enforce that more bits never look worse than fewer bits
        for a, b in zip(bits_allowed[:-1], bits_allowed[1:]):
            cost[(u["name"], b)] = min(cost[(u["name"], b)], cost[(u["name"], a)])
    by = {u["name"]: {b: bytes_for_bits(u["rows"], u["din"], b, cfg) for b in bits_allowed} for u in units}
    cur = {u["name"]: bits_allowed[0] for u in units}
    used = sum(by[n][cur[n]] for n in cur)
    if used > budget_eligible_bytes:
        raise ValueError("budget below the all-minimum-bit allocation")
    # per-unit lower convex hull of (bytes, cost) over the allowed bits
    hull = {}
    for u in units:
        n = u["name"]
        pts = sorted([(by[n][b], max(cost[(n, b)], 0.0), b) for b in bits_allowed])
        h = []
        for p in pts:
            if h and p[1] >= h[-1][1]:  # dominated: more bytes but no lower cost
                continue
            while len(h) >= 2 and (h[-1][1] - h[-2][1]) * (p[0] - h[-1][0]) >= (p[1] - h[-1][1]) * (h[-1][0] - h[-2][0]):
                h.pop()
            h.append(p)
        hull[n] = h
    import heapq
    heap = []

    def push(n):
        h = hull[n]
        k = next(i for i, p in enumerate(h) if p[2] == cur[n])
        if k + 1 < len(h):
            dB, dC = h[k + 1][0] - h[k][0], h[k][1] - h[k + 1][1]
            heapq.heappush(heap, (-(dC / dB), n, h[k + 1][2], dB))
    for n in cur:
        if hull[n][0][2] == cur[n]:
            push(n)
    while heap:
        _, n, nb, dB = heapq.heappop(heap)
        if used + dB > budget_eligible_bytes:
            continue  # cannot afford this upgrade; cheaper ones may still fit
        cur[n] = nb; used += dB
        push(n)
    # spend leftover bytes on any affordable single-step upgrade (off-hull) with positive gain, best gain/byte first
    improved = True
    while improved:
        improved = False
        cands = []
        for u in units:
            n = u["name"]
            for b in bits_allowed:
                if b > cur[n]:
                    dB = by[n][b] - by[n][cur[n]]; dC = cost[(n, cur[n])] - cost[(n, b)]
                    if dC > 0 and used + dB <= budget_eligible_bytes:
                        cands.append((dC / dB, n, b, dB))
        if cands:
            _, n, b, dB = max(cands)
            cur[n] = b; used += dB; improved = True
    return cur, used
