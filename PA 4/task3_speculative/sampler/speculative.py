"""Exact speculative sampling (Leviathan et al.) and the adjacent target-only sampler.

Invariant between rounds: with committed sequence s (prompt + emitted tokens), BOTH models have absorbed exactly s[:-1]; s[-1] ("last")
is fed at the start of the next round.  One round with g proposals:
  1. draft:   feed last -> q_1, sample x_1; feed x_1 -> q_2, sample x_2; ... (g draft forwards; x_g is NOT fed)
  2. target:  ONE forward over [last, x_1..x_g] -> p_1..p_{g+1}
  3. accept x_i with prob min(1, p_i(x_i)/q_i(x_i)); at the first rejection emit a sample of norm((p_i - q_i)^+) (fallback p_i if the residual is all-zero);
     if all g accepted emit a bonus sample of p_{g+1}
  4. rollback/advance: target.crop(|s|-1+k) where k = number of emitted tokens; draft.crop(|s|-1+k) (k<=g) or, if k=g+1, feed x_g.
`residual="p"` is the deliberately INCORRECT negative-control sampler (rejection => sample from p instead of the positive residual).
"""
from __future__ import annotations
import time
import torch


def _sync(dev):
    if dev is not None and torch.cuda.is_available() and str(dev).startswith("cuda"):
        torch.cuda.synchronize()


def _probs(logits, temperature):
    return torch.softmax(logits.float() / temperature, -1)


@torch.no_grad()
def speculative_generate(target, draft, prompt, gamma, max_new, eos_ids, gen, temperature=1.0, ignore_eos=False, residual="positive",
                         device=None, debug=None):
    """target/draft: adapters. prompt: list[int] (len>=1). gen: torch.Generator on the model device. Returns dict(tokens, finish, rounds, times, ...)."""
    dev = device
    T = dict(prefill_s=0.0, draft_s=0.0, verify_s=0.0, accept_s=0.0, rollback_s=0.0)
    t0 = time.perf_counter(); _sync(dev)
    target.reset(prompt[:-1]); draft.reset(prompt[:-1]); _sync(dev)
    T["prefill_s"] = time.perf_counter() - t0
    out, rounds, last, finish = [], [], prompt[-1], "length"
    t_loop = time.perf_counter()
    while len(out) < max_new:
        remaining = max_new - len(out)
        g = min(gamma, remaining)
        base = target.n                                           # == |s|-1
        # ---- 1. draft proposals
        _sync(dev); t = time.perf_counter()
        xs, qs, inp = [], [], torch.as_tensor([last], dtype=torch.long, device=dev) if dev is not None else [last]
        for _ in range(g):
            q = _probs(draft.feed(inp)[-1], temperature)
            x = torch.multinomial(q, 1, generator=gen)
            xs.append(x); qs.append(q); inp = x
        _sync(dev); T["draft_s"] += time.perf_counter() - t
        # ---- 2. target verification (single pass)
        t = time.perf_counter()
        xt = torch.cat(xs)
        lastt = torch.as_tensor([last], dtype=torch.long, device=xt.device)
        p = _probs(target.feed(torch.cat([lastt, xt])), temperature)    # [g+1, V]
        _sync(dev); T["verify_s"] += time.perf_counter() - t
        # ---- 3. accept / reject / residual
        t = time.perf_counter()
        Q = torch.stack(qs)
        idx = torch.arange(g, device=xt.device)
        ratio = p[idx, xt] / Q[idx, xt]
        u = torch.rand(g, generator=gen, device=xt.device)
        acc = (u < ratio).tolist()
        m = next((i for i, a in enumerate(acc) if not a), g)         # number accepted
        rejected = m < g
        if rejected:
            if residual == "positive":
                r = (p[m] - Q[m]).clamp_min(0)
                z = r.sum()
                r = r / z if z > 0 else p[m]
            else:
                r = p[m]
            e = torch.multinomial(r, 1, generator=gen)
        else:
            e = torch.multinomial(p[g], 1, generator=gen)
        emitted = xt[:m].tolist() + [int(e.item())]
        _sync(dev); T["accept_s"] += time.perf_counter() - t
        # ---- truncate (EOS / length)
        k_full = len(emitted); hit_eos = False
        if not ignore_eos:
            for j, tok in enumerate(emitted):
                if tok in eos_ids:
                    emitted = emitted[: j + 1]; hit_eos = True; break
        emitted = emitted[:remaining]
        k = len(emitted)
        # ---- 4. rollback / advance
        t = time.perf_counter()
        target.crop(base + k)
        if k <= g:
            draft.crop(base + k)
        else:                                                         # all accepted + bonus: draft has not absorbed x_g yet
            draft.feed(xt[-1:])
        _sync(dev); T["rollback_s"] += time.perf_counter() - t
        if debug is not None:
            debug(target, draft, prompt, out + emitted)
        out += emitted
        # counts reflect what the single verification pass decided, restricted to tokens that were actually emitted (EOS / length truncation)
        acc_n, exam_n = (k, k) if k <= m else (m, m + (1 if rejected else 0))
        rounds.append(dict(g=g, accepted=acc_n, examined=exam_n, emitted=k, rejected=bool(rejected), full_accept=(not rejected)))
        if hit_eos:
            finish = "eos"; break
        last = out[-1]
    _sync(dev)
    total = time.perf_counter() - t_loop
    T["total_decode_s"] = total; T["host_overhead_s"] = total - sum(T[k] for k in ("draft_s", "verify_s", "accept_s", "rollback_s"))
    return dict(tokens=out, finish=finish, rounds=rounds, times=T)


@torch.no_grad()
def target_only_generate(target, prompt, max_new, eos_ids, gen, temperature=1.0, ignore_eos=False, device=None):
    """Ordinary autoregressive sampling from the target with the same adapter / cache path and the same per-step host synchronisation."""
    dev = device
    t0 = time.perf_counter(); _sync(dev)
    target.reset(prompt[:-1]); _sync(dev)
    pre = time.perf_counter() - t0
    out, last, finish, t_loop = [], prompt[-1], "length", time.perf_counter()
    inp = torch.as_tensor([last], dtype=torch.long, device=dev)
    for _ in range(max_new):
        p = _probs(target.feed(inp)[-1], temperature)
        x = torch.multinomial(p, 1, generator=gen)
        tok = int(x.item())
        out.append(tok)
        if not ignore_eos and tok in eos_ids:
            finish = "eos"; break
        inp = x
    _sync(dev)
    return dict(tokens=out, finish=finish, times=dict(prefill_s=pre, total_decode_s=time.perf_counter() - t_loop))


def summarize_rounds(rounds):
    """Per-run acceptance statistics."""
    proposed = sum(r["g"] for r in rounds); examined = sum(r["examined"] for r in rounds); accepted = sum(r["accepted"] for r in rounds)
    n_emit = sum(r["emitted"] for r in rounds)
    return dict(rounds=len(rounds), proposed=proposed, examined=examined, accepted=accepted, emitted=n_emit,
                accepted_over_examined=accepted / max(examined, 1), accepted_over_proposed=accepted / max(proposed, 1),
                mean_accepted_prefix=accepted / max(len(rounds), 1), target_passes=len(rounds), target_passes_per_token=len(rounds) / max(n_emit, 1))
