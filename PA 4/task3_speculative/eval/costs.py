"""Isolated draft / target per-step costs at several context lengths, verification cost v_gamma, cost ratio c, model-projected speed-up and break-even acceptance.
    S_hat(gamma) = (1 + sum_{j=1..gamma} alpha^j) / (gamma c + v_gamma);   break-even = smallest alpha in [0,1] with 1 + sum alpha^j > gamma c + v_gamma."""
from __future__ import annotations
import time
import numpy as np
import torch
from transformers import DynamicCache
from common.utils import wpath, save_json


def _time(fn, reps, warmup):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(); t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(1e3 * (time.perf_counter() - t0))
    return dict(median_ms=float(np.median(ts)), mean_ms=float(np.mean(ts)), std_ms=float(np.std(ts)))


@torch.no_grad()
def step_cost(model, ctx, n_new, reps, warmup):
    """Latency of a forward over n_new tokens on top of a cache with ctx tokens (cache rolled back after each call)."""
    g = torch.Generator(device="cuda").manual_seed(6304)
    ids = torch.randint(1000, 100000, (1, ctx), device="cuda", generator=g); new = torch.randint(1000, 100000, (1, n_new), device="cuda", generator=g)
    cache = DynamicCache(); model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)

    def f():
        model(input_ids=new, past_key_values=cache, use_cache=True)
        for l in getattr(cache, 'layers', []):
            l.keys = l.keys[..., :ctx, :]; l.values = l.values[..., :ctx, :]
    return _time(f, reps, warmup)


def break_even(gamma, c, v):
    for a in np.linspace(0, 1, 100001):
        if 1 + sum(a ** j for j in range(1, gamma + 1)) > gamma * c + v:
            return float(a)
    return None


def speedup(alpha, gamma, c, v):
    return (1 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


def run_costs(cfg, target, draft_models: dict, tag="costs"):
    k = cfg["costs"]; out = dict(unit="ms", per_ctx={})
    for ctx in k["ctx_lens"]:
        t1 = step_cost(target, ctx, 1, k["reps"], k["warmup"])
        row = dict(target_step=t1, verify={g: step_cost(target, ctx, g + 1, k["reps"], k["warmup"]) for g in cfg["eval"]["gammas"]}, drafts={})
        for n, mk in draft_models.items():
            m = mk()                                   # lazily loaded: one draft resident at a time
            d1 = step_cost(m, ctx, 1, k["reps"], k["warmup"])
            row["drafts"][n] = dict(step=d1, c=d1["median_ms"] / t1["median_ms"])
            del m; torch.cuda.empty_cache()
        row["v_gamma"] = {g: row["verify"][g]["median_ms"] / t1["median_ms"] for g in cfg["eval"]["gammas"]}
        out["per_ctx"][ctx] = row
    save_json(out, wpath("results", "task3", f"{tag}.json"))
    return out
