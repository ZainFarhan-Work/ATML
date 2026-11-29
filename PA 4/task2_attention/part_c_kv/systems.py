"""C5 systems benchmark: REAL packed-cache encode/decode (bit-packing + FP16 scale/offset), serialized bytes vs the formula, and
end-to-end decode-step latency with unpack+dequantise-before-SDPA versus an FP16 cache at matched shapes."""
from __future__ import annotations
import copy, time
import numpy as np
import torch
from transformers import DynamicCache
from common.utils import wpath, save_json, env_record
from . import cache_ops as C


def timed(fn, reps, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(reps):
        torch.cuda.synchronize(); t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(1e3 * (time.perf_counter() - t0))
    return dict(mean_ms=float(np.mean(ts)), std_ms=float(np.std(ts)), all_ms=ts)


def synth_cache(g, B, L, seed=6304):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    kv = []
    for _ in range(g.nl):
        k = torch.randn(B, g.hkv, L, g.dh, device="cuda", generator=gen).half(); v = torch.randn(B, g.hkv, L, g.dh, device="cuda", generator=gen).half()
        k[..., :4] *= 8  # a few outlier channels, as in real K caches
        kv.append((k, v))
    return kv


def run_bench(cfg, model):
    cc = cfg["part_c"]; g = C.Geom(model); recs = []
    for L in cc["bench_ctx"]:
        for B in cc["bench_batches"]:
            kv = synth_cache(g, B, L)
            tok = torch.zeros(B, 1, dtype=torch.long, device="cuda")
            pos = torch.full((B, 1), L, device="cuda")

            def step_fp16():
                cache = DynamicCache()
                for i, (k, v) in enumerate(kv):
                    cache.update(k, v, i)  # references only (no copy); update() concatenates the new token -> new tensors
                with torch.no_grad():
                    model(input_ids=tok, past_key_values=cache, position_ids=pos, use_cache=True, logits_to_keep=1)
            base = timed(step_fp16, cc["bench_reps"], cc["bench_warmup"])
            for layout in ("token", "channel"):
                for bits in (4, 2):
                    r = dict(L=L, B=B, layout=layout, bits=bits, fp16_step=base)
                    try:
                        enc = lambda: [C.encode_kv(k, v, layout, bits) for k, v in kv]
                        r["pack"] = timed(enc, cc["bench_reps"], cc["bench_warmup"])
                        packed = enc()
                        r["serialized_bytes"] = int(sum(p["bytes"] for p in packed))
                        r["formula_bytes"] = int(B * C.mb(g, L, bits)); r["fp16_bytes"] = int(B * g.m16(L))
                        r["unpack"] = timed(lambda: [C.decode_kv(p) for p in packed], cc["bench_reps"], cc["bench_warmup"])
                        err = [(C.decode_kv(p)[0].float() - k.float()).pow(2).mean().sqrt().item() for p, (k, v) in zip(packed[:2], kv[:2])]
                        r["k_rmse_first2_layers"] = err

                        def step_unpack():
                            cache = DynamicCache()
                            for i, p in enumerate(packed):
                                k, v = C.decode_kv(p); cache.update(k, v, i)
                            with torch.no_grad():
                                model(input_ids=tok, past_key_values=cache, position_ids=pos, use_cache=True, logits_to_keep=1)
                        r["step_with_unpack"] = timed(step_unpack, cc["bench_reps"], cc["bench_warmup"])
                        r["decode_step_overhead_ms"] = r["step_with_unpack"]["mean_ms"] - base["mean_ms"]
                        del packed
                    except torch.cuda.OutOfMemoryError:
                        r["status"] = "OOM"
                    torch.cuda.empty_cache(); recs.append(r)
                    print(L, B, layout, bits, {k: (round(v["mean_ms"], 2) if isinstance(v, dict) else v) for k, v in r.items() if k in ("pack", "unpack", "step_with_unpack", "serialized_bytes", "formula_bytes", "status")}, flush=True)
            del kv
            torch.cuda.empty_cache()
    save_json(dict(env=env_record(), records=recs, note="packed bytes are serialized sizes of real bit-packed tensors; the decode path dequantises to FP16 before ordinary SDPA, so allocated GPU memory is FP16-sized"),
              wpath("results", "task2", "part_c", "systems_bench.json"))
