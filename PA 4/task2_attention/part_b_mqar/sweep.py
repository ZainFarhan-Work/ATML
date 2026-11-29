"""Forward-only inference sweep (B2/B3 resource part): fixed random Q,K,V (matched B,H,d), T in {256,1024,4096,8192}.
Isolates kernel execution from learnability. Every operator states whether it materialises a TxT mask / score matrix."""
from __future__ import annotations
import time
import numpy as np
import torch
import torch.nn.functional as F
from common.utils import wpath, save_json, env_record
from . import attn as A
from .model import state_bytes


def ops(W=64, dil=4):
    sdpa = F.scaled_dot_product_attention
    return {
        "dense_sdpa_causal": (lambda q, k, v: sdpa(q, k, v, is_causal=True), "no mask (is_causal flag); fused backend if available"),
        "dense_masked_sdpa": (lambda q, k, v: sdpa(q, k, v, attn_mask=torch.ones(q.shape[2], q.shape[2], dtype=torch.bool, device=q.device).tril()), "MATERIALISES a TxT bool mask"),
        "window_masked_sdpa": (lambda q, k, v: A.attend(q, k, v, "window", W, dil), "MATERIALISES [H,T,T] bool mask; dense score computation"),
        "window_banded": (lambda q, k, v: A.local_banded(q, k, v, W), "no TxT tensor; 2W keys per query (exact)"),
        "dilated_masked_sdpa": (lambda q, k, v: A.attend(q, k, v, "dilated", W, dil), "MATERIALISES [H,T,T] bool mask (2 local + 2 dilated heads)"),
        "hybrid2_masked": (lambda q, k, v: A.attend(q, k, v, ("hybrid", 2), W, dil), "2 window heads (mask) + 2 linear heads (parallel TxT form)"),
        "linear_parallel": (lambda q, k, v: A.linear_parallel(q, k, v), "MATERIALISES TxT scores (quadratic form of linear attention)"),
        "linear_recurrent": (lambda q, k, v: A.linear_recurrent(q, k, v), "MATERIALISES [B,H,T,dk,dv] prefix states (cumsum)"),
        "linear_chunked": (lambda q, k, v: A.linear_chunked(q, k, v, 64), "O(T) memory: chunk=64 intra-chunk TxT + carried state"),
    }


def main(cfg):
    sc = cfg["part_b"]["sweep"]; recs = []
    for T in sc["lengths"]:
        g = torch.Generator().manual_seed(6304)
        q, k, v = [torch.randn(sc["B"], sc["H"], T, sc["dh"], generator=g).cuda() for _ in range(3)]
        for name, (fn, note) in ops(cfg["part_b"]["window"], cfg["part_b"]["dilation"]).items():
            r = dict(op=name, T=T, note=note)
            try:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
                with torch.no_grad():
                    for _ in range(sc["warmup"]):
                        fn(q, k, v)
                    torch.cuda.synchronize(); ts = []
                    for _ in range(sc["reps"]):
                        t0 = time.perf_counter(); fn(q, k, v); torch.cuda.synchronize(); ts.append(1e3 * (time.perf_counter() - t0))
                r.update(status="ok", ms=float(np.mean(ts)), ms_std=float(np.std(ts)), peak_alloc_mb=(torch.cuda.max_memory_allocated() - base) / 2**20)
            except torch.cuda.OutOfMemoryError:
                r["status"] = "OOM"
            torch.cuda.empty_cache(); recs.append(r)
            print(T, name, r["status"], f"{r.get('ms', float('nan')):.2f} ms {r.get('peak_alloc_mb', float('nan')):.0f} MiB", flush=True)
    # theoretical numbers at T=256 (per layer): pairs, state bytes; hybrid byte matching to the linear comparator (allowed precision adjustment)
    from .attn import keys_per_query
    c = cfg["part_b"]; th = {}
    for nm, sp in (("dense", "dense"), ("window", "window"), ("dilated", "dilated"), ("linear", "linear"), ("hybrid1", ("hybrid", 1)), ("hybrid2", ("hybrid", 2)), ("hybrid3", ("hybrid", 3))):
        th[nm] = dict(mean_keys_per_query_per_head=float(keys_per_query(sp, 256, c["window"], c["dilation"], c["n_heads"]).mean()),
                      attention_pairs_per_layer=float(keys_per_query(sp, 256, c["window"], c["dilation"], c["n_heads"]).sum()),
                      state_bytes_fp32=state_bytes(sp, cfg, 256, 4, 4, 4), state_bytes_local_fp16_linear_fp32=state_bytes(sp, cfg, 256, 4, 2, 2))
    save_json(dict(env=env_record(), records=recs, theory_T256=th, config=sc), wpath("results", "task2", "part_b", "inference_sweep.json"))
