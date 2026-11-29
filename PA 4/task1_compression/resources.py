"""Storage accounting (dense FP16 / unstructured-sparse / 2:4 / packed low-bit) and latency + peak-memory measurement.
All storage numbers are *calculated* from the format definitions below; all latency numbers are *measured* on dense FP16
execution (no sparse / low-bit kernels are used, so zeros and fake-quantised weights give no speed-up by construction)."""
from __future__ import annotations
import math, time
import numpy as np
import torch
from .modelio import eligible_linears
from .quantization.quantizer import packed_bytes


def dense_fp16_bytes(acct):
    return 2 * acct["total_params_counted_once"]


def sparse_bytes_matrix(W: torch.Tensor):
    """Unstructured 16-bit sparse format: 1 mask bit per weight (byte-aligned per matrix) + 16 bits per nonzero."""
    n, nnz = W.numel(), int((W != 0).sum().item())
    return dict(n=n, nnz=nnz, mask_bytes=math.ceil(n / 8), value_bytes=2 * nnz, total=math.ceil(n / 8) + 2 * nnz)


def sparse_model_storage(model, cfg, acct, structured_24=False):
    nnz = tot = 0
    elig_bytes = 0
    for _, lin in eligible_linears(model, cfg):
        s = sparse_bytes_matrix(lin.weight.data)
        nnz += s["nnz"]; tot += s["n"]; elig_bytes += s["total"]
    other = 2 * acct["other_params"]
    out = dict(eligible_nnz=nnz, eligible_total=tot, nonzero_fraction=nnz / tot, achieved_sparsity=1 - nnz / tot,
               sparse_fp16_eligible_bytes=elig_bytes, other_fp16_bytes=other, sparse_fp16_total_bytes=elig_bytes + other,
               dense_fp16_total_bytes=dense_fp16_bytes(acct))
    if structured_24:  # NVIDIA-style 2:4: 2 kept FP16 values per group of 4 + 2-bit position index per kept value
        out["structured_2_4_eligible_bytes"] = math.ceil(tot / 2 * (16 + 2) / 8)
        out["structured_2_4_total_bytes"] = out["structured_2_4_eligible_bytes"] + other
    return out


def quant_model_storage(model, cfg, acct, bits_map):
    q = cfg["quant"]
    payload = meta = 0
    for name, lin in eligible_linears(model, cfg):
        r, d = lin.weight.shape
        pb = packed_bytes(r, d, bits_map[name], q["group_size"], q["scale_bytes"], q["zero_bytes"])
        payload += pb["payload"]; meta += pb["meta"]
    other = 2 * acct["other_params"]  # embeddings (tied: once), norms (incl. AWQ-folded), biases, all FP16
    elig = sum(l.weight.numel() for _, l in eligible_linears(model, cfg))
    return dict(payload_bytes=payload, metadata_bytes=meta, other_fp16_bytes=other, packed_total_bytes=payload + meta + other,
                nominal_bits_per_eligible_weight=8 * payload / elig, effective_bits_per_eligible_weight=8 * (payload + meta) / elig,
                dense_fp16_total_bytes=dense_fp16_bytes(acct))


def bytes_for_bits(rows, din, bits, cfg):
    q = cfg["quant"]
    return packed_bytes(rows, din, bits, q["group_size"], q["scale_bytes"], q["zero_bytes"])["total"]


# ------------------------------------------------------------------ latency
def _timed(fn, reps, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
    return ts


@torch.no_grad()
def measure_latency(model, cfg, device="cuda"):
    r = cfg["resources"]
    g = torch.Generator().manual_seed(6304)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    out = dict(unit="milliseconds", reps=r["reps"], warmup=r["warmup"], note="dense FP16 execution (fake-quantised / zero-filled weights)")
    for L in r["prefill_lengths"]:
        ids = torch.randint(0, 150000, (1, L), generator=g).to(device)
        ts = _timed(lambda: model(ids, use_cache=True, logits_to_keep=1), r["reps"], r["warmup"])
        out[f"prefill_{L}"] = dict(mean_ms=1e3 * float(np.mean(ts)), std_ms=1e3 * float(np.std(ts)), all_ms=[1e3 * t for t in ts])
    from transformers import DynamicCache
    ids = torch.randint(0, 150000, (1, r["decode_prompt_len"]), generator=g).to(device)

    def decode():
        cache = DynamicCache()
        o = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        tok = o.logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(r["decode_tokens"]):
            o = model(tok, past_key_values=cache, use_cache=True)
            tok = o.logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    for _ in range(r["warmup"]):
        decode()
    ts = [decode() for _ in range(r["reps"])]
    out[f"decode_{r['decode_tokens']}tok"] = dict(mean_ms=1e3 * float(np.mean(ts)), std_ms=1e3 * float(np.std(ts)),
                                                 per_token_ms=1e3 * float(np.mean(ts)) / r["decode_tokens"], all_ms=[1e3 * t for t in ts])
    out["peak_allocated_gb"] = torch.cuda.max_memory_allocated() / 2**30
    return out
