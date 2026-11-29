"""Part A driver: A1 correctness (causality, edge cases), A2 tile-size/dtype checks, A3 benchmark vs SDPA.
    python -m task2_attention.part_a_operators.bench            # -> results/task2/part_a/*.json, figures/task2/part_a_*.png
"""
from __future__ import annotations
import argparse, time
import numpy as np
import torch
from common.utils import load_config, wpath, save_json, seed_everything, env_record
from .ops import dense_attention, tiled_attention, sdpa_attention, detect_default_backend

DT = dict(float16=torch.float16, float32=torch.float32)


def make_qkv(B, H, L, d, dtype, device="cuda", seed=6304):
    g = torch.Generator(device="cpu").manual_seed(seed)
    mk = lambda: torch.randn(B, H, L, d, generator=g).to(device=device, dtype=dtype)
    return mk(), mk(), mk()


def _err(a, b):
    a, b = a.float(), b.float()
    return dict(max_abs=(a - b).abs().max().item(), rel_l2=((a - b).norm() / b.norm().clamp_min(1e-30)).item())


def fwd_bwd(fn, q, k, v, w):
    q, k, v = [x.detach().clone().requires_grad_(True) for x in (q, k, v)]
    out = fn(q, k, v)
    (out.float() * w).sum().backward()
    return out.detach(), (q.grad, k.grad, v.grad)


def reference(q, k, v, w):
    """Dense FP32 reference on the same (possibly fp16-rounded) inputs."""
    return fwd_bwd(lambda a, b, c: dense_attention(a, b, c), q.float(), k.float(), v.float(), w)


def a1_correctness(cfg):
    out = {}
    B, H, L, d = 1, 2, 256, 64
    q, k, v = make_qkv(B, H, L, d, torch.float32)
    base = dense_attention(q, k, v)
    for name, fn in (("dense", dense_attention), ("tiled", lambda a, b, c: tiled_attention(a, b, c, 64, 64)), ("sdpa", sdpa_attention)):
        cut = 100
        k2, v2 = k.clone(), v.clone()
        k2[:, :, cut:] = torch.randn_like(k2[:, :, cut:]) * 5; v2[:, :, cut:] = torch.randn_like(v2[:, :, cut:]) * 5
        o1, o2 = fn(q, k, v), fn(q, k2, v2)
        out[f"causality_{name}"] = dict(max_abs_change_before_cut=(o1[:, :, :cut] - o2[:, :, :cut]).abs().max().item(),
                                        max_abs_change_after_cut=(o1[:, :, cut:] - o2[:, :, cut:]).abs().max().item())
    # extreme scores (would overflow exp without max-subtraction), fp16
    qh, kh, vh = [x.half() * 40 for x in (q, k, v)]
    ref = dense_attention(qh.float(), kh.float(), vh.float())
    for name, fn in (("dense", dense_attention), ("tiled", lambda a, b, c: tiled_attention(a, b, c, 64, 64)), ("sdpa", sdpa_attention)):
        o = fn(qh, kh, vh)
        out[f"extreme_scores_fp16_{name}"] = dict(finite=bool(torch.isfinite(o).all().item()), **_err(o, ref))
    # all-masked rows: rows 10..19 may attend to nothing
    mask = torch.ones(L, L, dtype=torch.bool, device=q.device); mask[10:20] = False
    for name, fn in (("dense", lambda a, b, c: dense_attention(a, b, c, mask=mask)), ("tiled", lambda a, b, c: tiled_attention(a, b, c, 64, 64, mask=mask))):
        o = fn(q, k, v)
        out[f"all_masked_rows_{name}"] = dict(finite=bool(torch.isfinite(o).all().item()), masked_rows_are_zero=bool((o[:, :, 10:20] == 0).all().item()))
    # tiled == dense for several tile sizes and dtypes (A2), L=512
    L2 = 512
    for dtn, dt in DT.items():
        q, k, v = make_qkv(2, 4, L2, 64, dt); w = torch.randn(2, 4, L2, 64, device="cuda")
        ro, rg = reference(q, k, v, w)
        for bq, bk in cfg["part_a"]["tile_sizes_check"]:
            o, g = fwd_bwd(lambda a, b, c: tiled_attention(a, b, c, bq, bk), q, k, v, w)
            out[f"tiled_{dtn}_bq{bq}_bk{bk}"] = dict(out=_err(o, ro), dq=_err(g[0], rg[0]), dk=_err(g[1], rg[1]), dv=_err(g[2], rg[2]))
        o, g = fwd_bwd(lambda a, b, c: dense_attention(a, b, c), q, k, v, w)
        out[f"dense_{dtn}"] = dict(out=_err(o, ro), dq=_err(g[0], rg[0]), dk=_err(g[1], rg[1]), dv=_err(g[2], rg[2]))
    return out


def timed(fn, reps, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(); t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(1e3 * (time.perf_counter() - t0))
    return ts


def bench_one(name, fn, q, k, v, w, ref, reps, warmup):
    """Returns a record; OOM / unsupported are recorded, not hidden."""
    rec = dict(method=name)
    try:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        with torch.no_grad():
            ts = timed(lambda: fn(q, k, v), reps, warmup)
        rec.update(fwd_ms=float(np.mean(ts)), fwd_std_ms=float(np.std(ts)), fwd_peak_alloc_mb=(torch.cuda.max_memory_allocated() - base) / 2**20,
                   fwd_peak_reserved_mb=torch.cuda.max_memory_reserved() / 2**20)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
        ts = timed(lambda: fwd_bwd(fn, q, k, v, w), reps, warmup)
        rec.update(fwdbwd_ms=float(np.mean(ts)), fwdbwd_std_ms=float(np.std(ts)), fwdbwd_peak_alloc_mb=(torch.cuda.max_memory_allocated() - base) / 2**20,
                   fwdbwd_peak_reserved_mb=torch.cuda.max_memory_reserved() / 2**20)
        if ref is not None:
            o, g = fwd_bwd(fn, q, k, v, w)
            rec.update(out_err=_err(o, ref[0]), dq_err=_err(g[0], ref[1][0]), dk_err=_err(g[1], ref[1][1]), dv_err=_err(g[2], ref[1][2]))
        rec["status"] = "ok"
    except torch.cuda.OutOfMemoryError:
        rec["status"] = "OOM"
    except (RuntimeError, NotImplementedError) as e:
        rec["status"] = f"unsupported: {str(e)[:120]}"
    torch.cuda.empty_cache()
    return rec


def a3_benchmark(cfg):
    pa = cfg["part_a"]; recs = []; backends = {}
    for dtn in pa["dtypes"]:
        for L in pa["lengths"]:
            q, k, v = make_qkv(pa["B"], pa["H"], L, pa["dh"], DT[dtn])
            w = torch.randn(pa["B"], pa["H"], L, pa["dh"], device="cuda", generator=None)
            ref = None
            if L <= pa["ref_max_len"]:
                try:
                    ref = reference(q, k, v, w)
                except torch.cuda.OutOfMemoryError:
                    ref = None; torch.cuda.empty_cache()
            try:
                backends[f"{dtn}_{L}"] = detect_default_backend(q, k, v)
            except Exception as e:
                backends[f"{dtn}_{L}"] = f"error: {str(e)[:80]}"
            methods = [("dense", lambda a, b, c: dense_attention(a, b, c)),
                       ("tiled", lambda a, b, c: tiled_attention(a, b, c, pa["tiled"]["block_q"], pa["tiled"]["block_k"])),
                       ("sdpa_default", lambda a, b, c: sdpa_attention(a, b, c))]
            methods += [(f"sdpa_{be}", (lambda be: lambda a, b, c: sdpa_attention(a, b, c, be))(be)) for be in ("flash", "efficient", "math", "cudnn")]
            for name, fn in methods:
                r = bench_one(name, fn, q, k, v, w, ref, pa["reps"], pa["warmup"]); r.update(dtype=dtn, L=L, reference="dense_fp32" if ref is not None else "none")
                recs.append(r)
                print(dtn, L, name, r["status"], f"fwd={r.get('fwd_ms', float('nan')):.2f}ms fb={r.get('fwdbwd_ms', float('nan')):.2f}ms", flush=True)
            del ref, q, k, v, w
            torch.cuda.empty_cache()
    return recs, backends


def plot(recs, fig_dir):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig_dir.mkdir(parents=True, exist_ok=True)
    for dtn in ("float16", "float32"):
        fig, ax = plt.subplots(1, 4, figsize=(18, 4))
        for m in ("dense", "tiled", "sdpa_default", "sdpa_flash", "sdpa_efficient", "sdpa_math"):
            rs = sorted([r for r in recs if r["method"] == m and r["dtype"] == dtn and r["status"] == "ok"], key=lambda r: r["L"])
            if not rs:
                continue
            Ls = [r["L"] for r in rs]
            ax[0].plot(Ls, [r["fwd_ms"] for r in rs], "o-", label=m); ax[1].plot(Ls, [r["fwdbwd_ms"] for r in rs], "o-", label=m)
            ax[2].plot(Ls, [r["fwd_peak_alloc_mb"] for r in rs], "o-", label=m); ax[3].plot(Ls, [r["fwdbwd_peak_alloc_mb"] for r in rs], "o-", label=m)
        for a, t in zip(ax, ("forward latency (ms)", "forward+backward latency (ms)", "forward peak allocated (MiB)", "fwd+bwd peak allocated (MiB)")):
            a.set_xscale("log", base=2); a.set_yscale("log"); a.set_title(f"{t} [{dtn}]", fontsize=9); a.set_xlabel("sequence length L"); a.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(fig_dir / f"part_a_{dtn}.png", dpi=150); plt.close(fig)


def main():
    cfg = load_config("task2"); seed_everything(cfg["seed"])
    out = wpath("results", "task2", "part_a")
    res = dict(env=env_record(), a1_a2=a1_correctness(cfg))
    save_json(res, out / "a1_a2_correctness.json")
    recs, backends = a3_benchmark(cfg)
    save_json(dict(env=env_record(), default_backend=backends, records=recs, config=cfg["part_a"]), out / "a3_benchmark.json")
    plot(recs, wpath("figures", "task2"))


if __name__ == "__main__":
    main()
