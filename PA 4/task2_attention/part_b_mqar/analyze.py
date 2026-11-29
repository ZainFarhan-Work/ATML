"""Part B tables/figures from results/task2/part_b/runs/*.json.   python -m task2_attention.part_b_mqar.analyze"""
from __future__ import annotations
import glob, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common.utils import wpath, load_json, save_json, load_config


def load_runs():
    runs = {}
    for f in sorted(glob.glob(str(wpath("results", "task2", "part_b", "runs", "*.json")))):
        r = load_json(f)
        runs.setdefault(r["name"], []).append(r)
    return runs


def agg(rs, getter):
    v = np.array([getter(r) for r in rs], float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def main():
    cfg = load_config("task2"); bins = [f"[{a},{b})" for a, b in cfg["part_b"]["dist_bins"]]
    runs = {k: v for k, v in load_runs().items() if "test" in v[0]}
    rows = []
    for name, rs in runs.items():
        r0 = rs[0]; K = r0["K"]
        row = dict(run=name, attn=r0["attn"], n_local=r0.get("n_local"), K=K, train_regime=r0["train_regime"], seeds=len(rs), params=r0["n_params"],
                   train_s=np.mean([r["train_seconds"] for r in rs]), keys_per_query=r0["theory_T256"]["mean_keys_per_query_per_head"],
                   state_bytes_layer_fp32=r0["theory_T256"]["state_bytes_per_layer_fp32"], chance_K=1 / K, chance_64=1 / 64)
        for reg in ("near", "far", "mixed"):
            m, s = agg(rs, lambda r: r["test"][f"K{K}_{reg}"]["acc"]); row[f"{reg}_acc"], row[f"{reg}_std"] = m, s
            row[f"{reg}_loss"] = agg(rs, lambda r: r["test"][f"K{K}_{reg}"]["loss"])[0]
        for b in bins:
            row[f"mixed_bin{b}"] = agg(rs, lambda r: r["test"][f"K{K}_mixed"]["acc_by_bin"][b] or np.nan)[0]
        for ctl in ("test_masked_window", "test_dense_mask"):
            if ctl in rs[0]:
                for reg in ("near", "far", "mixed"):
                    row[f"{ctl}_{reg}_acc"] = agg(rs, lambda r: r[ctl][f"K{K}_{reg}"]["acc"])[0]
        rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(wpath("results", "task2", "part_b", "summary.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(df[["run", "seeds", "near_acc", "far_acc", "mixed_acc", "near_std", "far_std", "mixed_std", "params", "train_s"]].round(3).to_string(index=False))
    F = wpath("figures", "task2"); F.mkdir(parents=True, exist_ok=True)
    # learning curves (dev mixed accuracy; mean over seeds, per-seed thin lines)
    names = list(runs)
    fig, axs = plt.subplots(2, (len(names) + 1) // 2, figsize=(3.3 * ((len(names) + 1) // 2), 6), squeeze=False)
    for ax, name in zip(axs.flat, names):
        rs = runs[name]; K = rs[0]["K"]
        for r in rs:
            ax.plot([c["update"] for c in r["curve"]], [c["dev"][f"K{K}_mixed"]["acc"] for c in r["curve"]], alpha=.4, lw=.8, color="C0")
            ax.plot([c["update"] for c in r["curve"]], [c["dev"][f"K{K}_near"]["acc"] for c in r["curve"]], alpha=.4, lw=.8, color="C1")
            ax.plot([c["update"] for c in r["curve"]], [c["dev"][f"K{K}_far"]["acc"] for c in r["curve"]], alpha=.4, lw=.8, color="C2")
        ax.axhline(1 / K, color="k", ls=":", lw=.6); ax.set_title(name, fontsize=8); ax.set_ylim(0, 1.02)
    axs.flat[0].legend(["mixed", "near", "far"], fontsize=6)
    fig.suptitle("dev accuracy vs update (3 seeds; blue=mixed, orange=near, green=far; dotted=1/K)", fontsize=8); fig.tight_layout(); fig.savefig(F / "mqar_learning_curves.png", dpi=150); plt.close(fig)
    # train-loss curves
    fig, axs = plt.subplots(2, (len(names) + 1) // 2, figsize=(3.3 * ((len(names) + 1) // 2), 6), squeeze=False)
    for ax, name in zip(axs.flat, names):
        for r in runs[name]:
            y = np.array(r["train_loss_every10"]); ax.plot(np.arange(len(y)) * 10, y, alpha=.5, lw=.6)
        ax.set_title(name, fontsize=8); ax.set_yscale("log")
    fig.tight_layout(); fig.savefig(F / "mqar_train_loss.png", dpi=150); plt.close(fig)
    # distance-by-load heatmap: mixed test set, each model evaluated at the K it was trained at
    sel = [n for n in names if runs[n][0]["train_regime"] == "mixed"]
    G = np.array([[agg(runs[n], lambda r, b=b: r["test"][f"K{runs[n][0]['K']}_mixed"]["acc_by_bin"][b] or np.nan)[0] for b in bins] for n in sel])
    fig, ax = plt.subplots(figsize=(5.5, 0.38 * len(sel) + 1.2))
    im = ax.imshow(G, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(bins))); ax.set_xticklabels(bins, fontsize=7); ax.set_yticks(range(len(sel))); ax.set_yticklabels([f"{n} (trained K={runs[n][0]['K']})" for n in sel], fontsize=7)
    for i in range(len(sel)):
        for j in range(len(bins)):
            ax.text(j, i, f"{G[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w" if G[i, j] < .6 else "k")
    ax.set_xlabel("source-query distance bin (mixed test set)"); plt.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(F / "mqar_distance_by_load.png", dpi=160); plt.close(fig)
    # inference sweep
    f = wpath("results", "task2", "part_b", "inference_sweep.json")
    if f.exists():
        sw = load_json(f)["records"]; fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        for op in dict.fromkeys(r["op"] for r in sw):
            rs = [r for r in sw if r["op"] == op and r["status"] == "ok"]
            if rs:
                ax[0].plot([r["T"] for r in rs], [r["ms"] for r in rs], "o-", label=op); ax[1].plot([r["T"] for r in rs], [r["peak_alloc_mb"] for r in rs], "o-", label=op)
        for a, t in zip(ax, ("forward latency (ms)", "peak allocated (MiB)")):
            a.set_xscale("log", base=2); a.set_yscale("log"); a.set_xlabel("T"); a.set_title(t); a.legend(fontsize=5)
        fig.tight_layout(); fig.savefig(F / "mqar_inference_sweep.png", dpi=150); plt.close(fig)
    save_json(rows, wpath("results", "task2", "part_b", "summary.json"))


if __name__ == "__main__":
    main()
