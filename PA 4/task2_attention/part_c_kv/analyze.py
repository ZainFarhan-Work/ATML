"""Part C tables, paired bootstrap, breakdowns, qualitative cases.   python -m task2_attention.part_c_kv.analyze"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common.utils import wpath, save_json, load_json, load_config

METHODS = ["fp16", "sink_recent", "qa_evict", "int4_token", "int4_channel", "hybrid"]
PAIRS = [("qa_evict", "sink_recent"), ("int4_channel", "int4_token"), ("hybrid", "qa_evict"), ("hybrid", "int4_channel"), ("qa_evict", "int4_channel"),
         ("hybrid", "int4_token"), ("fp16", "hybrid"), ("fp16", "qa_evict"), ("fp16", "int4_channel")]


def boot(a, b, n_boot, seed=6304):
    rng = np.random.default_rng(seed); n = len(a); idx = rng.integers(0, n, (n_boot, n))
    d = (a[idx] - b[idx]).mean(1)
    return dict(diff=float((a - b).mean()), lo=float(np.quantile(d, .025)), hi=float(np.quantile(d, .975)), n=int(n), resamples=n_boot)


def main():
    cfg = load_config("task2"); nb = cfg["part_c"]["bootstrap_resamples"]
    df = pd.DataFrame([json.loads(l) for l in open(wpath("results", "task2", "part_c", "per_prompt.jsonl"))])
    ref = df[df.method == "fp16"].set_index("case_id")
    df["ref_correct"] = df.case_id.map(ref.exact)
    df["ev_frac"] = df.evidence.apply(lambda e: e["mean_fraction"] if isinstance(e, dict) else np.nan)
    df["ev_all"] = df.evidence.apply(lambda e: e["frac_heads_with_all_evidence"] if isinstance(e, dict) else np.nan)
    df["decode_ms_per_tok"] = 1e3 * df.decode_s / df.n_generated.clip(lower=1)
    out = wpath("results", "task2", "part_c")
    # --- main matched-budget table
    rows = []
    for m in METHODS:
        d = df[df.method == m]
        rows.append(dict(method=m, n=len(d), acc=d.exact.mean(), acc_given_ref_correct=d[d.ref_correct == 1].exact.mean(), nll=d.nll_gold.mean(), kl_post=d.kl_post_prefill.mean(),
                         kl_tf=d.kl_teacher_forced_mean.mean(), evidence_frac=d.ev_frac.mean(), evidence_all_heads=d.ev_all.mean(),
                         bytes_frac_of_fp16=d.frac_of_fp16.mean(), bytes_mean=d.bytes.mean(), budget_mean=d.budget_bytes.mean(), allocated_cache_bytes=d.allocated_cache_bytes.mean(),
                         shared_decode_bytes=d.shared_decode_bytes.mean(), k_rel_l2=d.k_rel_l2.mean(), v_rel_l2=d.v_rel_l2.mean(), prefill_s=d.prefill_s.mean(), scoring_s=d.scoring_s.mean(),
                         compress_s=d.compress_s.mean(), suffix_prefill_s=d.suffix_prefill_s.mean(), decode_ms_per_tok=d.decode_ms_per_tok.mean(), peak_alloc_gb=d.peak_alloc_gb.mean(),
                         exact_n_correct=int(d.exact.sum())))
    main_tab = pd.DataFrame(rows); main_tab.to_csv(out / "main_table.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(main_tab[["method", "n", "acc", "acc_given_ref_correct", "nll", "kl_post", "kl_tf", "evidence_frac", "bytes_frac_of_fp16", "peak_alloc_gb"]].round(4).to_string(index=False))
    # --- breakdowns
    br = {}
    for key in ("target_tokens", "position", "distractors"):
        br[key] = df.pivot_table(index=key, columns="method", values="exact", aggfunc="mean")[METHODS].round(3).reset_index().to_dict("records")
    br["cell_target_position_distractors"] = df.pivot_table(index=["target_tokens", "position", "distractors"], columns="method", values="exact", aggfunc="mean")[METHODS].round(2).reset_index().to_dict("records")
    save_json(br, out / "breakdowns.json")
    for key in ("target_tokens", "position", "distractors"):
        print(df.pivot_table(index=key, columns="method", values="exact", aggfunc="mean")[METHODS].round(3))
    # --- paired bootstrap over prompts (full 180-prompt set)
    piv = df.pivot(index="case_id", columns="method", values="exact")[METHODS].dropna()
    pivn = df.pivot(index="case_id", columns="method", values="nll_gold")[METHODS].dropna()
    bs = {f"{a}-{b}": dict(exact_match=boot(piv[a].values.astype(float), piv[b].values.astype(float), nb), nll_gold=boot(pivn[a].values, pivn[b].values, nb)) for a, b in PAIRS}
    save_json(bs, out / "paired_bootstrap.json")
    # --- qualitative: rule fixed in advance = first 6 cases (by id) where fp16 is correct and >=1 compressed method is wrong; plus first 2 where all are right
    ids = sorted(piv.index)
    flips = [i for i in ids if piv.loc[i, "fp16"] == 1 and (piv.loc[i, METHODS[1:]] == 0).any()][:6]
    allok = [i for i in ids if (piv.loc[i] == 1).all()][:2]
    q = []
    for i in flips + allok:
        sub = df[df.case_id == i].set_index("method")
        q.append(dict(case_id=i, code=sub.code.iloc[0], position=sub.position.iloc[0], distractors=int(sub.distractors.iloc[0]),
                      generations={m: sub.loc[m, "text"] for m in METHODS}, exact={m: int(sub.loc[m, "exact"]) for m in METHODS},
                      evidence_fraction_retained={m: (None if not isinstance(sub.loc[m, "evidence"], dict) else sub.loc[m, "evidence"]["mean_fraction"]) for m in METHODS},
                      nll_gold={m: float(sub.loc[m, "nll_gold"]) for m in METHODS}, n_fp16_positions={m: sub.loc[m, "n_fp16_positions"] for m in METHODS}))
    save_json(q, out / "qualitative.json")
    # --- figures
    F = wpath("figures", "task2"); F.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    ax[0].bar(METHODS, main_tab.acc); ax[0].set_ylim(0, 1.05); ax[0].set_title("exact-match accuracy (180 prompts), matched INT4 budget"); ax[0].tick_params(axis="x", rotation=45, labelsize=7)
    for j, key in enumerate(("position", "distractors", "target_tokens")):
        t = df.pivot_table(index=key, columns="method", values="exact", aggfunc="mean")[METHODS]
        t.plot(kind="bar", ax=ax[j + 1], legend=(j == 0), rot=0); ax[j + 1].set_title(f"accuracy by {key}", fontsize=9); ax[j + 1].set_ylim(0, 1.05)
    ax[1].legend(fontsize=5)
    fig.tight_layout(); fig.savefig(F / "kv_accuracy_breakdown.png", dpi=150); plt.close(fig)
    # bytes: packed vs allocated
    fig, ax = plt.subplots(figsize=(6, 3.6)); w = .4; x = np.arange(len(METHODS))
    ax.bar(x - w / 2, main_tab.bytes_mean / 2**20, w, label="calculated packed / retained bytes (MiB)"); ax.bar(x + w / 2, main_tab.allocated_cache_bytes / 2**20, w, label="allocated cache tensors (MiB)")
    ax.set_xticks(x); ax.set_xticklabels(METHODS, rotation=45, fontsize=7); ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(F / "kv_bytes_vs_allocated.png", dpi=150); plt.close(fig)
    # systems benchmark
    f = out / "systems_bench.json"
    if f.exists():
        sb = pd.DataFrame([{**{k: r[k] for k in ("L", "B", "layout", "bits") if k in r}, "pack_ms": r.get("pack", {}).get("mean_ms"), "unpack_ms": r.get("unpack", {}).get("mean_ms"),
                            "fp16_step_ms": r["fp16_step"]["mean_ms"], "step_with_unpack_ms": r.get("step_with_unpack", {}).get("mean_ms"), "serialized_bytes": r.get("serialized_bytes"),
                            "formula_bytes": r.get("formula_bytes"), "fp16_bytes": r.get("fp16_bytes"), "status": r.get("status", "ok")} for r in load_json(f)["records"]])
        sb.to_csv(out / "systems_table.csv", index=False); print(sb.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
