"""Task 3 tables/figures -> results/task3/analysis.json, figures/task3/*.png.   python -m task3_speculative.analyze"""
from __future__ import annotations
import gzip, json, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common.utils import load_config, wpath, save_json
from .eval.costs import break_even, speedup

rng = np.random.default_rng(6304)


def boot(vals_by_prompt, stat, B):
    """Paired bootstrap over prompts. vals_by_prompt: array [n_prompts, ...] -> stat(array) CI."""
    n = len(vals_by_prompt); out = [stat(vals_by_prompt[rng.integers(0, n, n)]) for _ in range(B)]
    return float(stat(vals_by_prompt)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def load_runs(tag):
    return [json.loads(l) for l in open(wpath("results", "task3", f"bench_{tag}", "runs.jsonl"))]


def main():
    cfg = load_config("task3"); B = cfg["eval"]["bootstrap_resamples"]; A = {}
    # ---- alignment
    al = {}
    for f in sorted(glob.glob(str(wpath("results", "task3", "align", "*.json.gz")))):
        d = json.load(gzip.open(f)); rows = d["rows"]
        def agg(rs):
            by = {}
            for r in rs: by.setdefault(r["prompt_id"], []).append([r["fkl"], r["rkl"], r["tv"], r["agree"], r["accept"]])
            arr = np.array([np.mean(v, 0) for v in by.values()])      # prompt-level means, then average over prompts
            return {k: boot(arr[:, i], np.mean, B) for i, k in enumerate(["fkl", "rkl", "tv", "agree", "accept"])}
        e = {"all": agg(rows)}
        for dom in sorted({r["domain"] for r in rows}): e[dom] = agg([r for r in rows if r["domain"] == dom])
        for lo, hi in ((1, 16), (17, 32), (33, 64), (65, 192)):
            sub = [r for r in rows if lo <= r["position"] <= hi]
            if sub: e[f"pos{lo}-{hi}"] = agg(sub)
        al[f"{d['bank']}__{d['draft']}"] = e
    A["alignment"] = al
    # ---- standalone quality
    sf = wpath("results", "task3", "standalone.jsonl")
    if sf.exists():
        rows = [json.loads(l) for l in open(sf)]; q = {}
        for m in sorted({r["model"] for r in rows}):
            for dom in ("math", "short_familiar", "short_shifted"):
                rs = [r for r in rows if r["model"] == m and r["domain"] == dom]
                if rs:
                    by = {}
                    for r in rs: by.setdefault(r["prompt_id"], []).append(r["correct"])
                    arr = np.array([np.mean(v) for v in by.values()])
                    q[f"{m}|{dom}"] = dict(acc=boot(arr, np.mean, B), n_prompts=len(arr), trunc=float(np.mean([r["truncated"] for r in rs])),
                                           mean_len=float(np.mean([r["n_tokens"] for r in rs])))
        A["standalone"] = q
    # ---- speed benchmark
    bf = wpath("results", "task3", "bench_main", "runs.jsonl")
    if bf.exists():
        runs = load_runs("main"); S = {}
        for mode in ("main", "diag64"):
            R = [r for r in runs if r["mode"] == mode]
            if not R: continue
            tg = {(r["prompt_id"], r["rep"], r["seed"]): r for r in R if r["kind"] == "target"}
            for d in sorted({r["draft"] for r in R if r["kind"] == "spec"}):
                for g in cfg["eval"]["gammas"]:
                    for dom in ("all", "math", "short"):
                        sp = [r for r in R if r["kind"] == "spec" and r["draft"] == d and r["gamma"] == g and (dom == "all" or r["domain"].startswith(dom))]
                        by = {}
                        for r in sp:
                            t = tg[(r["prompt_id"], r["rep"], r["seed"])]
                            by.setdefault(r["prompt_id"], []).append([r["n_tokens"], r["wall_s"], t["n_tokens"], t["wall_s"], r["accepted"], r["examined"], r["target_passes"], r["emitted"]])
                        if not by: continue
                        arr = np.array([np.sum(v, 0) for v in by.values()])
                        sp_up = lambda a: (a[:, 0].sum() / a[:, 1].sum()) / (a[:, 2].sum() / a[:, 3].sum())   # token-weighted e2e speed ratio
                        S[f"{mode}|{d}|g{g}|{dom}"] = dict(speedup=boot(arr, sp_up, B), accept=boot(arr, lambda a: a[:, 4].sum() / max(a[:, 5].sum(), 1), B),
                                                          tokens_per_pass=boot(arr, lambda a: a[:, 7].sum() / a[:, 6].sum(), B), n_prompts=len(arr))
        A["bench"] = S
    cf = wpath("results", "task3", "costs.json")
    if cf.exists():
        c = json.load(open(cf)); proj = {}
        for ctx, row in c["per_ctx"].items():
            for dn, dd in row["drafts"].items():
                for g in cfg["eval"]["gammas"]:
                    v = row["v_gamma"][str(g)]; proj[f"{ctx}|{dn}|g{g}"] = dict(c=dd["c"], v=v, break_even_alpha=break_even(g, dd["c"], v), S_at_alpha=[dict(alpha=a, S=speedup(a, g, dd["c"], v)) for a in (0.6, 0.7, 0.8, 0.9)])
        A["cost_model"] = proj
    tr = {}
    for f in glob.glob(str(wpath("results", "task3", "train", "*", "summary.json"))):
        s = json.load(open(f)); tr[s["name"]] = s
    pc = wpath("results", "task3", "teacher_pool_cost.json")
    A["training"] = tr; A["teacher_pool_cost"] = json.load(open(pc)) if pc.exists() else None
    save_json(A, wpath("results", "task3", "analysis.json"))
    # ---- figure: acceptance & speedup
    if "bench" in A:
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4)); ds = sorted({k.split("|")[1] for k in A["bench"]})
        for i, key in enumerate(("accept", "speedup")):
            for j, g in enumerate(cfg["eval"]["gammas"]):
                ys = [A["bench"].get(f"main|{d}|g{g}|all", {}).get(key, (np.nan,) * 3) for d in ds]
                ax[i].errorbar(np.arange(len(ds)) + 0.15 * j, [y[0] for y in ys], [[y[0] - y[1] for y in ys], [y[2] - y[0] for y in ys]], fmt="o", capsize=3, label=f"γ={g}")
            ax[i].set_xticks(range(len(ds))); ax[i].set_xticklabels(ds, rotation=25, ha="right", fontsize=7); ax[i].set_title(key); ax[i].legend()
        plt.tight_layout(); p = wpath("figures", "task3"); p.mkdir(parents=True, exist_ok=True); plt.savefig(p / "bench.png", dpi=150)
    print(json.dumps({k: (list(v)[:3] if isinstance(v, dict) else v) for k, v in A.items()}, default=str)[:600])


if __name__ == "__main__":
    main()
