"""Builds every Task-1 table / figure / qualitative file from saved results (no GPU, no model).
    python -m task1_compression.analyze
Outputs: results/task1/summary.csv|json, paired_bootstrap.json, qualitative.json, figures/task1/*.png"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common.utils import wpath, load_json, save_json
from common.stats import paired_bootstrap_acc, paired_bootstrap_ppl
from .data import load_hellaswag

RES = lambda: wpath("results", "task1")
ORDER = ["baseline", "p1_s25", "p1_s50", "p1_s75", "p2_s25", "p2_s50", "p2_s75", "p3_s50", "p3_s75", "nm24",
         "q1_b8", "q1_b4", "q1_b3", "q2_b8", "q2_b4", "q2_b3", "q3_b4", "q3_b3"]
PAIRS = [("p3_s50", "p2_s50"), ("p3_s75", "p2_s75"), ("q3_b4", "q2_b4"), ("q3_b3", "q2_b3"),
         ("p2_s50", "p1_s50"), ("p2_s75", "p1_s75"), ("q2_b4", "q1_b4"), ("q2_b3", "q1_b3"), ("nm24", "p2_s50")]


def load_all():
    out = {}
    for n in ORDER:
        d = RES() / "conditions" / n
        if (d / "metrics.json").exists():
            out[n] = (load_json(d / "metrics.json"), dict(np.load(d / "arrays.npz")))
    return out


def summary(C):
    base = C["baseline"][0]
    rows = []
    for n, (m, a) in C.items():
        st = m["storage"]; lat = m["latency"]
        r = dict(condition=n, family=m["family"],
                 wiki_N=m["wikitext2"]["N"], wiki_nll=m["wikitext2"]["mean_nll"], wiki_ppl=m["wikitext2"]["ppl"],
                 c4_N=m["c4_val"]["N"], c4_nll=m["c4_val"]["mean_nll"], c4_ppl=m["c4_val"]["ppl"],
                 hs_subset=m["hellaswag_subset"], hs_n=m["hellaswag"]["n"], hs_acc=m["hellaswag"]["acc"], hs_acc_norm=m["hellaswag"]["acc_norm"],
                 hs512_acc=m["hellaswag_diag512"]["acc"], hs512_acc_norm=m["hellaswag_diag512"]["acc_norm"],
                 d_wiki_ppl=m["wikitext2"]["ppl"] - base["wikitext2"]["ppl"], d_c4_ppl=m["c4_val"]["ppl"] - base["c4_val"]["ppl"],
                 d_hs512_acc_pp=100 * (m["hellaswag_diag512"]["acc"] - base["hellaswag_diag512"]["acc"]),
                 d_hs512_acc_norm_pp=100 * (m["hellaswag_diag512"]["acc_norm"] - base["hellaswag_diag512"]["acc_norm"]),
                 prefill512_ms=lat["prefill_512"]["mean_ms"], prefill2048_ms=lat["prefill_2048"]["mean_ms"],
                 decode64_ms=lat["decode_64tok"]["mean_ms"], peak_mem_gb=lat["peak_allocated_gb"],
                 compress_s=m["compress"].get("seconds"), calib_s=m["compress"].get("calibration_seconds"),
                 dense_fp16_bytes=st.get("dense_fp16_total_bytes"))
        if "achieved_sparsity" in st:
            r.update(achieved_sparsity=st["achieved_sparsity"], nonzero_fraction=st["nonzero_fraction"], sparse_fp16_bytes=st["sparse_fp16_total_bytes"],
                     structured_2_4_bytes=st.get("structured_2_4_total_bytes"))
        if "packed_total_bytes" in st:
            r.update(packed_bytes=st["packed_total_bytes"], metadata_bytes=st["metadata_bytes"], eff_bits=st["effective_bits_per_eligible_weight"])
        if "layer_output_error" in m:
            r.update(calib_err_mean=m["layer_output_error"]["mean"], calib_err_max=m["layer_output_error"]["max"])
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(RES() / "summary.csv", index=False)
    save_json(rows, RES() / "summary.json")
    return df


def paired(C, nb):
    out = {}
    def ppl(a, b, key):
        return paired_bootstrap_ppl(a[f"{key}_nll"], a[f"{key}_cnt"], b[f"{key}_nll"], b[f"{key}_cnt"], nb)
    def hs(a, b, col):
        n = min(len(a["hs_ll"]), len(b["hs_ll"]))
        return n
    hsd = load_hellaswag()
    gold = np.array([e["gold"] for e in hsd]); chars = np.array([e["ending_chars"] for e in hsd], float)
    def correct(arr, norm):
        n = len(arr["hs_ll"])
        s = arr["hs_ll"] / chars[:n] if norm else arr["hs_ll"]
        return (s.argmax(1) == gold[:n])
    for x, y in PAIRS + [(n, "baseline") for n in ORDER if n != "baseline"]:
        if x not in C or y not in C:
            continue
        ax, ay = C[x][1], C[y][1]
        n = min(len(ax["hs_ll"]), len(ay["hs_ll"]))
        out[f"{x}-{y}"] = dict(wikitext2=ppl(ax, ay, "wiki"), c4_val=ppl(ax, ay, "c4"),
                               hellaswag_acc=paired_bootstrap_acc(correct(ax, False)[:n], correct(ay, False)[:n], nb),
                               hellaswag_acc_norm=paired_bootstrap_acc(correct(ax, True)[:n], correct(ay, True)[:n], nb),
                               hellaswag_n=int(n), hellaswag_note="full 2000 IDs" if n == 2000 else f"first {n} IDs (paired diagnostic subset)")
    save_json(out, RES() / "paired_bootstrap.json")
    return out


# ----------------------------------------------------------------------------- figures
def _grid(vals_by_name, projs=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
    G = np.full((28, 7), np.nan)
    for n, v in vals_by_name.items():
        p = n.split("."); G[int(p[2]), projs.index(p[-1])] = v
    return G


def _heat(ax, G, title, cmap="viridis", fmt=None, log=False):
    im = ax.imshow(np.log10(np.maximum(G, 1e-12)) if log else G, aspect="auto", cmap=cmap)
    ax.set_xticks(range(7)); ax.set_xticklabels(["q", "k", "v", "o", "gate", "up", "down"]); ax.set_ylabel("block")
    ax.set_title(title, fontsize=9); plt.colorbar(im, ax=ax, fraction=0.05)


def figures(C):
    F = wpath("figures", "task1"); F.mkdir(parents=True, exist_ok=True)
    R = RES()
    # --- sensitivity maps
    if (R / "sensitivity" / "prune.json").exists():
        s = load_json(R / "sensitivity" / "prune.json")
        fig, ax = plt.subplots(1, 3, figsize=(11, 6))
        _heat(ax[0], _grid(s["dnll"]), "P3 probe: dNLL, one projection pruned 50% (Wanda)", log=False)
        _heat(ax[1], _grid(s["owl_outlier_ratio"]), "P3 probe: OWL outlier ratio of Wanda scores")
        if "p2_s50" in C:
            _heat(ax[2], _grid(C["p2_s50"][0]["layer_output_error"]["per_projection"]), "calibration layer-output rel. error, uniform 50% Wanda (log10)", log=True)
        fig.tight_layout(); fig.savefig(F / "sensitivity_prune.png", dpi=160); plt.close(fig)
    if (R / "sensitivity" / "quant.json").exists():
        s = load_json(R / "sensitivity" / "quant.json")
        fig, ax = plt.subplots(1, 4, figsize=(15, 6))
        for k, b in enumerate((2, 3, 4)):
            _heat(ax[k], _grid({n.split("|")[0]: v for n, v in s["dnll"].items() if n.endswith(f"|{b}")}), f"Q3 probe dNLL, RTN INT{b}, one projection")
        _heat(ax[3], _grid({n.split("|")[0]: v for n, v in s["gram"].items() if n.endswith("|3")}), "Gram output error, RTN INT3 (log10)", log=True)
        fig.tight_layout(); fig.savefig(F / "sensitivity_quant.png", dpi=160); plt.close(fig)
    # --- final allocations
    fig, ax = plt.subplots(1, 4, figsize=(15, 6)); k = 0
    for n in ("p3_s50", "p3_s75"):
        f = R / "allocations" / f"{n}.json"
        if f.exists():
            _heat(ax[k], _grid(load_json(f)["sparsity"]), f"{n}: per-projection sparsity"); k += 1
    for n in ("q3_b4", "q3_b3"):
        f = R / "allocations" / f"{n}.json"
        if f.exists():
            _heat(ax[k], _grid(load_json(f)["bits"]), f"{n}: bit width", cmap="plasma"); k += 1
    for j in range(k, 4):
        ax[j].axis("off")
    fig.tight_layout(); fig.savefig(F / "allocations.png", dpi=160); plt.close(fig)
    # --- quality vs resource
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for fam, mk in (("p1", "o-"), ("p2", "s-"), ("p3", "^")):
        xs = [(C[n][0]["storage"]["achieved_sparsity"], C[n][0]["wikitext2"]["ppl"], C[n][0]["c4_val"]["ppl"]) for n in C if n.startswith(fam + "_")]
        xs.sort()
        if xs:
            ax[0].plot([x[0] for x in xs], [x[1] for x in xs], mk, label=fam.upper() + " WikiText-2")
            ax[0].plot([x[0] for x in xs], [x[2] for x in xs], mk[0], ls="--", alpha=.6, label=fam.upper() + " C4")
    if "nm24" in C:
        ax[0].plot([.5], [C["nm24"][0]["wikitext2"]["ppl"]], "k*", ms=10, label="Wanda 2:4 WikiText-2")
    ax[0].set_yscale("log"); ax[0].set_xlabel("achieved eligible-weight sparsity"); ax[0].set_ylabel("perplexity (log)"); ax[0].legend(fontsize=6); ax[0].set_title("pruning")
    for fam, mk in (("q1", "o-"), ("q2", "s-"), ("q3", "^")):
        xs = sorted([(C[n][0]["storage"]["packed_total_bytes"] / 2**30, C[n][0]["wikitext2"]["ppl"], C[n][0]["c4_val"]["ppl"]) for n in C if n.startswith(fam + "_")])
        if xs:
            ax[1].plot([x[0] for x in xs], [x[1] for x in xs], mk, label=fam.upper() + " WikiText-2")
            ax[1].plot([x[0] for x in xs], [x[2] for x in xs], mk[0], ls="--", alpha=.6, label=fam.upper() + " C4")
    ax[1].axvline(C["baseline"][0]["storage"]["dense_fp16_total_bytes"] / 2**30, color="gray", ls=":", label="dense FP16")
    ax[1].set_yscale("log"); ax[1].set_xlabel("packed model bytes incl. metadata + FP16 non-eligible (GiB)"); ax[1].legend(fontsize=6); ax[1].set_title("quantization")
    names = [n for n in C if n != "baseline"]
    ax[2].bar(range(len(names)), [C[n][0]["latency"]["prefill_2048"]["mean_ms"] / C["baseline"][0]["latency"]["prefill_2048"]["mean_ms"] for n in names])
    ax[2].axhline(1, color="k", lw=.8); ax[2].set_xticks(range(len(names))); ax[2].set_xticklabels(names, rotation=90, fontsize=7)
    ax[2].set_ylabel("measured prefill-2048 latency / baseline"); ax[2].set_title("measured speed (dense FP16 kernels: no speed-up expected)")
    fig.tight_layout(); fig.savefig(F / "quality_vs_resource.png", dpi=160); plt.close(fig)
    # --- calibration criterion vs held-out quality
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for n, (m, a) in C.items():
        if "layer_output_error" in m:
            ax[0].scatter(m["layer_output_error"]["mean"], m["wikitext2"]["mean_nll"], label=n)
            ax[1].scatter(m["layer_output_error"]["mean"], m["hellaswag_diag512"]["acc_norm"])
            ax[0].annotate(n, (m["layer_output_error"]["mean"], m["wikitext2"]["mean_nll"]), fontsize=6)
    ax[0].set_xscale("log"); ax[1].set_xscale("log")
    ax[0].set_xlabel("mean calibration layer-output relative error"); ax[0].set_ylabel("WikiText-2 test NLL")
    ax[1].set_xlabel("mean calibration layer-output relative error"); ax[1].set_ylabel("HellaSwag acc_norm (first 512)")
    fig.tight_layout(); fig.savefig(F / "calibration_vs_heldout.png", dpi=160); plt.close(fig)
    # --- selection curves
    fig, ax = plt.subplots(1, 2, figsize=(10, 4)); k = 0
    for n in ("p3_s50", "p3_s75"):
        f = R / "selection" / f"{n}.json"
        if f.exists():
            for meas in ("dnll", "owl", "gram"):
                pts = sorted((c["alpha"], c["dev_nll"]) for c in load_json(f)["candidates"] if c["measure"] == meas or c["alpha"] == 0)
                ax[k].plot(*zip(*pts), "o-", label=meas)
            ax[k].set_title(f"{n}: dev-set NLL vs alpha"); ax[k].set_xlabel("alpha"); ax[k].set_ylabel("dev NLL"); ax[k].legend(); ax[k].set_yscale("log"); k += 1
    fig.tight_layout(); fig.savefig(F / "p3_dev_selection.png", dpi=160); plt.close(fig)


def qualitative(C, n_cases=6):
    """Deterministic rule (fixed before looking at outputs): among the first 512 HellaSwag IDs, take the first `n_cases` (by order)
    where the baseline is correct and at least one compressed condition changes its answer, plus the first 2 where all agree."""
    hs = load_hellaswag()
    conds = [n for n in ORDER if n in C]
    nmin = min(512, min(len(C[n][1]["hs_ll"]) for n in conds))
    pred = {n: C[n][1]["hs_ll"][:nmin] for n in conds}
    gold = np.array([e["gold"] for e in hs[:nmin]])
    flips, agree = [], []
    for i in range(nmin):
        ok = {n: int(pred[n][i].argmax() == gold[i]) for n in conds}
        if ok["baseline"] and not all(ok.values()):
            flips.append(i)
        elif all(ok.values()):
            agree.append(i)
    sel = flips[:n_cases] + agree[:2]
    out = []
    for i in sel:
        e = hs[i]
        out.append(dict(order=e["order"], query=e["query"], choices=e["choices"], gold=e["gold"],
                        loglik={n: pred[n][i].tolist() for n in conds}, predicted={n: int(pred[n][i].argmax()) for n in conds}))
    save_json(out, RES() / "qualitative.json")


def main():
    C = load_all()
    nb = 2000
    df = summary(C)
    paired(C, nb)
    figures(C)
    qualitative(C)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(df[["condition", "wiki_ppl", "c4_ppl", "hs_acc", "hs_acc_norm", "hs512_acc_norm", "prefill2048_ms", "peak_mem_gb"]].to_string(index=False))


if __name__ == "__main__":
    main()
