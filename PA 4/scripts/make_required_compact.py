"""NON-DESTRUCTIVE compact variant: plots instead of tables. Writes figures/compact/*.png and `Local Reports/extra/required_data_compact.tex`.
(required_data.tex / its generator are untouched.)  Run: python scripts/make_required_compact.py"""
import json, csv
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.1})
R = Path(__file__).resolve().parents[1]; OUT = R.parent / "Local Reports" / "extra" / "required_data_compact.tex"; FD = R / "figures/compact"
J = lambda p: json.load(open(R / p)); CSV = lambda p: list(csv.DictReader(open(R / p)))
e = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
fx = lambda x, n=2: "--" if x in (None, "") else f"{float(x):.{n}f}"
o = []; W = o.append
C = {"p1": "#c44e52", "p2": "#4c72b0", "p3": "#55a868", "q1": "#c44e52", "q2": "#4c72b0", "q3": "#55a868", "off": "#4c72b0", "on": "#dd8452", "orig": "#8c8c8c", "teacher": "#222222"}
from matplotlib.transforms import Bbox
def save_groups(fig, groups, base):
    """Save each group of axes as its own cropped PNG (native size, so fonts stay readable); returns the file names."""
    fig.tight_layout(pad=0.4, w_pad=1.2); r = fig.canvas.get_renderer(); names = []
    for i, g in enumerate(groups):
        bb = Bbox.union([a.get_tightbbox(r) for a in g]).transformed(fig.dpi_scale_trans.inverted()).padded(0.04)
        names.append(f"{base}_{i + 1}.png"); fig.savefig(FD / names[-1], dpi=220, bbox_inches=bb)
    plt.close(fig); return names
def fig_tex(names, cap, label, w="\\linewidth"):
    names = [names] if isinstance(names, str) else names
    W("\\begin{figure}[htbp]\n\\centering\n" + "\\\\[2pt]\n".join(f"\\includegraphics[width={w}]{{figures/compact/{n}}}" for n in names) + f"\n\\caption{{{cap}}}\\label{{{label}}}\n\\end{{figure}}\n")
def table(cap, label, cols, rows, spec=None):
    spec = spec or "l" + "r" * (len(cols) - 1)
    W(f"\\begin{{table}}[htbp]\n\\centering\\scriptsize\\setlength{{\\tabcolsep}}{{3pt}}\n\\caption{{{cap}}}\\label{{{label}}}\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n" + " & ".join(cols) + " \\\\\n\\midrule")
    for r in rows: W(" & ".join(map(str, r)) + " \\\\")
    W("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
W("% COMPACT required data (plots instead of tables). Needs booktabs; copy PA 4/figures next to the report (figures/compact, figures/task1..3).\n% Original uncut file: required_data.tex (untouched).\n")

# ================================================================= TASK 1
W("\n% ################ TASK 1 ################\n")
S = {r["condition"]: r for r in J("results/task1/summary.json")}; B = J("results/task1/paired_bootstrap.json")
fig, ax = plt.subplots(1, 4, figsize=(11.6, 2.2))
for fam in ("p1", "p2", "p3"):
    xs = [s for s in (25, 50, 75) if f"{fam}_s{s}" in S]; ax[0].plot(xs, [S[f"{fam}_s{s}"]["wiki_ppl"] for s in xs], "o-", color=C[fam], label=fam.upper(), ms=3)
ax[0].plot([50], [S["nm24"]["wiki_ppl"]], "k*", ms=5, label="2:4"); ax[0].axhline(S["baseline"]["wiki_ppl"], color="k", ls=":", lw=0.7)
ax[0].set_yscale("log"); ax[0].set_xlabel("sparsity (%)"); ax[0].set_ylabel("WikiText-2 PPL"); ax[0].legend(); ax[0].set_title("(a) pruning")
for fam in ("q1", "q2", "q3"):
    xs = [b for b in (8, 4, 3) if f"{fam}_b{b}" in S]; ax[1].plot(xs, [S[f"{fam}_b{b}"]["wiki_ppl"] for b in xs], "o-", color=C[fam], label=fam.upper(), ms=3)
ax[1].axhline(S["baseline"]["wiki_ppl"], color="k", ls=":", lw=0.7); ax[1].set_yscale("log"); ax[1].invert_xaxis(); ax[1].set_xlabel("bits / weight"); ax[1].legend(); ax[1].set_title("(b) quantization")
cs = ["p1_s50", "p2_s50", "p3_s50", "p2_s75", "p3_s75", "q2_b4", "q3_b4", "q2_b3", "q3_b3"]
ax[2].barh(range(len(cs)), [S[c]["d_hs512_acc_norm_pp"] for c in cs], color=[C[c[:2]] for c in cs]); ax[2].set_yticks(range(len(cs))); ax[2].set_yticklabels([c.replace("_", " ") for c in cs]); ax[2].invert_yaxis()
ax[2].set_xlabel("HellaSwag acc_norm change (pp)"); ax[2].set_title("(c) downstream")
pairs = [("p3_s50-p2_s50", "P3-P2 50%"), ("p3_s75-p2_s75", "P3-P2 75%"), ("q3_b4-q2_b4", "Q3-Q2 4b"), ("q3_b3-q2_b3", "Q3-Q2 3b")]
for i, (k, lab) in enumerate(pairs):
    d = B[k]["hellaswag_acc_norm"]; ax[3].errorbar(100 * d["diff"], i, xerr=[[100 * (d["diff"] - d["lo"])], [100 * (d["hi"] - d["diff"])]], fmt="o", color="k", ms=3, capsize=2)
ax[3].axvline(0, color="gray", lw=0.7); ax[3].set_yticks(range(4)); ax[3].set_yticklabels([p[1] for p in pairs]); ax[3].invert_yaxis(); ax[3].set_xlabel("paired $\\Delta$HS acc_norm (pp, 95% CI)"); ax[3].set_title("(d) adaptive $-$ uniform")
nm1 = save_groups(fig, [[ax[0], ax[1]], [ax[2], ax[3]]], "t1_quality")
fig_tex(nm1, "Task 1 quality: (a,b) WikiText-2 perplexity (dashed = unchanged FP16 model); (c) HellaSwag acc\\_norm change on the common 512-ID subset; (d) paired bootstrap intervals, adaptive minus uniform. "
        + " ".join(f"{lab}: Wiki PPL {B[k]['wikitext2']['ppl_diff']:+.2f} [{B[k]['wikitext2']['lo']:+.2f},{B[k]['wikitext2']['hi']:+.2f}], C4 {B[k]['c4_val']['ppl_diff']:+.2f} [{B[k]['c4_val']['lo']:+.2f},{B[k]['c4_val']['hi']:+.2f}];" for k, lab in pairs).replace("%", "\\%"), "fig:t1_quality")
W("\\begin{figure}[htbp]\n\\centering\\includegraphics[width=0.47\\linewidth]{figures/task1/sensitivity_prune.png}\\hfill\\includegraphics[width=0.47\\linewidth]{figures/task1/sensitivity_quant.png}\\\\[2pt]\n\\includegraphics[width=0.47\\linewidth]{figures/task1/allocations.png}\\hfill\\includegraphics[width=0.47\\linewidth]{figures/task1/calibration_vs_heldout.png}\n\\caption{Task 1: pruning and quantization sensitivity (top), final sparsity / bit maps and calibration error versus held-out quality (bottom).}\\label{fig:t1_sens}\n\\end{figure}\n")
rows = []
for c in ["baseline", "p2_s50", "p3_s50", "q2_b4", "q3_b4"]:
    r = S[c]; by = r.get("packed_bytes") or r.get("sparse_fp16_bytes") or r["dense_fp16_bytes"]
    rows.append([e(c), fx(float(by) / 2**20, 0), fx(r.get("compress_s"), 0), fx(r["peak_mem_gb"], 1), fx(r["prefill512_ms"], 0), fx(r["decode64_ms"], 0)])
table("Task 1 resources (RTX 4050; dense FP16 kernels, so no speed-up from zeros or fake quantization).", "tab:t1_res", ["Cond.", "Storage MiB", "Compress s", "Peak GB", "Prefill512 ms", "Decode64 ms"], rows)

# ================================================================= TASK 2
W("\n% ################ TASK 2 ################\n")
A = J("results/task2/part_a/a3_benchmark.json")["records"]
fig, ax = plt.subplots(1, 2, figsize=(10.6, 2.6)); cm = {"dense": "#4c72b0", "tiled": "#dd8452", "sdpa_default": "#55a868", "sdpa_math": "#c44e52"}
for m, cc in cm.items():
    rs = sorted([r for r in A if r["method"] == m and r["dtype"] == "float16" and r["status"] == "ok" and r.get("fwdbwd_ms")], key=lambda r: r["L"])
    ax[0].plot([r["L"] for r in rs], [r["fwdbwd_ms"] for r in rs], "o-", color=cc, ms=3, label=m.replace("_", " "))
    ax[1].plot([r["L"] for r in rs], [r["fwdbwd_peak_alloc_mb"] for r in rs], "o-", color=cc, ms=3, label=m.replace("_", " "))
for a_, yl, t in ((ax[0], "forward+backward time (ms)", "(a) latency"), (ax[1], "forward+backward peak allocated (MiB)", "(b) allocated memory")):
    a_.set_xscale("log", base=2); a_.set_yscale("log"); a_.set_xlabel("sequence length $L$"); a_.set_ylabel(yl); a_.set_title(t)
ax[0].legend(); nmA = save_groups(fig, [[ax[0], ax[1]]], "t2a")
rows_fwd = {}
for m in ("dense", "tiled", "sdpa_default", "sdpa_math"):
    rs = {r["L"]: r for r in A if r["method"] == m and r["dtype"] == "float16"}
    if rs:
        r = rs.get(4096) or rs[max(rs)]; bad = sorted({x["status"] + f"@{L}" for L, x in rs.items() if x["status"] != "ok"})
        rows_fwd[m] = (r, bad)
fig_tex(nmA, "Task 2A exact attention (FP16, $B{=}2,H{=}4,d_h{=}64$, causal): forward+backward latency and peak allocated memory against length (dense and the math backend run out of memory beyond $L{=}4096$). At $L{=}4096$ relative $L_2$ output error vs.\\ FP32: "
        + "; ".join(f"{m.replace('_','~')} {r['out_err']['rel_l2']:.1e}" for m, (r, bad) in rows_fwd.items() if r.get("out_err")) + ". Forward-only times (ms): " + "; ".join(f"{m.replace('_','~')} {r['fwd_ms']:.1f}" for m, (r, bad) in rows_fwd.items() if r.get("fwd_ms")) + ".", "fig:t2a")
# ---- B: learning curves (2 panels) + accuracy
def curves(run, K, regime="mixed"):
    out = []
    for sd in (6304, 6305, 6306):
        d = J(f"results/task2/part_b/runs/{run}_s{sd}.json"); out.append(([c["update"] for c in d["curve"]], [c["dev"][f"K{K}_mixed"]["acc"] for c in d["curve"]]))
    return out
fig, ax = plt.subplots(1, 2, figsize=(10.6, 2.6)); cl = {"dense": "#4c72b0", "window": "#8c564b", "dilated": "#dd8452", "linear": "#55a868", "hybrid": "#c44e52"}
for K, a_, runs_ in ((16, ax[0], ["dense_mixed_K16", "window_mixed_K16", "dilated_mixed_K16", "linear_mixed_K16", "hybrid_mixed_K16"]), (4, ax[1], ["dense_mixed_K4", "window_near_K4", "dilated_mixed_K4", "linear_mixed_K4"])):
    for run in runs_:
        fam = run.split("_")[0]
        for i, (x, y) in enumerate(curves(run, K)): a_.plot(x, y, color=cl[fam], lw=1.0, alpha=0.85, label=fam if i == 0 else None)
    a_.axhline(1 / K, color="gray", ls=":", lw=0.8); a_.set_xlabel("update"); a_.set_ylabel("dev mixed accuracy"); a_.set_title(f"({'a' if K == 16 else 'b'}) $K{{=}}{K}$ (3 seeds each; dotted = 1/K)")
ax[0].legend(loc="center right"); nmC = save_groups(fig, [[ax[0], ax[1]]], "t2b_curves")
fig_tex(nmC, "Task 2B learning curves (dev accuracy on the mixed distance distribution, every 500 updates, one thin line per seed). The window model at $K{=}4$ is the near-trained one.", "fig:t2b_curves")
P = {r["run"]: r for r in CSV("results/task2/part_b/summary.csv")}
runs = ["dense_mixed_K16", "window_near_K16", "window_mixed_K16", "dilated_mixed_K16", "linear_mixed_K4", "linear_mixed_K16", "hybrid_mixed_K16"]
fig, ax = plt.subplots(1, 1, figsize=(5.9, 2.6)); w = 0.27
for j, k in enumerate(("near", "far", "mixed")):
    ax.bar(np.arange(len(runs)) + (j - 1) * w, [100 * float(P[r][f"{k}_acc"]) for r in runs], w, yerr=[100 * float(P[r][f"{k}_std"]) for r in runs], capsize=1.5, label=k)
ax.set_xticks(range(len(runs))); ax.set_xticklabels([r.replace("_mixed", "").replace("_near", "*").replace("_", "\n") for r in runs], fontsize=6.5); ax.axhline(100 / 16, color="gray", ls=":", lw=0.7)
ax.set_ylabel("test accuracy (%)"); ax.legend(ncol=3, loc="upper right"); ax.set_title("MQAR test accuracy (3 seeds, mean±std; *=near-trained; dotted = chance at $K{=}16$)", fontsize=7)
nmB = save_groups(fig, [[ax]], "t2b_acc"); pc = lambda r, k: f"{100*float(P[r][k]):.1f}" if P[r].get(k) not in (None, "") else "--"
fig_tex(nmB, "Task 2B associative recall, $K{=}16$ unless stated. Mask controls (mixed accuracy \\%, own mask $\\to$ swapped test mask): dense " + f"{pc('dense_mixed_K16','mixed_acc')}$\\to${pc('dense_mixed_K16','test_masked_window_mixed_acc')} (window mask); window (mixed-trained) {pc('window_mixed_K16','mixed_acc')}$\\to${pc('window_mixed_K16','test_dense_mask_mixed_acc')}, window (near-trained) {pc('window_near_K16','mixed_acc')}$\\to${pc('window_near_K16','test_dense_mask_mixed_acc')} (dense mask). Theoretical keys attended per query / FP32 state: "
        + "; ".join(f"{r.replace('_mixed','').replace('_near','*').replace('_','~')} {float(P[r]['keys_per_query']):.0f} / {float(P[r]['state_bytes_layer_fp32'])/1024:.0f}\\,KiB" for r in ["dense_mixed_K16", "window_mixed_K16", "linear_mixed_K16", "hybrid_mixed_K16"]) + ". Hybrid = 2 window ($W{=}64$) + 2 linear heads.", "fig:t2b_acc", w="0.62\\linewidth")
W("\\begin{figure}[htbp]\n\\centering\\includegraphics[width=0.48\\linewidth]{figures/task2/mqar_distance_by_load.png}\n\\caption{Task 2B distance-by-load accuracy (training $K$ in the row labels).}\\label{fig:t2b_heat}\n\\end{figure}\n")
# ---- C
M = {r["method"]: r for r in CSV("results/task2/part_c/main_table.csv")}; CB = J("results/task2/part_c/paired_bootstrap.json"); pol = ["fp16", "sink_recent", "qa_evict", "int4_token", "int4_channel", "hybrid"]
fig, ax = plt.subplots(1, 2, figsize=(10.6, 2.6), gridspec_kw={"width_ratios": [1.3, 1]})
lab = [f"{p.replace('_', chr(10))}\n{float(M[p]['bytes_mean'])/2**20:.0f}MiB" for p in pol]
ax[0].bar(range(6), [100 * float(M[p]["acc"]) for p in pol], color="#4c72b0"); ax[0].set_xticks(range(6)); ax[0].set_xticklabels(lab, fontsize=6.5); ax[0].set_ylabel("exact match (%)"); ax[0].set_title("(a) retrieval accuracy (n=180; packed cache size)")
dd = [("qa_evict-sink_recent", "QA-evict − sink+recent"), ("int4_channel-int4_token", "INT4 channel − token"), ("hybrid-qa_evict", "hybrid − QA-evict")]
for i, (k, l) in enumerate(dd):
    d = CB[k]["exact_match"]; ax[1].errorbar(100 * d["diff"], i, xerr=[[100 * (d["diff"] - d["lo"])], [100 * (d["hi"] - d["diff"])]], fmt="o", color="k", ms=3, capsize=2)
ax[1].axvline(0, color="gray", lw=0.7); ax[1].set_yticks(range(3)); ax[1].set_yticklabels([d[1] for d in dd], fontsize=7); ax[1].invert_yaxis(); ax[1].set_xlabel("$\\Delta$ accuracy (pp, paired 95% CI)"); ax[1].set_title("(b) principal differences")
nmD = save_groups(fig, [[ax[0], ax[1]]], "t2c_kv")
fig_tex(nmD, "Task 2C matched-INT4-budget KV compression (Qwen2.5-1.5B-Instruct, 180 prompts). Gold-answer NLL: " + ", ".join(f"{p.replace('_','~')} {float(M[p]['nll']):.3f}" for p in pol) + ". Post-prefill KL to FP16: " + ", ".join(f"{p.replace('_','~')} {float(M[p]['kl_post']):.3f}" for p in pol[1:]) + ". Retained evidence: QA-evict " + f"{float(M['qa_evict']['evidence_frac']):.2f}, hybrid {float(M['hybrid']['evidence_frac']):.2f}.", "fig:t2c")
SY = [r for r in CSV("results/task2/part_c/systems_table.csv") if r["bits"] == "4" and r["layout"] == "channel"]
table("Task 2C systems (INT4 channel layout): packed encode/decode (ms), decode step without / with unpacking, serialized MiB (= byte formula in all rows) versus FP16. Per-policy prefill/scoring/decode times: \\texttt{results/task2/part\\_c/main\\_table.csv}.", "tab:t2c_sys",
      ["$L$", "B", "Pack", "Unpack", "Step FP16", "Step+unpack", "Serial. MiB", "FP16 MiB"], [[r["L"], r["B"], fx(r["pack_ms"], 1), fx(r["unpack_ms"], 1), fx(r["fp16_step_ms"], 1), fx(r["step_with_unpack_ms"], 1), fx(float(r["serialized_bytes"]) / 2**20, 1), fx(float(r["fp16_bytes"]) / 2**20, 1)] for r in SY], spec="rrrrrrrr")

# ================================================================= TASK 3
W("\n% ################ TASK 3 ################\n")
T = R / "results/task3"; AN = J("results/task3/analysis.json"); toy = J("results/task3/sampler_toy.json"); rl = J("results/task3/sampler_real.json"); CO = J("results/task3/consistency_target_vs_spec.json")
g2c, g2n = toy["correct_gamma2"], toy["negative_control_gamma2"]
W("\\noindent\\textbf{Sampler correctness.} 100{,}000 length-3 Markov sequences, $\\gamma{=}2$: $\\chi^2{=}%.1f$ ($p{=}%.3f$, 26 d.o.f.) for the exact sampler vs.\\ $\\chi^2{=}%.0f$ ($p{<}10^{-100}$) for the residual$\\to p$ control; $\\gamma{=}1,3$: $p{=}%.3f, %.3f$ and control $p{<}10^{-100}$. Real models: split-prefill max logit gap %.3f, rollback-cache gap %.3f, self-draft acceptance %.3f; EOS and truncation exact. Target-only vs.\\ speculative NLL difference %+.3f (SEM %.3f, $p{=}%.2f$, 24 prompts $\\times$ %d samples).\n"
  % (g2c["chi2"], g2c["p_value"], g2n["chi2"], toy["correct_gamma1"]["p_value"], toy["correct_gamma3"]["p_value"], rl["split_prefill_max_abs_logit_diff"], rl["rollback_cache_consistency_max_abs_logit_diff"], rl["self_draft"]["accepted_over_proposed"], CO["mean_diff"], CO["sem"], CO["p_value"], CO["n_samples"]))
al = AN["alignment"]; main = [json.loads(l) for l in open(T / "bench_main/runs.jsonl")]; main = [r for r in main if r["mode"] == "main"]
costs = J("results/task3/costs.json")["per_ctx"]["256"]; c = costs["drafts"]["orig_merged"]["c"]
dr = ["orig", "off_policy_s6304", "off_policy_s6305", "on_policy_s6304", "on_policy_s6305"]; nm = {"orig": "orig", "off_policy_s6304": "off 6304", "off_policy_s6305": "off 6305", "on_policy_s6304": "on 6304", "on_policy_s6305": "on 6305"}
fig, ax = plt.subplots(1, 2, figsize=(10.6, 2.9))
for name in sorted(AN["training"]):
    U = [json.loads(l) for l in open(T / "train" / name / "updates.jsonl")]; x = np.array([u["cum_scored_tokens"] for u in U]); y = np.array([u["loss_per_token"] for u in U]); k = 8
    ax[0].plot(x[k - 1:], np.convolve(y, np.ones(k) / k, mode="valid"), color=C["off" if name.startswith("off") else "on"], ls="-" if name.endswith("6304") else "--", label=name.replace("_policy", "").replace("_s", " "))
ax[0].set_yscale("log"); ax[0].set_xlabel("teacher-scored tokens"); ax[0].set_ylabel("forward KL / token"); ax[0].legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False, fontsize=6.5); ax[0].set_title("(a) distillation loss")
sp, pr = [], []
for d in dr:
    for g in (2, 4):
        s_ = [r for r in main if r["kind"] == "spec" and r["draft"] == d and r["gamma"] == g]; alpha = sum(r["accepted"] for r in s_) / sum(r["examined"] for r in s_)
        pr.append((1 + sum(alpha ** j for j in range(1, g + 1))) / (g * c + costs["v_gamma"][str(g)])); sp.append(AN["bench"][f"main|{d}|g{g}|all"]["speedup"])
for gi, (g, mk) in enumerate(((2, "o"), (4, "s"))):
    idx = [2 * i + gi for i in range(5)]; xs = np.arange(5) + (gi - 0.5) * 0.22
    ax[1].errorbar(xs, [sp[i][0] for i in idx], yerr=[[sp[i][0] - sp[i][1] for i in idx], [sp[i][2] - sp[i][0] for i in idx]], fmt=mk, color="k", ms=3, capsize=1.5, label=f"measured $\\gamma$={g}")
    ax[1].plot(xs, [pr[i] for i in idx], mk, mfc="none", color="#c44e52", ms=4, label=f"predicted $\\gamma$={g}")
ax[1].axhline(1, color="gray", ls=":"); ax[1].set_xticks(range(5)); ax[1].set_xticklabels([nm[d] for d in dr], rotation=35, ha="right"); ax[1].set_ylabel("speed-up vs target-only")
ax[1].legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.38), frameon=False, fontsize=6.5); ax[1].set_title("(b) end-to-end speed-up")
nmE = save_groups(fig, [[ax[0], ax[1]]], "t3_main")
be = {g: AN["cost_model"][f"256|orig_merged|g{g}"]["break_even_alpha"] for g in (2, 4)}
acc = {d: al[f"teacher_clean__{d}"]["all"] for d in dr}
split = []
for g in (2, 4):
    s_ = [r for r in main if r["kind"] == "spec" and r["draft"] == "orig" and r["gamma"] == g]; rd = sum(r["rounds"] for r in s_)
    split.append(f"$\\gamma{{=}}{g}$: " + ", ".join(f"{lab_} {1e3 * sum(r['times'][k_] for r in s_) / rd:.1f}" for k_, lab_ in (("draft_s", "draft"), ("verify_s", "verify"), ("accept_s", "accept"), ("rollback_s", "rollback"), ("host_overhead_s", "host"))))
fig_tex(nmE, "Task 3. (a) Forward-KL loss per teacher-scored token (solid seed 6304, dashed 6305; on- and off-policy losses are on different prefixes). (b) Speed-up over adjacent target-only decoding (95\\%% paired bootstrap over prompts) and speed-up predicted from measured acceptance, $c{=}%.2f$ and $v_\\gamma$; break-even acceptance %.2f ($\\gamma{=}2$), %.2f ($\\gamma{=}4$). Expected acceptance $1-$TV on the clean teacher bank: " % (c, be[2], be[4])
        + ", ".join(f"{nm[d]} {acc[d]['accept'][0]:.3f} [{acc[d]['accept'][1]:.3f},{acc[d]['accept'][2]:.3f}]" for d in dr) + ". Per-round time split (ms, original draft): " + "; ".join(split) + ".", "fig:t3_main")
rows = []
for d in ["orig", "off_policy_s6304", "on_policy_s6304"]:
    for g in (2, 4):
        s_ = [r for r in main if r["kind"] == "spec" and r["draft"] == d and r["gamma"] == g]; ex = sum(r["examined"] for r in s_); ac = sum(r["accepted"] for r in s_); pp = sum(r["proposed"] for r in s_); em = sum(r["emitted"] for r in s_); rd = sum(r["rounds"] for r in s_)
        rows.append([nm[d], g, "%.3f" % (ac / ex), "%.3f" % (ac / pp), "%.2f" % (ac / rd), "%.3f" % (rd / em), "%.2f" % (sum(r["draft_forward_passes"] for r in s_) / em), "%.1f" % np.mean([r["tokens_per_s_e2e"] for r in s_]), "%.2f" % max(r["peak_extra_gb"] for r in s_)])
tgt = [r for r in main if r["kind"] == "target"]
rows.append(["target-only", "--", "--", "--", "--", "1.000", "--", "%.1f" % np.mean([r["tokens_per_s_e2e"] for r in tgt]), "%.2f" % max(r["peak_extra_gb"] for r in tgt)])
table("Task 3 speculative decoding (EOS-aware, 64 new tokens): accepted/examined, accepted/proposed, mean accepted prefix $\\bar k$, target passes and draft forwards per output token, mean tokens/s, extra peak GPU memory (GB).", "tab:t3_spec", ["Draft", "$\\gamma$", "acc/exam", "acc/prop", "$\\bar k$", "passes/tok", "draft/tok", "tok/s", "GB"], rows)
S = AN["standalone"]; pool = AN["teacher_pool_cost"]; rows = []
for mname in ["teacher", "orig", "off_policy_s6304", "on_policy_s6304"]:
    mm = [r for r in main if r["kind"] == ("target" if mname == "teacher" else "spec") and (mname == "teacher" or (r["draft"] == mname and r["gamma"] == 4))]
    v = AN["training"].get(mname); up = (v["total_seconds"] + (pool["teacher_generation_seconds"] if mname.startswith("off") else 0)) if v else None
    rows.append([nm.get(mname, mname), "%.2f" % S[f"{mname}|math"]["acc"][0], "%.2f" % S[f"{mname}|short_familiar"]["acc"][0], "%.2f" % S[f"{mname}|short_shifted"]["acc"][0], "%.2f" % S[f"{mname}|math"]["trunc"], "%.2f" % np.mean([r["finish"] == "eos" for r in mm]), fx(up, 0) if up else "--"])
mg = [J(f"results/task3/merge/{n}.json") for n in sorted(AN["training"])]
table("Task 3 standalone quality (temperature 1; GSM8K cap 512, short-form cap 32), truncation at the cap, EOS rate in the 64-token benchmark, upfront training seconds. Merged-vs-unmerged adapter: max$|\\Delta$logit$|$ %.3f, KL $\\le$ %.1e; unmerged draft step is %.2f$\\times$ the merged one (c %.2f vs %.2f, break-even $\\alpha>1$)." % (max(x["max_abs_logit_diff"] for x in mg), max(x["mean_kl_unmerged_to_merged"] for x in mg), costs["drafts"]["unmerged_lora"]["c"] / c, costs["drafts"]["unmerged_lora"]["c"], c),
      "tab:t3_stand", ["Model", "GSM8K", "Short fam.", "Short shift.", "Trunc.", "EOS", "Upfront s"], rows)
OUT.write_text("\n".join(o)); print("wrote", OUT)
