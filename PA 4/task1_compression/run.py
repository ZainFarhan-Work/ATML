"""Task 1 driver. Idempotent & resumable: every condition writes results/task1/conditions/<name>/ and is skipped if present.

    python -m task1_compression.run --stage baseline calibrate p1 p2 nm24 sens_prune p3 q1 q2 sens_quant q3
    python -m task1_compression.run --stage all                 # everything, in dependency order
Env: PA4_DATA_DIR (where public_locked/ lives), PA4_WORK_DIR (where results/cached are written; /kaggle/working on Kaggle).
"""
from __future__ import annotations
import argparse, os, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation on a 6 GB card
import numpy as np
import torch
from common.utils import load_config, wpath, save_json, load_json, seed_everything, env_record
from . import data as D
from .modelio import load_model, load_tokenizer, eligible_linears, param_accounting, Snapshot
from .eval.evaluation import window_nll, ppl_from, hellaswag_scores, seq_nll
from .calibration import compute_grams, layer_output_errors, PROJ_NAMES
from .pruning.prune import (scores, row_mask, nm_mask, per_row_counts, uniform_zeroed, apply_mask, summarize_scores)
from .quantization.awq import awq_quantize_model, rtn_quantize_model
from .quantization.quantizer import packed_bytes
from .sensitivity import allocation as A
from . import resources as R

ALL_STAGES = ["baseline", "calibrate", "p1", "p2", "nm24", "sens_prune", "p3", "q1", "q2", "sens_quant", "q3"]
FULL_HS = {"baseline", "p1_s50", "p2_s50", "p3_s50", "q1_b4", "q2_b4", "q3_b4", "q1_b3", "q2_b3", "q3_b3"}


class Ctx:
    def __init__(self, smoke=False):
        self.cfg = load_config("task1")
        self.smoke = smoke
        self.res = wpath("results", "task1")
        seed_everything(self.cfg["seed"])
        self.tok = load_tokenizer(self.cfg)
        self.model = load_model(self.cfg)
        self.units_cache = None
        self.snap = Snapshot(self.model, self.cfg)
        self.acct = param_accounting(self.model, self.cfg)
        self.wiki = D.load_windows("wikitext2_test_windows")
        self.c4v = D.load_windows("c4_validation_windows")
        self.hs = D.load_hellaswag()
        n = 8 if smoke else self.cfg["calib"]["n_seqs"]
        self.calib = D.load_calibration(n)
        self.dev = D.load_development()[: (4 if smoke else 32)]
        if smoke:
            self.wiki, self.c4v, self.hs = self.wiki[:8], self.c4v[:8], self.hs[:24]
        self._norms = None

    @property
    def units(self):
        if self.units_cache is None:
            self.units_cache = A.unit_table(self.model, self.cfg)
        return self.units_cache

    @property
    def norms(self):
        if self._norms is None:
            self._norms = compute_grams(self.model, self.cfg, self.calib)
        return self._norms

    def cond_dir(self, name):
        return self.res / "conditions" / name

    def done(self, name):
        return (self.cond_dir(name) / "metrics.json").exists()

    def metrics(self, name):
        return load_json(self.cond_dir(name) / "metrics.json")


# ----------------------------------------------------------------------------- evaluation of one condition
def evaluate(ctx: Ctx, name, family, compress_info=None, storage=None, extra=None, with_errors=False, col_scale=None, row_scale=None):
    cfg, m = ctx.cfg, ctx.model
    t = {}
    arrays = {}
    t0 = time.perf_counter()
    nll, cnt = window_nll(m, ctx.wiki, cfg["eval"]["ppl_batch_size"]); arrays.update(wiki_nll=nll, wiki_cnt=cnt)
    wiki = ppl_from(nll, cnt)
    nll, cnt = window_nll(m, ctx.c4v, cfg["eval"]["ppl_batch_size"]); arrays.update(c4_nll=nll, c4_cnt=cnt)
    c4 = ppl_from(nll, cnt)
    t["ppl_eval_s"] = time.perf_counter() - t0
    n_hs = len(ctx.hs) if (name in FULL_HS) else min(cfg["eval"]["hellaswag_n_diag"], len(ctx.hs))
    t0 = time.perf_counter()
    ll, hs = hellaswag_scores(m, ctx.tok, ctx.hs[:n_hs], cfg["eval"]["hellaswag_batch_endings"])
    t["hellaswag_eval_s"] = time.perf_counter() - t0
    arrays["hs_ll"] = ll
    hs_diag = {k: v for k, v in hs.items() if not k.startswith("correct")}
    nd = min(cfg["eval"]["hellaswag_n_diag"], n_hs)
    gold = np.array([e["gold"] for e in ctx.hs[:nd]]); chars = np.array([e["ending_chars"] for e in ctx.hs[:nd]], float)
    from .eval.evaluation import hs_metrics
    diag = {k: v for k, v in hs_metrics(ll[:nd], chars, gold).items() if not k.startswith("correct")}
    out = dict(name=name, family=family, wikitext2=wiki, c4_val=c4, hellaswag=hs_diag, hellaswag_diag512=diag,
               hellaswag_subset="full_2000" if n_hs == len(ctx.hs) and not ctx.smoke else f"first_{n_hs}", eval_seconds=t,
               compress=compress_info or {}, storage=storage or {}, extra=extra or {})
    if with_errors:
        errs = layer_output_errors(m, cfg, ctx.snap, col_scale, row_scale)
        out["layer_output_error"] = dict(per_projection=errs, mean=float(np.mean(list(errs.values()))), max=float(np.max(list(errs.values()))))
    out["latency"] = R.measure_latency(m, cfg)
    d = ctx.cond_dir(name); d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "arrays.npz", **arrays)
    save_json(out, d / "metrics.json")
    print(f"[done] {name}: wiki {wiki['ppl']:.3f} c4 {c4['ppl']:.3f} hs acc {hs['acc']:.4f}/{hs['acc_norm']:.4f} (n={hs['n']})", flush=True)
    ctx.snap.restore()
    return out


def dev_nll(ctx):
    return seq_nll(ctx.model, ctx.dev, 4)


def sparse_storage(ctx, structured=False):
    return R.sparse_model_storage(ctx.model, ctx.cfg, ctx.acct, structured)


# ----------------------------------------------------------------------------- pruning helpers
@torch.no_grad()
def prune_model(ctx, method, sparsity=None, zeros=None, nm=False):
    """method: 'magnitude' | 'wanda'.  zeros: optional {name: number of zeroed weights} (P3); otherwise uniform per-row round(s*din)."""
    t0 = time.perf_counter()
    norms = ctx.norms if method == "wanda" else None
    zeroed = 0
    for (name, lin), u in zip(eligible_linears(ctx.model, ctx.cfg), ctx.units):
        W = lin.weight.data
        sc = scores(W, None if norms is None else norms[f"{u['block']}.{u['proj']}"])
        if nm:
            mask = nm_mask(sc, 2, 4)
        elif zeros is not None:
            mask = row_mask(sc, per_row_counts(zeros[name], u["rows"], W.device))
        else:
            mask = row_mask(sc, int(round(sparsity * u["din"])))
        apply_mask(W, mask)
        zeroed += int(mask.sum().item())
    torch.cuda.synchronize()
    return dict(mask_zeroed=zeroed, seconds=time.perf_counter() - t0, method=method, sparsity=sparsity, calibration_seconds=float(ctx.norms.get("_calib_seconds", 0)) if method == "wanda" else 0.0)


def stage_baseline(ctx):
    if ctx.done("baseline"):
        return
    info = dict(accounting=ctx.acct, env=env_record(), eligible_modules=[n for n, _ in eligible_linears(ctx.model, ctx.cfg)])
    assert len(info["eligible_modules"]) == 28 * 7
    assert ctx.acct["tied_embeddings"], "Qwen2.5-1.5B ties lm_head to embed_tokens; counted once"
    st = R.sparse_model_storage(ctx.model, ctx.cfg, ctx.acct)
    evaluate(ctx, "baseline", "baseline", compress_info=info, storage=st, with_errors=False)


def stage_calibrate(ctx):
    norms = ctx.norms
    f = ctx.res / "score_stats.json"
    if f.exists():
        return
    stats = {}
    for (name, lin), u in zip(eligible_linears(ctx.model, ctx.cfg), ctx.units):
        stats[name] = summarize_scores(lin.weight.data, norms[f"{u['block']}.{u['proj']}"])
        stats[name].update(rows=u["rows"], din=u["din"])
    save_json(stats, f)
    print("[calibrate] score statistics saved")


def stage_prune_uniform(ctx, method, tag):
    for s in ctx.cfg["prune"]["sparsities"]:
        name = f"{tag}_s{int(s * 100)}"
        if ctx.done(name):
            continue
        ctx.snap.restore()
        info = prune_model(ctx, method, sparsity=s)
        evaluate(ctx, name, tag, info, sparse_storage(ctx), extra=dict(target_sparsity=s), with_errors=True)


def stage_nm24(ctx):
    if ctx.done("nm24"):
        return
    ctx.snap.restore()
    info = prune_model(ctx, "wanda", nm=True)
    evaluate(ctx, "nm24", "nm24", info, sparse_storage(ctx, structured=True), extra=dict(target_sparsity=0.5, pattern="2:4 along input channels, Wanda score"), with_errors=True)


# ----------------------------------------------------------------------------- sensitivity (calibration data only)
def stage_sens_prune(ctx):
    f = ctx.res / "sensitivity" / "prune.json"
    if f.exists():
        return
    cfg = ctx.cfg
    ctx.snap.restore()
    ids = ctx.calib[: cfg["sensitivity"]["probe_seqs"]]
    t0 = time.perf_counter()
    base, dn = A.probe_prune_dnll(ctx.model, cfg, ctx.units, ctx.norms, ids, cfg["sensitivity"]["probe_sparsity"])
    sec = time.perf_counter() - t0
    ctx.snap.restore()
    stats = load_json(ctx.res / "score_stats.json")
    save_json(dict(probe_base_nll=base, probe_seqs=int(len(ids)), probe_sparsity=cfg["sensitivity"]["probe_sparsity"], dnll=dn,
                   owl_outlier_ratio={n: stats[n]["owl_outlier_ratio"] for n in stats}, seconds=sec), f)


def stage_p3(ctx):
    cfg = ctx.cfg
    sens = load_json(ctx.res / "sensitivity" / "prune.json")
    measures = {"dnll": {k: max(v, 1e-6) for k, v in sens["dnll"].items()},
                "owl": {k: v + 1e-4 for k, v in sens["owl_outlier_ratio"].items()}}
    p2 = ctx.metrics("p2_s50")  # the 'gram' measure = calibration layer-output error of uniform 50% Wanda
    measures["gram"] = {k: max(v, 1e-8) for k, v in p2["layer_output_error"]["per_projection"].items()}
    for target in cfg["prune"]["p3_targets"]:
        name = f"p3_s{int(target * 100)}"
        if ctx.done(name):
            continue
        # ---- selection on the 32-sequence C4 DEVELOPMENT manifest only (no test data) ----
        cands = []
        for meas, d in measures.items():
            for alpha in cfg["sensitivity"]["p3_alphas"]:
                if alpha == 0 and meas != "dnll":
                    continue  # alpha=0 is identical for every measure (uniform), evaluate once
                zeros, T = A.allocate_sparsity(ctx.units, d, alpha, target, cfg["prune"]["s_min"], cfg["prune"]["s_max"])
                ctx.snap.restore()
                prune_model(ctx, "wanda", zeros=zeros)
                cands.append(dict(measure=meas, alpha=alpha, dev_nll=dev_nll(ctx), zeroed=int(sum(zeros.values())), target_zeroed=int(T)))
                print(f"[p3 s{target}] {meas} alpha={alpha}: dev nll {cands[-1]['dev_nll']:.4f}", flush=True)
        best = min(cands, key=lambda c: c["dev_nll"])
        save_json(dict(target=target, candidates=cands, selected=best, criterion="min mean NLL on 32-seq C4 development manifest"),
                  ctx.res / "selection" / f"{name}.json")
        zeros, T = A.allocate_sparsity(ctx.units, measures[best["measure"]], best["alpha"], target, cfg["prune"]["s_min"], cfg["prune"]["s_max"])
        save_json(dict(zeros=zeros, sparsity={u["name"]: zeros[u["name"]] / u["n"] for u in ctx.units}, selected=best), ctx.res / "allocations" / f"{name}.json")
        ctx.snap.restore()
        info = prune_model(ctx, "wanda", zeros=zeros)
        p2_zeroed = ctx.metrics(f"p2_s{int(target * 100)}")["compress"]["mask_zeroed"]
        assert info["mask_zeroed"] == p2_zeroed, f"P3 zeroed {info['mask_zeroed']} != P2 zeroed {p2_zeroed}"  # exact budget match
        evaluate(ctx, name, "p3", info, sparse_storage(ctx), extra=dict(target_sparsity=target, selected=best, matched_p2_zeroed=p2_zeroed), with_errors=True)


# ----------------------------------------------------------------------------- quantization
def uniform_bits(ctx, b):
    return {n: b for n, _ in eligible_linears(ctx.model, ctx.cfg)}


def stage_q(ctx, which):
    for b in ctx.cfg["quant"]["bits"]:
        name = f"{which}_b{b}"
        if ctx.done(name):
            continue
        ctx.snap.restore()
        bm = uniform_bits(ctx, b)
        if which == "q1":
            info = rtn_quantize_model(ctx.model, ctx.cfg, bm)
            cs, rs = {}, {}
        else:
            info = awq_quantize_model(ctx.model, ctx.cfg, ctx.calib, bm)
            cs, rs = info.pop("col_scale"), info.pop("row_scale")
        evaluate(ctx, name, which, info, R.quant_model_storage(ctx.model, ctx.cfg, ctx.acct, bm), extra=dict(bits=b), with_errors=True, col_scale=cs, row_scale=rs)


def stage_sens_quant(ctx):
    f = ctx.res / "sensitivity" / "quant.json"
    if f.exists():
        return
    cfg = ctx.cfg
    ctx.snap.restore()
    bits = cfg["sensitivity"]["probe_bits"]
    ids = ctx.calib[: cfg["sensitivity"]["probe_seqs"]]
    t0 = time.perf_counter()
    base, dn = A.probe_quant_dnll(ctx.model, cfg, ctx.units, ids, bits)
    sec = time.perf_counter() - t0
    ctx.snap.restore()
    gr = A.gram_quant_errors(ctx.model, cfg, ctx.snap, bits)
    ser = lambda d: {f"{n}|{b}": v for (n, b), v in d.items()}
    save_json(dict(probe_base_nll=base, probe_seqs=int(len(ids)), bits=bits, dnll=ser(dn), gram=ser(gr), seconds=sec), f)


def stage_q3(ctx):
    cfg = ctx.cfg
    sens = load_json(ctx.res / "sensitivity" / "quant.json")
    parse = lambda d: {(k.split("|")[0], int(k.split("|")[1])): v for k, v in d.items()}
    measures = {"dnll": parse(sens["dnll"]), "gram": parse(sens["gram"])}
    for b in (4, 3):
        name = f"q3_b{b}"
        if ctx.done(name):
            continue
        q2 = ctx.metrics(f"q2_b{b}")["storage"]
        budget_total = q2["packed_total_bytes"]
        budget_elig = budget_total - q2["other_fp16_bytes"]
        cands = []
        for meas in cfg["sensitivity"]["q3_measures"]:
            bits, used = A.allocate_bits(ctx.units, measures[meas], cfg, budget_elig, cfg["quant"]["mixed_bits"])
            ctx.snap.restore()
            awq_quantize_model(ctx.model, cfg, ctx.calib, bits, log=lambda *a: None)
            cands.append(dict(measure=meas, dev_nll=dev_nll(ctx), eligible_bytes=int(used), budget_eligible_bytes=int(budget_elig),
                              bit_hist={str(x): sum(1 for v in bits.values() if v == x) for x in cfg["quant"]["mixed_bits"]}, bits=bits))
            print(f"[q3 b{b}] {meas}: dev nll {cands[-1]['dev_nll']:.4f} hist {cands[-1]['bit_hist']}", flush=True)
        best = min(cands, key=lambda c: c["dev_nll"])
        save_json(dict(budget_uniform_bits=b, candidates=cands, selected=dict(measure=best["measure"], dev_nll=best["dev_nll"]),
                       criterion="min mean NLL on 32-seq C4 development manifest"), ctx.res / "selection" / f"{name}.json")
        bits = best["bits"]
        save_json(dict(bits=bits, measure=best["measure"]), ctx.res / "allocations" / f"{name}.json")
        ctx.snap.restore()
        info = awq_quantize_model(ctx.model, cfg, ctx.calib, bits)
        cs, rs = info.pop("col_scale"), info.pop("row_scale")
        st = R.quant_model_storage(ctx.model, cfg, ctx.acct, bits)
        assert st["packed_total_bytes"] <= budget_total, (st["packed_total_bytes"], budget_total)
        st["matched_q2_budget_bytes"] = budget_total
        evaluate(ctx, name, "q3", info, st, extra=dict(budget_uniform_bits=b, selected_measure=best["measure"]), with_errors=True, col_scale=cs, row_scale=rs)


STAGE_FN = dict(baseline=stage_baseline, calibrate=stage_calibrate, p1=lambda c: stage_prune_uniform(c, "magnitude", "p1"),
                p2=lambda c: stage_prune_uniform(c, "wanda", "p2"), nm24=stage_nm24, sens_prune=stage_sens_prune, p3=stage_p3,
                q1=lambda c: stage_q(c, "q1"), q2=lambda c: stage_q(c, "q2"), sens_quant=stage_sens_quant, q3=stage_q3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", default=["all"])
    ap.add_argument("--smoke", action="store_true", help="tiny subsets for a pipeline test; use together with PA4_WORK_DIR=<tmp>")
    a = ap.parse_args()
    stages = ALL_STAGES if a.stage == ["all"] else a.stage
    ctx = Ctx(a.smoke)
    for s in ALL_STAGES:  # fixed dependency order regardless of CLI order
        if s in stages:
            print(f"===== stage {s} =====", flush=True)
            STAGE_FN[s](ctx)


if __name__ == "__main__":
    main()
