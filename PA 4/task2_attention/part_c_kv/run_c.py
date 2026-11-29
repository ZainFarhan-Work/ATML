"""Part C driver (Qwen2.5-1.5B-Instruct, FP16, SDPA, greedy).
    python -m task2_attention.part_c_kv.run_c c1            # C1: split-prefill validation + full-FP16 reference on all 180 prompts
    python -m task2_attention.part_c_kv.run_c c5            # C2-C5: the five compressed-cache policies on the same prompts (resumable)
    python -m task2_attention.part_c_kv.run_c bench         # packed encode/decode + decode-step benchmark (batch 1/8, both lengths)
    add --limit N for a smoke test on the first N prompts.
Needs transformers==4.57.1 (cache layer API)."""
from __future__ import annotations
import argparse, copy, json, os, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common.utils import load_config, wpath, save_json, seed_everything, env_record
from . import cache_ops as C, policies as P
from .data import load_cases, extract_code


def load(cfg):
    c = cfg["part_c"]
    tok = AutoTokenizer.from_pretrained(c["model_id"], revision=c["model_revision"])
    model = AutoModelForCausalLM.from_pretrained(c["model_id"], revision=c["model_revision"], dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
    model.requires_grad_(False)
    return tok, model


def c1_validate(cfg, tok, model, cases, n=6):
    g = C.Geom(model); out = dict(env=env_record(), geom=dict(n_layers=g.nl, n_kv_heads=g.hkv, head_dim=g.dh), checks=[])
    sel = [c for c in cases if c.target_tokens == 2048][:n // 2] + [c for c in cases if c.target_tokens == 4096][:n // 2]
    for c in sel:
        ids = c.ids.cuda(); ctx, suf = ids[:c.n_ctx], ids[c.n_ctx:]
        with torch.no_grad():
            direct = model(ids[None], use_cache=False).logits[0, c.n_ctx:].float()
            cache = P.prefill(model, ctx)
            split = P.feed(model, cache, suf[None], c.n_ctx, None, keep_all_logits=True)[0]
            ref_gen = model.generate(ids[None], max_new_tokens=cfg["part_c"]["max_new_tokens"], do_sample=False)[0, len(ids):].tolist()
        cache = P.prefill(model, ctx)
        _, toks, post, _ = P.generate(model, tok, cache, None, suf, c.n_ctx, cfg["part_c"]["max_new_tokens"])
        eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
        ref_cut = [t for t in ref_gen]
        for j, t in enumerate(ref_cut):
            if t in eos:
                ref_cut = ref_cut[:j]; break
        out["checks"].append(dict(id=c.id, n_ctx=c.n_ctx, n_total=c.n_total, split_vs_direct_max_abs_logit=(direct - split).abs().max().item(),
                                  split_vs_direct_argmax_agree=float((direct.argmax(-1) == split.argmax(-1)).float().mean().item()),
                                  kl_direct_split_max=P.kl(direct, split).max().item(), all_logits_finite=bool(torch.isfinite(split).all().item() and torch.isfinite(direct).all().item()),
                                  full_cache_generate_equals_hf_generate=bool(toks == ref_cut), ours=tok.decode(toks), hf=tok.decode(ref_cut)))
    # a cache-editing sanity check: eviction that keeps EVERYTHING must reproduce the full cache exactly (explicit position ids + physical length)
    c = sel[0]; ids = c.ids.cuda(); ctx, suf = ids[:c.n_ctx], ids[c.n_ctx:]
    full = P.prefill(model, ctx)
    idx = torch.arange(c.n_ctx, device="cuda")[None].expand(g.hkv, -1)
    ed = copy.deepcopy(full)
    for i, (k, v) in enumerate(C.layers_kv(ed)):
        C.set_layer(ed, i, P._gather(k, idx).contiguous(), P._gather(v, idx).contiguous())
    a = P.feed(model, copy.deepcopy(full), suf[None], c.n_ctx); b = P.feed(model, ed, suf[None], c.n_ctx)
    out["edit_identity_max_abs_logit"] = (a - b).abs().max().item()
    # sanity of RoPE preservation: evict a block in the middle, positions of new tokens must stay absolute -> logits differ from the shifted-position variant
    ev = torch.cat([torch.arange(0, 8), torch.arange(c.n_ctx - 512, c.n_ctx)]).cuda()[None].expand(g.hkv, -1)
    ed2 = copy.deepcopy(full)
    for i, (k, v) in enumerate(C.layers_kv(ed2)):
        C.set_layer(ed2, i, P._gather(k, ev).contiguous(), P._gather(v, ev).contiguous())
    ed3 = copy.deepcopy(ed2)
    la = P.feed(model, ed2, suf[None], c.n_ctx)
    lb = P.feed(model, ed3, suf[None], 520)  # WRONG (re-indexed) positions, for contrast
    out["rope_absolute_vs_reindexed_logit_gap"] = (la - lb).abs().max().item()
    save_json(out, wpath("results", "task2", "part_c", "c1_validation.json"))
    print(json.dumps({k: v for k, v in out.items() if k != "checks"}, indent=1)); [print({k: v for k, v in x.items() if k not in ("ours", "hf")}) for x in out["checks"]]


def run_cases(cfg, tok, model, cases, methods):
    cc = cfg["part_c"]; g = C.Geom(model)
    f = wpath("results", "task2", "part_c", "per_prompt.jsonl"); f.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if f.exists():
        for l in open(f):
            r = json.loads(l); done.add((r["case_id"], r["method"]))
    ref_cache_dir = {}
    for ci, c in enumerate(cases):
        todo = [m for m in methods if (c.id, m) not in done]
        if not todo:
            continue
        ids = c.ids.cuda(); ctx, suf = ids[:c.n_ctx], ids[c.n_ctx:]
        gold = torch.tensor(tok.encode(c.code), device="cuda")
        torch.cuda.reset_peak_memory_stats(); P.sync(); t0 = time.perf_counter()
        full = P.prefill(model, ctx); P.sync(); prefill_s = time.perf_counter() - t0
        prefill_peak = torch.cuda.max_memory_allocated() / 2**30
        t0 = time.perf_counter(); scores = P.question_scores(model, full, suf[None], c.n_ctx); P.sync(); score_s = time.perf_counter() - t0
        budget = C.mb(g, c.n_ctx, cc["int4_bits"])
        # reference (FP16) passes are always needed for KL
        ref = {}
        for m in (["fp16"] + [x for x in todo if x != "fp16"]):
            torch.cuda.reset_peak_memory_stats(); P.sync(); t0 = time.perf_counter()
            cache, qs, info = P.compress(m, full, scores, c.n_ctx, g, cc, budget); P.sync(); comp_s = time.perf_counter() - t0
            cache_tf, qs_tf = copy.deepcopy(cache), copy.deepcopy(qs)
            tf = P.teacher_forced(model, cache_tf, qs_tf, suf, gold, c.n_ctx); del cache_tf
            text, toks, post, t = P.generate(model, tok, cache, qs, suf, c.n_ctx, cc["max_new_tokens"])
            peak = torch.cuda.max_memory_allocated() / 2**30
            nll = -torch.log_softmax(tf.float(), -1).gather(-1, gold[:, None]).sum().item()
            if m == "fp16":
                ref.update(post=post, tf=tf)
            if m not in todo:
                continue
            ev = P.evidence_retained(info, c.evidence_tokens, c.n_ctx)
            rec = dict(case_id=c.id, method=m, position=c.position, distractors=c.distractors, target_tokens=c.target_tokens, n_ctx=c.n_ctx, n_total=c.n_total,
                       code=c.code, text=text, extracted=extract_code(text), exact=int(extract_code(text) == c.code), nll_gold=nll,
                       kl_post_prefill=P.kl(ref["post"][None], post[None]).item(), kl_teacher_forced_mean=P.kl(ref["tf"], tf).mean().item(),
                       argmax_first_token_agree=int(ref["post"].argmax().item() == post.argmax().item()),
                       evidence=ev, bytes=info["bytes"], m16_bytes=info["m16_bytes"], budget_bytes=budget, frac_of_fp16=info["frac_of_fp16"],
                       allocated_cache_bytes=info["allocated_cache_bytes"], n_fp16_positions=info.get("n_fp16"), n_extra=info.get("n_extra"),
                       k_rel_l2=info.get("k_rel_l2"), v_rel_l2=info.get("v_rel_l2"),
                       shared_decode_bytes=g.m16(c.n_total - c.n_ctx + t["n_generated"]), prefill_s=prefill_s, prefill_peak_gb=prefill_peak,
                       scoring_s=score_s if m in ("qa_evict", "hybrid") else 0.0, compress_s=comp_s, suffix_prefill_s=t["suffix_prefill_s"],
                       decode_s=t["decode_s"], n_generated=t["n_generated"], peak_alloc_gb=peak)
            if qs is not None:
                rec.update(qs.rel_errors())
            with open(f, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            del cache, qs
        del full
        torch.cuda.empty_cache()
        print(f"[{ci + 1}/{len(cases)}] {c.id} done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["c1", "c5", "bench"]); ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    cfg = load_config("task2"); seed_everything(cfg["seed"])
    if a.stage == "bench":
        from .systems import run_bench
        tok, model = load(cfg); run_bench(cfg, model); return
    tok, model = load(cfg)
    cases = load_cases(tok, a.limit)
    if a.stage == "c1":
        c1_validate(cfg, tok, model, cases)
        run_cases(cfg, tok, model, cases, ["fp16"])
    else:
        run_cases(cfg, tok, model, cases, ["fp16"] + P.METHODS[1:])


if __name__ == "__main__":
    main()
