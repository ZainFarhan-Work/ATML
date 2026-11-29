"""Task 3 orchestrator (resumable; every stage skips finished outputs).
   python -m task3_speculative.run --stage all            # full run (Kaggle T4 16GB)
   python -m task3_speculative.run --stage all --smoke    # tiny local check (use PA4_WORK_DIR=<disk dir>)
Stages: toy, real_checks, tok, pool, train, merge, banks, align, standalone, costs, bench"""
from __future__ import annotations
import argparse, json, os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from common.utils import load_config, seed_everything, wpath, save_json, env_record

ORDER = ["toy", "tok", "real_checks", "pool", "train", "merge", "banks", "align", "standalone", "costs", "bench"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="all"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--only-seed", type=int)
    a = ap.parse_args(); cfg = load_config("task3"); seed_everything(cfg["seed"])
    if a.smoke:
        t = cfg["train"]; t["quota_tokens"] = {"math": 600, "short": 200}; t["pool_responses_per_prompt"] = {"math": 1, "short": 1}; t["n_math_train"] = 16; t["n_short_train"] = 16
        cfg["eval"].update(n_math_test=4, n_short_test=4, reps=1, diag64_n_math=2, answer_caps={"math": 48, "short": 16}, standalone_reps=1)
        cfg["train"]["seeds"] = cfg["train"]["seeds"][:1]; cfg["validate"]["toy_sequences"] = 3000; cfg["costs"].update(ctx_lens=[64], reps=3, warmup=1)
        cfg["banks"]["max_new"] = 48; cfg["banks"]["positions"] = [[1, 16, 2], [17, 32, 2], [33, 48, 2]]
    stages = ORDER if a.stage == "all" else a.stage.split(",")
    from .data import load_tok, load_lm, load_eval_prompts, check_tokenizers
    tok = load_tok(cfg); save_json(env_record(), wpath("results", "task3", "env.json"))
    names = [f"{m}_s{s}" for m in cfg["train"]["methods"] for s in cfg["train"]["seeds"] if a.only_seed in (None, s)]
    if "toy" in stages:
        from .sampler.validate import toy; toy(cfg)
    if "tok" in stages:
        save_json(check_tokenizers(cfg, [p["text"] for p in load_eval_prompts(cfg)][:20]), wpath("results", "task3", "tokenizer_check.json"))
    if "real_checks" in stages:
        from .sampler.validate import real; real(cfg)
    teacher = None
    def T():
        nonlocal teacher
        teacher = teacher or load_lm(cfg, "target"); return teacher
    if "pool" in stages or "train" in stages:
        from .distill.pool import build_pool
        pool = build_pool(cfg, tok, T()) if any(n.startswith("off") for n in names) else None
    if "train" in stages:
        from .distill.train import run_training
        for n in names:
            m, s = n.rsplit("_s", 1); run_training(cfg, tok, T(), pool, m, int(s))
    if "merge" in stages:
        from .distill.merge import merge_and_verify
        for n in names:
            merge_and_verify(cfg, tok, n)
    orig = None
    if {"banks", "align", "costs", "standalone"} & set(stages):
        orig = load_lm(cfg, "draft")
    if a.smoke and "costs" in stages:
        pass
    if "banks" in stages:
        from .eval.banks import make_all; make_all(cfg, tok, T(), orig, names)
    if "align" in stages:
        from .eval.align import align_bank
        from .distill.merge import merged_dir
        from .eval.banks import bank_path
        banks = ["teacher_clean", "original_draft_clean", "exact_spec_original_gamma4", "teacher_supplied", "original_draft_supplied"] + [f"student_{n}" for n in names]
        for dn in ["orig"] + names:                       # one draft resident at a time (fits a 6GB card)
            dm = orig if dn == "orig" else load_lm(cfg, "draft", path=str(merged_dir(dn)))
            for b in banks:
                align_bank(cfg, tok, T(), dm, b, dn)
            if dn != "orig":
                del dm; torch.cuda.empty_cache()
    if "standalone" in stages:
        from .eval.standalone import run_standalone
        from .distill.merge import merged_dir
        run_standalone(cfg, tok, {"teacher": T(), "orig": orig})
        for n in names:                                   # one merged student resident at a time
            m = load_lm(cfg, "draft", path=str(merged_dir(n))); run_standalone(cfg, tok, {n: m}); del m; torch.cuda.empty_cache()
    if "costs" in stages:
        torch.cuda.empty_cache()
        from .eval.costs import run_costs
        from .distill.merge import load_unmerged
        ck = torch.load(wpath("checkpoints", "task3", names[0], "adapter.pt"))
        del orig; orig = None; torch.cuda.empty_cache()
        run_costs(cfg, T(), {"orig_merged": lambda: load_lm(cfg, "draft"), "unmerged_lora": lambda: load_unmerged(cfg, ck["state"], ck["seed"])})
    if "bench" in stages:
        orig = None; torch.cuda.empty_cache()             # the bench loads its own draft registry
        from .eval.spec_bench import draft_registry, run_bench
        run_bench(cfg, tok, T(), draft_registry(cfg, ["orig"] + (names[:1] if a.smoke else names)), "main")


if __name__ == "__main__":
    main()
