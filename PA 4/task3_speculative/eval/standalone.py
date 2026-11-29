"""Standalone answer quality of each model with the answer-appropriate cap (512 math / 32 extraction), temperature-1 sampling, 2 paired repetitions.
This measures the model itself; speculative generations are NOT used to rank students."""
from __future__ import annotations
import json
import torch
from common.utils import wpath
from ..data import prompt_ids, load_eval_prompts, math_correct, short_scores, extract_math
from ..distill.pool import batch_generate


def run_standalone(cfg, tok, models: dict, bs_math=12, bs_short=30):
    f = wpath("results", "task3", "standalone.jsonl")
    done = set()
    if f.exists():
        for l in open(f):
            r = json.loads(l); done.add((r["model"], r["rep"], r["prompt_id"]))
    prompts = load_eval_prompts(cfg); caps = cfg["eval"]["answer_caps"]; fh = open(f, "a")
    for name, m in models.items():
        for rep in range(cfg["eval"]["standalone_reps"]):
            for kind, sub, cap, bs in (("math", [p for p in prompts if p["domain"] == "math"], caps["math"], bs_math), ("short", [p for p in prompts if p["domain"] != "math"], caps["short"], bs_short)):
                sub = [p for p in sub if (name, rep, p["id"]) not in done]
                if not sub:
                    continue
                res = batch_generate(m, cfg, [prompt_ids(tok, p["text"]) for p in sub], cap, seed=cfg["eval"]["rep_seed_base"] + 31 * rep, batch_size=bs)
                for p, r in zip(sub, res):
                    text = tok.decode(r["tokens"], skip_special_tokens=True)
                    if p["domain"] == "math":
                        ok, pred = math_correct(text, p["gold"]); rec = dict(correct=bool(ok), extracted=pred, unextractable=pred is None)
                    else:
                        strict, contains = short_scores(text, p["gold"]); rec = dict(correct=bool(strict), contains=bool(contains), format_compliant=bool(strict))
                    fh.write(json.dumps(dict(model=name, rep=rep, prompt_id=p["id"], domain=p["domain"], n_tokens=len(r["tokens"]), finish=r["finish"], truncated=r["finish"] == "length", text=text, gold=p["gold"], **rec)) + "\n")
                fh.flush()
        print(f"[standalone] {name} done", flush=True)
    fh.close()
