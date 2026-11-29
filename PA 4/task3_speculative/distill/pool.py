"""Batched sampling helper (left-padded HF generate with explicit temperature-1 / top-p-1 / no-repetition-penalty settings) and the frozen teacher-response pool."""
from __future__ import annotations
import time
import torch
from common.utils import wpath, save_json, load_json, read_jsonl
from ..data import prompt_ids, load_train_prompts


def gen_kwargs(cfg):
    s = cfg["sampling"]
    return dict(do_sample=True, temperature=s["temperature"], top_p=s["top_p"], top_k=s["top_k"], repetition_penalty=s["repetition_penalty"],
                eos_token_id=cfg["eos_ids"], pad_token_id=cfg["eos_ids"][1])


@torch.no_grad()
def batch_generate(model, cfg, id_lists, cap, seed, batch_size, device="cuda"):
    """Sample one response per prompt. Returns list of dict(tokens (incl. EOS if emitted), finish). Seeded per batch (torch global RNG)."""
    order = sorted(range(len(id_lists)), key=lambda i: len(id_lists[i]))
    out = [None] * len(id_lists); pad = cfg["eos_ids"][1]; eos = set(cfg["eos_ids"])
    for b, s in enumerate(range(0, len(order), batch_size)):
        idx = order[s:s + batch_size]; L = max(len(id_lists[i]) for i in idx)
        x = torch.full((len(idx), L), pad, dtype=torch.long); m = torch.zeros(len(idx), L, dtype=torch.long)
        for j, i in enumerate(idx):
            ids = id_lists[i]; x[j, L - len(ids):] = torch.tensor(ids); m[j, L - len(ids):] = 1
        torch.manual_seed(seed + 7919 * b); torch.cuda.manual_seed_all(seed + 7919 * b)
        y = model.generate(input_ids=x.to(device), attention_mask=m.to(device), max_new_tokens=cap, **gen_kwargs(cfg))[:, L:].cpu().tolist()
        for j, i in enumerate(idx):
            toks, fin = [], "length"
            for t in y[j]:
                toks.append(t)
                if t in eos:
                    fin = "eos"; break
            out[i] = dict(tokens=toks, finish=fin, batch_seed=seed + 7919 * b)
    return out


def pool_path():
    return wpath("results", "task3", "teacher_pool.jsonl")


def build_pool(cfg, tok, teacher, smoke=False):
    """Frozen teacher-response collection: math: `pool_responses_per_prompt['math']` per prompt, short: 4 per prompt (temperature 1, caps 192 / 32).
    Wall time of ALL teacher generation is recorded (it is part of off-policy total cost)."""
    f = pool_path()
    if f.exists():
        return [__import__("json").loads(l) for l in open(f)]
    tc = cfg["train"]; math, short = load_train_prompts(cfg)
    recs, t_total = [], 0.0
    for cat, prompts in (("math", math), ("short", short)):
        for j in range(tc["pool_responses_per_prompt"][cat]):
            ids = [prompt_ids(tok, p["text"]) for p in prompts]
            torch.cuda.synchronize(); t0 = time.perf_counter()
            res = batch_generate(teacher, cfg, ids, tc["caps"][cat], seed=cfg["seed"] + 100 * j + (0 if cat == "math" else 50), batch_size=tc["pool_gen_batch"])
            torch.cuda.synchronize(); dt = time.perf_counter() - t0; t_total += dt
            for p, r in zip(prompts, res):
                recs.append(dict(source_id=p["id"], category=cat, sample_index=j, response=r["tokens"], termination=r["finish"], n_tokens=len(r["tokens"]), rollout_seed=r["batch_seed"]))
            print(f"[pool] {cat} sample {j}: {dt:.1f}s mean len {sum(len(r['tokens']) for r in res) / len(res):.1f}", flush=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "w") as fh:
        for r in recs:
            fh.write(__import__("json").dumps(r) + "\n")
    save_json(dict(teacher_generation_seconds=t_total, n_responses=len(recs), total_tokens=sum(r["n_tokens"] for r in recs)), wpath("results", "task3", "teacher_pool_cost.json"))
    return recs
