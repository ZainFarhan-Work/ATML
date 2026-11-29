"""Fixed prefix banks (target / original draft / exact-speculative / each trained student's own policy).
Record format and position selection follow the staff `setup_data.py --prefix-banks` script (same prompts, per-prompt generation seeds, positions per bin).

Two variants of the teacher / original-draft banks are produced:
  supplied : replicates the staff script exactly -> Qwen's generation_config repetition_penalty=1.1 is silently active (NOT a pure temperature-1 sample)
  clean    : identical but repetition_penalty=1.0 -> the true temperature-1, top-p-1 law that exact speculative sampling reproduces (primary analysis)"""
from __future__ import annotations
import gzip, json, random, time
import torch
from common.utils import wpath
from ..data import prompt_ids, load_eval_prompts
from ..sampler.adapters import HFAdapter
from ..sampler.speculative import speculative_generate


def bank_path(name):
    return wpath("results", "task3", "banks", f"{name}.jsonl.gz")


def positions_for(cfg, pid, which, L):
    rng = random.Random(f"PA4-banks-v1:{cfg['banks']['seed_base']}:{pid}:{which}")
    pos = []
    for lo, hi, n in cfg["banks"]["positions"]:
        cand = list(range(lo, min(hi, L) + 1))
        pos.extend(sorted(rng.sample(cand, min(n, len(cand)))))
    return pos


def _records(cfg, prompts, j, seq, bank, producer, seed):
    pid = prompts[j]["id"]
    return [dict(prompt_id=pid, domain=prompts[j]["domain"], bank=bank, position=p, prompt=prompts[j]["text"], response_prefix_token_ids=seq[:p - 1],
                 source_length=len(seq), source_generation_seed=seed, producer=producer) for p in positions_for(cfg, pid, bank, len(seq))]


def save_bank(name, recs):
    f = bank_path(name); f.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(f, "wt") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    print(f"[bank] wrote {f.name}: {len(recs)} records", flush=True)


def load_bank(name):
    with gzip.open(bank_path(name), "rt") as fh:
        return [json.loads(l) for l in fh]


@torch.no_grad()
def hf_bank(cfg, tok, model, prompts, which, bank_name, variant, producer, seed_off):
    """Per-prompt HF sampling exactly as the staff script (batch 1, torch.Generator seeded per prompt)."""
    f = bank_path(bank_name)
    if f.exists():
        return
    recs, cap = [], cfg["banks"]["max_new"]
    for j, pr in enumerate(prompts):
        ids = torch.tensor([prompt_ids(tok, pr["text"])], device="cuda")
        seed = cfg["banks"]["seed_base"] + 10007 * j + seed_off
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)   # transformers 4.57 generate() has no `generator` kwarg
        kw = dict(max_new_tokens=cap, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, pad_token_id=cfg["eos_ids"][1], eos_token_id=cfg["eos_ids"])
        if variant == "clean":
            kw["repetition_penalty"] = 1.0                      # explicit; 'supplied' leaves Qwen's default (1.1) in place, like the staff script
        seq = model.generate(ids, **kw)[0, ids.shape[1]:].tolist()
        recs += _records(cfg, prompts, j, seq, which, producer, seed)
        if (j + 1) % 20 == 0:
            print(f"[bank {bank_name}] {j + 1}/{len(prompts)}", flush=True)
    save_bank(bank_name, recs)


@torch.no_grad()
def exact_spec_bank(cfg, tok, target, draft, prompts, name="exact_spec_original_gamma4"):
    if bank_path(name).exists():
        return
    T, D = HFAdapter(target), HFAdapter(draft); recs = []
    for j, pr in enumerate(prompts):
        seed = cfg["banks"]["seed_base"] + 10007 * j + 456
        gen = torch.Generator(device="cuda").manual_seed(seed)
        r = speculative_generate(T, D, prompt_ids(tok, pr["text"]), cfg["banks"]["gamma_exact_spec"], cfg["banks"]["max_new"], set(cfg["eos_ids"]), gen, device="cuda")
        recs += _records(cfg, prompts, j, r["tokens"], "exact_spec_original_gamma4", "exact speculative sampler (own implementation), original 0.5B draft, gamma=4", seed)
    save_bank(name, recs)


def make_all(cfg, tok, target, draft_orig, merged_names, smoke=False):
    prompts = load_eval_prompts(cfg)
    from ..distill.merge import merged_dir
    from ..data import load_lm
    for variant in cfg["banks"]["variants"]:
        hf_bank(cfg, tok, target, prompts, "teacher", f"teacher_{variant}", variant, f"Qwen2.5-1.5B-Instruct ({variant})", 0)
        hf_bank(cfg, tok, draft_orig, prompts, "original_draft", f"original_draft_{variant}", variant, f"Qwen2.5-0.5B-Instruct ({variant})", 123)
    exact_spec_bank(cfg, tok, target, draft_orig, prompts)
    for n in merged_names:       # each trained student's OWN policy (clean sampling), producing checkpoint recorded
        m = load_lm(cfg, "draft", path=str(merged_dir(n)))
        hf_bank(cfg, tok, m, prompts, f"student_{n}", f"student_{n}", "clean", f"merged student checkpoint {n}", 789)
        del m; torch.cuda.empty_cache()
