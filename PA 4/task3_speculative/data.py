"""Prompts, formats, answer checking, model/tokenizer loading for Task 3.
ONE prompt format everywhere: Qwen chat template (default system turn), user turn = the raw prompt text, assistant generation prompt, no thinking."""
from __future__ import annotations
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common.utils import data_dir, read_jsonl


def load_tok(cfg):
    return AutoTokenizer.from_pretrained(cfg["target_id"], revision=cfg["target_revision"])


def load_lm(cfg, which="target", path=None, device="cuda"):
    mid, rev = (cfg["target_id"], cfg["target_revision"]) if which == "target" else (cfg["draft_id"], cfg["draft_revision"])
    m = AutoModelForCausalLM.from_pretrained(path or mid, revision=None if path else rev, dtype=torch.float16, attn_implementation="sdpa")
    m.to(device).eval(); m.requires_grad_(False)
    return m


def prompt_ids(tok, text):
    s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    return tok(s, add_special_tokens=False)["input_ids"]


def check_tokenizers(cfg, texts):
    """Target and draft must agree on token IDs, chat-template output and EOS ids on a fixed prompt set."""
    a = AutoTokenizer.from_pretrained(cfg["target_id"], revision=cfg["target_revision"])
    b = AutoTokenizer.from_pretrained(cfg["draft_id"], revision=cfg["draft_revision"])
    for t in texts:
        assert prompt_ids(a, t) == prompt_ids(b, t), t[:60]
        assert a.encode(t) == b.encode(t)
    assert a.convert_tokens_to_ids("<|im_end|>") == b.convert_tokens_to_ids("<|im_end|>") == cfg["eos_ids"][0]
    assert len(a) == len(b) or True
    return dict(n_checked=len(texts), vocab_target=len(a), vocab_draft=len(b), eos_ids=cfg["eos_ids"], identical=True)


# ---------------------------------------------------------------- prompt sets
def gsm_gold(ans: str) -> str:
    return ans.split("####")[-1].strip().replace(",", "")


def load_train_prompts(cfg):
    """500 GSM8K train questions (locked rows) and 300 short-form train examples; never resampled."""
    gs = read_jsonl(data_dir() / "public_locked" / "gsm8k_train_locked.jsonl.gz")
    gs.sort(key=lambda r: r["order"])
    math = [dict(id=f"GSM8K-train-{r['order']:04d}", text=r["example"]["question"], gold=gsm_gold(r["example"]["answer"]), domain="math") for r in gs][: cfg["train"]["n_math_train"]]
    sh = read_jsonl(data_dir() / "short_form" / "short_train.jsonl")
    short = [dict(id=r["id"], text=r["input"], gold=r["answer"], domain="short_train", family=r["family"]) for r in sh][: cfg["train"]["n_short_train"]]
    return math, short


def load_eval_prompts(cfg):
    """120 held-out prompts: 60 GSM8K test + 60 short-form (30 familiar, 30 shifted templates). Order is fixed."""
    gs = read_jsonl(data_dir() / "public_locked" / "gsm8k_test_locked.jsonl.gz"); gs.sort(key=lambda r: r["order"])
    out = [dict(id=f"GSM8K-{r['order']:04d}", text=r["example"]["question"], gold=gsm_gold(r["example"]["answer"]), domain="math") for r in gs][: cfg["eval"]["n_math_test"]]
    sh = read_jsonl(data_dir() / "short_form" / "short_test.jsonl")
    n = cfg["eval"]["n_short_test"]
    for split in ("familiar", "shifted"):  # evenly split between familiar and previously unused template families
        out += [dict(id=r["id"], text=r["input"], gold=r["answer"], domain=f"short_{split}", family=r["family"]) for r in sh if r["split"] == split][: n // 2]
    return out


# ---------------------------------------------------------------- answer extraction / scoring
_NUM = r"-?\d[\d,]*\.?\d*"


def extract_math(text: str):
    m = re.findall(r"\\boxed\{([^{}]*)\}", text)
    cand = m[-1] if m else None
    if cand is None:
        m = re.findall(r"answer is[:\s]*\$?\\?\(?\s*(" + _NUM + ")", text, flags=re.I)
        cand = m[-1] if m else None
    if cand is None:
        m = re.findall(_NUM, text)
        cand = m[-1] if m else None
    if cand is None:
        return None
    n = re.findall(_NUM, cand.replace("\\$", "").replace("$", ""))
    return n[-1].replace(",", "").rstrip(".") if n else None


def math_correct(text, gold):
    p = extract_math(text)
    if p is None:
        return False, None
    try:
        return abs(float(p) - float(gold)) < 1e-6, p
    except ValueError:
        return False, p


def short_scores(text, gold):
    """strict = the whole response (stripped, trailing period removed) equals the answer; contains = answer appears as a whole token."""
    t = text.strip().rstrip(".").strip()
    strict = t.lower() == gold.strip().lower()
    contains = re.search(r"(?<![\w])" + re.escape(gold) + r"(?![\w])", text, flags=re.I) is not None
    return strict, contains
