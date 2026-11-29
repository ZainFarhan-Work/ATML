"""KV-retrieval prompts: chat-template tokenisation, context/suffix split, gold-evidence token spans (evaluation only)."""
from __future__ import annotations
import re
from dataclasses import dataclass
import torch
from common.utils import data_dir, read_jsonl

SUFFIX_MARK = "QUESTION_BEGIN"


@dataclass
class Case:
    id: str
    code: str
    position: str
    distractors: int
    target_tokens: int
    ids: torch.Tensor          # full prompt token ids [n]
    n_ctx: int                 # tokens of the pre-question context (compressed cache); suffix = ids[n_ctx:]
    evidence_tokens: list      # token indices overlapping the gold evidence span (EVALUATION ONLY; never given to a policy)
    n_total: int


def load_cases(tok, limit=None):
    rows = read_jsonl(data_dir() / "kv_retrieval" / "kv_retrieval_cases.jsonl.gz")
    cases = []
    for r in rows[:limit]:
        text = tok.apply_chat_template([{"role": "user", "content": r["user_text"]}], tokenize=False, add_generation_prompt=True)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]; offs = enc["offset_mapping"]
        base = text.index(r["user_text"])
        suf_char = text.index(SUFFIX_MARK)
        n_ctx = next(i for i, (a, b) in enumerate(offs) if b > suf_char)  # first token reaching the question marker
        ev0, ev1 = base + r["evidence_char_start"], base + r["evidence_char_end"]
        assert text[ev0:ev1] == r["evidence_text"]
        ev = [i for i, (a, b) in enumerate(offs) if a < ev1 and b > ev0]
        assert ev and max(ev) < n_ctx
        cases.append(Case(r["id"], r["code"], r["position"], r["distractors"], r["target_tokens"], torch.tensor(ids), n_ctx, ev, len(ids)))
    return cases


def extract_code(text: str):
    """Deterministic extractor: the first run of exactly five consecutive digits in the generation (None if absent)."""
    m = re.search(r"(?<!\d)\d{5}(?!\d)", text)
    return m.group(0) if m else None
