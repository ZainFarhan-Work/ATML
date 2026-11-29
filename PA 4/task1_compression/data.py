"""Loading of the supplied (locked) Task-1 manifests. Nothing here is re-sampled."""
from __future__ import annotations
import re
import torch
from common.utils import data_dir, read_jsonl

PUB = lambda n: data_dir() / "public_locked" / f"{n}_locked.jsonl.gz"


def load_calibration(n: int = 128) -> torch.Tensor:
    rows = read_jsonl(PUB("c4_calibration"))
    assert len(rows) == 128 and all(len(r["token_ids"]) == 512 for r in rows)
    return torch.tensor([r["token_ids"] for r in rows[:n]], dtype=torch.long)


def load_development() -> torch.Tensor:
    rows = read_jsonl(PUB("c4_development"))
    assert len(rows) == 32 and all(len(r["token_ids"]) == 512 for r in rows)
    return torch.tensor([r["token_ids"] for r in rows], dtype=torch.long)


def load_windows(name: str):
    """name in {'wikitext2_test_windows','c4_validation_windows'}. Each record: token_ids (<=512), scored targets are token_ids[1:n+1]."""
    rows = read_jsonl(PUB(name))
    total = 0
    for r in rows:
        a, b = r["score_target_offsets"]
        assert a == 1 and b - a == r["scored_tokens"] == len(r["token_ids"]) - 1
        total += r["scored_tokens"]
    assert total == 50000, total
    return rows


def _pre(text: str) -> str:  # identical to lm-evaluation-harness hellaswag.preprocess
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


def load_hellaswag():
    """Returns list of dict(order, query, choices, gold, ending_chars). lm-eval 'hellaswag' task (version 1.0) formatting."""
    rows = read_jsonl(PUB("hellaswag_val"))
    rows.sort(key=lambda r: r["order"])
    out = []
    for r in rows:
        d = r["example"]
        ctx = d["ctx_a"] + " " + d["ctx_b"].capitalize()
        choices = [_pre(e) for e in d["endings"]]
        out.append(dict(order=r["order"], source_row=r["source_row_index"], query=_pre(d["activity_label"] + ": " + ctx),
                        choices=choices, gold=int(d["label"]), ending_chars=[len(c) for c in choices]))
    assert len(out) == 2000
    return out
