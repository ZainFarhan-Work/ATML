"""Common-prefix distribution comparison: for every saved prefix, target p and draft q next-token distributions (temperature 1, full vocabulary).
Metrics per (bank, draft, position): forward KL(p||q), reverse KL(q||p), TV, greedy agreement, expected one-token acceptance 1-TV = sum min(p,q)."""
from __future__ import annotations
import gzip, json
import numpy as np
import torch
from common.utils import wpath
from ..data import prompt_ids
from .banks import load_bank


@torch.no_grad()
def rows_for(model, ids, prefix, positions):
    inp = torch.tensor([ids + prefix], device="cuda")
    h = model.model(input_ids=inp, use_cache=False).last_hidden_state[0]
    idx = torch.tensor([len(ids) - 1 + (p - 1) for p in positions], device="cuda")
    return model.lm_head(h[idx]).float()


@torch.no_grad()
def align_bank(cfg, tok, target, draft, bank_name, draft_name):
    f = wpath("results", "task3", "align", f"{bank_name}__{draft_name}.json.gz")
    if f.exists():
        return
    recs = load_bank(bank_name); by = {}
    for r in recs:
        by.setdefault(r["prompt_id"], []).append(r)
    out = []
    for pid, rs in by.items():
        longest = max(rs, key=lambda r: r["position"]); ids = prompt_ids(tok, rs[0]["prompt"])
        pos = sorted(r["position"] for r in rs)
        lp = rows_for(target, ids, longest["response_prefix_token_ids"], pos).log_softmax(-1)
        lq = rows_for(draft, ids, longest["response_prefix_token_ids"], pos).log_softmax(-1)
        p, q = lp.exp(), lq.exp()
        fkl = (p * (lp - lq)).sum(-1); rkl = (q * (lq - lp)).sum(-1); tv = 0.5 * (p - q).abs().sum(-1)
        agree = (lp.argmax(-1) == lq.argmax(-1)).float()
        for k, ps in enumerate(pos):
            out.append(dict(prompt_id=pid, domain=rs[0]["domain"], position=ps, fkl=fkl[k].item(), rkl=rkl[k].item(), tv=tv[k].item(), agree=agree[k].item(), accept=1 - tv[k].item()))
    f.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(f, "wt") as fh:
        json.dump(dict(bank=bank_name, draft=draft_name, rows=out), fh)
    a = np.array([[r["fkl"], r["rkl"], r["tv"], r["agree"]] for r in out]).mean(0)
    print(f"[align] {bank_name} x {draft_name}: n={len(out)} fKL {a[0]:.3f} rKL {a[1]:.3f} TV {a[2]:.3f} agree {a[3]:.3f}", flush=True)
