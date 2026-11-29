"""Perplexity (nonoverlapping <=512-token windows, each target scored once) and zero-shot HellaSwag (lm-eval convention)."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def window_nll(model, windows, batch_size=4, device="cuda"):
    """Returns per-window summed NLL (float64) and scored-token counts, in the order of `windows`."""
    order = sorted(range(len(windows)), key=lambda i: len(windows[i]["token_ids"]))
    nll = np.zeros(len(windows)); cnt = np.zeros(len(windows), dtype=np.int64)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        L = max(len(windows[i]["token_ids"]) for i in idx)
        ids = torch.zeros(len(idx), L, dtype=torch.long)
        for j, i in enumerate(idx):
            t = windows[i]["token_ids"]; ids[j, :len(t)] = torch.tensor(t)
        h = model.model(ids.to(device), use_cache=False).last_hidden_state  # LM head applied per window: no [B,L,V] tensor
        for j, i in enumerate(idx):
            n = len(windows[i]["token_ids"]) - 1
            lg = model.lm_head(h[j, :n]).float()
            nll[i] = F.cross_entropy(lg, ids[j, 1:n + 1].to(device), reduction="sum").item(); cnt[i] = n
        del h
    return nll, cnt


def ppl_from(nll, cnt):
    n = int(cnt.sum()); mean = float(nll.sum() / n)
    return dict(N=n, mean_nll=mean, ppl=float(np.exp(mean)))


@torch.no_grad()
def seq_nll(model, ids: torch.Tensor, batch_size=4, device="cuda"):
    """Mean NLL on equal-length sequences (dev subset). The LM head is applied per sequence to keep fp32 logits small (6 GB GPU)."""
    tot, n = 0.0, 0
    for s in range(0, len(ids), batch_size):
        b = ids[s:s + batch_size].to(device)
        h = model.model(b, use_cache=False).last_hidden_state
        for j in range(b.shape[0]):
            lg = model.lm_head(h[j, :-1]).float()
            tot += F.cross_entropy(lg, b[j, 1:], reduction="sum").item(); n += lg.shape[0]
    return tot / n


def _encode_pair(tok, ctx, cont):  # lm-eval HFLM._encode_pair
    ns = len(ctx) - len(ctx.rstrip())
    if ns > 0:
        cont = ctx[-ns:] + cont; ctx = ctx[:-ns]
    whole = tok(ctx + cont, add_special_tokens=False)["input_ids"]
    c = tok(ctx, add_special_tokens=False)["input_ids"]
    return c, whole[len(c):]


@torch.no_grad()
def hellaswag_scores(model, tok, examples, batch=8, device="cuda"):
    """Returns ll [N,4] (sum log p(ending|ctx)), plus accuracies. Endings are scored as ' '+ending after the preprocessed query."""
    items = []
    for ei, ex in enumerate(examples):
        for ci, ch in enumerate(ex["choices"]):
            c, k = _encode_pair(tok, ex["query"], " " + ch)
            items.append((ei, ci, c, k))
    order = sorted(range(len(items)), key=lambda i: len(items[i][2]) + len(items[i][3]))
    ll = np.zeros((len(examples), 4))
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        seqs = [items[i][2] + items[i][3] for i in idx]
        L = max(map(len, seqs))
        ids = torch.zeros(len(idx), L, dtype=torch.long)
        for j, q in enumerate(seqs):
            ids[j, :len(q)] = torch.tensor(q)
        h = model.model(ids.to(device), use_cache=False).last_hidden_state
        for j, i in enumerate(idx):
            ei, ci, c, k = items[i]
            lg = model.lm_head(h[j, len(c) - 1:len(c) + len(k) - 1]).float()
            ll[ei, ci] = -F.cross_entropy(lg, torch.tensor(k, device=device), reduction="sum").item()
        del h
    gold = np.array([e["gold"] for e in examples])
    chars = np.array([e["ending_chars"] for e in examples], float)
    return ll, hs_metrics(ll, chars, gold)


def hs_metrics(ll, chars, gold):
    acc = (ll.argmax(1) == gold)
    accn = ((ll / chars).argmax(1) == gold)
    return dict(n=int(len(gold)), acc=float(acc.mean()), acc_norm=float(accn.mean()),
                correct_acc=acc.astype(int).tolist(), correct_acc_norm=accn.astype(int).tolist())
