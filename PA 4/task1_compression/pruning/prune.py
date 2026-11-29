"""Per-output-row unstructured pruning (magnitude / Wanda), 2:4 masks, and score statistics."""
from __future__ import annotations
import torch

QUANTILES = [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]


def scores(W: torch.Tensor, norm: torch.Tensor | None):
    """S_mag = |W|;  S_wanda = |W| * ||X_j||_2  (norm: [d_in])."""
    a = W.abs().float()
    return a if norm is None else a * norm.to(W.device).float()[None, :]


def row_mask(score: torch.Tensor, k) -> torch.Tensor:
    """Boolean mask (True = prune). k: int, or LongTensor [rows] with the number of weights to remove from each output row."""
    rows, din = score.shape
    if isinstance(k, int):
        k = torch.full((rows,), k, device=score.device, dtype=torch.long)
    idx = score.argsort(dim=1)  # ascending: smallest scores first
    sel = torch.arange(din, device=score.device)[None, :] < k.to(score.device)[:, None]
    m = torch.zeros_like(score, dtype=torch.bool)
    m.scatter_(1, idx, sel)
    return m


def nm_mask(score: torch.Tensor, n=2, m=4) -> torch.Tensor:
    """Prune (m-n) lowest-score weights in each group of m contiguous input channels (keep the n highest)."""
    rows, din = score.shape
    assert din % m == 0
    g = score.reshape(rows, din // m, m)
    idx = g.argsort(dim=-1)  # ascending
    prune = torch.zeros_like(g, dtype=torch.bool)
    prune.scatter_(-1, idx[..., :m - n], True)
    return prune.reshape(rows, din)


def per_row_counts(zeroed: int, rows: int, device) -> torch.Tensor:
    """Spread an integer number of zeroed weights over rows: floor(z/rows) each, +1 for the first (z mod rows) rows."""
    k = torch.full((rows,), zeroed // rows, dtype=torch.long, device=device)
    k[: zeroed % rows] += 1
    return k


def uniform_zeroed(rows: int, din: int, s: float) -> int:
    return rows * int(round(s * din))  # same convention for P1 and P2: round(s*din) per row


@torch.no_grad()
def apply_mask(weight: torch.Tensor, mask: torch.Tensor):
    weight.masked_fill_(mask, 0)


def summarize_scores(W: torch.Tensor, norm: torch.Tensor, outlier_M: float = 5.0) -> dict:
    """Per-projection score distributions kept for the sensitivity analysis (P2->P3). Quantiles are taken on a fixed subsample."""
    s_mag, s_w = scores(W, None), scores(W, norm)
    g = torch.Generator(device="cpu").manual_seed(6304)
    n = s_mag.numel()
    sub = torch.randint(0, n, (min(n, 2_000_000),), generator=g).to(W.device)
    q = torch.tensor(QUANTILES, device=W.device)
    return dict(
        mag_quantiles=torch.quantile(s_mag.flatten()[sub], q).tolist(),
        wanda_quantiles=torch.quantile(s_w.flatten()[sub], q).tolist(),
        mag_mean=s_mag.mean().item(), wanda_mean=s_w.mean().item(),
        # OWL-style outlier ratio: fraction of weights whose Wanda score exceeds M x the layer mean score
        owl_outlier_ratio=(s_w > outlier_M * s_w.mean()).float().mean().item(),
        norm_mean=norm.float().mean().item(), norm_max=norm.float().max().item(),
        # how much do magnitude and Wanda rankings disagree at 50% within a row (fraction of weights pruned by one but not the other)
        mask_disagreement_50=(row_mask(s_mag, W.shape[1] // 2) ^ row_mask(s_w, W.shape[1] // 2)).float().mean().item(),
    )
