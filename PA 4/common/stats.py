"""Paired bootstrap helpers."""
from __future__ import annotations
import numpy as np


def paired_bootstrap_acc(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 6304, alpha: float = 0.05):
    """Per-example 0/1 correctness arrays a (method) and b (reference). Returns mean diff (a-b), CI, per-resample draws."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    d = (a[idx] - b[idx]).mean(1)
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return dict(diff=float((a - b).mean()), lo=float(lo), hi=float(hi), n=int(n))


def paired_bootstrap_ppl(nll_a, cnt_a, nll_b, cnt_b, n_boot: int = 2000, seed: int = 6304, alpha: float = 0.05):
    """Resample whole evaluation windows; pooled token NLL recomputed per resample, then exponentiated.
    nll_* = per-window summed NLL, cnt_* = per-window scored tokens. Returns PPL difference (a-b) and CI."""
    nll_a, cnt_a, nll_b, cnt_b = map(lambda x: np.asarray(x, float), (nll_a, cnt_a, nll_b, cnt_b))
    rng = np.random.default_rng(seed)
    n = len(nll_a)
    idx = rng.integers(0, n, size=(n_boot, n))
    pa = np.exp(nll_a[idx].sum(1) / cnt_a[idx].sum(1))
    pb = np.exp(nll_b[idx].sum(1) / cnt_b[idx].sum(1))
    d = pa - pb
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    point = float(np.exp(nll_a.sum() / cnt_a.sum()) - np.exp(nll_b.sum() / cnt_b.sum()))
    dn = np.log(pa) - np.log(pb)
    nlo, nhi = np.quantile(dn, [alpha / 2, 1 - alpha / 2])
    return dict(ppl_diff=point, lo=float(lo), hi=float(hi),
                nll_diff=float(nll_a.sum() / cnt_a.sum() - nll_b.sum() / cnt_b.sum()), nll_lo=float(nlo), nll_hi=float(nhi),
                n_windows=int(n))
