"""MQAR data: frozen development/test files (supplied) and a deterministic cached training stream (split='train')."""
from __future__ import annotations
import multiprocessing as mp
import numpy as np
from common.utils import data_dir, read_jsonl, wpath
from . import mqar_generator as G


def _pad(rows, width=16):
    out = np.full((len(rows), width), -1, np.int16)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


def _pack(recs):
    """Per-query arrays are padded to width 16 with -1 (K varies across records); cell() trims to the cell's K."""
    return dict(tokens=np.array([r["tokens"] for r in recs], np.uint8), q_pos=_pad([r["query_positions"] for r in recs]),
                ans=_pad([r["answer_ids"] for r in recs]), src=_pad([r["source_positions"] for r in recs]),
                dist=_pad([r["distances"] for r in recs]), K=np.array([r["K"] for r in recs], np.int16),
                regime=np.array([r["regime"] for r in recs]))


_FROZEN = {}


def load_frozen(split: str):
    """split in {'development','test'} -> dict of arrays over ALL K and regimes (rows carry K and regime)."""
    if split not in _FROZEN:
        _FROZEN[split] = _pack(read_jsonl(data_dir() / "mqar" / f"mqar_{split}.jsonl.gz"))
    return _FROZEN[split]


def cell(split: str, K: int, regime: str):
    d = load_frozen(split)
    m = (d["K"] == K) & (d["regime"] == regime)
    out = {k: v[m] for k, v in d.items()}
    for k in ("q_pos", "ans", "src", "dist"):
        out[k] = out[k][:, :K]
    return out


def _gen(args):
    k, regime, i = args
    return G.make_example("train", k, regime, i)


def train_stream(K: int, regime: str, n: int, workers: int = 8):
    """Examples 0..n-1 of the 'train' stream for (K, regime); generated once with the supplied generator and cached on disk.
    The same stream is used for every seed; the seed changes initialisation and batch order only."""
    f = wpath("cached", "task2", "mqar_train", f"K{K}_{regime}_{n}.npz")
    if f.exists():
        z = np.load(f); return {k: z[k][:, :K] if k in ("q_pos", "ans", "src", "dist") else z[k] for k in z.files}
    f.parent.mkdir(parents=True, exist_ok=True)
    with mp.Pool(workers) as p:
        recs = p.map(_gen, [(K, regime, i) for i in range(n)], chunksize=500)
    d = _pack(recs)
    np.savez_compressed(f, **d)
    return {k: v[:, :K] if k in ("q_pos", "ans", "src", "dist") else v for k, v in d.items()}


def verify_generator(n=64):
    """Invariant checks + regeneration of frozen test records (bit-identical)."""
    d = load_frozen("test")
    for regime in ("near", "far", "mixed"):
        for K in (4, 8, 16):
            c = cell("test", K, regime)
            for i in range(0, 1024, 1024 // n):
                r = G.make_example("test", K, regime, i)
                assert r["tokens"] == c["tokens"][i].tolist() and r["answer_ids"] == c["ans"][i].tolist() and r["distances"] == c["dist"][i].tolist(), (K, regime, i)
                G.validate(r)
    return True
