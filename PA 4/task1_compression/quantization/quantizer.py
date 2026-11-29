"""Group-wise asymmetric uniform weight quantizer shared by Q1 / Q2 / Q3 (identical conventions everywhere).

Convention (fixed): groups of `gs`=128 consecutive INPUT columns within each output row; per group
    s = (w_max - w_min)/(2^b - 1)  stored in FP16,   z = round(-w_min/s) clipped to [0, 2^b-1]  stored as uint8,
    q = clip(round(w/s) + z, 0, 2^b-1)   (round-half-to-even),   w_hat = s (q - z).
Columns are zero-padded to a multiple of gs if needed (not needed for Qwen2.5-1.5B: 1536 and 8960 are multiples of 128).
"""
from __future__ import annotations
import math
import numpy as np
import torch

S_MIN = 1e-5


def quant_dequant(W: torch.Tensor, bits: int, gs: int = 128, return_q: bool = False):
    """W: [out,in] (any float dtype). Returns dequantised fp32 tensor (and (q uint8, scale fp16, zero uint8) if return_q)."""
    out, din = W.shape
    W = W.float()
    pad = (-din) % gs
    if pad:
        W = torch.cat([W, torch.zeros(out, pad, device=W.device)], 1)
    g = W.reshape(out, -1, gs)
    mn, mx = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1
    s = ((mx - mn) / qmax).clamp_min(S_MIN).half().float()  # FP16-representable scale (what is actually stored)
    z = torch.round(-mn / s).clamp(0, qmax)
    q = torch.clamp(torch.round(g / s) + z, 0, qmax)
    deq = (s * (q - z)).reshape(out, -1)[:, :din]
    if return_q:
        return deq, q.reshape(out, -1)[:, :din + pad].to(torch.uint8), s.half().squeeze(-1), z.to(torch.uint8).squeeze(-1)
    return deq


def pack_bits(q: np.ndarray, bits: int) -> bytes:
    """Pack uint values (< 2^bits) densely, little-endian bit order, final byte zero-padded."""
    q = np.asarray(q, np.uint8).reshape(-1)
    bitmat = (q[:, None] >> np.arange(bits, dtype=np.uint8)) & 1
    return np.packbits(bitmat.reshape(-1), bitorder="little").tobytes()


def unpack_bits(buf: bytes, bits: int, n: int) -> np.ndarray:
    b = np.unpackbits(np.frombuffer(buf, np.uint8), bitorder="little")[: n * bits].reshape(n, bits)
    return (b << np.arange(bits, dtype=np.uint8)).sum(1).astype(np.uint8)


def packed_bytes(rows: int, din: int, bits: int, gs: int = 128, scale_bytes: int = 2, zero_bytes: int = 1) -> dict:
    """Serialized size of one quantized matrix: each row's payload is byte-aligned; per group an FP16 scale and a uint8 zero-point."""
    dpad = din + (-din) % gs
    payload = rows * math.ceil(dpad * bits / 8)
    meta = rows * (dpad // gs) * (scale_bytes + zero_bytes)
    return dict(payload=payload, meta=meta, total=payload + meta)


def serialize_matrix(W: torch.Tensor, bits: int, gs: int = 128) -> bytes:
    """Actually serialise (used by tests to confirm packed_bytes is exact): per row payload | scales | zeros."""
    _, q, s, z = quant_dequant(W, bits, gs, return_q=True)
    q, s, z = q.cpu().numpy(), s.cpu().numpy(), z.cpu().numpy()
    parts = []
    for r in range(q.shape[0]):
        parts.append(pack_bits(q[r], bits))
    return b"".join(parts) + s.astype(np.float16).tobytes() + z.astype(np.uint8).tobytes()
