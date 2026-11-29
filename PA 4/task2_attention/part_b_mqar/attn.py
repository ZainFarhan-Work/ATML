"""Attention operators for Part B. All take q,k,v: [B,H,T,d] and return [B,H,T,d]; only the operator differs between models."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F

EPS = 1e-6
_MASKS: dict = {}


def causal_window_mask(T, W, device):
    i = torch.arange(T, device=device)[:, None]; j = torch.arange(T, device=device)[None, :]
    return (j <= i) & (i - j < W)


def causal_dilated_mask(T, W, dilation, device):
    """positions i - dilation*m, m = 0..W-1 (64 positions with offsets 0,4,...,252 for W=64, dilation=4)."""
    i = torch.arange(T, device=device)[:, None]; j = torch.arange(T, device=device)[None, :]
    d = i - j
    return (d >= 0) & (d % dilation == 0) & (d // dilation < W)


def head_masks(spec, T, W, dilation, H, device):
    """Per-head boolean masks [H,T,T] for the softmax heads of a spec. spec: 'dense'|'window'|'dilated'|('hybrid',n_local)."""
    key = (str(spec), T, W, dilation, H, str(device))
    if key in _MASKS:
        return _MASKS[key]
    full = torch.ones(T, T, device=device, dtype=torch.bool).tril()
    win = causal_window_mask(T, W, device)
    dil = causal_dilated_mask(T, W, dilation, device)
    if spec == "dense":
        m = None
    elif spec == "window":
        m = win[None].expand(H, T, T)
    elif spec == "dilated":  # two local heads + two dilated heads (H=4)
        m = torch.stack([win] * (H // 2) + [dil] * (H - H // 2))
    elif isinstance(spec, tuple) and spec[0] == "hybrid":
        m = win[None].expand(spec[1], T, T)
    else:
        raise ValueError(spec)
    _MASKS[key] = m
    return m


def phi(x):
    return F.elu(x) + 1.0


def linear_parallel(q, k, v):
    """ELU+1 causal linear attention, quadratic-masked form (exactly equal to the recurrent form)."""
    qf, kf = phi(q.float()), phi(k.float())
    T = q.shape[2]
    s = (qf @ kf.transpose(-1, -2)).tril()
    return ((s @ v.float()) / (s.sum(-1, keepdim=True) + EPS)).to(v.dtype)


def linear_recurrent(q, k, v):
    """S_t = S_{t-1} + phi(k_t) v_t^T, z_t = z_{t-1} + phi(k_t);  out_t = phi(q_t)^T S_t / (phi(q_t)^T z_t + eps). Materialises [B,H,T,dk,dv]."""
    qf, kf = phi(q.float()), phi(k.float())
    S = torch.cumsum(kf.unsqueeze(-1) * v.float().unsqueeze(-2), dim=2)
    z = torch.cumsum(kf, dim=2)
    num = torch.einsum("bhtk,bhtkv->bhtv", qf, S)
    return (num / ((qf * z).sum(-1, keepdim=True) + EPS)).to(v.dtype)


def linear_chunked(q, k, v, chunk=64):
    """Same function, O(T) memory: exact intra-chunk quadratic part + carried state for earlier chunks."""
    B, H, T, d = q.shape
    qf, kf, vf = phi(q.float()), phi(k.float()), v.float()
    S = torch.zeros(B, H, d, v.shape[-1], device=q.device); z = torch.zeros(B, H, d, device=q.device)
    outs = []
    for s in range(0, T, chunk):
        qc, kc, vc = qf[:, :, s:s + chunk], kf[:, :, s:s + chunk], vf[:, :, s:s + chunk]
        a = (qc @ kc.transpose(-1, -2)).tril()
        num = a @ vc + qc @ S
        den = a.sum(-1, keepdim=True) + (qc * z[:, :, None]).sum(-1, keepdim=True)
        outs.append(num / (den + EPS))
        S = S + kc.transpose(-1, -2) @ vc; z = z + kc.sum(2)
    return torch.cat(outs, 2).to(v.dtype)


def local_banded(q, k, v, W=64):
    """Efficient exact sliding-window attention: queries of block i see keys of blocks i-1, i (2W keys) => O(T*2W), no TxT mask."""
    B, H, T, d = q.shape
    assert T % W == 0
    nb = T // W
    qb = q.reshape(B * H, nb, W, d)
    kp = F.pad(k, (0, 0, W, 0)).reshape(B * H, nb + 1, W, d); vp = F.pad(v, (0, 0, W, 0)).reshape(B * H, nb + 1, W, d)
    k2 = torch.cat([kp[:, :-1], kp[:, 1:]], 2); v2 = torch.cat([vp[:, :-1], vp[:, 1:]], 2)  # [BH, nb, 2W, d]
    a = torch.arange(W, device=q.device)[:, None]; c = torch.arange(2 * W, device=q.device)[None, :]
    m = ((c >= a + 1) & (c <= a + W))[None].repeat(nb, 1, 1)
    m[0] &= (c >= W)  # no previous block for the first block
    return F.scaled_dot_product_attention(qb, k2, v2, attn_mask=m).reshape(B, H, T, d)


def attend(q, k, v, spec, W=64, dilation=4):
    """Dispatch by spec: 'dense' | 'window' | 'dilated' | 'linear' | ('hybrid', n_local)."""
    B, H, T, d = q.shape
    if spec == "dense":
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    if spec == "linear":
        return linear_parallel(q, k, v)
    if spec in ("window", "dilated"):
        m = head_masks(spec, T, W, dilation, H, q.device)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=m[None])
    if isinstance(spec, tuple) and spec[0] == "hybrid":
        n = spec[1]
        m = head_masks(spec, T, W, dilation, H, q.device)
        parts = []
        if n > 0:
            parts.append(F.scaled_dot_product_attention(q[:, :n], k[:, :n], v[:, :n], attn_mask=m[None]))
        if n < H:
            parts.append(linear_parallel(q[:, n:], k[:, n:], v[:, n:]))
        return torch.cat(parts, 1)
    raise ValueError(spec)


def keys_per_query(spec, T, W=64, dilation=4, H=4):
    """Average number of candidate key/value positions per (query position, head); linear heads: constant state, reported as 0 positions."""
    i = torch.arange(T)
    dense = (i + 1).float()
    win = torch.clamp(i + 1, max=W).float()
    dil = torch.clamp(i // dilation + 1, max=W).float()
    if spec == "dense":
        per = [dense] * H
    elif spec == "window":
        per = [win] * H
    elif spec == "dilated":
        per = [win] * (H // 2) + [dil] * (H - H // 2)
    elif spec == "linear":
        per = [torch.zeros(T)] * H
    else:
        per = [win] * spec[1] + [torch.zeros(T)] * (H - spec[1])
    return torch.stack(per)  # [H,T]
