"""Part A: dense causal attention, exact online-softmax tiled attention, and SDPA wrappers. q,k,v: [B,H,L,d]."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F


def dense_attention(q, k, v, mask=None, causal=True):
    """Explicit QK^T, mask, numerically-stable softmax (row max subtracted, fp32 accumulation of exp/sum), times V.
    mask: optional bool [L,L] or broadcastable (True = may attend). Rows with NO allowed key return zeros (not NaN)."""
    B, H, L, d = q.shape
    s = (q @ k.transpose(-1, -2)).float() / math.sqrt(d)
    allow = torch.ones(L, k.shape[-2], dtype=torch.bool, device=q.device)
    if causal:
        allow = allow & torch.ones_like(allow).tril()
    if mask is not None:
        allow = allow & mask
    s = s.masked_fill(~allow, float("-inf"))
    m = s.amax(-1, keepdim=True)
    m = torch.where(torch.isinf(m), torch.zeros_like(m), m)  # fully-masked row: avoid (-inf) - (-inf)
    p = torch.exp(s - m)
    den = p.sum(-1, keepdim=True)
    p = torch.where(den > 0, p / den.clamp_min(1e-30), torch.zeros_like(p))
    return (p.to(v.dtype) @ v)


def tiled_attention(q, k, v, block_q=128, block_k=128, mask=None, causal=True):
    """Exact blockwise attention with the online-softmax update (m, l, o) of the manual. Never forms the LxL score matrix;
    only a [block_q x block_k] tile is live. Pure-PyTorch (autograd stores per-tile intermediates for backward, so training memory
    is NOT reduced versus dense; forward-only (no_grad) memory is). Not a fused FlashAttention kernel."""
    B, H, L, d = q.shape
    scale = 1.0 / math.sqrt(d)
    outs = []
    for qs in range(0, L, block_q):
        qe = min(qs + block_q, L)
        qb = q[:, :, qs:qe]
        m = torch.full((B, H, qe - qs, 1), float("-inf"), device=q.device, dtype=torch.float32)
        l = torch.zeros((B, H, qe - qs, 1), device=q.device, dtype=torch.float32)
        o = torch.zeros((B, H, qe - qs, d), device=q.device, dtype=torch.float32)
        k_end = qe if causal else k.shape[2]
        for ks in range(0, k_end, block_k):
            ke = min(ks + block_k, k_end)
            s = (qb @ k[:, :, ks:ke].transpose(-1, -2)).float() * scale
            allow = None
            if causal and ke > qs:  # tile touches the diagonal
                allow = (torch.arange(qs, qe, device=q.device)[:, None] >= torch.arange(ks, ke, device=q.device)[None, :])
            if mask is not None:
                mt = mask[qs:qe, ks:ke]
                allow = mt if allow is None else allow & mt
            if allow is not None:
                s = s.masked_fill(~allow, float("-inf"))
            m_new = torch.maximum(m, s.amax(-1, keepdim=True))
            m_safe = torch.where(torch.isinf(m_new), torch.zeros_like(m_new), m_new)
            alpha = torch.exp(torch.where(torch.isinf(m), torch.full_like(m, float("-inf")), m) - m_safe)
            p = torch.exp(s - m_safe)
            l = alpha * l + p.sum(-1, keepdim=True)
            o = alpha * o + p @ v[:, :, ks:ke].float()
            m = m_new
        outs.append(torch.where(l > 0, o / l.clamp_min(1e-30), torch.zeros_like(o)).to(v.dtype))
    return torch.cat(outs, 2)


def sdpa_attention(q, k, v, backend=None):
    """torch SDPA, causal. backend in {None(default dispatch), 'flash', 'efficient', 'math', 'cudnn'} forces that kernel (raises if unsupported)."""
    if backend is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    from torch.nn.attention import sdpa_kernel, SDPBackend
    be = dict(flash=SDPBackend.FLASH_ATTENTION, efficient=SDPBackend.EFFICIENT_ATTENTION, math=SDPBackend.MATH, cudnn=SDPBackend.CUDNN_ATTENTION)[backend]
    with sdpa_kernel(be):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def detect_default_backend(q, k, v):
    """Which kernel does the default dispatcher actually launch? Read it from the CUDA profiler's kernel names."""
    from torch.profiler import profile, ProfilerActivity
    F.scaled_dot_product_attention(q, k, v, is_causal=True); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        F.scaled_dot_product_attention(q, k, v, is_causal=True); torch.cuda.synchronize()
    names = " ".join(e.key.lower() for e in prof.key_averages())
    for tag, key in (("flash", "flash"), ("efficient", "efficient"), ("cudnn", "cudnn"), ("efficient", "mem_eff"), ("efficient", "attention_forward_kernel"), ("efficient", "fmha_cutlass"), ("efficient", "cutlass")):
        if key in names:
            return tag
    return "math" if any(t in names for t in ("gemm", "bmm", "cublas")) else "unrecognised"
