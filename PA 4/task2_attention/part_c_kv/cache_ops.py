"""KV-cache byte accounting, group quantizers (fake-quant for quality, real bit-packing for systems), and cache-editing helpers.

Quantizer (fixed for every layout / precision): groups of G=64 elements, FP16 scale s=(max-min)/(2^b-1) and FP16 offset min
(4 metadata bytes per group), q = clip(round((x-min)/s), 0, 2^b-1) (round-half-even), x_hat = q*s + min.  No integer zero-point.
Layouts:  channel-wise K: a group = 64 consecutive TOKENS of one channel;   token-wise K/V: a group = 64 consecutive FEATURES of one token.
Only COMPLETE groups are quantized; trailing tokens stay FP16 (for K and V, in both layouts).
"""
from __future__ import annotations
import math
import torch

G = 64


# ------------------------------------------------------------------ byte accounting (per case, whole model)
class Geom:
    def __init__(self, model):
        c = model.config
        self.nl, self.hkv, self.dh = c.num_hidden_layers, c.num_key_value_heads, c.hidden_size // c.num_attention_heads

    @property
    def chan(self):  # number of (layer, kv-head, channel) triples for K (same for V)
        return self.nl * self.hkv * self.dh

    def m16(self, L):  # FP16 K+V bytes for L tokens
        return 4 * self.chan * L


def mb(g: Geom, L, b, group=G, meta=4):
    """Manual's M_b(L): INT-b bytes of a uniformly quantised cache of L tokens incl. metadata and the FP16 trailing tokens."""
    return 2 * g.chan * ((L // group) * (group * b // 8 + meta) + 2 * (L % group))


def evict_bytes(g: Geom, n_keep, index_bytes):
    """n_keep FP16 positions per (layer, kv-head) (independent selection => same count everywhere), plus position indices."""
    return g.nl * g.hkv * n_keep * (4 * g.dh + index_bytes)


def max_keep(g: Geom, budget, index_bytes, L):
    return int(min(L, budget // (g.nl * g.hkv * (4 * g.dh + index_bytes))))


def hybrid_bytes(g: Geom, L, n_extra, protected, low_bits, index_bytes, group=G, meta=4):
    """Per-(layer,head) FP16 set = protected (sink+recent) + n_extra selected + incomplete low-precision residual; rest INT-b in complete groups."""
    n_lp = L - protected - n_extra
    n_grp, resid = divmod(n_lp, group)
    n_fp = protected + n_extra + resid
    fp = n_fp * (4 * g.dh + index_bytes)
    q = 2 * g.dh * n_grp * (group * low_bits // 8 + meta)  # K: dh channels x n_grp groups; V: (n_grp*64 tokens) x (dh/64) groups -> equal count
    return g.nl * g.hkv * (fp + q), dict(n_fp=n_fp, n_groups=n_grp, n_lp_quantized=n_grp * group, n_resid=resid)


def choose_n_extra(g: Geom, L, budget, protected, low_bits, index_bytes):
    best = None
    for n in range(0, L - protected + 1):
        by, _ = hybrid_bytes(g, L, n, protected, low_bits, index_bytes)
        if by <= budget:
            best = n
    return best


# ------------------------------------------------------------------ fake quantization (dequantised values, FP16 in/out)
def _fq(x, bits, dim):
    """Quantise-dequantise along `dim` as ONE group (callers reshape so that the group axis is `dim`)."""
    x32 = x.float()
    mn, mx = x32.amin(dim, keepdim=True), x32.amax(dim, keepdim=True)
    qmax = 2 ** bits - 1
    s = ((mx - mn) / qmax).half().float()
    mn = mn.half().float()
    s_safe = torch.where(s == 0, torch.ones_like(s), s)
    q = torch.clamp(torch.round((x32 - mn) / s_safe), 0, qmax)
    return (q * s_safe + mn).to(x.dtype)


def fq_channelwise(x, bits):
    """x: [..., n, dh] with n % 64 == 0.  groups: 64 tokens x 1 channel."""
    *lead, n, dh = x.shape
    return _fq(x.reshape(*lead, n // G, G, dh), bits, -2).reshape(*lead, n, dh)


def fq_tokenwise(x, bits):
    """x: [..., n, dh] with dh % 64 == 0.  groups: 1 token x 64 consecutive features."""
    *lead, n, dh = x.shape
    return _fq(x.reshape(*lead, n, dh // G, G), bits, -1).reshape(*lead, n, dh)


def fq_layout(k, v, layout, bits):
    """layout: 'token' (K token-wise, V token-wise) | 'channel' (K channel-wise, V token-wise)."""
    return (fq_tokenwise(k, bits) if layout == "token" else fq_channelwise(k, bits)), fq_tokenwise(v, bits)


# ------------------------------------------------------------------ real packing (systems benchmark; verifies the byte formula)
def pack(q, bits):
    """q: uint8 [..., 64] values < 2^bits -> uint8 [..., 64*bits/8] (dense little-endian bit packing)."""
    vpb = 8 // bits
    sh = (bits * torch.arange(vpb, device=q.device, dtype=torch.uint8))
    return (q.reshape(*q.shape[:-1], G // vpb, vpb) << sh).sum(-1, dtype=torch.uint8)


def unpack(p, bits):
    vpb = 8 // bits
    sh = (bits * torch.arange(vpb, device=p.device, dtype=torch.uint8))
    return ((p[..., None] >> sh) & (2 ** bits - 1)).reshape(*p.shape[:-1], G)


def encode_groups(x, bits):
    """x: [..., 64] fp16 -> dict(payload uint8 [...,8b], scale fp16 [...], offset fp16 [...])."""
    x32 = x.float()
    mn, mx = x32.amin(-1, keepdim=True), x32.amax(-1, keepdim=True)
    s = ((mx - mn) / (2 ** bits - 1)).half(); off = mn.half()
    s_safe = torch.where(s.float() == 0, torch.ones_like(s.float()), s.float())
    q = torch.clamp(torch.round((x32 - off.float()) / s_safe), 0, 2 ** bits - 1).to(torch.uint8)
    return dict(payload=pack(q, bits), scale=s.squeeze(-1), offset=off.squeeze(-1))


def decode_groups(e, bits):
    s = e["scale"].float().unsqueeze(-1); s = torch.where(s == 0, torch.ones_like(s), s)
    return (unpack(e["payload"], bits).float() * s + e["offset"].float().unsqueeze(-1)).half()


def encode_kv(k, v, layout, bits):
    """k,v: [B,H,L,dh] -> packed complete groups + FP16 residual. Returns dict with total serialized bytes."""
    B, H, L, dh = k.shape
    n = (L // G) * G
    kk, vv = k[:, :, :n], v[:, :, :n]
    if layout == "channel":
        kg = kk.reshape(B, H, n // G, G, dh).transpose(-1, -2)  # [B,H,ng,dh,64]
    else:
        kg = kk.reshape(B, H, n, dh // G, G)
    vg = vv.reshape(B, H, n, dh // G, G)
    ek, ev = encode_groups(kg, bits), encode_groups(vg, bits)
    out = dict(k=ek, v=ev, k_res=k[:, :, n:].clone(), v_res=v[:, :, n:].clone(), layout=layout, bits=bits, shape=(B, H, L, dh))
    out["bytes"] = sum(t.numel() * t.element_size() for e in (ek, ev) for t in e.values()) + out["k_res"].numel() * 2 + out["v_res"].numel() * 2
    return out


def decode_kv(p):
    B, H, L, dh = p["shape"]; n = (L // G) * G
    kg = decode_groups(p["k"], p["bits"])
    k = (kg.transpose(-1, -2).reshape(B, H, n, dh) if p["layout"] == "channel" else kg.reshape(B, H, n, dh))
    v = decode_groups(p["v"], p["bits"]).reshape(B, H, n, dh)
    return torch.cat([k, p["k_res"]], 2), torch.cat([v, p["v_res"]], 2)


# ------------------------------------------------------------------ cache editing helpers (transformers 4.57 layered DynamicCache)
def layers_kv(cache):
    return [(l.keys, l.values) for l in cache.layers]


def set_layer(cache, i, k, v):
    cache.layers[i].keys, cache.layers[i].values = k, v


def cache_nbytes(cache):
    return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in layers_kv(cache))


@torch.no_grad()
def quantize_range(cache, start, n_tokens, layout, bits, errs=None):
    """In-place fake-quantise physical tokens [start, start+n_tokens) (n_tokens % 64 == 0) of every layer; the cache then holds the
    dequantised FP16 values. Groups never straddle blocks, so quantising many blocks at once equals block-by-block. Error sums stay on GPU."""
    for i, (k, v) in enumerate(layers_kv(cache)):
        kb, vb = k[:, :, start:start + n_tokens], v[:, :, start:start + n_tokens]
        kq, vq = fq_layout(kb, vb, layout, bits)
        if errs is not None:
            errs["k_num"] += (kq.float() - kb.float()).pow(2).sum(); errs["k_den"] += kb.float().pow(2).sum()
            errs["v_num"] += (vq.float() - vb.float()).pow(2).sum(); errs["v_den"] += vb.float().pow(2).sum()
        k[:, :, start:start + n_tokens] = kq; v[:, :, start:start + n_tokens] = vq


class QuantState:
    """Tracks how many leading physical tokens are already quantised; complete 64-token groups are quantised as tokens are appended."""

    def __init__(self, layout, bits):
        self.layout, self.bits, self.nq = layout, bits, 0
        z = lambda: torch.zeros((), device="cuda")
        self.errs = dict(k_num=z(), k_den=z(), v_num=z(), v_den=z())

    def step(self, cache):
        n = ((cache.get_seq_length() - self.nq) // G) * G
        if n > 0:
            quantize_range(cache, self.nq, n, self.layout, self.bits, self.errs)
            self.nq += n

    def rel_errors(self):
        e = {k: v.item() for k, v in self.errs.items()}
        return dict(k_rel_l2=math.sqrt(e["k_num"] / max(e["k_den"], 1e-30)), v_rel_l2=math.sqrt(e["v_num"] / max(e["v_den"], 1e-30)))
