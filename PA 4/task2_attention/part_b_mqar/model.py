"""Two-layer pre-LN decoder-only Transformer (d=128, 4 heads x 32, 4x MLP, learned token emb, sinusoidal positions, vocab 256).
Identical projections / norms / MLP for every method; only attention.attend(spec) differs."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .attn import attend


def sinusoid(T, d, device):
    pos = torch.arange(T, device=device)[:, None].float()
    div = torch.exp(torch.arange(0, d, 2, device=device).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
    return pe


class Block(nn.Module):
    def __init__(self, d, H, mult):
        super().__init__()
        self.H, self.dh = H, d // H
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)
        self.fc1, self.fc2 = nn.Linear(d, mult * d), nn.Linear(mult * d, d)

    def forward(self, x, spec, W, dil):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(B, T, 3, self.H, self.dh).permute(2, 0, 3, 1, 4)
        a = attend(q, k, v, spec, W, dil).transpose(1, 2).reshape(B, T, D)
        x = x + self.o(a)
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class MQARModel(nn.Module):
    def __init__(self, cfg, spec):
        super().__init__()
        c = cfg["part_b"]
        self.spec, self.W, self.dil = spec, c["window"], c["dilation"]
        self.emb = nn.Embedding(c["vocab"], c["d_model"])
        self.blocks = nn.ModuleList([Block(c["d_model"], c["n_heads"], c["mlp_mult"]) for _ in range(c["n_layers"])])
        self.lnf = nn.LayerNorm(c["d_model"]); self.head = nn.Linear(c["d_model"], c["vocab"])
        self.d = c["d_model"]
        nn.init.normal_(self.emb.weight, std=c.get("emb_std", 1.0))  # unit-scale token embeddings (same scale as the sinusoidal positions)

    def hidden(self, tokens, spec=None):
        spec = self.spec if spec is None else spec
        x = self.emb(tokens) + sinusoid(tokens.shape[1], self.d, tokens.device)[None]
        for b in self.blocks:
            x = b(x, spec, self.W, self.dil)
        return self.lnf(x)

    def query_logits(self, tokens, q_pos, spec=None):
        """Logits over the 64 value tokens (IDs 128..191) at the K marked query positions. [B,K,64]."""
        h = self.hidden(tokens, spec)
        hq = torch.gather(h, 1, q_pos[..., None].expand(-1, -1, h.shape[-1]))
        return self.head(hq)[..., 128:192]


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def spec_from_name(attn: str, n_local: int | None = None):
    return ("hybrid", n_local) if attn == "hybrid" else attn


def state_bytes(attn_spec, cfg, T=256, linear_bytes=4, local_bytes=4, kv_bytes=4):
    """Theoretical per-LAYER persistent inference state (bytes) for one sequence at length T.
    dense: full KV cache of T positions; window/dilated: KV of the attended positions (W) per head; linear: per head (dk*dv + dk) values."""
    c = cfg["part_b"]; H, dh, W = c["n_heads"], c["d_model"] // c["n_heads"], c["window"]
    lin_head = (dh * dh + dh) * linear_bytes
    if attn_spec == "dense":
        return H * T * 2 * dh * kv_bytes
    if attn_spec == "window":
        return H * min(T, W) * 2 * dh * kv_bytes
    if attn_spec == "dilated":
        return (H // 2) * min(T, W) * 2 * dh * kv_bytes + (H - H // 2) * min(T, W) * 2 * dh * kv_bytes
    if attn_spec == "linear":
        return H * lin_head
    n = attn_spec[1]
    return n * min(T, W) * 2 * dh * local_bytes + (H - n) * lin_head
