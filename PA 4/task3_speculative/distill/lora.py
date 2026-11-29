"""From-scratch LoRA (no PEFT): FP32 adapters on a frozen FP16 backbone, merge into a fresh FP16 backbone."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, gen: torch.Generator):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        bound = 1 / math.sqrt(base.in_features)               # == kaiming_uniform_(a=sqrt(5)), PEFT default
        with torch.no_grad():
            self.A.copy_(torch.empty(r, base.in_features).uniform_(-bound, bound, generator=gen))
        self.A.data = self.A.data.to(dev)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale


def inject_lora(model, cfg_lora, seed):
    """Wrap q/k/v/o of every decoder layer. Same seed => identical initial A for off-/on-policy runs. Returns list of trainable params."""
    gen = torch.Generator().manual_seed(seed)
    params = []
    for layer in model.model.layers:
        for n in cfg_lora["targets"]:
            lin = getattr(layer.self_attn, n)
            w = LoRALinear(lin, cfg_lora["r"], cfg_lora["alpha"], gen)
            setattr(layer.self_attn, n, w); params += [w.A, w.B]
    return params


def lora_state(model):
    return {f"{i}.{n}": (getattr(l.self_attn, n).A.detach().cpu(), getattr(l.self_attn, n).B.detach().cpu()) for i, l in enumerate(model.model.layers)
            for n in ("q_proj", "k_proj", "v_proj", "o_proj") if isinstance(getattr(l.self_attn, n), LoRALinear)}


@torch.no_grad()
def merge_into(base_model, state, scale):
    """W <- W + scale * B A computed in FP32, stored FP16, into a fresh FP16 backbone."""
    for i, l in enumerate(base_model.model.layers):
        for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
            k = f"{i}.{n}"
            if k in state:
                A, B = state[k]; lin = getattr(l.self_attn, n)
                lin.weight.data = (lin.weight.data.float() + scale * (B.to(lin.weight.device).float() @ A.to(lin.weight.device).float())).half()
    return base_model


def n_trainable(params):
    return sum(p.numel() for p in params)
