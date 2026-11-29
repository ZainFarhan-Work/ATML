"""Model loading, eligible-projection enumeration, and restoring the unchanged FP16 weights between conditions."""
from __future__ import annotations
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_tokenizer(cfg):
    return AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["model_revision"])


def load_model(cfg, device="cuda"):
    m = AutoModelForCausalLM.from_pretrained(cfg["model_id"], revision=cfg["model_revision"], dtype=torch.float16,
                                             attn_implementation="sdpa")
    m.to(device).eval()
    m.requires_grad_(False)
    m.config.use_cache = True
    return m


def eligible_linears(model, cfg):
    """[(name, module)] in block order. Only the 7 projections of each Transformer block; never embeddings / lm_head."""
    out = []
    for i, layer in enumerate(model.model.layers):
        for sub, names in (("self_attn", ["q_proj", "k_proj", "v_proj", "o_proj"]), ("mlp", ["gate_proj", "up_proj", "down_proj"])):
            for n in names:
                assert n in cfg["eligible"]
                out.append((f"model.layers.{i}.{sub}.{n}", getattr(getattr(layer, sub), n)))
    return out


def param_accounting(model, cfg):
    """Counts shared/tied parameters once. Returns eligible weights and everything else (kept FP16)."""
    elig = eligible_linears(model, cfg)
    elig_ids = {id(m.weight) for _, m in elig}
    n_elig = sum(m.weight.numel() for _, m in elig)
    seen, other = set(), 0
    for _, p in model.named_parameters():
        if id(p) in seen or id(p) in elig_ids:
            continue
        seen.add(id(p))
        other += p.numel()
    tied = model.lm_head.weight is model.model.embed_tokens.weight
    return dict(eligible_weights=n_elig, other_params=other, tied_embeddings=bool(tied),
                total_params_counted_once=n_elig + other,
                n_named_parameters=sum(1 for _ in model.named_parameters()))


class Snapshot:
    """CPU copy of everything a compression method may modify (eligible weights + the two RMSNorm weights per block)."""

    def __init__(self, model, cfg):
        self.model, self.cfg = model, cfg
        self.w = {n: m.weight.detach().cpu().clone() for n, m in eligible_linears(model, cfg)}
        self.norms = {}
        for i, l in enumerate(model.model.layers):
            self.norms[f"{i}.in"] = l.input_layernorm.weight.detach().cpu().clone()
            self.norms[f"{i}.post"] = l.post_attention_layernorm.weight.detach().cpu().clone()

    def restore(self):
        for n, m in eligible_linears(self.model, self.cfg):
            m.weight.data.copy_(self.w[n])
        for i, l in enumerate(self.model.model.layers):
            l.input_layernorm.weight.data.copy_(self.norms[f"{i}.in"])
            l.post_attention_layernorm.weight.data.copy_(self.norms[f"{i}.post"])
        torch.cuda.empty_cache()
