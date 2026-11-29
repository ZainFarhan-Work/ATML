"""Layer-wise calibration utilities (dense activations): Gram matrices / input norms, per-projection output error,
and a block-resumable probe runner used by the sensitivity probes."""
from __future__ import annotations
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from common.utils import wpath
from .modelio import eligible_linears

# projection -> which captured input it consumes
INPUT_OF = dict(q_proj="attn_in", k_proj="attn_in", v_proj="attn_in", o_proj="o_in", gate_proj="mlp_in", up_proj="mlp_in", down_proj="down_in")
PROJ_NAMES = list(INPUT_OF)


def block_kwargs(model, T, device="cuda"):
    pos = torch.arange(T, device=device)[None]
    dummy = torch.zeros(1, T, model.config.hidden_size, device=device, dtype=torch.float16)
    return dict(attention_mask=None, position_ids=pos, position_embeddings=model.model.rotary_emb(dummy, pos))


def call_layer(layer, h, kw):
    out = layer(h, **kw)
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def embed(model, ids, batch, device="cuda"):
    return [model.model.embed_tokens(ids[s:s + batch].to(device)) for s in range(0, len(ids), batch)]


@torch.no_grad()
def layerwise(model, ids, batch=8, device="cuda"):
    """Generator over blocks: yields (i, layer, X_list, Y_list, kw). Y = dense block output (computed BEFORE the consumer
    may modify the layer); the next block's input is Y, so every block sees the *unchanged* model's activations."""
    kw = block_kwargs(model, ids.shape[1], device)
    X = embed(model, ids, batch, device)
    for i, layer in enumerate(model.model.layers):
        Y = [call_layer(layer, x, kw) for x in X]
        yield i, layer, X, Y, kw
        X = Y


def gram_path(i):
    return wpath("cached", "task1", "grams", f"block_{i:02d}.pt")


@torch.no_grad()
def compute_grams(model, cfg, ids, force=False, device="cuda"):
    """Σ_t x_t x_tᵀ (fp32) for the four distinct projection inputs of every block, from the dense model on the 128 calibration
    sequences. diag(G) = ‖X_j‖² gives Wanda's activation norms; G also gives exact layer-output errors tr(ΔW G ΔWᵀ)."""
    if not force and all(gram_path(i).exists() for i in range(len(model.model.layers))) and wpath("cached", "task1", "norms.pt").exists():
        return torch.load(wpath("cached", "task1", "norms.pt"))
    t0 = time.perf_counter()
    norms = {}
    for i, layer, X, Y, kw in layerwise(model, ids, cfg["calib"]["batch_size"], device):
        G = {}
        hooks = []

        def mk(key):
            def hook(mod, args):
                x = args[0].reshape(-1, args[0].shape[-1]).float()
                G[key] = G.get(key, 0) + x.T @ x
            return hook
        hooks.append(layer.self_attn.q_proj.register_forward_pre_hook(mk("attn_in")))
        hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(mk("o_in")))
        hooks.append(layer.mlp.gate_proj.register_forward_pre_hook(mk("mlp_in")))
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(mk("down_in")))
        for x in X:
            call_layer(layer, x, kw)
        for h in hooks:
            h.remove()
        gram_path(i).parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.cpu() for k, v in G.items()}, gram_path(i))
        for p, k in INPUT_OF.items():
            norms[f"{i}.{p}"] = G[k].diagonal().sqrt().cpu()
        print(f"[calib] block {i} gram done", flush=True)
        del G
    norms["_calib_seconds"] = time.perf_counter() - t0
    torch.save(norms, wpath("cached", "task1", "norms.pt"))
    return norms


@torch.no_grad()
def layer_output_errors(model, cfg, snapshot, col_scale=None, row_scale=None, device="cuda"):
    """Relative layer-output error on calibration activations per projection:
       tr(ΔW G ΔWᵀ) / tr(W0 G W0ᵀ), ΔW = W_eff − W0, where W_eff is the weight expressed in the ORIGINAL function's basis
       (AWQ: W_hat / s_in * s_row). Exact (all 65,536 calibration tokens) thanks to the cached Gram matrices."""
    col_scale, row_scale = col_scale or {}, row_scale or {}
    lin = dict(eligible_linears(model, cfg))
    out = {}
    for i in range(len(model.model.layers)):
        G = {k: v.to(device) for k, v in torch.load(gram_path(i)).items()}
        for p in PROJ_NAMES:
            sub = "self_attn" if p in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            name = f"model.layers.{i}.{sub}.{p}"
            W = lin[name].weight.float()
            if name in col_scale:
                W = W / col_scale[name].to(device)[None, :].float()
            if name in row_scale:
                W = W * row_scale[name].to(device)[:, None].float()
            W0 = snapshot.w[name].to(device).float()
            g = G[INPUT_OF[p]]
            d = W - W0
            num = ((d @ g) * d).sum().item(); den = ((W0 @ g) * W0).sum().item()
            out[name] = num / den
        del G
    return out


class ProbeRunner:
    """Caches dense block inputs for a fixed set of sequences so a probe that changes only block i can resume from block i."""

    def __init__(self, model, ids, batch=8, device="cuda"):
        self.model, self.ids, self.batch, self.device = model, ids, batch, device
        self.kw = block_kwargs(model, ids.shape[1], device)
        self.inputs = []  # per block: CPU tensor [N,T,H] fp16
        with torch.no_grad():
            X = embed(model, ids, batch, device)
            for layer in model.model.layers:
                self.inputs.append(torch.cat([x.cpu() for x in X]))
                X = [call_layer(layer, x, self.kw) for x in X]

    @torch.no_grad()
    def nll(self, start_block=0):
        m, tot, n = self.model, 0.0, 0
        for s in range(0, len(self.ids), self.batch):
            h = self.inputs[start_block][s:s + self.batch].to(self.device)
            for layer in m.model.layers[start_block:]:
                h = call_layer(layer, h, self.kw)
            h = m.model.norm(h)
            ids = self.ids[s:s + self.batch].to(self.device)
            for j in range(h.shape[0]):  # head per sequence keeps the fp32 logits small (6 GB GPU)
                lg = m.lm_head(h[j, :-1]).float()
                tot += F.cross_entropy(lg, ids[j, 1:], reduction="sum").item(); n += lg.shape[0]
        return tot / n
