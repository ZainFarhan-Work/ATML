"""AWQ-style activation-aware weight quantization (simplified; see README for exactly what is / is not reproduced).

Reproduced : per-input-channel scales s = x_mean^a / sqrt(max*min) found by grid search of a in {0,1/n,...,(n-1)/n} on
             calibration activations, minimising the MSE of the *module* output after group-wise quantization;
             W <- W diag(s) before quantization, inverse scale folded into the previous op (RMSNorm weight / up_proj rows).
Not reproduced: AWQ's weight-clipping search (auto_clip), the fused W4A16 inference kernels, the original 128x512 search
             set (we use the first `search_seqs` calibration sequences), o_proj scaling (v_proj output width 256 != o_proj input
             width 1536 under GQA, so the inverse scale cannot be folded -> o_proj uses plain rounding, as in llm-awq).
"""
from __future__ import annotations
import time
import torch
from ..calibration import block_kwargs, call_layer, layerwise
from .quantizer import quant_dequant


def _qdq(W, bits, gs):
    return quant_dequant(W, bits, gs)


@torch.no_grad()
def search_scale(inp_list, linears, bits_list, inspect_fn, n_grid, gs):
    """inp_list: list of input batches (fp16); linears: nn.Linear modules sharing this input; returns (best_s fp32, best_ratio, errs)."""
    x_mean = torch.cat([x.reshape(-1, x.shape[-1]).abs().float().mean(0, keepdim=True) for x in inp_list]).mean(0)
    org = [inspect_fn(x) for x in inp_list]
    W0 = [l.weight.data.clone() for l in linears]
    best, best_s, best_r, errs = float("inf"), None, 0.0, []
    try:
        for gi in range(n_grid):
            r = gi / n_grid
            s = x_mean.pow(r).clamp(min=1e-4)
            s = s / (s.max() * s.min()).sqrt()
            s = torch.nan_to_num(s, nan=1.0).clamp(min=1e-4)
            for l, w0, b in zip(linears, W0, bits_list):
                l.weight.data = (_qdq(w0.float() * s[None, :], b, gs) / s[None, :]).half()
            err = sum(((inspect_fn(x).float() - o.float()) ** 2).mean().item() for x, o in zip(inp_list, org)) / len(inp_list)
            errs.append(err)
            if err < best:
                best, best_s, best_r = err, s.clone(), r
    finally:
        for l, w0 in zip(linears, W0):
            l.weight.data = w0
    return best_s, best_r, errs


@torch.no_grad()
def awq_quantize_model(model, cfg, ids, bits_map: dict, device="cuda", log=print):
    """bits_map: {proj full name -> bits} for every eligible projection (uniform for Q2, mixed for Q3).
    Modifies the model in place (fake-quantised FP16 weights, folded scales). Returns dict with scales / ratios / timing."""
    gs, aw = cfg["quant"]["group_size"], cfg["quant"]["awq"]
    ids = ids[: aw["search_seqs"]]
    t0 = time.perf_counter()
    col_scale, row_scale, ratios, fold_err = {}, {}, {}, {}
    for i, layer, X, Y, kw in layerwise(model, ids, aw["search_batch"], device):
        a, m = layer.self_attn, layer.mlp
        nm = lambda sub, p: f"model.layers.{i}.{sub}.{p}"
        B = lambda sub, p: bits_map[nm(sub, p)]
        # dense intermediate inputs of the three scale groups
        ln1 = [layer.input_layernorm(x) for x in X]
        mid = [x + a(hidden_states=h, attention_mask=None, position_embeddings=kw["position_embeddings"])[0] for x, h in zip(X, ln1)]
        ln2 = [layer.post_attention_layernorm(h) for h in mid]
        dn = [m.act_fn(m.gate_proj(h)) * m.up_proj(h) for h in ln2]
        pe = kw["position_embeddings"]
        g_qkv = search_scale(ln1, [a.q_proj, a.k_proj, a.v_proj], [B("self_attn", p) for p in ("q_proj", "k_proj", "v_proj")],
                             lambda x: a(hidden_states=x, attention_mask=None, position_embeddings=pe)[0], aw["n_grid"], gs)
        g_mlp = search_scale(ln2, [m.gate_proj, m.up_proj], [B("mlp", "gate_proj"), B("mlp", "up_proj")], m, aw["n_grid"], gs)
        g_dn = search_scale(dn, [m.down_proj], [B("mlp", "down_proj")], m.down_proj, aw["n_grid"], gs)
        del ln1, mid, ln2, dn
        # ---- fold scales (function-preserving in full precision) ----
        s_qkv, s_mlp, s_dn = g_qkv[0], g_mlp[0], g_dn[0]
        layer.input_layernorm.weight.data = (layer.input_layernorm.weight.data.float() / s_qkv).half()
        for l in (a.q_proj, a.k_proj, a.v_proj):
            l.weight.data = (l.weight.data.float() * s_qkv[None, :]).half()
        layer.post_attention_layernorm.weight.data = (layer.post_attention_layernorm.weight.data.float() / s_mlp).half()
        for l in (m.gate_proj, m.up_proj):
            l.weight.data = (l.weight.data.float() * s_mlp[None, :]).half()
        m.up_proj.weight.data = (m.up_proj.weight.data.float() / s_dn[:, None]).half()
        m.down_proj.weight.data = (m.down_proj.weight.data.float() * s_dn[None, :]).half()
        # check: block output after rescaling but BEFORE rounding still equals the dense output (fp16 noise only)
        y = [call_layer(layer, x, kw) for x in X[:1]]
        fold_err[i] = dict(max_abs=(y[0].float() - Y[0].float()).abs().max().item(),
                           rel=((y[0].float() - Y[0].float()).norm() / Y[0].float().norm()).item())
        for sub, p, s in (("self_attn", "q_proj", s_qkv), ("self_attn", "k_proj", s_qkv), ("self_attn", "v_proj", s_qkv),
                          ("mlp", "gate_proj", s_mlp), ("mlp", "up_proj", s_mlp), ("mlp", "down_proj", s_dn)):
            col_scale[nm(sub, p)] = s.cpu()
        row_scale[nm("mlp", "up_proj")] = s_dn.cpu()
        ratios[i] = dict(qkv=g_qkv[1], mlp=g_mlp[1], down=g_dn[1])
        # ---- quantise every projection of the block with its own bit width (same quantizer as Q1) ----
        for sub, mod in (("self_attn", a), ("mlp", m)):
            for p in ({"self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"), "mlp": ("gate_proj", "up_proj", "down_proj")}[sub]):
                lin = getattr(mod, p)
                lin.weight.data = quant_dequant(lin.weight.data, B(sub, p), gs).half()
        log(f"[awq] block {i}: ratios {ratios[i]} fold_rel_err {fold_err[i]['rel']:.2e}")
    return dict(col_scale=col_scale, row_scale=row_scale, ratios=ratios, fold_err=fold_err, seconds=time.perf_counter() - t0)


@torch.no_grad()
def rtn_quantize_model(model, cfg, bits_map: dict):
    """Q1 / probes: plain round-to-nearest group-wise quantization, same quantizer, no scaling."""
    from ..modelio import eligible_linears
    t0 = time.perf_counter()
    for name, lin in eligible_linears(model, cfg):
        lin.weight.data = quant_dequant(lin.weight.data, bits_map[name], cfg["quant"]["group_size"]).half()
    return dict(col_scale={}, row_scale={}, seconds=time.perf_counter() - t0)
