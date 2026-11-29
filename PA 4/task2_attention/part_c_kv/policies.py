"""Part C: cache construction for every compressed-cache policy, importance scoring, and decoding on edited caches.
Policies (all at the SAME case-specific serialised-byte budget = uniform INT4 channel-wise-K / token-wise-V reference):
  fp16            full FP16 reference
  sink_recent     FP16 eviction: first 8 sink tokens + the most recent tokens (largest legal count)
  qa_evict        FP16 eviction: 8 sink + 64 recent + highest question-attention positions (SnapKV-inspired, simplified), selected
                  INDEPENDENTLY per (layer, kv-head); same count everywhere; position indices (int16) are charged to the budget
  int4_token      INT4, K token-wise & V token-wise
  int4_channel    INT4, K channel-wise & V token-wise (KIVI-style reference defining the budget)
  hybrid          8 sink + 64 recent + question-aware extras in FP16 (+ incomplete low-bit residual), rest INT2 channel-K/token-V
Rotary: kept keys retain their ORIGINAL rotated positions; new tokens get their ORIGINAL absolute position_ids, while the
physical cache length (used for masking/cache_position) is the number of stored entries."""
from __future__ import annotations
import copy, time
import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
from . import cache_ops as C

METHODS = ["fp16", "sink_recent", "qa_evict", "int4_token", "int4_channel", "hybrid"]


def sync():
    torch.cuda.synchronize()


@torch.no_grad()
def feed(model, cache, ids, pos0, qstate=None, keep_all_logits=False):
    """Append `ids` [1,n] to the cache with logical positions pos0..pos0+n-1. Returns logits of the last token ([1,V] fp32) (or all)."""
    n = ids.shape[1]
    pos = torch.arange(pos0, pos0 + n, device=ids.device)[None]
    out = model(input_ids=ids, past_key_values=cache, position_ids=pos, use_cache=True, logits_to_keep=0 if keep_all_logits else 1)
    if qstate is not None:
        qstate.step(cache)
    return out.logits.float() if keep_all_logits else out.logits[:, -1].float()


@torch.no_grad()
def prefill(model, ids_ctx):
    cache = DynamicCache()
    model(input_ids=ids_ctx[None], past_key_values=cache, use_cache=True, logits_to_keep=1)
    return cache


@torch.no_grad()
def question_scores(model, cache, suffix_ids, n_ctx):
    """Attention of the question-suffix queries onto the context keys: masked FP32 softmax over [context keys ; causal suffix keys] using
    the query projections captured from the SDPA model's own forward and the already rotary-rotated cached keys.
    Returns list over layers of [Hkv, n_ctx] (mean over suffix queries, summed over the query heads of each kv group). Cache is restored."""
    cfg = model.config
    Hq, Hkv, dh = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads
    qs = {}
    hooks = [layer.self_attn.q_proj.register_forward_hook(lambda m, a, o, i=i: qs.__setitem__(i, o.detach())) for i, layer in enumerate(model.model.layers)]
    n = suffix_ids.shape[1]
    pos = torch.arange(n_ctx, n_ctx + n, device=suffix_ids.device)[None]
    try:
        model(input_ids=suffix_ids, past_key_values=cache, position_ids=pos, use_cache=True, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    cos, sin = model.model.rotary_emb(qs[0], pos)
    causal = torch.ones(n, n, dtype=torch.bool, device=suffix_ids.device).tril()
    out = []
    for i, layer in enumerate(model.model.layers):
        q = qs[i].view(1, n, Hq, dh).transpose(1, 2)
        q, _ = apply_rotary_pos_emb(q, q, cos, sin)
        k = cache.layers[i].keys[:, :, :n_ctx + n]
        k = k.repeat_interleave(Hq // Hkv, dim=1)
        s = (q.float() @ k.float().transpose(-1, -2)) / dh ** 0.5                     # [1,Hq,n,n_ctx+n]
        allow = torch.cat([torch.ones(n, n_ctx, dtype=torch.bool, device=s.device), causal], 1)
        w = torch.softmax(s.masked_fill(~allow, float("-inf")), -1)[..., :n_ctx]        # weight on context positions
        out.append(w[0].mean(1).reshape(Hkv, Hq // Hkv, n_ctx).sum(1))  # mean over suffix queries; sum over the query heads of a kv group
    cache.crop(n_ctx)
    return out


def _gather(t, idx):
    """t [1,H,L,dh], idx [H,n] -> [1,H,n,dh]"""
    return t.gather(2, idx[None, :, :, None].expand(1, -1, -1, t.shape[-1]))


def _topk_sorted(score, k, n_ctx, sink, recent):
    s = score.clone()
    s[:, :sink] = float("inf"); s[:, n_ctx - recent:] = float("inf")
    return s.topk(k, dim=-1).indices.sort(-1).values  # [H,k] ascending positions


@torch.no_grad()
def compress(method, full_cache, scores, n_ctx, geom, cfg_c, budget):
    """Returns (cache, qstate or None, info). full_cache is NOT modified (a copy is edited)."""
    cache = copy.deepcopy(full_cache)
    g, sink, recent, ib = geom, cfg_c["sink"], cfg_c["recent"], cfg_c["index_bytes"]
    info = dict(method=method, n_ctx=n_ctx, m16_bytes=g.m16(n_ctx), budget_bytes=budget, retained=None)
    qstate = None
    if method == "fp16":
        info.update(bytes=g.m16(n_ctx), n_fp16=n_ctx)
    elif method == "sink_recent":
        n = C.max_keep(g, budget, 0, n_ctx)
        idx = torch.cat([torch.arange(sink), torch.arange(n_ctx - (n - sink), n_ctx)]).cuda()
        idx = idx[None].expand(g.hkv, -1)
        for i, (k, v) in enumerate(C.layers_kv(cache)):
            C.set_layer(cache, i, _gather(k, idx).contiguous(), _gather(v, idx).contiguous())
        info.update(bytes=C.evict_bytes(g, n, 0), n_fp16=n, retained=[idx] * g.nl)
    elif method == "qa_evict":
        n = C.max_keep(g, budget, ib, n_ctx)
        ret = []
        for i, (k, v) in enumerate(C.layers_kv(cache)):
            idx = _topk_sorted(scores[i], n, n_ctx, sink, recent)
            C.set_layer(cache, i, _gather(k, idx).contiguous(), _gather(v, idx).contiguous()); ret.append(idx)
        info.update(bytes=C.evict_bytes(g, n, ib), n_fp16=n, retained=ret)
    elif method in ("int4_token", "int4_channel"):
        qstate = C.QuantState("token" if method == "int4_token" else "channel", cfg_c["int4_bits"])
        qstate.step(cache)
        info.update(bytes=C.mb(g, n_ctx, cfg_c["int4_bits"]), n_fp16=n_ctx % C.G, **qstate.rel_errors())
    elif method == "hybrid":
        prot = sink + recent
        n_extra = C.choose_n_extra(g, n_ctx, budget, prot, cfg_c["low_bits"], ib)
        by, det = C.hybrid_bytes(g, n_ctx, n_extra, prot, cfg_c["low_bits"], ib)
        ret = []; errs = dict(k_num=0.0, k_den=0.0, v_num=0.0, v_den=0.0)
        for i, (k, v) in enumerate(C.layers_kv(cache)):
            fp_idx = _topk_sorted(scores[i], prot + n_extra, n_ctx, sink, recent)
            mask = torch.zeros(g.hkv, n_ctx, dtype=torch.bool, device=k.device); mask.scatter_(1, fp_idx, True)
            lp = torch.stack([(~mask[h]).nonzero().flatten() for h in range(g.hkv)])          # [H, n_lp] ascending
            nq = det["n_groups"] * C.G
            qidx = lp[:, :nq]
            if nq:
                kq, vq = _gather(k, qidx), _gather(v, qidx)
                kh, vh = C.fq_channelwise(kq, cfg_c["low_bits"]), C.fq_tokenwise(vq, cfg_c["low_bits"])
                errs["k_num"] += (kh.float() - kq.float()).pow(2).sum().item(); errs["k_den"] += kq.float().pow(2).sum().item()
                errs["v_num"] += (vh.float() - vq.float()).pow(2).sum().item(); errs["v_den"] += vq.float().pow(2).sum().item()
                k.scatter_(2, qidx[None, :, :, None].expand(1, -1, -1, k.shape[-1]), kh)
                v.scatter_(2, qidx[None, :, :, None].expand(1, -1, -1, v.shape[-1]), vh)
            fp_all = mask.clone(); fp_all.scatter_(1, lp[:, nq:], True)
            ret.append(fp_all)
        info.update(bytes=by, n_extra=n_extra, n_fp16=det["n_fp"], n_groups=det["n_groups"], n_int2_positions=det["n_lp_quantized"],
                    k_rel_l2=(errs["k_num"] / max(errs["k_den"], 1e-30)) ** .5, v_rel_l2=(errs["v_num"] / max(errs["v_den"], 1e-30)) ** .5, retained=ret, retained_is_mask=True)
    assert info["bytes"] <= budget or method == "fp16", (method, info["bytes"], budget)
    info["frac_of_fp16"] = info["bytes"] / info["m16_bytes"]
    info["allocated_cache_bytes"] = C.cache_nbytes(cache)
    return cache, qstate, info


def evidence_retained(info, evidence_tokens, n_ctx):
    """Fraction of gold-evidence tokens held in FP16 (eviction: retained; hybrid: FP16 set), averaged over (layer, kv-head)."""
    if info["retained"] is None:
        return None
    ev = torch.tensor(evidence_tokens, device="cuda")
    fr, full = [], []
    for r in info["retained"]:
        if info.get("retained_is_mask"):
            hit = r[:, ev].float().mean(1)
        else:
            hit = torch.stack([torch.isin(ev, r[h]).float().mean() for h in range(r.shape[0])])
        fr.append(hit); full.append((hit == 1).float())
    fr = torch.cat(fr); full = torch.cat(full)
    return dict(mean_fraction=fr.mean().item(), frac_heads_with_all_evidence=full.mean().item())


@torch.no_grad()
def generate(model, tok, cache, qstate, suffix_ids, n_ctx, max_new):
    """Greedy decoding from an (edited) cache. Returns text, token ids, post-prefill logits, timings."""
    t = {}
    sync(); t0 = time.perf_counter()
    logits = feed(model, cache, suffix_ids[None] if suffix_ids.dim() == 1 else suffix_ids, n_ctx, qstate)
    sync(); t["suffix_prefill_s"] = time.perf_counter() - t0
    post = logits[0]
    pos = n_ctx + suffix_ids.numel()
    out = []
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    sync(); t0 = time.perf_counter()
    for _ in range(max_new):
        nxt = logits.argmax(-1)
        if nxt.item() in eos:
            break
        out.append(nxt.item())
        logits = feed(model, cache, nxt[None], pos, qstate); pos += 1
    sync(); t["decode_s"] = time.perf_counter() - t0; t["n_generated"] = len(out)
    return tok.decode(out), out, post, t


@torch.no_grad()
def teacher_forced(model, cache, qstate, suffix_ids, gold_ids, n_ctx):
    """Feed the question suffix, then the gold answer tokens one at a time. Returns logits [n_gold, V] predicting each gold token."""
    logits = [feed(model, cache, suffix_ids[None], n_ctx, qstate)[0]]
    pos = n_ctx + suffix_ids.numel()
    for j in range(len(gold_ids) - 1):
        logits.append(feed(model, cache, gold_ids[j:j + 1][None], pos, qstate)[0]); pos += 1
    return torch.stack(logits)


def kl(p_logits, q_logits):
    """KL(P || Q) per row, FP32."""
    lp, lq = F.log_softmax(p_logits.float(), -1), F.log_softmax(q_logits.float(), -1)
    return (lp.exp() * (lp - lq)).sum(-1)
