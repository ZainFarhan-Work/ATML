"""Forward-KL distillation of the 0.5B student (LoRA) from the 1.5B teacher on teacher-generated (off-policy) or current-student-generated (on-policy) prefixes.

Per presentation (microbatch 1): prompt + response -> teacher distribution p_T(.|h) at every response position (no grad, FP16) and student distribution q_phi(.|h)
(FP16 backbone, FP32 adapters, FP16 autocast); loss = sum_h KL(p_T || q_phi) over the FULL vocabulary. Gradients are accumulated until >= 256 teacher-scored tokens, then
one optimizer step (loss normalised by the tokens of that update; unscale BEFORE clipping). The teacher's soft distribution is the target; the sampled token is never a label."""
from __future__ import annotations
import json, time
import torch
import torch.nn.functional as F
from common.utils import wpath, save_json, seed_everything
from ..data import prompt_ids, load_train_prompts, load_lm
from .lora import inject_lora, lora_state, n_trainable
from .pool import batch_generate, gen_kwargs


def sync():
    torch.cuda.synchronize()


def head_logits(model, ids, positions):
    h = model.model(input_ids=ids, use_cache=False).last_hidden_state
    return model.lm_head(h[0, positions]).float()


def run_training(cfg, tok, teacher, pool, method, seed, smoke=False):
    tc = cfg["train"]; name = f"{method}_s{seed}"
    out_dir = wpath("results", "task3", "train", name); out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "summary.json").exists():
        print(f"[train] {name} already done"); return
    seed_everything(seed)
    student = load_lm(cfg, "draft")
    params = inject_lora(student, tc["lora"], seed)
    n_params_total = sum(p.numel() for p in student.parameters())
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    math, short = load_train_prompts(cfg)
    cats = {"math": math, "short": short}
    ids_cache = {c: [prompt_ids(tok, p["text"]) for p in ps] for c, ps in cats.items()}
    g = torch.Generator().manual_seed(seed)
    perms = {c: torch.randperm(len(ps), generator=g).tolist() for c, ps in cats.items()}   # fixed seeded round-robin order within each category
    pool_idx = {}
    for r in (pool or []):
        pool_idx.setdefault((r["source_id"], r["sample_index"]), r)
    n_resp = tc["pool_responses_per_prompt"]
    quota, used, count = dict(tc["quota_tokens"]), {"math": 0, "short": 0}, {"math": 0, "short": 0}
    T = dict(teacher_scoring_s=0.0, student_rollout_s=0.0, student_fwd_bwd_s=0.0, optimizer_s=0.0)
    pres_f = open(out_dir / "presentations.jsonl", "w"); upd_f = open(out_dir / "updates.jsonl", "w")
    acc_tokens, acc_kl, acc_n = 0, 0.0, 0
    n_updates, n_skipped, scored_total = 0, 0, 0
    torch.cuda.reset_peak_memory_stats(); t_run = time.perf_counter()
    params_list = params

    def do_update(final=False):
        nonlocal acc_tokens, acc_kl, acc_n, n_updates, n_skipped
        if acc_tokens == 0:
            return
        sync(); t0 = time.perf_counter()
        scaler.unscale_(opt)
        for p in params_list:
            if p.grad is not None:
                p.grad.mul_(tc["update_tokens"] / acc_tokens)              # loss was divided by 256; renormalise to this update's token count
        gn = torch.nn.utils.clip_grad_norm_(params_list, tc["grad_clip"]).item()
        scale_before = scaler.get_scale()
        scaler.step(opt); scaler.update()
        skipped = scaler.get_scale() < scale_before
        opt.zero_grad(set_to_none=True); sync(); T["optimizer_s"] += time.perf_counter() - t0
        n_updates += 1; n_skipped += int(skipped)
        upd_f.write(json.dumps(dict(update=n_updates, tokens=acc_tokens, presentations=acc_n, loss_per_token=acc_kl / acc_tokens, grad_norm=gn, loss_scale=scale_before,
                                    skipped_overflow=bool(skipped), cum_scored_tokens=scored_total, lr=opt.param_groups[0]["lr"])) + "\n"); upd_f.flush()
        acc_tokens, acc_kl, acc_n = 0, 0.0, 0

    while any(used[c] < quota[c] for c in cats):
        open_c = [c for c in cats if used[c] < quota[c]]
        cat = min(open_c, key=lambda c: used[c] / quota[c])
        i = count[cat]; count[cat] += 1
        n = len(cats[cat]); pi = perms[cat][i % n]; occ = i // n
        pr, pids = cats[cat][pi], ids_cache[cat][pi]
        rec = dict(i=sum(count.values()), category=cat, source_id=pr["id"], occurrence=occ)
        if method == "off_policy":
            r = pool_idx[(pr["id"], occ % n_resp[cat])]
            resp, term = r["response"], r["termination"]; rec.update(pool_sample_index=occ % n_resp[cat], rollout_seed=r["rollout_seed"])
        else:
            rs = seed * 1_000_003 + sum(count.values())
            sync(); t0 = time.perf_counter()
            torch.manual_seed(rs); torch.cuda.manual_seed_all(rs)
            with torch.no_grad():
                y = student.generate(input_ids=torch.tensor([pids], device="cuda"), max_new_tokens=tc["caps"][cat], **gen_kwargs(cfg))[0, len(pids):].tolist()
            sync(); T["student_rollout_s"] += time.perf_counter() - t0
            resp, term = [], "length"
            for t in y:
                resp.append(t)
                if t in cfg["eos_ids"]:
                    term = "eos"; break
            rec.update(rollout_seed=rs)
        n_score = min(len(resp), quota[cat] - used[cat])
        truncated = n_score < len(resp)
        seq = torch.tensor([pids + resp[:n_score]], device="cuda")
        pos = torch.arange(len(pids) - 1, len(pids) + n_score - 1, device="cuda")
        sync(); t0 = time.perf_counter()
        with torch.no_grad():
            pt = head_logits(teacher, seq[:, :-1], pos).log_softmax(-1)
        sync(); T["teacher_scoring_s"] += time.perf_counter() - t0
        sync(); t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            sl = head_logits(student, seq[:, :-1], pos)
        lq = sl.float().log_softmax(-1)
        kl_sum = (pt.exp() * (pt - lq)).sum()
        scaler.scale(kl_sum / tc["update_tokens"]).backward()
        sync(); T["student_fwd_bwd_s"] += time.perf_counter() - t0
        used[cat] += n_score; scored_total += n_score
        acc_tokens += n_score; acc_kl += kl_sum.item(); acc_n += 1
        rec.update(response_tokens=resp[:n_score], n_response_tokens=len(resp), n_scored=n_score, truncated_by_quota=truncated, termination=term, kl_per_token=kl_sum.item() / n_score)
        pres_f.write(json.dumps(rec) + "\n")
        if acc_tokens >= tc["update_tokens"]:
            do_update()
    do_update(final=True)
    pres_f.close(); upd_f.close()
    total = time.perf_counter() - t_run
    ckpt = wpath("checkpoints", "task3", name); ckpt.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=lora_state(student), seed=seed, method=method, lora=tc["lora"]), ckpt / "adapter.pt")
    save_json(dict(name=name, method=method, seed=seed, scored_tokens=dict(used), updates=n_updates, skipped_overflow_updates=n_skipped, presentations=dict(count),
                   trainable_params=n_trainable(params), student_params_frozen_backbone=n_params_total, seconds=T, total_seconds=total,
                   peak_alloc_gb=torch.cuda.max_memory_allocated() / 2**30, note="student_rollout_s is 0 for off-policy; teacher pool generation cost is in teacher_pool_cost.json"),
              out_dir / "summary.json")
    print(f"[train] {name}: {n_updates} updates ({n_skipped} skipped), scored {used}, {total:.0f}s", flush=True)
    del student, opt
    torch.cuda.empty_cache()
