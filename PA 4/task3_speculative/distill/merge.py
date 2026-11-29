"""Merge each trained LoRA adapter into a FRESH FP16 0.5B backbone; verify merged-vs-unmerged logits; keep one merged checkpoint per (method, seed)."""
from __future__ import annotations
import time
import torch
from common.utils import wpath, save_json
from ..data import load_lm, prompt_ids, load_eval_prompts
from .lora import inject_lora, merge_into


def merged_dir(name):
    return wpath("checkpoints", "task3", "merged", name)


def load_unmerged(cfg, state, seed):
    m = load_lm(cfg, "draft"); inject_lora(m, cfg["train"]["lora"], seed)
    for i, l in enumerate(m.model.layers):
        for n in cfg["train"]["lora"]["targets"]:
            mod = getattr(l.self_attn, n); A, B = state[f"{i}.{n}"]; mod.A.data = A.to("cuda"); mod.B.data = B.to("cuda")
    return m


@torch.no_grad()
def merge_and_verify(cfg, tok, name, n_check=8):
    f = wpath("results", "task3", "merge", f"{name}.json")
    if f.exists():
        return
    ck = torch.load(wpath("checkpoints", "task3", name, "adapter.pt"))
    scale = cfg["train"]["lora"]["alpha"] / cfg["train"]["lora"]["r"]
    torch.cuda.synchronize(); t0 = time.perf_counter()
    base = load_lm(cfg, "draft"); merge_into(base, ck["state"], scale); torch.cuda.synchronize(); t_merge = time.perf_counter() - t0
    d = merged_dir(name); d.mkdir(parents=True, exist_ok=True)
    t1 = time.perf_counter(); base.save_pretrained(d, safe_serialization=True); t_save = time.perf_counter() - t1
    un = load_unmerged(cfg, ck["state"], ck["seed"])
    prompts = load_eval_prompts(cfg); prompts = prompts[: n_check // 2] + prompts[-n_check // 2:]
    mx, kls, agree = 0.0, [], []
    for p in prompts:
        x = torch.tensor([prompt_ids(tok, p["text"])], device="cuda")
        a, b = base(x).logits[0].float(), un(x).logits[0].float()
        mx = max(mx, (a - b).abs().max().item())
        la, lb = a.log_softmax(-1), b.log_softmax(-1); kls.append((lb.exp() * (lb - la)).sum(-1).mean().item()); agree.append((a.argmax(-1) == b.argmax(-1)).float().mean().item())
    save_json(dict(name=name, merge_seconds=t_merge, save_seconds=t_save, max_abs_logit_diff=mx, mean_kl_unmerged_to_merged=sum(kls) / len(kls), mean_argmax_agreement=sum(agree) / len(agree),
                   n_prompts=len(prompts), merged_path=str(d), note="merge in FP32, stored FP16 (rounding is the only source of difference)"), f)
    del base, un
    torch.cuda.empty_cache()
