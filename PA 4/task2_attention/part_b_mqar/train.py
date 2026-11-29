"""Training + evaluation of one (attention, K, regime, seed) run under the fixed protocol."""
from __future__ import annotations
import time
import numpy as np
import torch
import torch.nn.functional as F
from common.utils import wpath, save_json, seed_everything
from . import data as D
from .model import MQARModel, n_params, spec_from_name, state_bytes
from .attn import keys_per_query

DEV = "cuda"


def lr_at(step, tc):
    if step < tc["warmup"]:
        return tc["peak_lr"] * (step + 1) / tc["warmup"]
    frac = (step - tc["warmup"]) / max(1, tc["updates"] - tc["warmup"])
    return tc["peak_lr"] * (1 - (1 - tc["final_lr_frac"]) * frac)


def to_dev(d, idx=None):
    g = (lambda a: a if idx is None else a[idx])
    return (torch.from_numpy(g(d["tokens"]).astype(np.int64)).to(DEV), torch.from_numpy(g(d["q_pos"]).astype(np.int64)).to(DEV),
            torch.from_numpy(g(d["ans"]).astype(np.int64)).to(DEV) - 128)


@torch.no_grad()
def evaluate_cell(model, d, bins, spec=None, bs=256):
    """Accuracy/loss over all supervised query positions of a cell; per-query distance bins kept."""
    model.eval()
    toks, qp, ans = to_dev(d)
    correct, losses = [], []
    for s in range(0, len(toks), bs):
        lg = model.query_logits(toks[s:s + bs], qp[s:s + bs], spec)
        losses.append(F.cross_entropy(lg.reshape(-1, 64).float(), ans[s:s + bs].reshape(-1), reduction="none"))
        correct.append((lg.argmax(-1) == ans[s:s + bs]).reshape(-1))
    corr = torch.cat(correct).cpu().numpy(); loss = torch.cat(losses).cpu().numpy()
    dist = d["dist"].reshape(-1)
    out = dict(acc=float(corr.mean()), loss=float(loss.mean()), n_queries=int(len(corr)), K=int(d["K"][0]),
               chance_label_space=1 / 64, chance_K=1 / int(d["K"][0]), acc_by_bin={}, n_by_bin={})
    for lo, hi in bins:
        m = (dist >= lo) & (dist < hi)
        out["acc_by_bin"][f"[{lo},{hi})"] = float(corr[m].mean()) if m.any() else None
        out["n_by_bin"][f"[{lo},{hi})"] = int(m.sum())
    model.train()
    return out


def eval_all(model, cfg, split, spec=None, Ks=(4, 8, 16)):
    c = cfg["part_b"]; n = c["eval_dev_per_cell"] if split == "development" else c["eval_test_per_cell"]
    res = {}
    for K in Ks:
        for regime in ("near", "far", "mixed"):
            d = D.cell(split, K, regime)
            res[f"K{K}_{regime}"] = evaluate_cell(model, {k: v[:n] for k, v in d.items()}, c["dist_bins"], spec)
    return res


def run_one(cfg, name, attn, K, regime, seed, n_local=None, out_name=None, final_test=True, quiet=False):
    c, tc = cfg["part_b"], cfg["part_b"]["train"]
    out_name = out_name or name
    f = wpath("results", "task2", "part_b", "runs", f"{out_name}_s{seed}.json")
    if f.exists():
        return None
    seed_everything(seed)
    spec = spec_from_name(attn, n_local)
    model = MQARModel(cfg, spec).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["peak_lr"], weight_decay=tc["weight_decay"])
    data = D.train_stream(K, regime, c["n_train_examples"])
    toks, qp, ans = to_dev(data)
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(len(toks), generator=g).to(DEV)  # seed controls batch order
    curve, train_loss, t_train = [], [], 0.0
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.perf_counter()
    for step in range(tc["updates"]):
        idx = perm[(step * tc["batch_size"]) % len(perm):][: tc["batch_size"]]
        for gr in opt.param_groups:
            gr["lr"] = lr_at(step, tc)
        lg = model.query_logits(toks[idx], qp[idx])
        loss = F.cross_entropy(lg.reshape(-1, 64).float(), ans[idx].reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
        opt.step()
        train_loss.append(loss.item() if step % 10 == 0 else None)
        if (step + 1) in tc["eval_at"]:
            torch.cuda.synchronize(); t_train += time.perf_counter() - t0
            ev = eval_all(model, cfg, "development", Ks=(K,))
            curve.append(dict(update=step + 1, train_loss=float(np.mean([x for x in train_loss[-50:] if x is not None])), grad_norm=float(gn), dev=ev))
            if not quiet:
                print(f"[{out_name} s{seed}] upd {step + 1} train_loss {curve[-1]['train_loss']:.3f} dev_mixed_acc {ev[f'K{K}_mixed']['acc']:.3f} near {ev[f'K{K}_near']['acc']:.3f} far {ev[f'K{K}_far']['acc']:.3f}", flush=True)
            torch.cuda.synchronize(); t0 = time.perf_counter()
    torch.cuda.synchronize(); t_train += time.perf_counter() - t0
    ckpt = wpath("checkpoints", "task2", f"{out_name}_s{seed}.pt"); ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=model.state_dict(), attn=attn, n_local=n_local, K=K, regime=regime, seed=seed), ckpt)
    res = dict(name=out_name, attn=attn, n_local=n_local, K=K, train_regime=regime, seed=seed, n_params=n_params(model), train_seconds=t_train,
               updates=tc["updates"], batch_size=tc["batch_size"], curve=curve, train_loss_every10=[x for x in train_loss if x is not None])
    if final_test:
        res["test"] = eval_all(model, cfg, "test")
        res["dev_final"] = eval_all(model, cfg, "development")
        # train-vs-test mask controls
        if attn == "dense":
            res["test_masked_window"] = eval_all(model, cfg, "test", spec="window")
        if attn == "window":
            res["test_dense_mask"] = eval_all(model, cfg, "test", spec="dense")
    sp = spec
    res["theory_T256"] = dict(
        mean_keys_per_query_per_head=float(keys_per_query(sp, 256, c["window"], c["dilation"], c["n_heads"]).mean()),
        state_bytes_per_layer_fp32=state_bytes(sp, cfg, 256, 4, 4, 4),
        attention_pairs_per_layer_per_sequence=float(keys_per_query(sp, 256, c["window"], c["dilation"], c["n_heads"]).sum()),
        note="linear heads: 0 key/value positions; constant state of (dk*dv+dk) values per head; dilated/window pairs counted from the explicit mask")
    save_json(res, f)
    return res
