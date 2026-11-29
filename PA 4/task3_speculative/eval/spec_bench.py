"""End-to-end exact speculative decoding vs ADJACENT target-only decoding, same sampler code path, same prompts, EOS-aware (64 new tokens).
Order of conditions is counterbalanced (cyclic Latin square over prompts x reps) and the within-pair order (target-only first / second) alternates.
Records one JSON line per run: results/task3/bench_<tag>/runs.jsonl  (resumable)."""
from __future__ import annotations
import json, time
import torch
from common.utils import wpath, env_record, save_json
from ..data import prompt_ids, load_eval_prompts, load_lm
from ..sampler.adapters import HFAdapter
from ..sampler.speculative import speculative_generate, target_only_generate, summarize_rounds
from ..distill.merge import merged_dir


def draft_registry(cfg, names):
    """names: 'orig' or a merged-checkpoint name. Returns {name: HFAdapter}."""
    out = {}
    for n in names:
        out[n] = HFAdapter(load_lm(cfg, "draft") if n == "orig" else load_lm(cfg, "draft", path=str(merged_dir(n))))
    return out


def run_bench(cfg, tok, target_model, drafts: dict, tag, limit_prompts=None, diag64=True, blocked=False):
    ev = cfg["eval"]; eos = set(cfg["eos_ids"])
    out_dir = wpath("results", "task3", f"bench_{tag}"); out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / "runs.jsonl"
    done = set()
    if f.exists():
        for l in open(f):
            r = json.loads(l); done.add((r["prompt_id"], r["rep"], r["mode"], r["kind"], r["draft"], r["gamma"]))
    prompts = load_eval_prompts(cfg)
    if limit_prompts:
        prompts = prompts[: limit_prompts // 2] + prompts[ev["n_math_test"]: ev["n_math_test"] + limit_prompts // 2]
    T = HFAdapter(target_model)
    conds = [(d, g) for d in drafts for g in ev["gammas"]]
    w_t = sum(p.numel() * 2 for p in target_model.parameters()) / 2**30
    save_json(dict(env=env_record(), target_weights_gb=w_t, draft_weights_gb={n: sum(p.numel() * 2 for p in a.model.parameters()) / 2**30 for n, a in drafts.items()},
                   conditions=conds, n_prompts=len(prompts), reps=ev["reps"], speed_max_new=ev["speed_max_new"]), out_dir / "setup.json")
    diag_ids = {p["id"] for p in prompts if p["domain"] == "math"}
    diag_ids = set(sorted(diag_ids)[: ev["diag64_n_math"]])
    ids_cache = {p["id"]: prompt_ids(tok, p["text"]) for p in prompts}
    # warm-up (kernel selection / allocator): not recorded
    wp = ids_cache[prompts[0]["id"]]
    for _ in range(2):
        g0 = torch.Generator(device="cuda").manual_seed(1)
        target_only_generate(T, wp, 8, eos, g0, device="cuda")
        for d in drafts.values():
            speculative_generate(T, d, wp, 2, 8, eos, g0, device="cuda")
    fh = open(f, "a")
    work = [("main", p, rep) for p in prompts for rep in range(ev["reps"])]
    if diag64:
        work += [("diag64", p, 0) for p in prompts if p["id"] in diag_ids]
    if blocked:  # local low-memory convenience: group by draft is not needed because all drafts are resident; keep order
        pass
    for wi, (mode, pr, rep) in enumerate(work):
        ids = ids_cache[pr["id"]]; cap = ev["speed_max_new"]; ignore = (mode == "diag64")
        shift = (prompts.index(pr) * ev["reps"] + rep) % len(conds)
        order = conds[shift:] + conds[:shift]
        for ci, (dn, gm) in enumerate(order):
            pair_first_target = (ci + wi) % 2 == 0
            seed = ev["rep_seed_base"] + 1000 * prompts.index(pr) + 10 * rep + (0 if not ignore else 5)
            kinds = ["target", "spec"] if pair_first_target else ["spec", "target"]
            for kind in kinds:
                key = (pr["id"], rep, mode, kind, "-" if kind == "target" else dn, 0 if kind == "target" else gm)
                if key in done:
                    continue
                gen = torch.Generator(device="cuda").manual_seed(seed)
                torch.cuda.synchronize(); base_mem = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                if kind == "target":
                    r = target_only_generate(T, ids, cap, eos, gen, ignore_eos=ignore, device="cuda"); st = {}
                else:
                    r = speculative_generate(T, drafts[dn], ids, gm, cap, eos, gen, ignore_eos=ignore, device="cuda"); st = summarize_rounds(r["rounds"])
                torch.cuda.synchronize(); wall = time.perf_counter() - t0
                rec = dict(prompt_id=pr["id"], domain=pr["domain"], rep=rep, mode=mode, kind=kind, draft="-" if kind == "target" else dn, gamma=0 if kind == "target" else gm,
                           pair_order="target_first" if pair_first_target else "spec_first", seed=seed, n_prompt_tokens=len(ids), n_tokens=len(r["tokens"]), finish=r["finish"],
                           wall_s=wall, prefill_s=r["times"]["prefill_s"], decode_s=r["times"]["total_decode_s"], times=r["times"],
                           tokens_per_s_e2e=len(r["tokens"]) / wall, tokens_per_s_decode=len(r["tokens"]) / r["times"]["total_decode_s"],
                           peak_extra_gb=(torch.cuda.max_memory_allocated() - base_mem) / 2**30, **st)
                if kind == "spec":
                    rec["draft_forward_passes"] = sum(x["g"] for x in r["rounds"]) + sum(1 for x in r["rounds"] if x["emitted"] == x["g"] + 1)
                    rec["round_stats"] = [[x["g"], x["accepted"], x["examined"], x["emitted"]] for x in r["rounds"]]
                fh.write(json.dumps(rec) + "\n")
        if (wi + 1) % 10 == 0:
            fh.flush(); print(f"[bench {tag}] {wi + 1}/{len(work)} work items", flush=True)
    fh.close()
