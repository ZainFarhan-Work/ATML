"""Sampler correctness evidence.
    python -m task3_speculative.sampler.validate toy        # 100,000-sequence Markov chi-square test + negative control -> results/task3/sampler_toy.json
    python -m task3_speculative.sampler.validate real       # real-model checks: split prefill, rollback/cache-position, EOS, full-accept, one-token rounds
    python -m task3_speculative.sampler.validate consistency# target-only vs speculative statistics on real prompts
"""
from __future__ import annotations
import argparse, itertools, json, math
import numpy as np
import torch
from scipy import stats
from common.utils import load_config, wpath, save_json, seed_everything
from .adapters import ToyAdapter, HFAdapter
from .speculative import speculative_generate, target_only_generate, summarize_rounds


def toy_tables():
    """3-symbol order-1 Markov target and a clearly different draft; every joint probability of a length-3 sequence is >= ~1.5e-3."""
    Pt = torch.tensor([[0.60, 0.25, 0.15], [0.20, 0.50, 0.30], [0.35, 0.15, 0.50]])
    Pd = torch.tensor([[0.20, 0.30, 0.50], [0.45, 0.20, 0.35], [0.15, 0.55, 0.30]])
    return Pt.log(), Pd.log(), Pt


def exact_joint(Pt, start=0, n=3):
    out = {}
    for seq in itertools.product(range(3), repeat=n):
        p, prev = 1.0, start
        for s in seq:
            p *= Pt[prev, s].item(); prev = s
        out[seq] = p
    return out


def chi2_run(N, gamma, residual, seed=6304, n=3):
    Lt, Ld, Pt = toy_tables()
    tgt, drf = ToyAdapter(Lt), ToyAdapter(Ld)
    gen = torch.Generator().manual_seed(seed)
    counts = {s: 0 for s in itertools.product(range(3), repeat=n)}
    for _ in range(N):
        r = speculative_generate(tgt, drf, [0], gamma, n, set(), gen, residual=residual, ignore_eos=True)
        counts[tuple(r["tokens"])] += 1
    exp = exact_joint(Pt, 0, n)
    obs = np.array([counts[s] for s in counts]); e = np.array([exp[s] * N for s in counts])
    chi2 = float(((obs - e) ** 2 / e).sum()); df = len(obs) - 1
    return dict(N=N, gamma=gamma, residual=residual, chi2=chi2, df=df, p_value=float(stats.chi2.sf(chi2, df)), min_expected=float(e.min()),
                table=[dict(seq="".join(map(str, s)), observed=int(counts[s]), expected=float(exp[s] * N), exact_prob=exp[s], empirical_prob=counts[s] / N) for s in counts])


def toy(cfg):
    N = cfg["validate"]["toy_sequences"]; res = {}
    for gamma in (1, 2, 3):
        res[f"correct_gamma{gamma}"] = chi2_run(N, gamma, "positive")
        res[f"negative_control_gamma{gamma}"] = chi2_run(N, gamma, "p")
        c, n = res[f"correct_gamma{gamma}"], res[f"negative_control_gamma{gamma}"]
        print(f"gamma={gamma}: correct chi2={c['chi2']:.1f} p={c['p_value']:.3f} | residual->p control chi2={n['chi2']:.1f} p={n['p_value']:.2e} (min expected {c['min_expected']:.1f})", flush=True)
    res["alpha"] = cfg["validate"]["toy_alpha"]
    res["pass"] = all(res[f"correct_gamma{g}"]["p_value"] >= res["alpha"] and res[f"negative_control_gamma{g}"]["p_value"] < res["alpha"] for g in (1, 2, 3))
    save_json(res, wpath("results", "task3", "sampler_toy.json"))
    print("PASS" if res["pass"] else "FAIL")
    return res


def real(cfg, limit=3):
    from ..data import load_tok, load_lm, prompt_ids, load_eval_prompts
    tok = load_tok(cfg); tgt_m, drf_m = load_lm(cfg, "target"), load_lm(cfg, "draft")
    T, D = HFAdapter(tgt_m), HFAdapter(drf_m)
    prompts = load_eval_prompts(cfg); eos = set(cfg["eos_ids"]); out = dict(checks=[])
    gen = torch.Generator(device="cuda").manual_seed(6304)
    # (1) split-prefill equivalence: chunked feeding == one forward
    ids = prompt_ids(tok, prompts[0]["text"])
    with torch.no_grad():
        full = tgt_m(torch.tensor([ids]).cuda()).logits[0].float()
        T.reset([]); parts = [T.feed(ids[:20]), T.feed(ids[20:21]), T.feed(ids[21:])]
    out["split_prefill_max_abs_logit_diff"] = (torch.cat(parts) - full).abs().max().item()
    # (2) rollback / cache-position consistency: after every round both caches must equal a fresh forward on the committed sequence
    viol = []

    def dbg(target, draft, prompt, produced):
        s = list(prompt) + produced
        assert target.n == len(s) - 1 and draft.n == len(s) - 1, (target.n, draft.n, len(s))
        with torch.no_grad():
            fresh = tgt_m(torch.tensor([s]).cuda()).logits[0, -1].float()
            cached = target.feed(torch.tensor([s[-1]]).cuda())[-1]          # feed last -> next-token logits from the (rolled-back) cache
            target.crop(len(s) - 1)
            viol.append((fresh - cached).abs().max().item())
    for pr in prompts[:limit]:
        r = speculative_generate(T, D, prompt_ids(tok, pr["text"]), 4, 24, eos, gen, device="cuda", debug=dbg)
    out["rollback_cache_consistency_max_abs_logit_diff"] = max(viol)
    # (3) draft == target => every proposal accepted, every round is a full-accept round with a bonus token
    Tself = HFAdapter(tgt_m); r = speculative_generate(T, Tself, prompt_ids(tok, prompts[0]["text"]), 3, 20, eos, gen, device="cuda", ignore_eos=True)
    s = summarize_rounds(r["rounds"])
    out["self_draft"] = dict(accepted_over_proposed=s["accepted_over_proposed"], full_rounds=all(x["full_accept"] for x in r["rounds"][:-1]), n_tokens=len(r["tokens"]), rounds=s["rounds"])
    # (4) one-token rounds, final-token truncation, EOS handling (short answer ends with EOS before the cap)
    for g in (1, 2, 4):
        sh = [p for p in prompts if p["domain"].startswith("short")][0]
        r = speculative_generate(T, D, prompt_ids(tok, sh["text"]), g, 64, eos, gen, device="cuda")
        out["checks"].append(dict(gamma=g, finish=r["finish"], n_tokens=len(r["tokens"]), last_token_is_eos=r["tokens"][-1] in eos, text=tok.decode(r["tokens"])))
        r = speculative_generate(T, D, prompt_ids(tok, prompts[0]["text"]), g, 7, eos, gen, device="cuda", ignore_eos=True)
        out["checks"].append(dict(gamma=g, cap=7, n_tokens=len(r["tokens"]), truncation_exact=len(r["tokens"]) == 7))
    out["pass"] = (out["split_prefill_max_abs_logit_diff"] < 0.5 and out["rollback_cache_consistency_max_abs_logit_diff"] < 0.5 and out["self_draft"]["accepted_over_proposed"] > 0.999
                   and all(c.get("truncation_exact", True) for c in out["checks"]) and all(c.get("last_token_is_eos", True) for c in out["checks"]))
    save_json(out, wpath("results", "task3", "sampler_real.json")); print(json.dumps(out, indent=1)[:1500])
    return out


def consistency(cfg, n_prompts=24, n_samples=40, n_tokens=32):
    """Exact speculative sampling vs target-only sampling at matched prompts: mean per-token target NLL of the generated continuations (paired by prompt)
    and first-token frequencies. Under a correct sampler both are the same distribution => difference ~ 0 within sampling error."""
    from ..data import load_tok, load_lm, prompt_ids, load_eval_prompts
    tok = load_tok(cfg); tgt_m, drf_m = load_lm(cfg, "target"), load_lm(cfg, "draft")
    T, D = HFAdapter(tgt_m), HFAdapter(drf_m); eos = set(cfg["eos_ids"])
    prompts = load_eval_prompts(cfg); prompts = prompts[:n_prompts // 2] + prompts[60:60 + n_prompts // 2]
    gen = torch.Generator(device="cuda").manual_seed(6304)
    rows = []
    for pr in prompts:
        ids = prompt_ids(tok, pr["text"]); res = {}
        for kind in ("target", "spec"):
            nll = []
            for _ in range(n_samples):
                r = target_only_generate(T, ids, n_tokens, eos, gen, device="cuda", ignore_eos=True) if kind == "target" else \
                    speculative_generate(T, D, ids, 4, n_tokens, eos, gen, device="cuda", ignore_eos=True)
                seq = torch.tensor([ids + r["tokens"]]).cuda()
                with torch.no_grad():
                    lg = tgt_m(seq).logits[0, len(ids) - 1:-1].float().log_softmax(-1)
                nll.append(-lg.gather(-1, torch.tensor(r["tokens"]).cuda()[:, None]).mean().item())
            res[kind] = np.array(nll)
        rows.append(dict(prompt=pr["id"], target_nll=float(res["target"].mean()), spec_nll=float(res["spec"].mean()), se=float(np.sqrt(res["target"].var(ddof=1) / n_samples + res["spec"].var(ddof=1) / n_samples))))
        print(rows[-1], flush=True)
    d = np.array([r["spec_nll"] - r["target_nll"] for r in rows]); z = d / np.array([r["se"] for r in rows])
    out = dict(rows=rows, mean_diff=float(d.mean()), sem=float(d.std(ddof=1) / math.sqrt(len(d))), t_stat=float(stats.ttest_1samp(d, 0).statistic), p_value=float(stats.ttest_1samp(d, 0).pvalue),
               z_scores=z.tolist(), n_prompts=len(rows), n_samples=n_samples, n_tokens=n_tokens)
    save_json(out, wpath("results", "task3", "consistency_target_vs_spec.json")); print(out["mean_diff"], out["p_value"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["toy", "real", "consistency"]); ap.add_argument("--n", type=int)
    a = ap.parse_args(); cfg = load_config("task3"); seed_everything(cfg["seed"])
    if a.n:
        cfg["validate"]["toy_sequences"] = a.n
    {"toy": toy, "real": real, "consistency": consistency}[a.what](cfg)


if __name__ == "__main__":
    main()
