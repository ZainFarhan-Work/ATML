"""Part B driver.
    python -m task2_attention.part_b_mqar.run verify
    python -m task2_attention.part_b_mqar.run train [--only dense_mixed_K16 ...] [--seeds 6304]
    python -m task2_attention.part_b_mqar.run b3_select           # dev-set selection of n_local (seed 6304 only)
    python -m task2_attention.part_b_mqar.run b3_final            # 3 seeds of the selected intervention; REQUIRES results/task2/part_b/b3_prediction.txt
    python -m task2_attention.part_b_mqar.run sweep               # forward-only inference sweep + theoretical costs
"""
from __future__ import annotations
import argparse, time
from common.utils import load_config, wpath, save_json, load_json, seed_everything
from . import data as D
from .train import run_one


def b3_candidate_name(n):
    return f"b3cand_hybrid{n}_mixed_K16"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verify", "train", "b3_select", "b3_final", "sweep"])
    ap.add_argument("--only", nargs="*"); ap.add_argument("--seeds", nargs="*", type=int)
    a = ap.parse_args()
    cfg = load_config("task2"); c = cfg["part_b"]
    seeds = a.seeds or c["seeds"]
    if a.cmd == "verify":
        print("MQAR generator + frozen test regeneration OK:", D.verify_generator())
    elif a.cmd == "train":
        D.verify_generator()
        for name, attn, K, regime in c["runs"]:
            if a.only and name not in a.only:
                continue
            for s in seeds:
                run_one(cfg, name, attn, K, regime, s)
    elif a.cmd == "b3_select":
        res = {}
        for n in c["b3"]["candidates"]:
            run_one(cfg, "hybrid", "hybrid", 16, "mixed", 6304, n_local=n, out_name=b3_candidate_name(n), final_test=False)
            r = load_json(wpath("results", "task2", "part_b", "runs", f"{b3_candidate_name(n)}_s6304.json"))
            res[n] = r["curve"][-1]["dev"]["K16_mixed"]["acc"]
        best = max(res, key=res.get)
        save_json(dict(dev_mixed_acc=res, selected_n_local=best, rule="max final dev mixed-regime accuracy at K=16, seed 6304 only; test sets untouched"),
                  wpath("results", "task2", "part_b", "b3_selection.json"))
        print("selected n_local =", best, res)
    elif a.cmd == "b3_final":
        pred = wpath("results", "task2", "part_b", "b3_prediction.txt")
        if not pred.exists() or not pred.read_text().strip():
            raise SystemExit(f"Write your prediction for the B3 intervention to {pred} BEFORE evaluating it (manual: 'State a prediction before evaluation').")
        sel = load_json(wpath("results", "task2", "part_b", "b3_selection.json"))["selected_n_local"]
        for s in seeds:
            run_one(cfg, c["b3"]["name"], "hybrid", 16, "mixed", s, n_local=sel)
    elif a.cmd == "sweep":
        from .sweep import main as sweep_main
        sweep_main(cfg)


if __name__ == "__main__":
    main()
