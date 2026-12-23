"""
Evaluate saved PPO models with sampled actions instead of the most likely
action (T-26-0724 revision).

steady_train.py tests each model with deterministic=True. Because the route
is fixed at entry, the state of later stages is out of date when the job
gets there, and randomised rules do well in that setting. This script
re-tests the selected models on the same test replications with actions
sampled from the policy, to see whether deterministic testing handicaps them.

Usage (repository root):
    python revision_experiments/stochastic_eval.py --cells cn_j10c5d1_load085 --modes factorised flat
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

import numpy as np

import measure as M
import steady_train as S


def _one(args):
    path, cell, seed = args
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    model = PPO.load(path)
    torch.manual_seed(int(seed))              # after loading, which seeds torch itself
    fact = "_factorised_" in path
    cfg0 = S.load_cell(cell, "factorised" if fact else "flat")
    t = S.test_protocol(cell)
    cfg = M.with_window(cfg0, t["warmup"], t["window"], t["cooldown"], dt=60)
    conv = (lambda a: a) if fact else (lambda a: int(a))
    fac = lambda env: (None, lambda obs: conv(model.predict(obs, deterministic=False)[0]))
    w = M.run_once(cfg, fac, seed)["window"]
    return {"model": os.path.basename(os.path.dirname(path)), "seed": int(seed),
            "completion_fraction": w["completion_fraction"], "lead_time": w["lead_time"],
            "cost_per_unit": w["cost_per_unit"],
            "balanced_reward_per_480min": M.balanced_rate(w, cfg0["norm_constants"]),
            "total_cost_rate": M.total_cost_rate(w), "wip_drift": M.wip_drift(w)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", required=True)
    ap.add_argument("--modes", nargs="+", default=["factorised", "flat"])
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    jobs = []
    for cell in a.cells:
        seeds = [S.SEED_BLOCK[cell] + r for r in range(S.TEST["reps"])]
        for mode in a.modes:
            for d in sorted(glob.glob(os.path.join(S.OUT, "models", f"{cell}_PPO_{mode}_s*"))):
                jobs += [(os.path.join(d, "best_validation"), cell, s) for s in seeds]
    with Pool(a.procs) as pool:
        rows = pool.map(_one, jobs)
    with open(os.path.join(S.OUT, "stochastic_eval.json"), "w") as f:
        json.dump(rows, f)
    for name in sorted({r["model"] for r in rows}):
        g = [r for r in rows if r["model"] == name]
        print(f"{name:44s} sampled actions: lead time {np.mean([r['lead_time'] for r in g]):8.1f}  "
              f"total cost rate {np.mean([r['total_cost_rate'] for r in g]):7.2f}  "
              f"completion {np.mean([r['completion_fraction'] for r in g]):.3f}", flush=True)


if __name__ == "__main__":
    main()
