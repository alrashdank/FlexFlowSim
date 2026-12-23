"""
Test the selected PPO models with the most likely action (T-26-0724 revision).

In the grid, PPO actions are sampled from the learned policy in validation
and in test. This script repeats the test of every selected PPO model of
the main runs with deterministic=True, on the same test replications, so
that the two ways of acting can be compared model by model. The sampled
results are read from the training logs (run_*.json); nothing is retrained.

Usage (repository root):
    python revision_experiments/greedy_eval.py --procs 4
    python revision_experiments/greedy_eval.py --cells cn_j10c5d1_load085 --procs 4
Writes steady_out/greedy_eval.json and steady_out/tables/greedy.csv.
"""
import argparse
import csv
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
    fact = "_factorised_" in path
    cfg0 = S.load_cell(cell, "factorised" if fact else "flat")
    t = S.test_protocol(cell)
    cfg = M.with_window(cfg0, t["warmup"], t["window"], t["cooldown"], dt=60)
    conv = (lambda a: a) if fact else (lambda a: int(a))
    fac = lambda env: (None, lambda obs: conv(model.predict(obs, deterministic=True)[0]))
    w = M.run_once(cfg, fac, seed)["window"]
    return {"model": os.path.basename(os.path.dirname(path)), "cell": cell, "seed": int(seed),
            "completion_fraction": w["completion_fraction"], "lead_time": w["lead_time"],
            "total_cost_rate": M.total_cost_rate(w)}


def _cost(x):
    """Total cost per minute of a test row (older logs store its two parts)."""
    if "total_cost_rate" in x:
        return x["total_cost_rate"]
    if "cost_rate" in x and "time_avg_wip" in x:
        return x["cost_rate"] + M.HOLDING_COST * x["time_avg_wip"]
    return float("nan")


def table(rows):
    """One line per model: most likely action against sampled actions."""
    by = {}
    for r in rows:
        by.setdefault(r["model"], []).append(r)
    out = []
    for name, rr in sorted(by.items()):
        log = os.path.join(S.OUT, f"run_{name}.json")
        sampled = json.load(open(log))["test"]["best_validation"] if os.path.exists(log) else []
        s = {x["seed"]: x for x in sampled}
        g = {x["seed"]: x for x in rr}
        common = sorted(set(s) & set(g))
        row = {"cell": rr[0]["cell"], "model": name, "replications": len(rr),
               "greedy_total_cost_rate": round(float(np.mean([x["total_cost_rate"] for x in rr])), 3),
               "greedy_completion": round(float(np.mean([x["completion_fraction"] for x in rr])), 4),
               "greedy_lowest_completion": round(float(min(x["completion_fraction"] for x in rr)), 4),
               "greedy_stable": bool(np.mean([x["completion_fraction"] for x in rr]) >= S.STABLE),
               "sampled_total_cost_rate": "", "sampled_completion": "", "greedy_minus_sampled": ""}
        if common:
            row["sampled_total_cost_rate"] = round(float(np.mean([_cost(s[k]) for k in common])), 3)
            row["sampled_completion"] = round(float(np.mean([s[k]["completion_fraction"] for k in common])), 4)
            row["greedy_minus_sampled"] = round(float(np.mean([g[k]["total_cost_rate"] - _cost(s[k]) for k in common])), 3)
        out.append(row)
    os.makedirs(os.path.join(S.OUT, "tables"), exist_ok=True)
    with open(os.path.join(S.OUT, "tables", "greedy.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=None, help="default: every cell that has PPO models")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="first N models only (for a quick test)")
    a = ap.parse_args()
    dirs = sorted(d for d in glob.glob(os.path.join(S.OUT, "models", "*_PPO_*_s*"))
                  if "__" not in os.path.basename(d))          # main runs only, no variants
    if a.cells:
        dirs = [d for d in dirs if any(os.path.basename(d).startswith(c + "_PPO_") for c in a.cells)]
    if a.limit:
        dirs = dirs[:a.limit]
    jobs = []
    for d in dirs:
        cell = os.path.basename(d).split("_PPO_")[0]
        jobs += [(os.path.join(d, "best_validation"), cell, S.SEED_BLOCK[cell] + r) for r in range(S.TEST["reps"])]
    print(f"{len(dirs)} models, {len(jobs)} runs")
    with Pool(a.procs) as pool:
        rows = pool.map(_one, jobs, chunksize=2)
    with open(os.path.join(S.OUT, "greedy_eval.json"), "w") as f:
        json.dump(rows, f)
    out = table(rows)
    n = sum(not r["greedy_stable"] for r in out)
    print(f"models unstable with the most likely action: {n} of {len(out)}")
    for r in out:
        print(f"  {r['model']:48s} greedy {r['greedy_total_cost_rate']:8.2f} (completion {r['greedy_completion']:.3f})"
              f"  sampled {r['sampled_total_cost_rate']}")


if __name__ == "__main__":
    main()
