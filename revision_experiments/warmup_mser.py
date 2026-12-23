"""
Warm-up length by MSER-5 (White 1997) on the WIP series, T-26-0724 revision.

For each topology, load and routing rule: R replications from an empty
system, WIP sampled every minute, series averaged across replications,
batched in fives, and truncated at the point minimising the MSER statistic
(search restricted to the first half of the run).

Usage (repository root):
    python revision_experiments/warmup_mser.py
    python revision_experiments/warmup_mser.py --cells cn_j10c5d1_load070 --horizon 20000 --procs 4
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

import measure as M
from env import FlexFlowSimEnv, load_config

OUT = os.path.join(M.HERE, "verification_out")
REPS = 30
CASES = [  # (topology, config, load, horizon in minutes)
    ("electronics", "electronics_3stage.json", 0.70, 6_000),
    ("electronics", "electronics_3stage.json", 0.85, 8_000),
    ("electronics", "electronics_3stage.json", 0.95, 20_000),
    ("bakery", "bakery_bk50.json", 0.70, 6_000),
    ("bakery", "bakery_bk50.json", 0.85, 8_000),
    ("bakery", "bakery_bk50.json", 0.95, 20_000),
]
RULES = ["ShortestQueue", "ProportionalRandom"]


def wip_series(args):
    cfg, rule, seed = args
    env = FlexFlowSimEnv(config=cfg, decision_mode="interval")
    pol = M.make_rule(rule, env, 500_000 + seed)
    pol.reset()
    obs, info = env.reset(seed=seed)
    out = [info["wip"]]
    while True:
        obs, r, term, trunc, info = env.step(pol.predict(obs))
        out.append(info["wip"])
        if term or trunc:
            break
    return out


def mser5(y):
    """Truncation point (in observations) minimising the MSER-5 statistic."""
    y = np.asarray(y, dtype=float)
    k = len(y) // 5
    z = y[:k * 5].reshape(k, 5).mean(axis=1)
    best, best_d = np.inf, 0
    for d in range(k // 2):
        tail = z[d:]
        stat = tail.var() / len(tail)
        if stat < best:
            best, best_d = stat, d
    return best_d * 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", help="grid cells (configs/grid); without it, the six published cases")
    ap.add_argument("--horizon", type=int, default=20_000, help="run length in minutes for --cells")
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.cells:
        return grid(a.cells, a.horizon, a.reps, a.procs)
    res = []
    with Pool(a.procs) as pool:
        for topo, fname, load, horizon in CASES:
            cfg = M.with_load(load_config(os.path.join(M.ROOT, "configs", fname)), load)
            cfg["max_time"] = float(horizon); cfg["dt"] = 1.0
            for rule in RULES:
                series = pool.map(wip_series, [(cfg, rule, 300 + r) for r in range(a.reps)])
                n = min(len(s) for s in series)
                mean = np.mean([s[:n] for s in series], axis=0)
                d = mser5(mean)
                late = float(mean[n // 2:].mean())
                res.append({"topology": topo, "load": load, "rule": rule, "horizon_min": horizon,
                            "mser5_truncation_min": int(d), "mean_wip_second_half": late})
                print(f"{topo:11s} load {load:.2f} {rule:18s} MSER-5 truncation {d:6d} min; "
                      f"mean WIP in second half {late:6.2f}")
    with open(os.path.join(OUT, "warmup_mser.json"), "w") as f:
        json.dump(res, f, indent=1)


def grid(cells, horizon, reps, procs):
    """MSER-5 truncation points on grid cells. Results are merged into
    warmup_mser_grid.json, one entry per cell, rule and horizon. A point at
    the search limit (half the run) means the run was too short to settle
    the question: repeat with a longer horizon."""
    import steady_train as S
    path = os.path.join(S.OUT if S.SMOKE else OUT, "warmup_mser_grid.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    res = {}
    if os.path.exists(path):
        res = {(r["cell"], r["rule"], r["horizon_min"]): r for r in json.load(open(path))}
    with Pool(procs) as pool:
        for cell in cells:
            cfg = S.load_cell(cell)
            cfg["max_time"] = float(horizon); cfg["dt"] = 1.0
            for rule in RULES:
                series = pool.map(wip_series, [(cfg, rule, 300 + r) for r in range(reps)])
                n = min(len(s) for s in series)
                mean = np.mean([s[:n] for s in series], axis=0)
                d = int(mser5(mean))
                limit = (n // 5 // 2 - 1) * 5
                res[(cell, rule, horizon)] = {
                    "cell": cell, "rule": rule, "horizon_min": horizon, "replications": reps,
                    "mser5_truncation_min": d, "at_search_limit": bool(d >= limit),
                    "mean_wip_second_half": float(mean[n // 2:].mean())}
                print(f"{cell:28s} {rule:18s} horizon {horizon:6d}  MSER-5 truncation {d:6d} min"
                      f"{'  (at the search limit)' if d >= limit else ''}", flush=True)
    with open(path, "w") as f:
        json.dump(sorted(res.values(), key=lambda r: (r["cell"], r["rule"], r["horizon_min"])), f, indent=1)


if __name__ == "__main__":
    main()
