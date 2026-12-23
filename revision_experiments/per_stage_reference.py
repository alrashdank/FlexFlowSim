"""
Reference with current information (T-26-0724 revision).

In the benchmark problem the complete route is fixed when the job enters.
This script measures what that costs: the same shortest-queue (or shortest
expected delay) rule is applied when the job reaches each stage, on the
state at that moment. It is a reference, not a policy of the problem.

Usage (repository root):
    python revision_experiments/per_stage_reference.py
    python revision_experiments/per_stage_reference.py --cells bakery_2x2_load070 --procs 4

Results of the cells given are merged into per_stage_reference.json.
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

import measure as M
import steady_train as S

CELLS = ["electronics_2x3x2_load085", "cn_j10c5c1_load085", "cn_j10c5d1_load085"]


def _one(args):
    cell, kind = args
    cfg0 = S.load_cell(cell)
    t = S.test_protocol(cell)
    cfg = M.with_window(cfg0, t["warmup"], t["window"], t["cooldown"], dt=60)
    rows = []
    for r in range(S.TEST["reps"]):
        seed = S.SEED_BLOCK[cell] + r
        w = M.run_once(cfg, M.per_stage_factory(kind), seed)["window"]
        rows.append({"seed": int(seed), "completion_fraction": w["completion_fraction"],
                     "lead_time": w["lead_time"], "time_avg_wip": w["time_avg_wip"],
                     "cost_rate": w["cost_rate"], "cost_per_unit": w["cost_per_unit"],
                     "balanced_reward_per_480min": M.balanced_rate(w, cfg0["norm_constants"]),
                     "total_cost_rate": M.total_cost_rate(w), "wip_drift": M.wip_drift(w)})
    return f"{cell}|PerStage{kind}", rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=CELLS)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(S.OUT, exist_ok=True)
    path = os.path.join(S.OUT, "per_stage_reference.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    with Pool(a.procs) as pool:
        res = pool.map(_one, [(c, k) for c in a.cells for k in ["ShortestQueue", "ShortestExpectedDelay"]])
    for key, rows in res:
        out[key] = rows
        cell, name = key.split("|")
        print(f"{cell:28s} {name:30s} lead time {np.mean([x['lead_time'] for x in rows]):7.1f}  "
              f"total cost rate {np.mean([x['total_cost_rate'] for x in rows]):7.2f}", flush=True)
    with open(path, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
