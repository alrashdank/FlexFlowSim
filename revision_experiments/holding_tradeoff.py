"""
Cost-delay trade-off of the rule family as the holding cost varies
(T-26-0724 revision; appendix table).

The objective is the operating cost per minute plus a holding cost h per
job in the system. The main experiments use h = 1. This script shows how the
best rule moves as h changes, on the instances where machines differ in
processing cost per job (bakery, electronics). On the instances derived from
Carlier and Neron the processing cost per job is the same on all machines of
a stage, so the objective orders policies by congestion for any h.

Rule: at each stage, join the machine with the smallest
    (n + 1) m  +  theta s m e  +  w c m
with n jobs at the machine, m its mean service time, c its processing cost
per minute, s the position of the stage along the line (0 to 1) and e
exponential noise. The last term is w times the processing cost of the job
on that machine; w = 0 gives the noisy expected-delay rule of noisy_sed.py.

The tuning replications are run once for a grid of (theta, w). Window
statistics do not depend on h, so the best pair for each h is read from the
same runs. The rule chosen for each h is then tested on the test
replications.

Usage (repository root):
    python revision_experiments/holding_tradeoff.py --cells electronics_2x3x2_load085
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

import gp_rules as G
import measure as M
import noisy_sed as N
import steady_train as S

H = [0.25, 1.0, 4.0]
W = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
THETAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]


def expression(theta, w):
    return f"add({N.expression(theta)}, mul(mul({float(w)}, c), m))"


def _tune(args):
    cell, theta, w = args
    rows = G.runs(cell, expression(theta, w), G.TUNE, [G.TUNE_SEED0 + i for i in range(G.TUNE["reps"])])
    return float(np.mean([r["cost_rate"] for r in rows])), float(np.mean([r["time_avg_wip"] for r in rows]))


def _test(args):
    cell, theta, w = args
    return G.runs(cell, expression(theta, w), S.test_protocol(cell),
                  [S.SEED_BLOCK[cell] + r for r in range(S.TEST["reps"])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=["electronics_2x3x2_load085"])
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(S.OUT, exist_ok=True)
    grid = [(t, w) for t in THETAS for w in W]
    with Pool(a.procs) as pool:
        for cell in a.cells:
            tuned = pool.map(_tune, [(cell, t, w) for t, w in grid])
            chosen = {h: grid[int(np.argmin([c + h * n for c, n in tuned]))] for h in H}
            tests = dict(zip(sorted(set(chosen.values())),
                             pool.map(_test, [(cell, t, w) for t, w in sorted(set(chosen.values()))])))
            out = {"cell": cell, "grid": grid, "tuning": tuned, "rows": []}
            print(f"{cell}: rule tuned for each holding cost h, tested on the test replications")
            print("     h   theta     w   operating cost per job   lead time (min)   total cost per minute at this h")
            for h in H:
                t, w = chosen[h]
                rows = tests[(t, w)]
                cpu = M.mean_ci([r["cost_per_unit"] for r in rows])
                lt = M.mean_ci([r["lead_time"] for r in rows])
                tot = M.mean_ci([r["cost_rate"] + h * r["time_avg_wip"] for r in rows])
                out["rows"].append({"h": h, "theta": t, "w": w, "cost_per_unit": cpu, "lead_time": lt,
                                    "total_cost_rate": tot, "test": rows})
                print(f"  {h:4.2f}  {t:6.2f}  {w:4.2f}   {cpu[0]:10.1f} +- {cpu[1]:4.1f}      "
                      f"{lt[0]:8.1f} +- {lt[1]:4.1f}      {tot[0]:8.2f} +- {tot[1]:.2f}", flush=True)
            with open(os.path.join(S.OUT, f"tradeoff_{cell}.json"), "w") as f:
                json.dump(out, f)


if __name__ == "__main__":
    main()
