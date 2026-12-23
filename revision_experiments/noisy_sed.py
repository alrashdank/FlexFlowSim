"""
Shortest expected delay with noise that grows along the line (T-26-0724 revision).

At each stage the job joins the machine with the smallest

    (n + 1) * m  +  theta * s * m * e

n = jobs at the machine, m = its mean service time, s = relative position of
the stage (0 first, 1 last), e = unit exponential noise per machine and
decision. theta = 0 is shortest expected delay; a large theta approaches
capacity-proportional random routing at the later stages. The idea follows
from the route being fixed at entry: the state of the first stage is
current, the state of later stages is out of date when the job gets there,
and with out-of-date information some randomisation does better than always
joining the apparently best machine.

theta is the only parameter. It is chosen on the tuning replications (a grid
search) and the rule is then tested once on the test replications used for
every other policy.

Usage (repository root): python revision_experiments/noisy_sed.py
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

import gp_rules as G
import measure as M
import steady_train as S

CELLS = ["electronics_2x3x2_load085", "cn_j10c5c1_load085", "cn_j10c5d1_load085"]
THETAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]


def expression(theta):
    return f"add(mul(add(n, 1.0), m), mul(mul(mul({float(theta)}, s), m), e))"


def _tune(args):
    cell, theta = args
    rows = G.runs(cell, expression(theta), G.TUNE, [G.TUNE_SEED0 + i for i in range(G.TUNE["reps"])])
    return M.selection_score(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=CELLS)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(S.OUT, exist_ok=True)
    with Pool(a.procs) as pool:
        for cell in a.cells:
            scores = pool.map(_tune, [(cell, t) for t in THETAS])
            theta = THETAS[int(np.argmax(scores))]
            test = G.runs(cell, expression(theta), S.TEST, [S.SEED_BLOCK[cell] + r for r in range(S.TEST["reps"])])
            G.show(cell, "NoisyExpectedDelay", test, f"theta = {theta}")
            lam = 1.0 / S.load_cell(cell)["arrival"]["mean"]
            p = S.for_load(cell, G.TUNE)
            minutes = p["warmup"] + p["window"] + p["cooldown"]
            with open(os.path.join(S.OUT, f"rules_{cell}__noisy.json"), "w") as f:
                json.dump({"NoisyExpectedDelay": test}, f)
            with open(os.path.join(S.OUT, f"noisy_{cell}.json"), "w") as f:
                json.dump({"theta": theta, "grid": THETAS, "tuning_score": scores,
                           "tuning_replications": G.TUNE["reps"],
                           "simulated_arrivals_for_tuning": len(THETAS) * G.TUNE["reps"] * minutes * lam}, f, indent=1)


if __name__ == "__main__":
    main()
