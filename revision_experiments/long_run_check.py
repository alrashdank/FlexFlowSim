"""
Long-run stationarity check (T-26-0724 revision).

A completion fraction near one does not exclude slow growth of the queues,
and a learned policy can degrade late, in states it rarely met in training.
Each reported policy is therefore run on the test replications with a window
three times as long, split in three, and the work in process in the last
third is compared with the first third. Capacity-proportional random
routing, which is stationary by construction, is run on the same
replications as a control variate for the fluctuation of the arrivals
(measure.long_run_verdict). A policy is flagged for late growth when the
adjusted change is above 10% and its 95% interval lies above zero.

Usage (repository root):
    python revision_experiments/long_run_check.py --cells cn_j10c5d1_load085
    python revision_experiments/long_run_check.py --cells electronics_2x3x2_load085 --policies noisy:0.25 ShortestExpectedDelay
    python revision_experiments/long_run_check.py --cells cn_j10c5d1_load085 --report

Without --policies, every saved model of the cell is checked. --report
prints the table from the saved runs without simulating.
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

import measure as M
import policy_spec as P
import steady_train as S


def _one(args):
    cell, spec, seed = args
    cfg0 = S.load_cell(cell, P.action_mode(spec))
    return M.long_run(cfg0, S.test_protocol(cell), [seed], lambda s: P.factory(spec, s))[0]


def check(cell, specs, procs=2, reps=None):
    seeds = [S.SEED_BLOCK[cell] + r for r in range(reps or S.TEST["reps"])]
    with Pool(procs) as pool:
        rows = pool.map(_one, [(cell, sp, s) for sp in specs for s in seeds])
    return {sp: rows[i * len(seeds):(i + 1) * len(seeds)] for i, sp in enumerate(specs)}


def load(cell):
    path = os.path.join(S.OUT, f"long_run_{cell}.json")
    d = json.load(open(path)) if os.path.exists(path) else {}
    return {k: (v["rows"] if isinstance(v, dict) else v) for k, v in d.items()}


def show(cell, runs):
    ctrl = runs[M.LONG_REFERENCE]
    print(f"{cell}: work in process, last third against first third of a "
          f"{M.LONG_FACTOR * S.test_protocol(cell)['window']}-minute window; control {M.LONG_REFERENCE}")
    out = {}
    for sp, rows in runs.items():
        if len(rows) != len(ctrl):
            continue
        v = out[sp] = M.long_run_verdict(rows, ctrl)
        name = os.path.basename(os.path.dirname(sp)) if sp.startswith("model:") else sp
        print(f"  {name:46s} change {v['change']:+.3f}   adjusted {v['adjusted_change']:+.3f} +- {v['adjusted_hw']:.3f}   "
              f"largest ratio in a replication {v['largest_ratio']:.2f}   "
              f"{'LATE GROWTH' if v['late_growth'] else ''}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", required=True)
    ap.add_argument("--policies", nargs="+")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--reps", type=int)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore the saved runs of the cell and write a new file")
    a = ap.parse_args()
    for cell in a.cells:
        runs = {} if a.fresh else load(cell)
        if not a.report:
            specs = a.policies or ["model:" + os.path.join(d, "best_validation")
                                   for d in sorted(glob.glob(os.path.join(S.OUT, "models", f"{cell}_*")))]
            specs = [sp for sp in dict.fromkeys([M.LONG_REFERENCE] + specs)
                     if sp != M.LONG_REFERENCE or M.LONG_REFERENCE not in runs or a.reps]
            runs.update(check(cell, specs, a.procs, a.reps))
            with open(os.path.join(S.OUT, f"long_run_{cell}.json"), "w") as f:
                json.dump(runs, f)
        show(cell, runs)


if __name__ == "__main__":
    main()
