"""
Direct check of the warm-up length (T-26-0724 revision).

MSER-5 truncation points vary with the run length and with the rule. This
script tests the warm-up of the test protocol directly: it runs a rule with
the standard warm-up and with longer ones on the same seeds and reports the
paired difference in total cost per minute. A warm-up that is long enough
gives differences that cannot be told from zero.

Usage (repository root):
    python revision_experiments/warmup_sensitivity.py --cell bakery_2x2_load085 --reps 400 --procs 4
Writes steady_out/warmup_sensitivity_<cell>.json. Seeds start at 9,000,000
and are not used anywhere else.
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
from scipy import stats

import measure as M
import policy_spec as P
import steady_train as S

SEED0 = 9_000_000


def _one(args):
    cell, spec, warmup, seed = args
    cfg0 = S.load_cell(cell, P.action_mode(spec))
    t = S.test_protocol(cell)
    cfg = M.with_window(cfg0, warmup, t["window"], t["cooldown"], dt=60)
    w = M.run_once(cfg, P.factory(spec, seed), seed)["window"]
    return {"policy": spec, "warmup": warmup, "seed": seed,
            "total_cost_rate": M.total_cost_rate(w), "completion_fraction": w["completion_fraction"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="bakery_2x2_load085")
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--factors", nargs="+", type=float, default=[2.0, 4.0],
                    help="longer warm-ups, as multiples of the standard one")
    ap.add_argument("--policies", nargs="+", default=["ProportionalRandom", "ShortestQueue"])
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    base = S.test_protocol(a.cell)["warmup"]
    warmups = [base] + [int(round(base * f)) for f in a.factors]
    seeds = [SEED0 + i for i in range(a.reps)]
    jobs = [(a.cell, p, w, s) for p in a.policies for w in warmups for s in seeds]
    with Pool(a.procs) as pool:
        rows = pool.map(_one, jobs, chunksize=8)
    summary = []
    for p in a.policies:
        v = {w: np.array([r["total_cost_rate"] for r in rows if r["policy"] == p and r["warmup"] == w]) for w in warmups}
        for w in warmups[1:]:
            d = v[base] - v[w]
            hw = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
            summary.append({"policy": p, "standard_warmup": base, "longer_warmup": w, "replications": len(d),
                            "cost_standard": float(v[base].mean()), "cost_longer": float(v[w].mean()),
                            "difference": float(d.mean()), "difference_hw": hw,
                            "difference_percent": float(100 * d.mean() / v[w].mean()),
                            "difference_hw_percent": float(100 * hw / v[w].mean())})
            print(f"{a.cell} {p:20s} warm-up {base:,} minus {w:,}: {d.mean():+.3f} ± {hw:.3f} "
                  f"({summary[-1]['difference_percent']:+.2f}% ± {summary[-1]['difference_hw_percent']:.2f}%)")
    with open(os.path.join(S.OUT, f"warmup_sensitivity_{a.cell}.json"), "w") as f:
        json.dump({"cell": a.cell, "summary": summary, "rows": rows}, f)


if __name__ == "__main__":
    main()
