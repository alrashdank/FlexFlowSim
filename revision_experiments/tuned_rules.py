"""
Stronger rule baselines (T-26-0724 revision).

1. Shortest expected delay: at each stage, join the server where the job is
   expected to finish soonest, (n + 1) * m.
2. Tuned composite rule: at each stage, join the server minimising
       n * m + w_service * m + w_cost * c * m
   with (w_service, w_cost) >= 0 tuned per cell by simulation optimisation
   (CMA-ES) on the objective of the revision (measure.selection_score), which
   is also what the agents are trained on. Tuning uses its own replications;
   the tuned rule is then tested on the same replications as every other
   policy.

Usage (repository root):
    python revision_experiments/tuned_rules.py
    python revision_experiments/tuned_rules.py --cells bakery_2x2_load070 --procs 4
"""
import argparse
import json
import os
from multiprocessing import Pool

import cma
import numpy as np

import measure as M
import steady_train as S

CELLS = ["electronics_2x3x2_load085", "cn_j10c5c1_load085", "cn_j10c5d1_load085"]
TUNE = dict(warmup=3_000, window=8_000, cooldown=1_000, reps=4)   # tuning replications
TUNE_SEED0 = 8_000_000
POPSIZE, ITERATIONS, SIGMA0, X0 = 8, 12, 0.6, (1.0, 0.5)
if S.SMOKE:
    TUNE = dict(warmup=200, window=600, cooldown=100, reps=2)
    POPSIZE, ITERATIONS = 4, 2


def runs(cell, kind, weights, proto, seeds):
    proto = S.for_load(cell, proto)
    cfg = M.with_window(S.load_cell(cell), proto["warmup"], proto["window"], proto["cooldown"], dt=60)
    norm = cfg["norm_constants"]
    rows = []
    for s in seeds:
        def fac(env):
            pol = M.StageWiseRule(env, kind, weights=weights)
            return pol.reset, pol.predict
        w = M.run_once(cfg, fac, s)["window"]
        rows.append({"seed": int(s), "completion_fraction": w["completion_fraction"],
                     "throughput_rate": w["throughput_rate"], "lead_time": w["lead_time"],
                     "time_avg_wip": w["time_avg_wip"], "cost_rate": w["cost_rate"],
                     "cost_per_unit": w["cost_per_unit"],
                     "balanced_reward_per_480min": M.balanced_rate(w, norm),
                     "total_cost_rate": M.total_cost_rate(w), "wip_drift": M.wip_drift(w)})
    return rows


def _objective(args):
    cell, u = args
    weights = (float(u[0]) ** 2, float(u[1]) ** 2)        # squares keep both weights >= 0
    rows = runs(cell, "Composite", weights, TUNE, [TUNE_SEED0 + i for i in range(TUNE["reps"])])
    return -M.selection_score(rows)


def tune(cell, pool):
    es = cma.CMAEvolutionStrategy(list(X0), SIGMA0, {"popsize": POPSIZE, "seed": 2026, "verbose": -9})
    history = []
    for it in range(ITERATIONS):
        xs = es.ask()
        fs = pool.map(_objective, [(cell, x) for x in xs])
        es.tell(xs, fs)
        history.append({"iteration": it + 1, "best_score": -min(fs),
                        "best_weights": [float(v) ** 2 for v in xs[int(np.argmin(fs))]]})
    u = es.result.xbest
    return (float(u[0]) ** 2, float(u[1]) ** 2), -float(es.result.fbest), history


def show(cell, name, rows, extra=""):
    print(f"{cell:28s} {name:22s} lead time {np.mean([r['lead_time'] for r in rows]):7.1f}  "
          f"cost/unit {np.mean([r['cost_per_unit'] for r in rows]):6.1f}  "
          f"total cost rate {np.mean([r['total_cost_rate'] for r in rows]):7.2f}  "
          f"completion {np.mean([r['completion_fraction'] for r in rows]):.3f} {extra}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=CELLS)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(S.OUT, exist_ok=True)
    with Pool(a.procs) as pool:
        for cell in a.cells:
            test_seeds = [S.SEED_BLOCK[cell] + r for r in range(S.TEST["reps"])]
            sed = runs(cell, "ShortestExpectedDelay", None, S.TEST, test_seeds)
            show(cell, "ShortestExpectedDelay", sed)
            weights, tune_score, history = tune(cell, pool)
            comp = runs(cell, "Composite", weights, S.TEST, test_seeds)
            show(cell, "TunedComposite", comp, f"weights (service, cost) = ({weights[0]:.2f}, {weights[1]:.2f})")
            with open(os.path.join(S.OUT, f"rules_{cell}__extra.json"), "w") as f:
                json.dump({"ShortestExpectedDelay": sed, "TunedComposite": comp}, f)
            with open(os.path.join(S.OUT, f"tuning_{cell}.json"), "w") as f:
                p = S.for_load(cell, TUNE)
                lam = 1.0 / S.load_cell(cell)["arrival"]["mean"]
                json.dump({"weights_service_cost": weights, "tuning_score": tune_score,
                           "evaluations": POPSIZE * ITERATIONS, "replications_per_evaluation": TUNE["reps"],
                           "simulated_arrivals_for_tuning": POPSIZE * ITERATIONS * TUNE["reps"]
                           * (p["warmup"] + p["window"] + p["cooldown"]) * lam,
                           "history": history}, f, indent=1)


if __name__ == "__main__":
    main()
