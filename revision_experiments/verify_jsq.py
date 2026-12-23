"""
Check C: state-dependent routing against a Markov chain (T-26-0724 revision).

Checks A and B (verify_queueing.py) use routing that ignores the state. This
check covers the part they leave out: the observation, the rule that reads
it, and the queue bookkeeping under state-dependent routing.

System: one stage, two identical machines with exponential service, Poisson
arrivals, join the shortest queue on the number of jobs at each machine, ties
to the first machine. The pair (n1, n2) is a continuous-time Markov chain.
Its stationary distribution is computed numerically on a truncated state
space and compared with the simulation.

Usage (repository root): python revision_experiments/verify_jsq.py
"""
import copy
import json
import os
from multiprocessing import Pool

import numpy as np
from scipy.sparse import lil_matrix, csc_matrix
from scipy.sparse.linalg import spsolve

import measure as M
from env import load_config

OUT = os.path.join(M.HERE, "verification_out")
MEAN_SERVICE, K = 10.0, 120                 # K: truncation of each queue
LOADS = [0.50, 0.70, 0.85]
PROTO = dict(warmup=5_000, window=50_000, cooldown=5_000)
EXPERIMENTS, REPS, SEED0 = 20, 10, 9_100_000


def chain(lam, mu, k=K):
    """Stationary results of the join-the-shortest-queue chain (ties to machine 1)."""
    n = (k + 1) ** 2
    idx = lambda a, b: a * (k + 1) + b
    q = lil_matrix((n, n))
    for a in range(k + 1):
        for b in range(k + 1):
            i = idx(a, b)
            if a <= b and a < k:
                q[i, idx(a + 1, b)] += lam
            elif a > b and b < k:
                q[i, idx(a, b + 1)] += lam
            if a > 0:
                q[i, idx(a - 1, b)] += mu
            if b > 0:
                q[i, idx(a, b - 1)] += mu
    q = q.tocsr()
    q.setdiag(q.diagonal() - np.asarray(q.sum(axis=1)).ravel())
    a_mat = lil_matrix(q.T)
    a_mat[0, :] = 1.0                       # normalisation replaces one balance equation
    rhs = np.zeros(n); rhs[0] = 1.0
    pi = spsolve(csc_matrix(a_mat), rhs).reshape(k + 1, k + 1)
    n1 = np.arange(k + 1)[:, None]; n2 = np.arange(k + 1)[None, :]
    wip = float((pi * (n1 + n2)).sum())
    return {"time_avg_wip": wip, "lead_time": wip / lam,
            "utilisation_1": float(pi[1:, :].sum()), "utilisation_2": float(pi[:, 1:].sum()),
            "queue_1": float((pi * np.maximum(n1 - 1, 0)).sum()), "queue_2": float((pi * np.maximum(n2 - 1, 0)).sum()),
            "tail_mass": float(pi[k, :].sum() + pi[:, k].sum())}


def config(load):
    cfg = copy.deepcopy(load_config(os.path.join(M.ROOT, "configs", "electronics_3stage.json")))
    cfg["stages"] = cfg["stages"][:1]
    for s in cfg["stages"][0]["servers"]:
        s["service_time"]["mean"] = MEAN_SERVICE
    cfg = M.exponential_services(cfg)
    lam = load * 2.0 / MEAN_SERVICE
    cfg["arrival"] = {"distribution": "exponential", "mean": 1.0 / lam}
    cfg["dedicated_arrival_rng"] = True
    cfg["max_queue"] = 1000.0               # no clipping of the observation in this check
    return M.with_window(cfg, PROTO["warmup"], PROTO["window"], PROTO["cooldown"], dt=60), lam


def one(args):
    load, seed = args
    cfg, lam = config(load)
    w = M.run_once(cfg, M.rule_factory("ShortestQueue", 0, stagewise=True), seed)["window"]
    return {"time_avg_wip": w["time_avg_wip"], "lead_time": w["lead_time"],
            "utilisation_1": w["utilisation"][0], "utilisation_2": w["utilisation"][1],
            "queue_1": w["time_avg_queue"][0], "queue_2": w["time_avg_queue"][1]}


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    with Pool(2) as pool:
        for li, load in enumerate(LOADS):
            lam = load * 2.0 / MEAN_SERVICE
            th = chain(lam, 1.0 / MEAN_SERVICE)
            sims = pool.map(one, [(load, SEED0 + 1000 * li + r) for r in range(EXPERIMENTS * REPS)])
            for key in ["time_avg_wip", "lead_time", "utilisation_1", "utilisation_2", "queue_1", "queue_2"]:
                x = np.array([s[key] for s in sims])
                pooled, half = x.mean(), 1.972 * x.std(ddof=1) / np.sqrt(len(x))
                cover = 0
                for e in range(EXPERIMENTS):
                    y = x[e * REPS:(e + 1) * REPS]
                    cover += abs(y.mean() - th[key]) <= 2.262 * y.std(ddof=1) / np.sqrt(REPS)
                rows.append({"load": load, "quantity": key, "theory": th[key], "pooled_estimate": float(pooled),
                             "pooled_ci_halfwidth": float(half), "rel_error_pct": float(100 * (pooled - th[key]) / th[key]),
                             "theory_in_pooled_ci": bool(abs(pooled - th[key]) <= half),
                             "experiment_ci_coverage": cover / EXPERIMENTS, "truncation_tail_mass": th["tail_mass"]})
                print(f"load {load:.2f} {key:14s} chain {th[key]:9.4f}  simulation {pooled:9.4f} +- {half:6.4f}  "
                      f"error {rows[-1]['rel_error_pct']:+6.2f}%  in interval {rows[-1]['theory_in_pooled_ci']}  "
                      f"coverage {cover / EXPERIMENTS:.2f}", flush=True)
    with open(os.path.join(OUT, "verification_jsq.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
