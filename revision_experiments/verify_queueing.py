"""
Verification of the simulator against queueing theory (T-26-0724 revision).

A. Jackson network. Exponential service at the published means, Poisson
   arrivals, one decision per arrival, static probabilistic routing with
   probabilities proportional to service rates. Each server is then an
   independent M/M/1 queue, so utilisation, queue length, WIP, lead time,
   throughput and cost rate have closed forms.
B. M/G/1 at stage 1. Published (truncated normal) service times with the
   same routing: stage-1 servers see Poisson arrivals, so their mean queue
   length follows the Pollaczek-Khinchine formula.
C. Conservation: arrivals = departures + jobs in the system, every run.
D. Reproducibility: the same seed gives identical statistics.

Usage (repository root): python revision_experiments/verify_queueing.py
"""
import json
import os
from multiprocessing import Pool

import numpy as np

import measure as M
from env import load_config

OUT = os.path.join(M.HERE, "verification_out")
BASE = os.path.join(M.ROOT, "configs", "electronics_3stage.json")
# Each check is repeated as N_EXP independent experiments of N_REP
# replications. Two things are reported per quantity: the pooled estimate
# over all replications against theory, and how often the 95% confidence
# interval of a single experiment contains the theoretical value.
N_EXP, N_REP = 20, 10
WARMUP, WINDOW, COOLDOWN = 20_000, 50_000, 5_000
LOADS = [0.50, 0.70, 0.85]
LOADS_PK = [0.70, 0.85]


def routing_probs(cfg):
    out = []
    for st in cfg["stages"]:
        r = np.array([1.0 / float(s["service_time"]["mean"]) for s in st["servers"]])
        out.append(r / r.sum())
    return out


def truncated_normal_moments(mu, sigma, lo):
    """E[S] and E[S^2] for S = max(N(mu, sigma), lo), by quadrature."""
    x = np.linspace(mu - 12 * sigma, mu + 12 * sigma, 400_001)
    pdf = np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    s = np.maximum(x, lo)
    return float(np.trapezoid(s * pdf, x)), float(np.trapezoid(s * s * pdf, x))


def jackson(cfg):
    """Closed-form steady state for exponential service."""
    lam = 1.0 / float(cfg["arrival"]["mean"])
    probs = routing_probs(cfg)
    util, lq, lead, cost = [], [], 0.0, 0.0
    for st, p in zip(cfg["stages"], probs):
        for s, pj in zip(st["servers"], p):
            m = float(s["service_time"]["mean"])
            rho = lam * pj * m
            util.append(rho); lq.append(rho * rho / (1 - rho))
            lead += pj * m / (1 - rho)
            cost += rho * float(s["processing_cost"]) + (1 - rho) * float(s.get("idle_cost", 1.0))
    cost += float(cfg["waiting_cost"]) * sum(lq)
    return {"throughput_rate": lam, "lead_time": lead, "time_avg_wip": lam * lead,
            "cost_rate": cost, "utilisation": util, "time_avg_queue": lq}


def pk_stage1(cfg):
    """Pollaczek-Khinchine mean queue length for the stage-1 servers."""
    lam = 1.0 / float(cfg["arrival"]["mean"])
    p = routing_probs(cfg)[0]
    out = []
    for s, pj in zip(cfg["stages"][0]["servers"], p):
        d = s["service_time"]
        es, es2 = truncated_normal_moments(float(d["mean"]), float(d["std"]), float(d.get("min", 0.1)))
        lj = lam * pj
        rho = lj * es
        out.append({"utilisation": rho, "time_avg_queue": lj * lj * es2 / (2 * (1 - rho))})
    return out


def _rep(args):
    # Simulation and routing seeds are distinct for every (check, load,
    # replication), so the checks at different loads are independent.
    cfg, seed = args
    info = M.run_once(cfg, M.rule_factory("ProportionalRandom", 7_000_000 + seed), seed)
    w = info["window"]
    w["conservation_ok"] = bool(abs(info["arrived"] - info["total_departed"] - info["wip"]) < 1e-9)
    return w


def compare(name, sims, theory, rows):
    """sims: one value per replication, ordered experiment by experiment."""
    x = np.asarray(sims, dtype=float)
    mean, hw = M.mean_ci(x)
    covered = 0
    for e in range(N_EXP):
        m, h = M.mean_ci(x[e * N_REP:(e + 1) * N_REP])
        covered += int(abs(m - theory) <= h)
    rows.append({"quantity": name, "theory": theory, "pooled_estimate": mean,
                 "pooled_ci_halfwidth": hw, "rel_error_pct": 100 * (mean - theory) / theory,
                 "theory_in_pooled_ci": bool(abs(mean - theory) <= hw),
                 "experiment_ci_coverage": covered / N_EXP})


def seeds(block):
    return [1_000_000 * block + 1_000 * e + r for e in range(N_EXP) for r in range(N_REP)]


def main():
    os.makedirs(OUT, exist_ok=True)
    base = load_config(BASE)
    names = [s.get("name", f"s{i}") for st in base["stages"] for i, s in enumerate(st["servers"])]
    report = {"protocol": {"experiments": N_EXP, "replications_per_experiment": N_REP,
                           "warmup": WARMUP, "window": WINDOW, "cooldown": COOLDOWN}}
    all_rows, conservation = [], []

    with Pool(2) as pool:
        # A. Jackson network
        for li, load in enumerate(LOADS):
            cfg = M.with_window(M.exponential_services(M.with_load(base, load)), WARMUP, WINDOW, COOLDOWN, dt=60)
            th = jackson(cfg)
            ws = pool.map(_rep, [(cfg, sd) for sd in seeds(li + 1)], chunksize=5)
            conservation += [w["conservation_ok"] for w in ws]
            rows = []
            for k in ["throughput_rate", "time_avg_wip", "lead_time", "cost_rate"]:
                compare(k, [w[k] for w in ws], th[k], rows)
            for j, nm in enumerate(names):
                compare(f"utilisation: {nm}", [w["utilisation"][j] for w in ws], th["utilisation"][j], rows)
                compare(f"mean queue: {nm}", [w["time_avg_queue"][j] for w in ws], th["time_avg_queue"][j], rows)
            for r in rows:
                r.update({"check": "A Jackson (exponential service)", "load": load})
            all_rows += rows
            print(f"A load {load}: largest |relative error| of the pooled estimates "
                  f"{max(abs(r['rel_error_pct']) for r in rows):.2f}%; theory inside the pooled 95% CI for "
                  f"{sum(r['theory_in_pooled_ci'] for r in rows)}/{len(rows)}; "
                  f"mean coverage of single-experiment CIs {np.mean([r['experiment_ci_coverage'] for r in rows]):.3f}", flush=True)

        # B. M/G/1 at stage 1 with the published service times
        for li, load in enumerate(LOADS_PK):
            cfg = M.with_window(M.with_load(base, load), 5_000, WINDOW, COOLDOWN, dt=60)
            th = pk_stage1(cfg)
            ws = pool.map(_rep, [(cfg, sd) for sd in seeds(li + 11)], chunksize=5)
            conservation += [w["conservation_ok"] for w in ws]
            rows = []
            for j in range(len(th)):
                compare(f"utilisation: {names[j]}", [w["utilisation"][j] for w in ws], th[j]["utilisation"], rows)
                compare(f"mean queue: {names[j]}", [w["time_avg_queue"][j] for w in ws], th[j]["time_avg_queue"], rows)
            for r in rows:
                r.update({"check": "B M/G/1 stage 1 (published service times)", "load": load})
            all_rows += rows
            print(f"B load {load}: largest |relative error| {max(abs(r['rel_error_pct']) for r in rows):.2f}%; "
                  f"theory inside the pooled 95% CI for {sum(r['theory_in_pooled_ci'] for r in rows)}/{len(rows)}; "
                  f"mean coverage {np.mean([r['experiment_ci_coverage'] for r in rows]):.3f}", flush=True)

    # C. conservation, D. reproducibility
    cfg = M.with_window(M.with_load(base, 0.85), 500, 5_000, 500, dt=60)
    a = _rep((cfg, 77)); b = _rep((cfg, 77)); c = _rep((cfg, 78))
    report["conservation_runs"] = len(conservation)
    report["conservation_all_ok"] = bool(all(conservation))
    report["same_seed_identical"] = bool(json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True))
    report["different_seed_differs"] = bool(json.dumps(a, sort_keys=True) != json.dumps(c, sort_keys=True))
    print(f"C conservation held in {sum(conservation)}/{len(conservation)} runs")
    print(f"D same seed identical: {report['same_seed_identical']}; different seed differs: {report['different_seed_differs']}")

    import pandas as pd
    df = pd.DataFrame(all_rows)
    df["kind"] = df.quantity.str.split(":").str[0]
    summ = df.groupby(["check", "kind"]).agg(n=("quantity", "size"),
                                              max_abs_rel_error_pct=("rel_error_pct", lambda v: float(np.abs(v).max())),
                                              mean_rel_error_pct=("rel_error_pct", "mean"),
                                              in_pooled_ci=("theory_in_pooled_ci", "sum"),
                                              experiment_ci_coverage=("experiment_ci_coverage", "mean")).reset_index()
    print(summ.round(3).to_string(index=False))
    report["rows"] = all_rows
    report["summary"] = summ.to_dict(orient="records")
    with open(os.path.join(OUT, "verification.json"), "w") as f:
        json.dump(report, f, indent=1)
    df[["check", "load", "quantity", "theory", "pooled_estimate", "pooled_ci_halfwidth", "rel_error_pct",
        "theory_in_pooled_ci", "experiment_ci_coverage"]].to_csv(os.path.join(OUT, "verification.csv"), index=False)
    summ.to_csv(os.path.join(OUT, "verification_summary.csv"), index=False)


if __name__ == "__main__":
    main()
