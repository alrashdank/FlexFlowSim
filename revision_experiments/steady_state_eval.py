"""
Steady-state evaluation with warm-up and cool-down (T-26-0724 revision).

Rules on both topologies at bottleneck loads 0.70, 0.85 and 0.95, and the
pilot agents on the electronics cell at 0.85. Statistics are collected on
the measurement window only; lead time is the mean over ALL jobs that
arrived in the window (the run continues through the cool-down so they can
finish). Arrival times come from a dedicated stream, so every policy faces
the same arrivals in a given replication.

Usage (repository root): python revision_experiments/steady_state_eval.py
"""
import glob
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

import measure as M
import baselines as B
from env import load_config

OUT = os.path.join(M.HERE, "verification_out")
PILOT = os.path.join(M.HERE, "pilot_out")
TOPOS = {"electronics": "electronics_3stage.json", "bakery": "bakery_bk50.json"}
LOADS = [0.70, 0.85, 0.95]
RULES = list(B.BASELINE_POLICIES) + ["ProportionalRandom"]
# Warm-up per load: at least twice the largest MSER-5 truncation point found
# by warmup_mser.py for that load (see verification_out/warmup_mser.json).
WARMUP = {0.70: 4_000, 0.85: 6_000, 0.95: 20_000}
WINDOW, COOLDOWN = 20_000, 3_000
REPS_RULE, REPS_AGENT = 10, 4
CELL_NORM = [3450.0, 47.0, 3450.0]   # norm constants of the pilot cell


def static_max_load(rule, cfg):
    """Largest server load implied by a state-independent rule (None if the
    rule depends on the state)."""
    lam = 1.0 / float(cfg["arrival"]["mean"])
    worst = 0.0
    for st in cfg["stages"]:
        means = np.array([float(s["service_time"]["mean"]) for s in st["servers"]])
        costs = np.array([float(s["processing_cost"]) for s in st["servers"]])
        n = len(means)
        if rule in ("Random", "RoundRobin"):
            frac = np.full(n, 1.0 / n)
        elif rule == "ProportionalRandom":
            frac = (1 / means) / (1 / means).sum()
        elif rule == "FastServerFirst":
            frac = np.eye(n)[0]
        elif rule == "SPT":
            frac = np.eye(n)[int(np.argmin(means))]
        elif rule == "LPT":
            frac = np.eye(n)[int(np.argmax(means))]
        elif rule == "CostMinimising":
            frac = np.eye(n)[int(np.argmin(costs))]
        else:
            return None
        worst = max(worst, float((lam * frac * means).max()))
    return worst


def agent_factory(algo, path):
    def f(env):
        import torch
        from stable_baselines3 import DQN, PPO
        torch.set_num_threads(1)
        model = {"PPO": PPO, "DQN": DQN}[algo].load(path)
        return None, (lambda obs: int(model.predict(obs, deterministic=True)[0]))
    return f


def _job(job):
    cfg, mode, kind, name, extra, seed = job
    fac = M.rule_factory(name, 3_000_000 + seed) if kind == "rule" else agent_factory(*extra)
    info = M.run_once(cfg, fac, seed, mode=mode)
    w = info["window"]
    return {k: w[k] for k in ["completion_fraction", "throughput_rate", "lead_time",
                              "time_avg_wip", "cost_rate", "cost_per_unit", "arrived"]}


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs, keys = [], []
    for ti, (topo, fname) in enumerate(TOPOS.items()):
        base = load_config(os.path.join(M.ROOT, "configs", fname))
        for li, load in enumerate(LOADS):
            cfg = M.with_window(M.with_load(base, load), WARMUP[load], WINDOW, COOLDOWN, dt=60)
            for rule in RULES:
                for r in range(REPS_RULE):
                    jobs.append((cfg, "arrival", "rule", rule, None, 10_000 * (ti * 3 + li + 1) + r))
                    keys.append((topo, load, "rule", rule, static_max_load(rule, cfg)))
    # pilot agents: electronics, load 0.85, in the decision mode they were trained in
    base = load_config(os.path.join(M.ROOT, "configs", "electronics_3stage.json"))
    groups = [("D", "PPO", "_n512", "arrival"), ("D", "PPO", "", "arrival"), ("D", "DQN", "", "arrival"),
              ("C", "PPO", "", "interval"), ("C", "DQN", "", "interval"),
              ("A", "PPO", "", "interval"), ("A", "DQN", "", "interval")]
    for arm, algo, suf, mode in groups:
        cfg = M.with_window(M.with_load(base, 0.85), WARMUP[0.85], WINDOW, COOLDOWN,
                            dt=60 if mode == "arrival" else 1)
        for seed in [42, 123, 256, 512, 1024]:
            path = os.path.join(PILOT, "models", f"{arm}_{algo}_s{seed}{suf}", "best_validation")
            for r in range(REPS_AGENT):
                # same replication seeds as the rules at electronics, load 0.85
                jobs.append((cfg, mode, "agent", f"{arm} {algo}{suf}", (algo, path), 10_000 * 2 + r))
                keys.append(("electronics", 0.85, "agent", f"arm {arm}, {algo}{suf.replace('_n', ', update every ')}", None))

    with Pool(2) as pool:
        res = pool.map(_job, jobs, chunksize=4)
    df = pd.DataFrame([{"topology": k[0], "load": k[1], "kind": k[2], "policy": k[3],
                        "static_max_server_load": k[4], **r} for k, r in zip(keys, res)])
    df.to_csv(os.path.join(OUT, "steady_state_raw.csv"), index=False)
    g = df.groupby(["topology", "load", "kind", "policy"], sort=False)
    out = g.agg(runs=("lead_time", "size"), static_max_server_load=("static_max_server_load", "first"),
                completion=("completion_fraction", "mean"), throughput_rate=("throughput_rate", "mean"),
                lead_time=("lead_time", "mean"), time_avg_wip=("time_avg_wip", "mean"),
                cost_rate=("cost_rate", "mean"), cost_per_unit=("cost_per_unit", "mean")).reset_index()
    out["stable"] = np.where(out.static_max_server_load.notna(), out.static_max_server_load < 1.0,
                             out.completion > 0.995)
    el = (out.topology == "electronics") & (out.load == 0.85)
    out.loc[el, "balanced_reward_per_480min"] = [
        M.balanced_rate({"cost_rate": c, "throughput_rate": t, "time_avg_wip": w}, CELL_NORM)
        for c, t, w in zip(out[el].cost_rate, out[el].throughput_rate, out[el].time_avg_wip)]
    out.to_csv(os.path.join(OUT, "steady_state_summary.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
