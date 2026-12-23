"""
Published baseline rules on the grid cells, with their stability status
(T-26-0724 revision).

Round robin, uniform random and the four fixed-route rules of the published
version are run on the test replications of a cell. For a rule that ignores
the state, the largest machine load implied by its routing fractions is
computed; the rule is unstable in the cell when that load is 1 or more. For
the other rules, stability is judged by the completion fraction.

Usage (repository root):
    python revision_experiments/baseline_rules.py --cells bakery_2x2_load085

Writes rules_<cell>__baselines.json (rows per replication) and
stability_<cell>.json.
"""
import argparse
import json
import os

import numpy as np

import measure as M
import steady_train as S
from steady_state_eval import static_max_load

RULES = ["RoundRobin", "Random", "FastServerFirst", "SPT", "LPT", "CostMinimising"]
STATIC_ONLY = ["ProportionalRandom"]          # run by steady_train.py --rules; only its load is added here


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", required=True)
    a = ap.parse_args()
    os.makedirs(S.OUT, exist_ok=True)
    for cell in a.cells:
        cfg0 = S.load_cell(cell)
        t = S.test_protocol(cell)
        cfg = M.with_window(cfg0, t["warmup"], t["window"], t["cooldown"], dt=60)
        out, status = {}, {}
        for rule in RULES:
            rows = []
            for r in range(S.TEST["reps"]):
                seed = S.SEED_BLOCK[cell] + r
                w = M.run_once(cfg, M.rule_factory(rule, 3_000_000 + seed), seed)["window"]
                rows.append({"seed": int(seed), "completion_fraction": w["completion_fraction"],
                             "throughput_rate": w["throughput_rate"], "lead_time": w["lead_time"],
                             "time_avg_wip": w["time_avg_wip"], "cost_rate": w["cost_rate"],
                             "cost_per_unit": w["cost_per_unit"],
                             "balanced_reward_per_480min": M.balanced_rate(w, cfg0["norm_constants"]),
                             "total_cost_rate": M.total_cost_rate(w), "wip_drift": M.wip_drift(w)})
            out[rule] = rows
            load = static_max_load(rule, cfg0)
            done = float(np.mean([x["completion_fraction"] for x in rows]))
            status[rule] = {"static_max_machine_load": load, "completion_fraction": done,
                            "stable": bool(load < 1.0) if load is not None else bool(done >= 0.995)}
            print(f"{cell:28s} {rule:16s} largest machine load "
                  f"{'state-dependent' if load is None else format(load, '.3f'):>15s}  completion {done:.3f}  "
                  f"{'stable' if status[rule]['stable'] else 'UNSTABLE'}", flush=True)
        for rule in STATIC_ONLY:
            status[rule] = {"static_max_machine_load": static_max_load(rule, cfg0)}
        with open(os.path.join(S.OUT, f"rules_{cell}__baselines.json"), "w") as f:
            json.dump(out, f)
        with open(os.path.join(S.OUT, f"stability_{cell}.json"), "w") as f:
            json.dump(status, f, indent=1)


if __name__ == "__main__":
    main()
