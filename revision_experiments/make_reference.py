"""
Build benchmark_reference.csv from the result files in steady_out
(T-26-0724 revision). benchmark.py prints these rows next to a new result.

One row per cell and policy: mean over the test replications (learned
policies: mean over training seeds of the per-seed means, with a 95% interval
across seeds). Re-run after the experiment grid so that the file holds the
reported results.

Usage (repository root):
    python revision_experiments/make_reference.py
"""
import csv
import glob
import json
import os
import re

import numpy as np

import measure as M
import steady_train as S

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = (os.path.join(S.OUT, "benchmark_reference_smoke.csv") if S.SMOKE
          else os.path.join(os.path.dirname(HERE), "benchmark_reference.csv"))
KIND = {"ShortestQueue": "rule", "ShortestExpectedDelay": "rule", "ProportionalRandom": "rule",
        "LeastUtilised": "rule", "EntryStateHybrid": "rule", "TunedComposite": "searched rule",
        "RoundRobin": "published baseline", "Random": "published baseline",
        "FastServerFirst": "published baseline", "SPT": "published baseline", "LPT": "published baseline",
        "CostMinimising": "published baseline",
        "GeneticProgramming": "searched rule", "NoisyExpectedDelay": "searched rule"}
FIELDS = ["cell", "policy", "kind", "runs", "total_cost_rate", "total_cost_rate_hw", "lead_time", "lead_time_hw",
          "cost_per_unit", "completion_fraction"]


def tcr(r):
    return r["total_cost_rate"] if "total_cost_rate" in r else r["cost_rate"] + M.HOLDING_COST * r["time_avg_wip"]


def row(cell, policy, kind, rows):
    t, th = M.mean_ci([tcr(r) for r in rows])
    lt, lh = M.mean_ci([r["lead_time"] for r in rows])
    return {"cell": cell, "policy": policy, "kind": kind, "runs": f"{len(rows)} replications",
            "total_cost_rate": round(t, 3), "total_cost_rate_hw": round(th, 3), "lead_time": round(lt, 2),
            "lead_time_hw": round(lh, 2), "cost_per_unit": round(float(np.mean([r["cost_per_unit"] for r in rows])), 2),
            "completion_fraction": round(float(np.mean([r["completion_fraction"] for r in rows])), 4)}


def collect():
    """One row per cell and policy, from the result files."""
    out = []
    for path in sorted(glob.glob(os.path.join(S.OUT, "rules_*.json"))):
        cell = re.sub(r"__\w+$", "", os.path.basename(path)[len("rules_"):-len(".json")])
        for name, rows in json.load(open(path)).items():
            if name in KIND:
                out.append(row(cell, name, KIND[name], rows))
    ref = os.path.join(S.OUT, "per_stage_reference.json")
    if os.path.exists(ref):
        for key, rows in json.load(open(ref)).items():
            cell, name = key.split("|")
            out.append(row(cell, name, "reference with current information (not a policy of the benchmark)", rows))
    learned, first = {}, {}
    for path in sorted(glob.glob(os.path.join(S.OUT, "run_*.json"))):          # runs tested by steady_train itself
        d = json.load(open(path))
        rows = (d.get("test") or {}).get("best_validation") or []
        if rows and "total_cost_rate" in rows[0] and d.get("reward_mode") == "holding":
            name = f"{d['algo']} {d.get('action_mode', 'flat')}" + (f" [{d['variant']}]" if d.get("variant") else "")
            learned.setdefault((d["cell"], name), {})[str(d["seed"])] = rows
    ev = os.path.join(S.OUT, "stochastic_eval.json")                           # first tests, submitted reward
    if os.path.exists(ev):
        for r in json.load(open(ev)):
            m = re.match(r"(.+)_(PPO|DQN)_(flat|factorised)_s(\d+)$", r["model"])
            if m and "total_cost_rate" in r:
                first.setdefault((m.group(1), f"{m.group(2)} {m.group(3)}"), {}).setdefault(m.group(4), []).append(r)
    for (cell, name), seeds in first.items():      # kept only where the grid has no run of that policy yet
        if (cell, name) not in learned:
            learned[(cell, name + " (first tests, submitted reward)")] = seeds
    for (cell, name), seeds in sorted(learned.items()):
        per = [(np.mean([tcr(r) for r in rows]), np.mean([r["lead_time"] for r in rows]),
                np.mean([r["cost_per_unit"] for r in rows]), np.mean([r["completion_fraction"] for r in rows]))
               for rows in seeds.values()]
        t, th = M.mean_ci([p[0] for p in per])
        lt, lh = M.mean_ci([p[1] for p in per])
        out.append({"cell": cell, "policy": name, "kind": "learned", "runs": f"{len(per)} training seeds",
                    "total_cost_rate": round(t, 3), "total_cost_rate_hw": round(th, 3), "lead_time": round(lt, 2),
                    "lead_time_hw": round(lh, 2), "cost_per_unit": round(float(np.mean([p[2] for p in per])), 2),
                    "completion_fraction": round(float(np.mean([p[3] for p in per])), 4)})
    out.sort(key=lambda r: (r["cell"], r["total_cost_rate"]))
    return out


def main():
    out = collect()
    with open(TARGET, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} rows written to {TARGET}")


if __name__ == "__main__":
    main()
