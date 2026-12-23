"""
Build benchmark_reference.csv from the result files in steady_out
(T-26-0724 revision). benchmark.py prints these rows next to a new result.

One row per cell, information level and policy, with the stability criterion
(measure.is_stable), the exclusion of unstable models and the intervals used
for the tables of the paper. An unstable policy has no cost entry. Re-run
after the experiment grid so that the file holds the reported results.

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
from paper_tables import two_way

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = (os.path.join(S.OUT, "benchmark_reference_smoke.csv") if S.SMOKE
          else os.path.join(os.path.dirname(HERE), "benchmark_reference.csv"))
KIND = {"ShortestQueue": "rule", "ShortestExpectedDelay": "rule", "ProportionalRandom": "rule",
        "LeastUtilised": "rule", "EntryStateHybrid": "rule", "TunedComposite": "searched rule",
        "RoundRobin": "published baseline", "Random": "published baseline",
        "FastServerFirst": "published baseline", "SPT": "published baseline", "LPT": "published baseline",
        "CostMinimising": "published baseline",
        "GeneticProgramming": "searched rule", "NoisyExpectedDelay": "searched rule"}
FIELDS = ["cell", "information", "policy", "kind", "runs", "stable", "largest_machine_load", "total_cost_rate", "total_cost_rate_hw", "lead_time", "lead_time_hw",
          "cost_per_unit", "completion_fraction"]


def tcr(r):
    return r["total_cost_rate"] if "total_cost_rate" in r else r["cost_rate"] + M.HOLDING_COST * r["time_avg_wip"]


def row(cell, policy, kind, rows, info):
    """A rule: mean and 95% t-interval over the test replications."""
    done = float(np.mean([r["completion_fraction"] for r in rows]))
    cfg = S.load_cell(cell)
    load = M.largest_machine_load(policy, cfg)
    out = {"cell": cell, "information": info, "policy": policy, "kind": kind, "runs": f"{len(rows)} replications",
           "stable": M.is_stable(policy, cfg, done), "largest_machine_load": "" if load is None else round(load, 3),
           "completion_fraction": round(done, 4)}
    if out["stable"]:                      # an unstable policy has no steady-state cost
        t, th = M.mean_ci([tcr(r) for r in rows])
        lt, lh = M.mean_ci([r["lead_time"] for r in rows])
        out.update(total_cost_rate=round(t, 3), total_cost_rate_hw=round(th, 3), lead_time=round(lt, 2),
                   lead_time_hw=round(lh, 2),
                   cost_per_unit=round(float(np.mean([r["cost_per_unit"] for r in rows])), 2))
    return out


def learned_row(cell, name, seeds, info):
    """A learning method: stable models only, as in the tables of the paper;
    training seed and test replication are crossed random factors."""
    ok = [rows for rows in seeds.values()
          if np.mean([r["completion_fraction"] for r in rows]) >= S.STABLE]
    out = {"cell": cell, "information": info, "policy": name, "kind": "learned",
           "runs": f"{len(ok)} stable of {len(seeds)} models", "stable": len(ok) == len(seeds),
           "largest_machine_load": "", "completion_fraction": round(float(np.mean(
               [r["completion_fraction"] for rows in seeds.values() for r in rows])), 4)}
    if ok:
        mat = lambda f: np.array([[f(r) for r in sorted(rows, key=lambda r: r["seed"])] for rows in ok])
        ci = lambda m: two_way(m) if len(m) > 1 else M.mean_ci(m[0])
        t, th = ci(mat(tcr))
        lt, lh = ci(mat(lambda r: r["lead_time"]))
        out.update(total_cost_rate=round(t, 3), total_cost_rate_hw=round(th, 3), lead_time=round(lt, 2),
                   lead_time_hw=round(lh, 2), cost_per_unit=round(float(mat(lambda r: r["cost_per_unit"]).mean()), 2))
    return out


def collect(folder, info):
    """One row per cell and policy, from the result files of one information level."""
    out = []
    for path in sorted(glob.glob(os.path.join(folder, "rules_*.json"))):
        cell = re.sub(r"__\w+$", "", os.path.basename(path)[len("rules_"):-len(".json")])
        for name, rows in json.load(open(path)).items():
            if name in KIND:
                out.append(row(cell, name, KIND[name], rows, info))
    ref = os.path.join(folder, "per_stage_reference.json")
    if os.path.exists(ref):
        for key, rows in json.load(open(ref)).items():
            cell, name = key.split("|")
            out.append(row(cell, name, "reference: machine chosen at each stage (not a policy of the benchmark)", rows, info))
    learned = {}
    for path in sorted(glob.glob(os.path.join(folder, "run_*.json"))):
        d = json.load(open(path))
        rows = (d.get("test") or {}).get("best_validation") or []
        if rows and "total_cost_rate" in rows[0] and d.get("reward_mode") == "holding":
            name = f"{d['algo']} {d.get('action_mode', 'flat')}" + (f" [{d['variant']}]" if d.get("variant") else "")
            learned.setdefault((d["cell"], name), {})[str(d["seed"])] = rows
    out += [learned_row(cell, name, seeds, info) for (cell, name), seeds in sorted(learned.items())]
    return out


def main():
    end = "_smoke" if S.SMOKE else ""
    out = []
    for info in ("queue", "committed"):
        folder = os.path.join(HERE, ("steady_out" if info == "queue" else f"steady_out_{info}") + end)
        out += collect(folder, info) if os.path.isdir(folder) else []
    out.sort(key=lambda r: (r["cell"], r["information"], not r["stable"], r.get("total_cost_rate", float("inf"))))
    with open(TARGET, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} rows written to {TARGET}")


if __name__ == "__main__":
    main()
