"""
Tables of the experiment grid, built from the result files (T-26-0724
revision). Written to <out>/tables/:

    policies.csv    every policy in every cell: total cost per minute, lead time, operating cost per job
    stability.csv   every rule in every cell: largest machine load of state-independent rules, completion, stable or not
    budget.csv      search or training budget of every method, in simulated arrivals
    searched.csv    what the searches found: noise parameter, composite weights, evolved expression
    ablation.csv    training protocol: arms A, B, C and the base protocol D, with both selection rules
    long_run.csv    long-run check of every reported policy
    warmup.csv      MSER-5 truncation points on the grid cells
    not_from_this_grid.txt   result files older than the first job of this grid (first tests shipped with the patch)

Usage (repository root): python revision_experiments/grid_tables.py
"""
import csv
import glob
import json
import os
import re

import numpy as np

import make_reference as R
import measure as M
import steady_train as S

OUT = os.path.join(S.OUT, "tables")
ARM = {"": "D", "ablA": "A", "ablB": "B", "ablC": "C"}
ARM_TEXT = {"A": "decision every minute, discount 0.95 per minute (as submitted)",
            "B": "decision per arrival, discount 0.95**IAT per arrival",
            "C": "decision every minute, discount 0.99**(1/IAT) per minute",
            "D": "decision per arrival, discount 0.99 per arrival (the protocol of the revision)"}


def write(name, rows, fields=None):
    if not rows:
        return
    fields = fields or list(rows[0])
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows", flush=True)


def cell_of(path, prefix):
    return re.sub(r"__\w+$", "", os.path.basename(path)[len(prefix):-len(".json")])


def logs():
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(S.OUT, "run_*.json")))]


def stability():
    rows = []
    for path in sorted(glob.glob(os.path.join(S.OUT, "rules_*.json"))):
        cell = cell_of(path, "rules_")
        sp = os.path.join(S.OUT, f"stability_{cell}.json")
        static = json.load(open(sp)) if os.path.exists(sp) else {}
        cfg = S.load_cell(cell)
        for rule, rr in json.load(open(path)).items():
            done = float(np.mean([r["completion_fraction"] for r in rr]))
            load = (static.get(rule) or {}).get("static_max_machine_load")
            rows.append({"cell": cell, "policy": rule,
                         "largest_machine_load": "" if load is None else round(load, 3),
                         "completion_fraction": round(done, 4),
                         "stable": M.is_stable(rule, cfg, done)})
    return sorted(rows, key=lambda r: (r["cell"], r["policy"]))


def budget(runs):
    rows = []
    for d in runs:
        name = f"{d['algo']} {d['action_mode']}" + (f" [{d['variant']}]" if d.get("variant") else "")
        rows.append({"cell": d["cell"], "method": name, "seed": d["seed"],
                     "simulated_arrivals": d.get("simulated_arrivals_budget", d["total_decisions"]),
                     "minutes": round(d["train_time_s"] / 60, 1)})
    for prefix, method in [("noisy_", "noisy rule (grid)"), ("tuning_", "composite rule (CMA-ES)"),
                           ("gp_", "evolved rule (genetic programming)")]:
        for path in sorted(glob.glob(os.path.join(S.OUT, prefix + "*.json"))):
            d = json.load(open(path))
            if "simulated_arrivals_for_tuning" in d:
                rows.append({"cell": cell_of(path, prefix), "method": method, "seed": "",
                             "simulated_arrivals": round(d["simulated_arrivals_for_tuning"]),
                             "minutes": round(d["minutes"], 1) if "minutes" in d else ""})
    return sorted(rows, key=lambda r: (r["cell"], r["method"], str(r["seed"])))


def searched():
    rows = {}
    for path in sorted(glob.glob(os.path.join(S.OUT, "noisy_*.json"))):
        rows.setdefault(cell_of(path, "noisy_"), {})["noise_parameter"] = json.load(open(path))["theta"]
    for path in sorted(glob.glob(os.path.join(S.OUT, "tuning_*.json"))):
        w = json.load(open(path))["weights_service_cost"]
        rows.setdefault(cell_of(path, "tuning_"), {}).update(composite_w_service=round(w[0], 4), composite_w_cost=round(w[1], 4))
    for path in sorted(glob.glob(os.path.join(S.OUT, "gp_*.json"))):
        d = json.load(open(path))
        rows.setdefault(cell_of(path, "gp_"), {}).update(
            evolved_expression=d["chosen"]["expression"], evolved_population=d["settings"]["population"],
            evolved_generations=d["settings"]["generations"], evolved_expressions_evaluated=d["distinct_expressions_evaluated"])
    fields = ["cell", "noise_parameter", "composite_w_service", "composite_w_cost", "evolved_expression",
              "evolved_population", "evolved_generations", "evolved_expressions_evaluated"]
    return [{"cell": c, **v} for c, v in sorted(rows.items())], fields


def ablation(runs):
    cells = sorted({d["cell"] for d in runs if d.get("variant", "") in ("ablA", "ablB", "ablC")})
    rows = []
    for cell in cells:
        for var, arm in sorted(ARM.items(), key=lambda kv: kv[1]):
            rr = [d for d in runs if d["cell"] == cell and d["algo"] == "PPO" and d["action_mode"] == "flat"
                  and d.get("variant", "") == var]
            for sel in ("best_validation", "best_validation_short", "final"):
                per = [(np.mean([r["total_cost_rate"] for r in d["test"][sel]]),
                        np.mean([r["lead_time"] for r in d["test"][sel]]),
                        np.mean([r["completion_fraction"] for r in d["test"][sel]])) for d in rr if sel in d["test"]]
                if not per:
                    continue
                t, th = M.mean_ci([p[0] for p in per]) if len(per) > 1 else (per[0][0], float("nan"))
                rows.append({"cell": cell, "arm": arm, "protocol": ARM_TEXT[arm], "selection": sel,
                             "discount": round(rr[0]["hyperparameters"]["gamma"], 5),
                             "training_seeds": len(per), "stable_models": sum(p[2] >= S.STABLE for p in per),
                             "total_cost_rate": round(t, 3), "total_cost_rate_hw": round(th, 3),
                             "lead_time": round(float(np.mean([p[1] for p in per])), 2)})
    return rows


def long_run():
    rows = []
    for path in sorted(glob.glob(os.path.join(S.OUT, "long_run_*.json"))):
        cell = cell_of(path, "long_run_")
        d = json.load(open(path))
        runs = {k: (v["rows"] if isinstance(v, dict) else v) for k, v in d.items()}
        ctrl = runs.get(M.LONG_REFERENCE)
        if not ctrl:
            continue
        for spec, rr in runs.items():
            if len(rr) != len(ctrl):
                continue
            v = M.long_run_verdict(rr, ctrl)
            name = os.path.basename(os.path.dirname(spec)) if spec.startswith("model:") else spec
            rows.append({"cell": cell, "policy": name, "replications": len(rr), "change": round(v["change"], 4),
                         "adjusted_change": round(v["adjusted_change"], 4), "adjusted_hw": round(v["adjusted_hw"], 4),
                         "largest_ratio_in_a_replication": round(v["largest_ratio"], 3),
                         "completion_fraction": round(float(np.mean([r["completion_fraction"] for r in rr])), 4),
                         "late_growth": v["late_growth"]})
    return rows


def warmup():
    path = os.path.join(S.OUT if S.SMOKE else os.path.join(M.HERE, "verification_out"), "warmup_mser_grid.json")
    return json.load(open(path)) if os.path.exists(path) else []


def stale():
    """Result files that this grid did not write (older than its first stamp)."""
    stamps = glob.glob(os.path.join(S.OUT, "_grid", "done", "*.json"))
    if not stamps:
        return
    start = min(os.path.getmtime(p) for p in stamps)
    old = sorted(os.path.basename(p) for p in glob.glob(os.path.join(S.OUT, "*.json")) if os.path.getmtime(p) < start - 3600)
    with open(os.path.join(OUT, "not_from_this_grid.txt"), "w") as f:
        f.write("Result files older than this grid (first tests shipped with the patch, or earlier runs).\n"
                "They are overwritten when the job that produces them runs.\n\n" + "\n".join(old) + "\n")
    print(f"not_from_this_grid.txt: {len(old)} files", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = logs()
    write("policies.csv", R.collect(S.OUT, M.INFO), R.FIELDS)
    write("stability.csv", stability())
    write("budget.csv", budget(runs))
    rows, fields = searched()
    write("searched.csv", rows, fields)
    write("ablation.csv", ablation(runs))
    write("long_run.csv", long_run())
    write("warmup.csv", warmup())
    stale()


if __name__ == "__main__":
    main()
