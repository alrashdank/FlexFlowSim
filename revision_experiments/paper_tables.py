"""
Tables and quoted figures of the paper, built from the released result files
(T-26-0724 revision). Nothing is simulated or trained here.

Usage (repository root):
    python revision_experiments/paper_tables.py

Reads   steady_out/ and steady_out_committed/ (results of run_grid.py at the two
        information levels), verification_out/ and configs/.
Writes  <folder>/paper/<table>.csv for each level, one file per table, with
        quoted_figures.csv, and revision_experiments/paper/ for the tables and
        figures that compare the two levels.

Rules applied:
  - The cost of a run is its total cost per minute: operating cost per minute
    plus h = 1 times the time-average number of jobs in the system.
  - A policy or model is stable in a cell if its mean completion fraction over
    the test replications is at least 0.995. Unstable models are counted and
    left out of the cost averages.
  - Policies are compared on the same replications (paired by seed).
  - Rules: t-interval over the 10 replications. Learned policies: training seed
    and test replication are crossed random factors; see two_way().
  - The learned policies of a level are compared with one rule named in advance:
    the noisy rule when only queues are observed, shortest expected delay when
    the committed jobs are observed as well. They are also compared with the
    rule that has the lowest test mean in the cell, which favours the rules.
"""
import argparse
import csv
import glob
import itertools
import json
import os
import re

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
STABLE = 0.995
INSTANCES = {"bakery_2x2": "Bakery", "electronics_2x3x2": "Electronics",
             "cn_j10c5c1": "j10c5c1", "cn_j10c5d1": "j10c5d1", "cn_j15c5c1": "j15c5c1"}
SMALL = ("bakery_2x2", "electronics_2x3x2")
CELLS = [f"{i}_load{l}" for i in INSTANCES for l in ("070", "085", "095") if l != "095" or i in SMALL]
LEARN = [c for c in CELLS if not c.endswith("095")]
FIVE = [c for c in LEARN if c.startswith("cn_")]
SEARCHED = ("NoisyExpectedDelay", "TunedComposite", "GeneticProgramming")
STATE = ("ShortestQueue", "ShortestExpectedDelay") + SEARCHED
METHODS = ("PPO flat", "PPO factorised", "DQN flat")
REFERENCE = {"queue": "NoisyExpectedDelay", "committed": "ShortestExpectedDelay"}
NAMES = {"ShortestQueue": "shortest queue", "ShortestExpectedDelay": "shortest expected delay", "NoisyExpectedDelay": "noisy rule",
         "TunedComposite": "composite rule", "GeneticProgramming": "evolved rule", "CostAware": "noisy rule with cost term",
         "LeastUtilised": "least utilised", "ProportionalRandom": "proportional random"}


# ── statistics ──────────────────────────────────────────────────────────────
def t_interval(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def two_way(m):
    """Mean and 95% half-width of a (training seeds x replications) matrix with
    both factors random and crossed. Variance (MS_S + MS_R - MS_E)/(S R) with
    Satterthwaite degrees of freedom. If that estimate is not positive, the
    larger of MS_S and MS_R is used with min(S, R) - 1 degrees of freedom."""
    m = np.asarray(m, float)
    s, r = m.shape
    g, row, col = m.mean(), m.mean(1), m.mean(0)
    a, b = r * row.var(ddof=1), s * col.var(ddof=1)
    e = ((m - row[:, None] - col[None, :] + g) ** 2).sum() / ((s - 1) * (r - 1))
    v = a + b - e
    if v > 0:
        df = v ** 2 / (a ** 2 / (s - 1) + b ** 2 / (r - 1) + e ** 2 / ((s - 1) * (r - 1)))
    else:
        v, df = max(a, b), min(s, r) - 1
        two_way.fallbacks += 1
    return float(g), float(stats.t.ppf(0.975, max(df, 1.0)) * np.sqrt(v / (s * r)))


two_way.fallbacks = 0


def welch(a, b):
    va, vb = np.var(a, ddof=1) / len(a), np.var(b, ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return float(np.mean(a) - np.mean(b)), float(stats.t.ppf(0.975, df) * np.sqrt(va + vb))


# ── formatting ──────────────────────────────────────────────────────────────
def num(x, d=2, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.lstrip("+-") if float(s) == 0 else s.replace("-", "\u2212")


def pm(v, d=2):
    return f"{num(v[0], d)} \u00b1 {num(v[1], d)}"


def diff(v):
    return f"{num(v[0], 2, True)} \u00b1 {num(v[1])}" + ("*" if abs(v[0]) > v[1] else "")


def pct(d, base):
    """A difference and its interval as a percentage of a reference mean."""
    return tuple(100 * x / base for x in d)


def split(cell):
    inst, load = cell.rsplit("_load", 1)
    return INSTANCES[inst], f"0.{load[1:]}"


# ── input ───────────────────────────────────────────────────────────────────
def cost(r):
    return r["total_cost_rate"] if "total_cost_rate" in r else r["cost_rate"] + r["time_avg_wip"]


def arr(rows, key=cost):
    """Values ordered by replication seed."""
    f = key if callable(key) else (lambda r: r[key])
    return np.array([f(r) for r in sorted(rows, key=lambda r: r["seed"])], float)


def completion(rows):
    return float(np.mean([r["completion_fraction"] for r in rows]))


class Results:
    def __init__(self, res, ver, cfg):
        self.res, self.ver, self.cfg = res, ver, cfg
        self.level = "committed" if os.path.basename(os.path.normpath(res)).endswith("_committed") else "queue"
        self.rules = {}
        for p in sorted(glob.glob(os.path.join(res, "rules_*.json"))):
            cell = re.sub(r"__\w+$", "", os.path.basename(p)[6:-5])
            if cell in CELLS:
                self.rules.setdefault(cell, {}).update(self.json(p))
        for key, rows in self.json("per_stage_reference.json").items():
            cell, name = key.split("|")
            if cell in CELLS:
                self.rules[cell][name] = rows
        for p in glob.glob(os.path.join(res, "tradeoff_*.json")):       # noisy rule with a cost term, tuned for h = 1
            d = self.json(p)
            self.rules[d["cell"]]["CostAware"] = next(r for r in d["rows"] if float(r["h"]) == 1)["test"]
        self.runs = [self.json(p) for p in sorted(glob.glob(os.path.join(res, "run_*.json")))]
        for r in self.runs:
            r["method"], r["variant"] = f"{r['algo']} {r['action_mode']}", r.get("variant") or ""
        self.main = [r for r in self.runs if not r["variant"]]

    def json(self, p):
        with open(p if os.path.isabs(p) else os.path.join(self.res, p)) as f:
            return json.load(f)

    def table(self, name):
        with open(os.path.join(self.res, "tables", name + ".csv")) as f:
            return list(csv.DictReader(f))

    def models(self, cell, method, variant=""):
        return sorted((r for r in self.runs if (r["cell"], r["method"], r["variant"]) == (cell, method, variant)),
                      key=lambda r: r["seed"])

    def lowest(self, cell):
        """The rule fixed at entry with the lowest mean on the test replications."""
        return min((n for n in NAMES if n in self.rules[cell]), key=lambda n: arr(self.rules[cell][n]).mean())

    def matrix(self, cell, method, variant="", which="best_validation"):
        """Cost of the stable models: seeds x replications."""
        rows = [r["test"][which] for r in self.models(cell, method, variant)]
        return np.array([arr(x) for x in rows if completion(x) >= STABLE])


# ── tables ──────────────────────────────────────────────────────────────────
def verification(R, q):
    with open(os.path.join(R.ver, "verification.csv")) as f:
        rows = list(csv.DictReader(f))
    kinds = [("A", "Utilisation, per machine", "utilisation"), ("A", "Throughput rate", "throughput_rate"),
             ("A", "Cost rate", "cost_rate"), ("A", "Mean lead time", "lead_time"),
             ("A", "Time-average work in process", "time_avg_wip"), ("A", "Mean queue length, per machine", "mean queue"),
             ("B", "Utilisation, first-stage machines", "utilisation"),
             ("B", "Mean queue length, first-stage machines", "mean queue")]
    out = []
    for check, label, k in kinds:
        x = [r for r in rows if r["check"].startswith(check) and r["quantity"].split(":")[0] == k]
        out.append([check, label, len(x), f"{max(abs(float(r['rel_error_pct'])) for r in x):.2f}%",
                    f"{np.mean([float(r['experiment_ci_coverage']) for r in x]) + 1e-9:.3f}"])
    for c in "AB":
        x = [r for r in rows if r["check"].startswith(c)]
        q(f"check {c}: quantities inside the pooled interval", f"{sum(r['theory_in_pooled_ci'] == 'True' for r in x)} of {len(x)}")
    miss = [(r["load"], r["quantity"], num(float(r["rel_error_pct"]), 1)) for r in rows
            if r["check"].startswith("A") and r["theory_in_pooled_ci"] != "True"]
    q("check A: misses (load, quantity, error %)", miss)
    c = R.json(os.path.join(os.path.abspath(R.ver), "verification_jsq.json"))
    q("check C: inside the pooled interval", f"{sum(r['theory_in_pooled_ci'] for r in c)} of {len(c)}")
    q("check C: largest error %", num(max(abs(r["rel_error_pct"]) for r in c)))
    q("check C: work in process error % by load", [(r["load"], num(r["rel_error_pct"], 2, True)) for r in c if r["quantity"] == "time_avg_wip"])
    q("check C: coverage range", (min(r["experiment_ci_coverage"] for r in c), max(r["experiment_ci_coverage"] for r in c)))
    q("check C: utilisations at 0.70", [num(r["pooled_estimate"], 3) for r in c if r["load"] == 0.7 and r["quantity"].startswith("util")])
    v = R.json(os.path.join(os.path.abspath(R.ver), "verification.json"))
    q("conservation runs, all ok", (v["conservation_runs"], v["conservation_all_ok"]))
    return ["Check", "Quantity", "Values compared", "Largest error of pooled estimate", "Coverage of 95% intervals"], out


def unstable_rules(R, q):
    st = R.table("stability")
    out = []
    for label, names in (("Fastest server; shortest processing time", ("FastServerFirst", "SPT")),
                         ("Longest processing time; lowest cost", ("LPT", "CostMinimising")),
                         ("Round robin; uniform random", ("RoundRobin", "Random"))):
        n, loads = [], []
        for name in names:
            v = [R.json(f"stability_{c}.json")[name]["static_max_machine_load"] for c in CELLS]
            n.append(sum(x >= 1 for x in v))
            loads += v
        out.append([label, "/".join(map(str, sorted(set(n)))), f"{min(loads):.2f} to {max(loads):.2f}"])
        q(f"{label}: machine loads in unstable cells", (num(min(x for x in loads if x >= 1)), num(max(loads))))
    q("rules stable in every cell", sorted({r["policy"] for r in st} - {r["policy"] for r in st if r["stable"] == "False"}))
    return ["Rule", "Unstable cells (of 12)", "Largest machine load, range over the 12 cells"], out


def rules(R, q):
    theta = {r["cell"]: float(r["noise_parameter"]) for r in R.table("searched")}
    names = ("ShortestQueue", "ShortestExpectedDelay", "ProportionalRandom") + SEARCHED
    out, gain, ref, lead, refdiff = [], {}, {}, {}, {}
    for c in CELLS:
        v = {n: arr(R.rules[c][n]) for n in names + ("PerStageShortestQueue", "LeastUtilised")}
        cells = [pm(t_interval(v[n])) + (f" ({theta[c]:g})" if n == "NoisyExpectedDelay" else "") for n in names]
        d = t_interval(v["NoisyExpectedDelay"] - v["ShortestQueue"])
        p = t_interval(v["NoisyExpectedDelay"] - v["PerStageShortestQueue"])
        out.append([*split(c), *cells, diff(d), pm(t_interval(v["PerStageShortestQueue"]))])
        gain[c] = 100 * d[0] / v["ShortestQueue"].mean()
        ref[c], refdiff[c] = 100 * p[0] / v["PerStageShortestQueue"].mean(), abs(p[0]) > p[1]
        lt = [arr(R.rules[c][n], "lead_time").mean() for n in ("NoisyExpectedDelay", "PerStageShortestQueue")]
        lead[c] = 100 * (lt[0] / lt[1] - 1)
        q(f"{c}: noisy rule against shortest queue, %", (num(gain[c], 1, True), "significant" if abs(d[0]) > d[1] else "not significant"))
        q(f"{c}: noisy rule against the per-stage reference, cost % and lead time %",
          (num(ref[c], 1, True), num(lead[c], 1, True), "significant" if refdiff[c] else "not significant"))
        pairs = []
        for a, b in itertools.combinations(STATE, 2):
            m, h = t_interval(v[a] - v[b])
            base = min(v[a].mean(), v[b].mean())
            pairs.append((100 * abs(m) / base, 100 * h / base, abs(m) > h))
        q(f"{c}: state-dependent rules, largest paired difference %, interval range %, significant pairs",
          (num(max(x[0] for x in pairs), 1), num(min(x[1] for x in pairs), 1), num(max(x[1] for x in pairs), 1), sum(x[2] for x in pairs)))
        q(f"{c}: proportional random against shortest queue, %", num(100 * (v["ProportionalRandom"].mean() / v["ShortestQueue"].mean() - 1), 1, True))
        q(f"{c}: least utilised over shortest queue, ratio", num(v["LeastUtilised"].mean() / v["ShortestQueue"].mean()))
        for n in ("TunedComposite", "GeneticProgramming"):
            b = "ShortestQueue" if n == "TunedComposite" else "NoisyExpectedDelay"
            m, h = t_interval(v[n] - v[b])
            q(f"{c}: {n} minus {b}", (diff((m, h)), num(100 * m / v[b].mean(), 1, True) + "%"))
    q("cells in which a rule fixed at entry has a lower mean than the per-stage reference", [c for c in CELLS if min(arr(R.rules[c][n]).mean() for n in names) < arr(R.rules[c]["PerStageShortestQueue"]).mean()])
    b = R.table("budget")
    for key in ("noisy", "composite", "evolved"):
        x = [int(float(r["simulated_arrivals"])) for r in b if r["method"].startswith(key) and r["cell"] in CELLS]
        q(f"tuning budget, {key} rule: range of simulated arrivals", (min(x), max(x)))
    q("tuning budget, noisy rule, j10c5d1 0.85", [int(float(r["simulated_arrivals"])) for r in b if r["method"].startswith("noisy") and r["cell"] == "cn_j10c5d1_load085"])
    q("evolved expressions", {r["cell"]: r["evolved_expression"] for r in R.table("searched")})
    return ["Instance", "Load", "Shortest queue", "Shortest expected delay", "Proportional random", "Noisy rule (\u03b8)", "Composite rule",
            "Evolved rule", "Noisy rule \u2212 shortest queue", "Shortest queue at each stage"], out


def learned(R, q):
    out, ref = [], REFERENCE[R.level]
    for c in LEARN:
        base, sq, low = arr(R.rules[c][ref]), arr(R.rules[c]["ShortestQueue"]), R.lowest(c)
        best = arr(R.rules[c][low])
        q(f"{c}: rule with the lowest mean", (NAMES[low], num(best.mean())))
        means, diffs = [], []
        for m in METHODS:
            k = len(R.models(c, m))
            if not k:
                means.append(""), diffs.append("")
                continue
            x = R.matrix(c, m)
            d = two_way(x - base)
            means.append(pm(two_way(x)) + ("" if len(x) == k else f" ({len(x)} of {k} models)"))
            t = diff(d)
            if abs(abs(d[0]) - d[1]) < 0.005:          # two decimals would hide the sign of the comparison
                t = f"{num(d[0], 3, True)} \u00b1 {num(d[1], 3)}" + ("*" if abs(d[0]) > d[1] else "")
            diffs.append(t)
            for label, y in ((f"the {NAMES[ref]}", base), ("shortest queue", sq), ("the rule with the lowest mean", best),
                             ("proportional random", arr(R.rules[c]["ProportionalRandom"]))):
                e = two_way(x - y)
                q(f"{c}: {m} against {label}, %", (num(100 * e[0] / y.mean(), 1, True), "significant" if abs(e[0]) > e[1] else "not significant"))
        out.append([*split(c), R.models(c, "PPO flat")[0]["routes"], pm(t_interval(base)), *means, *diffs])
        a, b = (R.matrix(c, m) for m in ("PPO factorised", "PPO flat"))
        k = min(len(a), len(b))
        d = two_way(a[:k] - b[:k])
        q(f"{c}: factorised minus flat encoding", (diff(d), num(100 * d[0] / b.mean(), 1, True) + "%"))
    # budget and learning setup
    c = "cn_j10c5d1_load085"
    base = arr(R.rules[c][ref])
    for m in METHODS[:2]:
        a, b = R.matrix(c, m), R.matrix(c, m, "b2400k")
        q(f"budget: {m}, stable models and cost at 600k and 2.4M, excess over the {NAMES[ref]} %",
          (len(a), len(b), num(a.mean(), 1), num(b.mean(), 1), num(100 * (a.mean() / base.mean() - 1), 0), num(100 * (b.mean() / base.mean() - 1), 0)))
        k = min(len(a), len(b))
        q(f"budget: {m}, 2.4M minus 600k", diff(two_way(b[:k] - a[:k])))
        q(f"budget: {m}, 2.4M against the {NAMES[ref]}", diff(two_way(b - base)))
    a, b = R.matrix(c, "PPO factorised"), R.matrix(c, "PPO factorised", "submitted")
    k = min(len(a), len(b))
    q("setup: PPO factorised, cost with the first and with the revised setup", (len(b), num(b.mean(), 1), len(a), num(a.mean(), 1)))
    q("setup: revised minus first", diff(two_way(a[:k] - b[:k])))
    q("setup: first setup against proportional random", diff(two_way(b - arr(R.rules[c]["ProportionalRandom"]))))
    # model selection
    test = {k: [r["test"][k] for r in R.main] for k in ("best_validation", "best_validation_short", "final")}
    co = {k: np.array([arr(x).mean() for x in v]) for k, v in test.items()}
    bad = {k: sum(completion(x) < STABLE for x in v) for k, v in test.items()}
    last, short = 100 * (co["final"] / co["best_validation"] - 1), 100 * (co["best_validation_short"] / co["best_validation"] - 1)
    q("selection: main runs", len(R.main))
    q("selection: runs with ten stable checkpoints", sum(r["stable_checkpoints"] == 10 for r in R.main))
    few = {}
    for r in R.main:
        if r["stable_checkpoints"] < 10:
            k = r["algo"] if r["algo"] == "DQN" else f"PPO {r['cell']}"
            few[k] = few.get(k, 0) + 1
    q("selection: runs with fewer, by group", few)
    ok = np.array([completion(a) >= STABLE and completion(b) >= STABLE for a, b in zip(test["best_validation"], test["final"])])
    q("selection: runs in which the selected and the last model are both stable, last more than 5% worse among them", (int(ok.sum()), int((last[ok] > 5).sum())))
    ok = np.array([completion(a) >= STABLE and completion(b) >= STABLE for a, b in zip(test["best_validation"], test["best_validation_short"])])
    q("selection: the same for short validation, and largest advantage of short validation %", (int(ok.sum()), int((short[ok] > 5).sum()), num(short[ok].min(), 1)))
    q("selection: last checkpoint more than 5% worse", (int((last > 5).sum()), {k: sum(1 for r, z in zip(R.main, last) if z > 5 and k in (r["algo"], r["cell"])) for k in ("DQN", c)}))
    q("selection: unstable in the test, by choice", bad)
    q("selection: same checkpoint by short validation", sum(r["best_validation_step"] == r["best_validation_short_step"] for r in R.main))
    q("selection: short validation more than 5% worse, %", [num(x, 0) for x in sorted(short[short > 5])])
    q("selection: best case of short validation, %", num(short.min(), 1))
    q("selection: unstable selected models, lowest completion in a replication",
      [(r["cell"], r["method"], r["seed"], num(min(x["completion_fraction"] for x in r["test"]["best_validation"]), 3)) for r in R.main if completion(r["test"]["best_validation"]) < STABLE])
    return ["Instance", "Load", "Routes", NAMES[ref].capitalize(), "PPO flat", "PPO factorised", "DQN", "PPO flat \u2212 rule",
            "PPO factorised \u2212 rule", "DQN \u2212 rule"], out


def ablation(R, q):
    c, out = "electronics_2x3x2_load085", []
    sq = arr(R.rules[c]["ShortestQueue"]).mean()
    q("ablation: shortest queue cost and lead time", (num(sq, 1), num(arr(R.rules[c]["ShortestQueue"], "lead_time").mean(), 0)))
    means = {}
    for arm, v in (("A", "ablA"), ("B", "ablB"), ("C", "ablC"), ("D", "")):
        rr = R.models(c, "PPO flat", v)
        g, arrival = rr[0]["hyperparameters"]["gamma"], rr[0]["decision_mode"] == "arrival"
        hor = (rr[0]["mean_interarrival_min"] if arrival else 1.0) / (1 - g)
        k = [r["stable_checkpoints"] for r in rr]
        x = R.matrix(c, "PPO flat", v).mean(1)
        means[arm] = x.mean()
        out.append([arm, "per arrival" if arrival else "every minute", f"{g:.4g} per {'arrival' if arrival else 'minute'}",
                    f"{hor:.0f}", str(k[0]) if min(k) == max(k) else f"{min(k)} to {max(k)}", len(x), len(R.matrix(c, "PPO flat", v, "final")),
                    num(x[0], 1) if len(x) == 1 else (f"{num(x.mean(), 1)} ({num(x.min(), 1)} to {num(x.max(), 1)})")])
        q(f"ablation {arm}: cost over shortest queue, ratio", (num(x.min() / sq, 1), num(x.max() / sq, 1)))
    q("ablation: arm C over arm D, %", num(100 * (means["C"] / means["D"] - 1), 0))
    return ["Arm", "Decision", "Discount \u03b3", "Horizon (min)", "Stable checkpoints per run (of 10)", "Stable selected models (of 5)",
            "Stable models at the end of training (of 5)", "Total cost per minute, stable selected models"], out


def warmup(R, q):
    w = {(r["cell"], r["rule"]): r for r in R.table("warmup")}
    out = []
    for c in CELLS:
        a, b = w[c, "ShortestQueue"], w[c, "ProportionalRandom"]
        out.append([*split(c), f"{int(a['mser5_truncation_min']):,}", f"{int(b['mser5_truncation_min']):,}", f"{int(a['horizon_min']):,}"])
    v = {c: max(int(w[c, r]["mser5_truncation_min"]) for r in ("ShortestQueue", "ProportionalRandom")) for c in CELLS}
    q("warm-up: smallest and largest truncation point", (min(int(r["mser5_truncation_min"]) for r in w.values()), max(v.values())))
    q("warm-up: largest point at 0.70 and 0.85", max(v[c] for c in LEARN))
    for s in R.json("warmup_sensitivity_bakery_2x2_load085.json")["summary"]:
        q(f"warm-up check: {s['policy']}, {s['standard_warmup']} minus {s['longer_warmup']}, %",
          f"{num(s['difference_percent'], 1, True)} \u00b1 {num(s['difference_hw_percent'], 1)} (n = {s['replications']})")
    return ["Instance", "Bottleneck load", "Join the shortest queue (min)", "Capacity-proportional random (min)", "Run length (min)"], out


def long_run(R, q):
    """Counts of the long-run check."""
    L = R.table("long_run")
    out = []
    f = lambda r: (float(r["adjusted_change"]), float(r["adjusted_hw"]))
    model = lambda r: bool(re.search(r"_s\d+", r["policy"]))
    q("long-run: rows, rules, models, flagged", (len(L), sum(not model(r) for r in L), sum(map(model, L)), sum(r["late_growth"] == "True" for r in L)))
    for name, x in (("rules at 0.70 and 0.85", [r for r in L if not model(r) and not r["cell"].endswith("095")]), ("models", [r for r in L if model(r)])):
        q(f"long-run: {name}, number, range of the adjusted change, intervals excluding zero",
          (len(x), num(min(f(r)[0] for r in x)), num(max(f(r)[0] for r in x)), sum(abs(f(r)[0]) > f(r)[1] for r in x)))
    q("long-run: bakery 0.95, rules", [(r["policy"], num(f(r)[0]), num(f(r)[1])) for r in L if r["cell"] == "bakery_2x2_load095"])
    for load in ("070", "085", "095"):
        for kind, x in (("rules", [r for r in L if not model(r) and r["cell"].endswith(load)]), ("models", [r for r in L if model(r) and r["cell"].endswith(load)])):
            if x:
                h = [f(r)[1] for r in x]
                out.append([f"0.{load[1:]}", kind, len(x), sum(r["late_growth"] == "True" for r in x), sum(sum(f(r)) > 0.10 for r in x),
                            num(float(np.median(h))), num(max(h)), sum(float(r["completion_fraction"]) < STABLE for r in x)])
    q("long-run: flagged", [(r["cell"], r["policy"], *map(num, f(r)), r["completion_fraction"]) for r in L if r["late_growth"] == "True"])
    q("long-run: above 0.10 or incomplete", [(r["cell"], r["policy"], *map(num, f(r)), r["completion_fraction"]) for r in L
                                             if f(r)[0] > 0.10 or float(r["completion_fraction"]) < STABLE])
    return ["Load", "Kind", "Checked", "Flagged", "Interval reaches above 10%", "Median half-width", "Largest half-width", "Completion below 99.5%"], out


def sizes(R, q):
    out = []
    for inst, label in INSTANCES.items():
        cfg = R.json(os.path.join(os.path.abspath(R.cfg), "grid", f"{inst}_load085.json"))
        k = [len(servers(s)) for s in cfg["stages"]]
        out.append([label, len(k), ", ".join(map(str, k)), int(np.prod(k)), sum(k), 2 * sum(k)])
    for name in ("bakery_bk50", "electronics_3stage"):
        with open(os.path.join(R.cfg, name + ".json"), encoding="utf-8") as f:
            cfg = json.load(f)
        load = max(1 / cfg["arrival"]["mean"] / sum(1 / m["service_time"]["mean"] for m in servers(s)) for s in cfg["stages"])
        q(f"submitted configuration {name}: bottleneck load, implied holding cost", (num(load), num(implied(cfg))))
    h = [implied(R.json(os.path.join(os.path.abspath(R.cfg), "grid", c + ".json"))) for c in CELLS]
    q("implied holding cost over the 12 cells", (num(min(h)), num(max(h))))
    return ["Instance", "Stages", "Machines per stage", "Routes (flat actions)", "Policy outputs, factorised", "Observation size"], out


def servers(stage):
    return stage["servers"] if isinstance(stage, dict) else stage


def implied(cfg):
    """h' = (w_l / N_l) / (w_c / N_c) of the submitted Balanced reward."""
    nc, _, nl = cfg["norm_constants"]
    return (0.34 / nl) / (0.33 / nc)


def holding(R, q):
    out = []
    for c in [f"{i}_load{l}" for i in SMALL for l in ("070", "085")]:
        rows = R.json(f"tradeoff_{c}.json")["rows"]
        for r in rows:
            out.append([*split(c), f"{r['h']:g}", f"{r['theta']:g}", f"{r['w']:g}", pm(r["cost_per_unit"], 1), pm(r["lead_time"], 1), pm(r["total_cost_rate"])])
        spread = lambda k: num(100 * (max(r[k][0] for r in rows) / min(r[k][0] for r in rows) - 1), 1)
        q(f"{c}: spread over h, cost per job % and lead time %", (spread("cost_per_unit"), spread("lead_time")))
    return ["Instance", "Load", "h", "\u03b8", "w", "Operating cost per job", "Lead time (min)", "Total cost per minute"], out


def greedy(R, q):
    by = {}
    for r in R.json("greedy_eval.json"):
        by.setdefault(r["model"], []).append(r)
    out, unstable = [], []
    for c in LEARN:
        for m in METHODS[:2]:
            g, s = [], []
            rr = R.models(c, m)
            for r in rr:
                x = by[f"{c}_{m.replace(' ', '_')}_s{r['seed']}"]
                if completion(x) >= STABLE:
                    g.append(arr(x)), s.append(arr(r["test"]["best_validation"]))
                else:
                    unstable.append((c, m, r["seed"], num(completion(x), 3)))
            row = ["\u2013"] * 3
            if len(g) > 1:
                g, s = np.array(g), np.array(s)
                d = two_way(g - s)
                row = [num(g.mean()), num(s.mean()), diff(d)]
                q(f"{c}: {m}, most likely action against sampled, %", (num(100 * d[0] / s.mean(), 1, True), "significant" if abs(d[0]) > d[1] else "not significant"))
            out.append([*split(c), m[4:], len(rr) - len(g), *row])
    q("most likely action: models tested, unstable", (len(by), len(unstable)))
    q("most likely action: unstable models and completion", unstable)
    return ["Instance", "Load", "Encoding", "Unstable models (of 5)", "Most likely action", "Sampled actions", "Difference"], out


def diagnostics(R, q):
    rows = R.json("diagnostics.json")

    def group(r):
        if r["kind"] != "model":
            return "noisy" if r["policy"].startswith("noisy:") else "sq"
        return "fact" if "_factorised_" in r["policy"] else "flat"

    def mean(c, g, key):
        return np.mean([r[key] for r in rows if r["cell"] == c and group(r) == g], axis=0)

    two = lambda v: f"{v[0]:.2f} / {np.mean(v[1:]):.2f}"
    out, first, later = [], [], {"noisy": [], "ppo": [], "sq": []}
    for c in LEARN:
        k = [len(x) for x in next(r for r in rows if r["cell"] == c)["share"]]
        a = {g: mean(c, g, "agree_expected_delay") for g in ("noisy", "flat", "fact", "sq")}
        e = {g: mean(c, g, "relative_entropy") for g in ("flat", "fact")}
        out.append([*split(c), ", ".join(map(str, k)), f"{np.mean([1 / x for x in k[1:]]) + 1e-9:.2f}",
                    two(a["noisy"]), two(a["flat"]), two(a["fact"]), two(e["flat"]), two(e["fact"])])
        later["sq"].append(a["sq"].min())
        if c in FIVE:
            first += [a["flat"][0], a["fact"][0]]
            later["noisy"].append(a["noisy"][1:].mean())
            later["ppo"] += [a["flat"][1:].mean(), a["fact"][1:].mean()]
        q(f"{c}: flat more random than factorised at every stage", bool((e["flat"] > e["fact"]).all()))
        if c.endswith("j10c5d1_load085"):
            q("j10c5d1 0.85: flat entropy by stage", [num(x) for x in e["flat"]])
    q("five-stage cells: PPO agreement at the first stage", (num(min(first)), num(max(first))))
    q("five-stage cells: later-stage agreement, noisy rule", (num(min(later["noisy"])), num(max(later["noisy"]))))
    q("five-stage cells: later-stage agreement, PPO", (num(min(later["ppo"])), num(max(later["ppo"]))))
    q("shortest queue: lowest agreement at any stage", num(min(later["sq"])))
    return ["Instance", "Load", "Machines per stage", "Chance, later stages", "Agreement, noisy rule", "Agreement, PPO flat",
            "Agreement, PPO factorised", "Entropy, PPO flat", "Entropy, PPO factorised"], out


def levels(Q, C, q):
    """Tables that compare the two information levels."""
    rules_out, learned_out = [], []
    for c in CELLS:
        a = {n: arr(Q.rules[c][n]) for n in ("ShortestQueue", "NoisyExpectedDelay", "GeneticProgramming", "PerStageShortestQueue", "PerStageShortestExpectedDelay")}
        b = {n: arr(C.rules[c][n]) for n in ("ShortestQueue", "ShortestExpectedDelay", "NoisyExpectedDelay", "TunedComposite", "GeneticProgramming")}
        theta = {l: next(float(r["noise_parameter"]) for r in R.table("searched") if r["cell"] == c) for l, R in (("q", Q), ("c", C))}
        sed, noisy, ref = b["ShortestExpectedDelay"], a["NoisyExpectedDelay"], a["PerStageShortestQueue"]
        d = pct(t_interval(sed - noisy), noisy.mean())
        g = pct(t_interval(sed - ref), ref.mean())
        h = pct(t_interval(noisy - ref), ref.mean())
        star = lambda v: f"{num(v[0], 1, True)} \u00b1 {num(v[1], 1)}" + ("*" if abs(v[0]) > v[1] else "")
        rules_out.append([*split(c), num(a["ShortestQueue"].mean()), f"{num(noisy.mean())} ({theta['q']:g})", num(a["GeneticProgramming"].mean()),
                          num(sed.mean()), num(b["TunedComposite"].mean()), num(b["GeneticProgramming"].mean()), star(d), num(ref.mean()), star(h), star(g)])
        q(f"{c}: theta with committed jobs, and noisy minus shortest expected delay there", (theta["c"], diff(t_interval(b["NoisyExpectedDelay"] - sed))))
        q(f"{c}: per-stage shortest expected delay, and entry rule with committed jobs against it, %",
          (num(a["PerStageShortestExpectedDelay"].mean()), star(pct(t_interval(sed - a["PerStageShortestExpectedDelay"]), a["PerStageShortestExpectedDelay"].mean()))))
        z = arr(Q.rules[c]["ShortestExpectedDelay"])
        q(f"{c}: shortest expected delay, committed against queue, %", star(pct(t_interval(sed - z), z.mean())))
        lt = [arr(x, "lead_time").mean() for x in (Q.rules[c]["NoisyExpectedDelay"], C.rules[c]["ShortestExpectedDelay"], Q.rules[c]["PerStageShortestQueue"])]
        q(f"{c}: lead time of the noisy rule, of the rule with committed jobs, of the per-stage reference", [num(x, 0) for x in lt])
        spread = [b[n].mean() for n in b if n != "ShortestQueue"]
        q(f"{c}: rules with committed jobs except shortest queue, spread %", num(100 * (max(spread) / min(spread) - 1), 1))
        q(f"{c}: committed, searched rules minus shortest expected delay, %",
          {n: star(pct(t_interval(b[n] - sed), sed.mean())) for n in ("NoisyExpectedDelay", "TunedComposite", "GeneticProgramming")})
    for c in LEARN:
        row = [*split(c), Q.models(c, "PPO flat")[0]["routes"]]
        for R in (Q, C):
            y = arr(R.rules[c][REFERENCE[R.level]])
            for m in METHODS:
                x = R.matrix(c, m)
                if not len(x):
                    row.append("")
                    continue
                d = pct(two_way(x - y), y.mean())
                k = len(R.models(c, m))
                near = abs(abs(d[0]) - d[1]) < 0.05
                row.append(f"{num(d[0], 1, True)} \u00b1 {num(d[1], 1)}" + ("*" if abs(d[0]) > d[1] else "") + (f" [{len(x)}]" if len(x) < k else ""))
                if near:
                    q(f"{c}, {R.level}: {m}, close to the limit", tuple(num(z, 3, True) for z in d))
        learned_out.append(row)
        for m in METHODS:
            x, y = C.matrix(c, m), Q.matrix(c, m)
            if len(x) and len(y):
                k = min(len(x), len(y))
                d = pct(two_way(x[:k] - y[:k]), y.mean())
                q(f"{c}: {m}, committed against queue, %", (num(d[0], 1, True), num(d[1], 1), "significant" if abs(d[0]) > d[1] else "not significant"))
    g = {}
    for R in (Q, C):
        for r in R.json("greedy_eval.json"):
            g.setdefault((R.level, r["model"]), []).append(r)
        bad = [m for (l, m), x in g.items() if l == R.level and completion(x) < STABLE]
        q(f"{R.level}: models unstable with the most likely action", (len(bad), sorted({m.split("_PPO")[0] for m in bad})))
    for c in LEARN:                                    # the most likely action with committed jobs, against the rule
        for m in METHODS[:2]:
            x = [arr(g["committed", f"{c}_{m.replace(' ', '_')}_s{r['seed']}"]) for r in C.models(c, m)
                 if completion(g["committed", f"{c}_{m.replace(' ', '_')}_s{r['seed']}"]) >= STABLE]
            y = arr(C.rules[c]["ShortestExpectedDelay"])
            d = pct(two_way(np.array(x) - y), y.mean())
            q(f"{c}, committed: {m} with the most likely action against shortest expected delay, %",
              (len(x), num(d[0], 1, True), num(d[1], 1), "significant" if abs(d[0]) > d[1] else "not significant"))
    for c in LEARN:                                    # the cheapest PPO variant with committed jobs, against the rule
        y, best = arr(C.rules[c]["ShortestExpectedDelay"]), None
        for m in METHODS[:2]:
            sampled = C.matrix(c, m)
            likely = np.array([arr(g["committed", f"{c}_{m.replace(' ', '_')}_s{r['seed']}"]) for r in C.models(c, m)
                               if completion(g["committed", f"{c}_{m.replace(' ', '_')}_s{r['seed']}"]) >= STABLE])
            for label, x in ((f"{m}, sampled actions", sampled), (f"{m}, most likely action", likely)):
                if len(x) and (best is None or x.mean() < best[1].mean()):
                    best = (label, x)
        d = pct(two_way(best[1] - y), y.mean())
        q(f"{c}, committed: cheapest PPO variant against shortest expected delay, %",
          (best[0], num(d[0], 1, True), num(d[1], 1), "significant" if abs(d[0]) > d[1] else "not significant"))
    rel, first = [], 0                                 # the seed used to choose the learning set-up, against the other four
    for R in (Q, C):
        for c in LEARN:
            for m in METHODS[:2]:
                runs = R.models(c, m)
                x = R.matrix(c, m)
                if len(x) < len(runs) or 42 not in [r["seed"] for r in runs]:
                    continue                           # only where all five selected models are stable
                means = dict(zip([r["seed"] for r in runs], x.mean(axis=1)))
                others = [v for k, v in means.items() if k != 42]
                rel.append(100 * (means[42] / np.mean(others) - 1))
                first += means[42] < min(others)
    q("PPO, seed 42 against the mean of the other four seeds, %: cases, mean, lowest, highest, cases in which seed 42 is the cheapest",
      (len(rel), num(np.mean(rel), 2, True), num(min(rel), 1, True), num(max(rel), 1, True), int(first)))
    minutes = [r["train_time_s"] / 60 for R in (Q, C) for r in R.main]      # computing time of the main training runs
    q("main training runs: number, shortest, median and longest in minutes, total in hours",
      (len(minutes), num(min(minutes), 0), num(float(np.median(minutes)), 0), num(max(minutes), 0), num(sum(minutes) / 60, 0)))
    return {"rules_by_level": (["Instance", "Load", "Shortest queue", "Noisy rule (\u03b8)", "Evolved rule", "Shortest expected delay, committed",
                                "Composite rule, committed", "Evolved rule, committed", "Shortest expected delay, committed, against the noisy rule (%)",
                                "Shortest queue at each stage", "Noisy rule above it (%)", "Shortest expected delay, committed, above it (%)"], rules_out),
            "learned_by_level": (["Instance", "Load", "Routes"] + [f"{m}, {l}" for l in ("queue", "committed") for m in METHODS], learned_out)}


TABLES = {"verification": verification, "unstable_rules": unstable_rules, "rules": rules, "learned_policies": learned,
          "training_protocol": ablation, "warm_up": warmup, "long_run": long_run, "instance_sizes": sizes, "holding_cost": holding,
          "most_likely_action": greedy, "policy_diagnostics": diagnostics}


def write(out, tables, quoted):
    os.makedirs(out, exist_ok=True)
    for name, (head, rows) in tables.items():
        with open(os.path.join(out, name + ".csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(head)
            w.writerows(rows)
        print(f"  {name:20s} {len(rows):3d} rows")
    with open(os.path.join(out, "quoted_figures.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["table", "figure", "value"])
        w.writerows(quoted)
    print(f"  {'quoted_figures':20s} {len(quoted):3d} rows -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--queue", default=os.path.join(HERE, "steady_out"))
    ap.add_argument("--committed", default=os.path.join(HERE, "steady_out_committed"))
    ap.add_argument("--verification", default=os.path.join(HERE, "verification_out"))
    ap.add_argument("--configs", default=os.path.join(HERE, os.pardir, "configs"))
    ap.add_argument("--out", default=os.path.join(HERE, "paper"), help="folder for the tables that compare the levels")
    a = ap.parse_args()
    loaded = []
    for folder in (a.queue, a.committed):
        R, quoted, tables = Results(os.path.abspath(folder), os.path.abspath(a.verification), os.path.abspath(a.configs)), [], {}
        two_way.fallbacks = 0
        for name, f in TABLES.items():
            if R.level == "committed" and name in ("training_protocol", "warm_up", "verification", "instance_sizes"):
                continue                               # not tied to a level, or run once at the level "queue"
            tables[name] = f(R, lambda k, v, n=name: quoted.append([n, k, v]))
        quoted.append(["learned_policies", "two_way(): times the fallback variance was used", two_way.fallbacks])
        print(R.level)
        write(os.path.join(R.res, "paper"), tables, quoted)
        loaded.append(R)
    quoted = []
    two_way.fallbacks = 0
    tables = levels(*loaded, lambda k, v: quoted.append(["levels", k, v]))
    quoted.append(["levels", "two_way(): times the fallback variance was used", two_way.fallbacks])
    print("both levels")
    write(a.out, tables, quoted)


if __name__ == "__main__":
    main()
