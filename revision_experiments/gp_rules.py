"""
Routing rule evolved by genetic programming (T-26-0724 revision).

At each stage the job joins the machine with the smallest value of a priority
function f(n, m, c, s, e). The function is an expression tree evolved by genetic
programming on the steady-state Balanced objective, which is the objective
the agents are trained on. The rule sees only what every other policy sees:

    n   jobs at the machine (waiting plus in service, plus committed jobs still
        upstream when FFS_INFO=committed), from the observation
    m   mean service time of the machine (static parameter)
    c   processing cost per minute of the machine (static parameter)
    s   relative position of the stage (0 = first stage, 1 = last stage)
    e   random noise, a unit exponential drawn per machine at each decision

The noise terminal lets the search express randomised rules: joining the
machine with the smallest e * m is capacity-proportional random routing.

Functions: add, sub, mul, protected division, max, min. Constants are drawn
from [0, 2].

Protocol
  1. Evolve on the tuning replications (the ones used for the tuned composite
     rule), with the shortest-queue, shortest-expected-delay, composite and
     capacity-proportional random forms seeded into the first population.
  2. Re-evaluate the best distinct rules on separate selection
     replications and keep the best one, so that the choice is not fitted to
     the tuning replications.
  3. Test the chosen rule once on the test replications used for every
     other policy.

Usage (repository root):
    python revision_experiments/gp_rules.py
    python revision_experiments/gp_rules.py --cells electronics_2x3x2_load085 --pop 60 --gens 25 --procs 4
"""
import argparse
import json
import operator
import os
import random
import time
from multiprocessing import Pool

import numpy as np
from deap import base, creator, gp, tools

import measure as M
import steady_train as S

CELLS = ["electronics_2x3x2_load085", "cn_j10c5c1_load085", "cn_j10c5d1_load085"]
TUNE = dict(warmup=3_000, window=8_000, cooldown=1_000, reps=4)      # evolution
SELECT = dict(warmup=3_000, window=8_000, cooldown=1_000, reps=8)    # final choice
TUNE_SEED0, SELECT_SEED0 = 8_000_000, 8_500_000
POP, GENS, TOURNAMENT, P_CROSS, P_MUT = 60, 25, 3, 0.8, 0.15
MAX_HEIGHT, ELITE, N_FINALISTS = 5, 2, 5
SIZE_PENALTY = 0.002          # per node, in units of the objective; favours short rules
# Seeded expressions: shortest queue, shortest expected delay, a composite
# with a cost term, capacity-proportional random, and the noisy expected
# delay of noisy_sed.py with two values of its parameter (added after the
# audit of 4 December, where that one-parameter rule beat the evolved rule).
SEEDS = ["n", "add(mul(n, m), m)", "add(mul(n, m), mul(m, add(1.0, mul(0.5, c))))", "mul(e, m)",
         "add(mul(add(n, 1.0), m), mul(mul(mul(1.0, s), m), e))",
         "add(mul(add(n, 1.0), m), mul(mul(mul(8.0, s), m), e))"]
if S.SMOKE:
    TUNE = dict(warmup=200, window=600, cooldown=100, reps=2)
    SELECT = dict(warmup=200, window=600, cooldown=100, reps=2)


# ── primitive set ───────────────────────────────────────────────────────────
def _div(a, b):
    """Protected division: 1 where the divisor is (close to) zero."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(b) > 1e-9, a / np.where(np.abs(b) > 1e-9, b, 1.0), 1.0)


def _const():
    return round(random.uniform(0.0, 2.0), 2)


PSET = gp.PrimitiveSet("MAIN", 5)
PSET.renameArguments(ARG0="n", ARG1="m", ARG2="c", ARG3="s", ARG4="e")
PSET.addPrimitive(np.add, 2, name="add")
PSET.addPrimitive(np.subtract, 2, name="sub")
PSET.addPrimitive(np.multiply, 2, name="mul")
PSET.addPrimitive(_div, 2, name="div")
PSET.addPrimitive(np.maximum, 2, name="max")
PSET.addPrimitive(np.minimum, 2, name="min")
PSET.addEphemeralConstant("const", _const)

creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)


def compile_expr(text):
    return gp.compile(gp.PrimitiveTree.from_string(text, PSET), PSET)


class ExpressionRule(M.StageWiseRule):
    """Stage-wise rule: at each stage, join the machine with the smallest
    f(n, m, c, s, e). Ties go to the first machine listed. The noise e is
    drawn from the rule's own generator, seeded per replication."""

    def __init__(self, env, func, seed=None):
        super().__init__(env, "ShortestExpectedDelay", seed=seed)
        self._f = func
        last = max(len(self._dims) - 1, 1)
        self._pos = [si / last for si in range(len(self._dims))]

    def _route(self, obs):
        nsys = self._counts(obs)
        out = []
        for si, idx in enumerate(self._idx):
            e = self._rng.exponential(size=len(idx))
            v = np.asarray(self._f(nsys[idx], self._mean[si], self._cost[si], self._pos[si], e), dtype=float)
            if v.ndim == 0:                       # expression ignores the machine
                v = np.full(len(idx), float(v))
            out.append(self._first_lowest(np.where(np.isfinite(v), v, np.inf)))
        return tuple(out)


# ── evaluation ──────────────────────────────────────────────────────────────
def runs(cell, text, proto, seeds):
    proto = S.for_load(cell, proto)
    cfg = M.with_window(S.load_cell(cell), proto["warmup"], proto["window"], proto["cooldown"], dt=60)
    norm = cfg["norm_constants"]
    func = compile_expr(text)
    rows = []
    for s in seeds:
        def fac(env):
            pol = ExpressionRule(env, func, seed=3_000_000 + int(s))
            return pol.reset, pol.predict
        w = M.run_once(cfg, fac, s)["window"]
        rows.append({"seed": int(s), "completion_fraction": w["completion_fraction"],
                     "throughput_rate": w["throughput_rate"], "lead_time": w["lead_time"],
                     "time_avg_wip": w["time_avg_wip"], "cost_rate": w["cost_rate"],
                     "cost_per_unit": w["cost_per_unit"],
                     "balanced_reward_per_480min": M.balanced_rate(w, norm),
                     "total_cost_rate": M.total_cost_rate(w), "wip_drift": M.wip_drift(w)})
    return rows


def _score(args):
    cell, text, proto, seed0 = args
    rows = runs(cell, text, proto, [seed0 + i for i in range(proto["reps"])])
    return M.selection_score(rows)


def evolve(cell, pool, pop_size, gens, seed):
    random.seed(seed)
    tb = base.Toolbox()
    tb.register("expr", gp.genHalfAndHalf, pset=PSET, min_=1, max_=3)
    tb.register("individual", tools.initIterate, creator.Individual, tb.expr)
    tb.register("mate", gp.cxOnePoint)
    tb.register("expr_mut", gp.genFull, min_=0, max_=2)
    tb.register("mutate", gp.mutUniform, expr=tb.expr_mut, pset=PSET)
    limit = gp.staticLimit(key=operator.attrgetter("height"), max_value=MAX_HEIGHT)
    tb.decorate("mate", limit)
    tb.decorate("mutate", limit)

    pop = [creator.Individual(gp.PrimitiveTree.from_string(t, PSET)) for t in SEEDS]
    pop += [tb.individual() for _ in range(pop_size - len(pop))]
    cache, history = {}, []

    def evaluate(individuals):
        todo = sorted({str(i) for i in individuals} - set(cache))
        for text, val in zip(todo, pool.map(_score, [(cell, t, TUNE, TUNE_SEED0) for t in todo])):
            cache[text] = val
        for ind in individuals:
            ind.fitness.values = (cache[str(ind)] - SIZE_PENALTY * len(ind),)

    evaluate(pop)
    for g in range(gens + 1):
        best = max(pop, key=lambda i: i.fitness.values[0])
        history.append({"generation": g, "best_score": cache[str(best)], "best_size": len(best),
                        "best_expression": str(best), "distinct_evaluated": len(cache)})
        print(f"  {cell} generation {g:2d}: best {cache[str(best)]:8.3f}  size {len(best):2d}  "
              f"{str(best)}", flush=True)
        if g == gens:
            break
        elite = [tb.clone(i) for i in tools.selBest(pop, ELITE)]
        children = [tb.clone(i) for i in tools.selTournament(pop, pop_size - ELITE, TOURNAMENT)]
        for a, b in zip(children[::2], children[1::2]):
            if random.random() < P_CROSS:
                tb.mate(a, b)
        for c in children:
            if random.random() < P_MUT:
                tb.mutate(c)
        evaluate(children)
        pop = elite + children

    # finalists: the best distinct behaviours. Expressions with the same tuning
    # score are variants of one rule; the shortest of each is kept.
    def size(t):
        return len(gp.PrimitiveTree.from_string(t, PSET))
    groups = {}
    for t in cache:
        k = round(cache[t], 9)
        if k not in groups or size(t) < size(groups[k]):
            groups[k] = t
    ranked = sorted(groups.values(), key=lambda t: cache[t] - SIZE_PENALTY * size(t), reverse=True)[:N_FINALISTS]
    sel = pool.map(_score, [(cell, t, SELECT, SELECT_SEED0) for t in ranked])
    finalists = [{"expression": t, "tuning_score": cache[t], "selection_score": v}
                 for t, v in zip(ranked, sel)]
    chosen = max(finalists, key=lambda f: f["selection_score"])
    return chosen, finalists, history, len(cache)


def _arrivals(cell, n_eval, n_finalists):
    """Search budget in simulated arrivals: every distinct expression on the
    tuning replications, and the finalists on the selection replications."""
    lam = 1.0 / S.load_cell(cell)["arrival"]["mean"]
    minutes = lambda p: sum(S.for_load(cell, p)[k] for k in ("warmup", "window", "cooldown"))
    return (n_eval * TUNE["reps"] * minutes(TUNE) + n_finalists * SELECT["reps"] * minutes(SELECT)) * lam


def show(cell, name, rows, extra=""):
    print(f"{cell:28s} {name:22s} lead time {np.mean([r['lead_time'] for r in rows]):7.1f}  "
          f"cost/unit {np.mean([r['cost_per_unit'] for r in rows]):6.1f}  "
          f"total cost rate {np.mean([r['total_cost_rate'] for r in rows]):7.2f}  "
          f"completion {np.mean([r['completion_fraction'] for r in rows]):.3f} {extra}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=CELLS)
    ap.add_argument("--pop", type=int, default=POP)
    ap.add_argument("--gens", type=int, default=GENS)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    os.makedirs(S.OUT, exist_ok=True)
    with Pool(a.procs) as pool:
        for cell in a.cells:
            t0 = time.time()
            chosen, finalists, history, n_eval = evolve(cell, pool, a.pop, a.gens, a.seed)
            test_seeds = [S.SEED_BLOCK[cell] + r for r in range(S.TEST["reps"])]
            test = runs(cell, chosen["expression"], S.TEST, test_seeds)
            show(cell, "GeneticProgramming", test, f"f = {chosen['expression']}")
            with open(os.path.join(S.OUT, f"rules_{cell}__gp.json"), "w") as f:
                json.dump({"GeneticProgramming": test}, f)
            with open(os.path.join(S.OUT, f"gp_{cell}.json"), "w") as f:
                json.dump({"chosen": chosen, "finalists": finalists, "history": history,
                           "settings": {"population": a.pop, "generations": a.gens, "tournament": TOURNAMENT,
                                        "p_crossover": P_CROSS, "p_mutation": P_MUT, "max_height": MAX_HEIGHT,
                                        "elite": ELITE, "size_penalty_per_node": SIZE_PENALTY,
                                        "seeded_expressions": SEEDS, "random_seed": a.seed,
                                        "tuning_replications": TUNE["reps"],
                                        "selection_replications": SELECT["reps"]},
                           "distinct_expressions_evaluated": n_eval,
                           "simulated_arrivals_for_tuning": _arrivals(cell, n_eval, len(finalists)),
                           "minutes": (time.time() - t0) / 60}, f, indent=1)


if __name__ == "__main__":
    main()
