"""
Shared helpers for the T-26-0724 revision experiments:
load-controlled configurations, measurement windows and replicated runs.
"""
import copy
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from env import FlexFlowSimEnv, load_config  # noqa: E402
import baselines as B  # noqa: E402

BALANCED = (0.33, 0.33, 0.34)

# Information available when a job is released (FFS_INFO, set by run_grid.py
# --info):
#   "queue"      jobs waiting and in service at every machine (default)
#   "committed"  the same, plus the jobs already routed to a machine that are
#                still at an earlier stage. The controller chose those routes.
# Rules and learned policies always see the same information. For rules, the
# number of jobs n at a machine then includes the committed ones.
INFO = os.environ.get("FFS_INFO", "queue")
if INFO not in ("queue", "committed"):
    raise ValueError(f"FFS_INFO must be queue or committed, not {INFO}")


def jobs_at(env, obs):
    """Number of jobs at every machine, from the observation: waiting plus in
    service, plus committed jobs still upstream when they are observed."""
    n = env._total_servers
    jobs = obs[:n].astype(np.float64) * env._max_queue + obs[n:2 * n]
    if env._observe_committed:      # whole numbers again, so that ties are true ties
        return np.rint(jobs + obs[2 * n:].astype(np.float64) * env._max_queue)
    return jobs


STATE_FREE = ("Random", "RoundRobin", "ProportionalRandom", "FastServerFirst", "SPT", "LPT", "CostMinimising")


def largest_machine_load(rule, cfg):
    """Largest machine load implied by the routing fractions of a rule that
    ignores the state; None for any other policy."""
    if rule not in STATE_FREE:
        return None
    from steady_state_eval import static_max_load
    return static_max_load(rule, cfg)


def is_stable(rule, cfg, completion, limit=0.995):
    """The stability criterion of the paper, for every table and tool: the
    mean completion fraction is at least 99.5%, and for a rule that ignores
    the state no machine is offered a load of 1 or more."""
    load = largest_machine_load(rule, cfg)
    return bool(completion >= limit and (load is None or load < 1.0))


def stage_capacities(cfg):
    """Nominal stage capacities in jobs per minute (sum of service rates)."""
    return [sum(1.0 / float(s["service_time"]["mean"]) for s in st["servers"])
            for st in cfg["stages"]]


def with_load(cfg, load):
    """Copy of cfg whose arrival rate gives the stated load at the
    bottleneck stage (arrival rate = load x smallest stage capacity)."""
    cfg = copy.deepcopy(cfg)
    caps = stage_capacities(cfg)
    lam = load * min(caps)
    cfg["arrival"] = {"distribution": "exponential", "mean": 1.0 / lam}
    cfg["dedicated_arrival_rng"] = True
    meta = dict(cfg.get("_metadata", {}))
    meta.update({"bottleneck_load": load,
                 "stage_loads": [round(lam / c, 4) for c in caps],
                 "arrival_rate_per_min": lam})
    cfg["_metadata"] = meta
    return cfg


def with_window(cfg, warmup, window, cooldown, dt=None, parts=2):
    """Copy of cfg run for warmup + window + cooldown minutes, with
    statistics collected on the window only. The window is split into
    `parts` equal parts for the stationarity diagnostic."""
    cfg = copy.deepcopy(cfg)
    cfg["max_time"] = float(warmup + window + cooldown)
    cfg["measurement"] = {"warmup": float(warmup), "cooldown": float(cooldown), "parts": int(parts)}
    if dt is not None:
        cfg["dt"] = float(dt)   # only affects the legacy sampled accounting
    return cfg


def exponential_services(cfg):
    """Copy of cfg with every service time exponential at the same mean."""
    cfg = copy.deepcopy(cfg)
    for st in cfg["stages"]:
        for s in st["servers"]:
            s["service_time"] = {"distribution": "exponential",
                                 "mean": float(s["service_time"]["mean"])}
    return cfg


class StageWiseRule:
    """Stage-by-stage form of the routing rules.

    The published rules score every complete route, which costs time
    proportional to the product of the servers per stage. Each score is a
    sum of per-stage terms, so the best route is found by choosing the best
    server at each stage separately. This class does that; for the
    deterministic rules it returns exactly the route the published rule
    returns (checked in test_factorised.py). It works with both the flat and
    the factorised action space.
    """
    KINDS = ("ShortestQueue", "LeastUtilised", "ProportionalRandom", "Random",
             "RoundRobin", "FastServerFirst", "SPT", "LPT", "CostMinimising",
             "ShortestExpectedDelay", "Composite", "EntryStateHybrid")

    def __init__(self, env, kind, seed=None, weights=None):
        """weights = (w_service, w_cost) for kind "Composite": at each stage
        the job goes to the server with the smallest
            n * m  +  w_service * m  +  w_cost * c * m
        where n is the number of jobs at the server, m its mean service time
        and c its processing cost per minute. The three terms are the expected
        wait, the job's own service time and its processing cost.
        "ShortestExpectedDelay" is the special case (1, 0)."""
        if kind not in self.KINDS:
            raise ValueError(kind)
        self.env, self.kind = env, kind
        self._w = (1.0, 0.0) if kind == "ShortestExpectedDelay" else tuple(weights or (1.0, 0.0))
        self._maxq = float(env.cfg["max_queue"])
        self._rng = np.random.default_rng(seed)
        self._dims = list(env._servers_per_stage)
        self._idx = [[env._flat_idx[(si, sj)] for sj in range(m)] for si, m in enumerate(self._dims)]
        self._mean = [np.array([float(s["service_time"]["mean"]) for s in st["servers"]]) for st in env._stages]
        self._cost = [np.array([float(s["processing_cost"]) for s in st["servers"]]) for st in env._stages]
        self._mean32 = [m.astype(np.float32) for m in self._mean]
        self._prob = [(1 / m) / (1 / m).sum() for m in self._mean]
        self._n_routes = int(np.prod(self._dims))
        self._k = 0

    def reset(self):
        self._k = 0

    def _counts(self, obs):
        return jobs_at(self.env, obs)

    def _first_lowest(self, v):
        """Index of the smallest value, the first machine listed on a tie.
        With committed jobs observed, the values are rounded first, so that
        a tie such as 5 x 4 = 4 x 5 does not depend on the last binary digit."""
        return int(np.argmin(np.round(v, 9) if self.env._observe_committed else v))

    def _route(self, obs):
        k = self.kind
        n = self.env._total_servers
        if k in ("ShortestQueue", "LeastUtilised"):
            # published form (scaled queue plus busy flag); same order of machines
            load = (self._counts(obs) if self.env._observe_committed
                    else obs[:n] + obs[n:2 * n])
            out = []
            for si, idx in enumerate(self._idx):
                # single precision, as in the published rule, so that exact
                # ties are broken the same way (first server listed)
                v = load[idx] * self._mean32[si] if k == "LeastUtilised" else load[idx]
                out.append(int(np.argmin(v)))
            return tuple(out)
        if k in ("ShortestExpectedDelay", "Composite"):
            ws, wc = self._w
            nsys = self._counts(obs)
            return tuple(self._first_lowest(nsys[idx] * self._mean[si] + ws * self._mean[si]
                                            + wc * self._cost[si] * self._mean[si])
                         for si, idx in enumerate(self._idx))
        if k == "EntryStateHybrid":
            # State-based choice only where the state is current (the first
            # stage, which the job joins immediately); capacity-proportional
            # random at later stages, whose queues will have changed by the
            # time the job reaches them.
            nsys = self._counts(obs)
            first = int(np.argmin((nsys[self._idx[0]] + 1.0) * self._mean[0]))
            return (first,) + tuple(int(self._rng.choice(len(p), p=p)) for p in self._prob[1:])
        if k == "ProportionalRandom":
            return tuple(int(self._rng.choice(len(p), p=p)) for p in self._prob)
        if k == "Random":
            return tuple(int(self._rng.integers(m)) for m in self._dims)
        if k == "RoundRobin":
            r = tuple(int(x) for x in np.unravel_index(self._k % self._n_routes, self._dims))
            self._k += 1
            return r
        if k == "FastServerFirst":
            return tuple(0 for _ in self._dims)
        if k == "SPT":
            return tuple(int(np.argmin(m)) for m in self._mean)
        if k == "LPT":
            return tuple(int(np.argmax(m)) for m in self._mean)
        return tuple(int(np.argmin(c)) for c in self._cost)     # CostMinimising

    def predict(self, obs):
        route = self._route(obs)
        if self.env._action_mode == "factorised":
            return np.array(route)
        return self.env._route_index[route]


def make_rule(name, env, seed, stagewise=None):
    """Published rule objects by default; the stage-wise form when asked for
    or when the environment uses the factorised action space."""
    if stagewise is None:
        stagewise = env._action_mode == "factorised"
    if stagewise:
        return StageWiseRule(env, name, seed)
    if name == "Random":
        return B.RandomPolicy(env=env, seed=seed)
    if name in B.EXTRA_POLICIES:
        return B.EXTRA_POLICIES[name](env=env, seed=seed)
    return B.BASELINE_POLICIES[name](env=env)


def run_once(cfg, act_factory, seed, mode="arrival", weights=BALANCED):
    """One replication. act_factory(env) returns (reset_fn, act_fn).
    Returns the end-of-run info dict (with info['window'])."""
    env = FlexFlowSimEnv(config=cfg, weights=weights, decision_mode=mode)
    reset_fn, act = act_factory(env)
    if reset_fn:
        reset_fn()
    obs, info = env.reset(seed=int(seed))
    while True:
        obs, r, term, trunc, info = env.step(act(obs))
        if term or trunc:
            break
    return info


def rule_factory(name, policy_seed, stagewise=None):
    def f(env):
        pol = make_rule(name, env, policy_seed, stagewise)
        return pol.reset, pol.predict
    return f


def per_stage_factory(kind="ShortestExpectedDelay"):
    """Reference with current information: the machine is chosen when the
    job reaches each stage, by shortest expected delay or shortest queue on
    the state at that moment. This is not a policy of the benchmark problem,
    in which the route is fixed at entry; it measures what fixing the route
    at entry costs."""
    def f(env):
        idx = [[env._flat_idx[(si, sj)] for sj in range(m)] for si, m in enumerate(env._servers_per_stage)]
        mean = [np.array([float(sv["service_time"]["mean"]) for sv in st["servers"]]) for st in env._stages]

        def router(si):
            n = np.array([env._queue_len[i] + min(env._in_service[i], 1.0) for i in idx[si]], dtype=float)
            return int(np.argmin((n + 1.0) * mean[si] if kind == "ShortestExpectedDelay" else n))
        env.set_stage_router(router)
        if env._action_mode == "factorised":
            return None, (lambda obs: np.zeros(len(env._servers_per_stage), dtype=int))
        return None, (lambda obs: 0)
    return f


HOLDING_COST = 1.0      # cost units per job in the system per minute
OBJECTIVE = "holding"   # "holding": total_cost_rate (revision); "balanced": submitted reward (earlier runs)


def selection_score(rows):
    """Mean score over replications for tuning and model selection; higher
    is better."""
    if OBJECTIVE == "holding":
        return -float(np.mean([r["total_cost_rate"] for r in rows]))
    return float(np.mean([r["balanced_reward_per_480min"] for r in rows]))


def total_cost_rate(window, h=None):
    """Objective of the revision: long-run operating cost per minute plus a
    holding cost h per job in the system. Lower is better."""
    return window["cost_rate"] + (HOLDING_COST if h is None else h) * window["time_avg_wip"]


def wip_drift(window):
    """Quick indicator: relative change of the time-average work in process
    from the first to the last part of the window (two halves by default).
    With 10 replications its interval is wide; the long-run check below is
    the criterion."""
    p = window["wip_parts"]
    return (p[-1] - p[0]) / max(window["time_avg_wip"], 1e-9)


def stationarity(drifts):
    """Mean drift over replications and its 95% half-width."""
    mean, half = mean_ci(drifts)
    return {"mean": mean, "half_width": half}


# Long-run check. A completion fraction near one does not exclude slow growth
# of the queues, and a learned policy can degrade late, in states it rarely
# met in training. Each reported policy is run on the test replications with
# a window three times as long, split in three, and the work in process in
# the last third is compared with the first third (symmetric relative change,
# which has mean zero for a stationary policy). All policies face the same
# arrivals in a replication, and work in process at high load is sensitive
# to the realised arrival rate, so the same statistic for capacity-
# proportional random routing is used as a control variate: that rule is
# stationary by construction (every machine carries its stage load, which is
# below one), so its expected change is zero.
LONG_FACTOR, LONG_PARTS, LONG_LIMIT, LONG_REFERENCE = 3, 3, 0.10, "ProportionalRandom"


def sym_change(first, last):
    return 2.0 * (last - first) / max(first + last, 1e-9)


def long_run(cfg0, proto, seeds, make_factory):
    """make_factory(seed) -> act factory for run_once. One row per seed."""
    cfg = with_window(cfg0, proto["warmup"], LONG_FACTOR * proto["window"], proto["cooldown"],
                      dt=60, parts=LONG_PARTS)
    rows = []
    for s in seeds:
        w = run_once(cfg, make_factory(s), s)["window"]
        p = w["wip_parts"]
        rows.append({"seed": int(s), "wip_first": p[0], "wip_last": p[-1], "change": sym_change(p[0], p[-1]),
                     "completion_fraction": w["completion_fraction"], "lead_time": w["lead_time"]})
    return rows


def long_run_verdict(policy_rows, control_rows, limit=LONG_LIMIT):
    """Change of work in process from the first to the last third, adjusted
    with the control rule on the same replications (regression control
    variate with known mean zero; interval from the intercept, n - 2 degrees
    of freedom). "late_growth": the adjusted change is above the limit and
    its 95% interval lies above zero. Not flagged does not prove
    stationarity; the interval says how tightly the change is bounded."""
    from scipy import stats
    ctrl = {r["seed"]: sym_change(r["wip_first"], r["wip_last"]) for r in control_rows}
    y = np.array([sym_change(r["wip_first"], r["wip_last"]) for r in policy_rows])
    x = np.array([ctrl[r["seed"]] for r in policy_rows])
    n = len(y)
    raw, raw_hw = mean_ci(y)
    sxx = float(((x - x.mean()) ** 2).sum())
    if n < 4 or sxx <= 0 or np.allclose(x, y):
        return {"change": raw, "change_hw": raw_hw, "adjusted_change": raw, "adjusted_hw": raw_hw,
                "slope": float("nan"), "late_growth": bool(raw > limit and raw - raw_hw > 0.0),
                "largest_ratio": float(max(r["wip_last"] / max(r["wip_first"], 1e-9) for r in policy_rows))}
    b = float(((x - x.mean()) * (y - y.mean())).sum() / sxx)
    a = float(y.mean() - b * x.mean())
    res = y - a - b * x
    se = float(np.sqrt((res ** 2).sum() / (n - 2) * (1.0 / n + x.mean() ** 2 / sxx)))
    hw = float(stats.t.ppf(0.975, n - 2) * se)
    return {"change": raw, "change_hw": raw_hw, "adjusted_change": a, "adjusted_hw": hw, "slope": b,
            "late_growth": bool(a > limit and a - hw > 0.0),
            "largest_ratio": float(max(r["wip_last"] / max(r["wip_first"], 1e-9) for r in policy_rows))}


def balanced_rate(window, norm, weights=BALANCED, scale=10.0, per=480.0):
    """Submitted Balanced reward expressed as a steady-state rate per `per`
    minutes, computed from window statistics."""
    w = weights
    return scale * per * (-w[0] * window["cost_rate"] / norm[0]
                          + w[1] * window["throughput_rate"] / norm[1]
                          - w[2] * window["time_avg_wip"] / norm[2])


def mean_ci(x):
    """Mean and 95% t half-width across replications."""
    from scipy import stats
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return float(x.mean()), float("nan")
    return float(x.mean()), float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n))
