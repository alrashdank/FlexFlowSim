"""
Driver of the FlexFlowSim page (docs/index.html).

It runs in the visitor's browser under Pyodide and calls the benchmark's own
code: env.py, measure.py, policy_spec.py and steady_train.py are loaded
unchanged from the repository. Nothing here computes a result; it only
chooses what to run, records the state of the line for the picture, and
packs the numbers for the page.
"""
import json
import sys
import time
import types

# Three modules that are imported but not used on this path, and that are not
# available in the browser: gymnasium imports multiprocessing, deap imports
# moocore, and steady_state_eval.py imports pandas for its own tables. Where a
# module cannot be imported, a placeholder takes its name.
class _Unused(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise NotImplementedError(f"{self.__name__}.{name} is not available in the browser")


for _name in ("_multiprocessing", "moocore", "pandas"):
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = _Unused(_name)
        if _name == "_multiprocessing":
            sys.modules[_name].SemLock = type("SemLock", (), {"SEM_VALUE_MAX": 1})
            sys.modules[_name].sem_unlink = lambda name: None

import numpy as np          # noqa: E402
import gymnasium            # noqa: E402
import simpy                # noqa: E402

import measure as M         # noqa: E402
import policy_spec as P     # noqa: E402
import steady_train as S    # noqa: E402


def versions():
    return json.dumps({"python": sys.version.split()[0], "numpy": np.__version__,
                       "simpy": simpy.__version__, "gymnasium": gymnasium.__version__})


def cells():
    """The instances of the benchmark, as the page shows them."""
    out = []
    for cell in sorted(S.SEED_BLOCK):
        cfg = S.load_cell(cell)
        t = S.test_protocol(cell)
        out.append({
            "cell": cell,
            "arrival_mean": float(cfg["arrival"]["mean"]),
            "holding_cost": float(M.HOLDING_COST),
            "protocol": {k: int(t[k]) for k in ("warmup", "window", "cooldown", "reps")},
            "first_seed": int(S.SEED_BLOCK[cell]),
            "stages": [[{"mean": float(m["service_time"]["mean"]), "cost": float(m["processing_cost"])}
                        for m in st["servers"]] for st in cfg["stages"]],
        })
    return json.dumps(out)


def _own_rule(text, seed):
    """A rule typed by the visitor: at each stage the job joins the machine
    with the smallest value of the expression. n jobs at the machine, m mean
    service time, c cost per minute, s position of the stage (0 to 1), e a
    random number (exponential, mean 1), drawn anew for each machine."""
    import gp_rules as G
    names = {"__builtins__": {}, "np": np, "max": np.maximum, "min": np.minimum, "abs": np.abs,
             "sqrt": np.sqrt, "log": np.log, "exp": np.exp}
    func = eval("lambda n, m, c, s, e: (" + text + ")", names)      # the visitor's own text, in the visitor's own browser

    def f(env):
        pol = G.ExpressionRule(env, func, seed=3_000_000 + int(seed))
        return pol.reset, pol.predict
    return f


def _factory(spec, seed):
    if spec.startswith("PerStage"):
        return M.per_stage_factory(spec[len("PerStage"):])
    if spec.startswith("own:"):
        return _own_rule(spec[4:], seed)
    return P.factory(spec, seed)


def _recorded(factory, stride, frames):
    """The same policy, with the state of the line noted at every stride-th
    decision. The policy and the simulator are not changed by it."""
    def f(env):
        reset, act = factory(env)
        k = [0]

        def act2(obs):
            if k[0] % stride == 0:
                frames.append([round(float(env._simpy_env.now), 1)]
                              + [int(v) for v in env._queue_len]
                              + [int(min(v, 1)) for v in env._in_service]
                              + [int(v) for v in env._upstream])
            k[0] += 1
            return act(obs)
        return reset, act2
    return f


def run(cell, spec, info, reps, n_frames, progress=None):
    """Replications 1..reps of the test protocol for one policy. The seeds
    are those of the reference results, so replication r here is replication
    r there. `progress` is called after each replication."""
    if info not in ("queue", "committed"):
        raise ValueError(info)
    M.INFO = info
    spec = str(spec)
    mode = "flat" if spec.startswith(("PerStage", "own:")) else P.action_mode(spec)
    cfg0 = S.load_cell(cell, mode)
    proto = dict(S.test_protocol(cell))
    cfg = M.with_window(cfg0, proto["warmup"], proto["window"], proto["cooldown"], dt=60)
    total = proto["warmup"] + proto["window"] + proto["cooldown"]
    stride = max(1, int(round(total / float(cfg0["arrival"]["mean"]) / max(int(n_frames), 1))))
    rows, frames, t0 = [], [], time.time()
    for r in range(int(reps)):
        seed = S.SEED_BLOCK[cell] + r
        fac = _factory(spec, seed)
        if r == 0 and n_frames:
            fac = _recorded(fac, stride, frames)
        w = M.run_once(cfg, fac, seed)["window"]
        rows.append({"seed": int(seed), "total_cost_rate": float(M.total_cost_rate(w)),
                     "lead_time": float(w["lead_time"]), "time_avg_wip": float(w["time_avg_wip"]),
                     "cost_per_unit": float(w["cost_per_unit"]),
                     "completion_fraction": float(w["completion_fraction"])})
        if progress is not None:
            progress(json.dumps({"done": r + 1, "of": int(reps), "row": rows[-1],
                                 "frames": frames if r == 0 else None}))
    done = float(np.mean([x["completion_fraction"] for x in rows]))
    load = None if spec.startswith(("PerStage", "own:")) else M.largest_machine_load(spec, cfg0)
    stable = bool(done >= 0.995 and (load is None or load < 1.0))
    return json.dumps({"cell": cell, "spec": spec, "information": info, "protocol": proto, "rows": rows,
                       "completion_fraction": done, "largest_machine_load": load, "stable": stable,
                       "frames": frames, "seconds": time.time() - t0})
