"""
Policy specifications shared by benchmark.py and long_run_check.py
(T-26-0724 revision).

    <RuleName>            built-in rule (ShortestQueue, ShortestExpectedDelay, ProportionalRandom, ...)
    noisy:<theta>         shortest expected delay with noise growing along the line
    expr:<expression>     priority function of n, m, c, s, e (gp_rules.py)
    composite:<w1>,<w2>   the composite rule n m + w1 m + w2 c m (tuned_rules.py)
    model:<path>          saved Stable-Baselines3 model (PPO: actions sampled; DQN: greedy)
    <module>:<function>   user policy: function(env) returns an object with predict(obs)
                          and optionally reset()
"""
import importlib
import os

import measure as M


def action_mode(spec):
    """Action encoding the environment must use for this policy."""
    return "factorised" if spec.startswith("model:") and "_factorised_" in spec else "flat"


def factory(spec, seed):
    """Act factory f(env) -> (reset, act) for measure.run_once."""
    if spec.startswith("noisy:") or spec.startswith("expr:"):
        import gp_rules as G
        import noisy_sed as N
        text = N.expression(float(spec[6:])) if spec.startswith("noisy:") else spec[5:]
        func = G.compile_expr(text)

        def f(env):
            pol = G.ExpressionRule(env, func, seed=3_000_000 + int(seed))
            return pol.reset, pol.predict
        return f
    if spec.startswith("composite:"):
        ws, wc = (float(v) for v in spec[10:].split(","))

        def f(env):
            pol = M.StageWiseRule(env, "Composite", weights=(ws, wc))
            return pol.reset, pol.predict
        return f
    if spec.startswith("model:"):
        import torch
        from stable_baselines3 import DQN, PPO
        path = spec[6:]
        torch.set_num_threads(1)
        dqn = "_DQN_" in os.path.basename(os.path.dirname(path) or path)
        model = (DQN if dqn else PPO).load(path)
        torch.manual_seed(int(seed))          # after loading, which seeds torch itself
        fact = action_mode(spec) == "factorised"
        conv = (lambda a: a) if fact else (lambda a: int(a))
        return lambda env: (None, lambda obs: conv(model.predict(obs, deterministic=dqn)[0]))
    if ":" in spec:
        mod, fn = spec.split(":", 1)
        make = getattr(importlib.import_module(mod), fn)

        def f(env):
            pol = make(env)
            return getattr(pol, "reset", None), pol.predict
        return f
    return M.rule_factory(spec, 3_000_000 + int(seed), stagewise=True)
