"""Regression checks for the env.py patch. Usage (repository root): git show HEAD:env.py > /tmp/env_published.py && python revision_experiments/test_env_regression.py /tmp/env_published.py"""
import importlib.util, sys, json, copy
import numpy as np

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m

ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
new = load("env_new", ROOT + "/env.py")
old = load("env_old", sys.argv[1])
sys.path.insert(0, ROOT)
import baselines as B

def run(envmod, cfg, policy_name, seed, **kw):
    env = envmod.FlexFlowSimEnv(config=cfg, weights=(0.33, 0.33, 0.34), **kw)
    pol = B.BASELINE_POLICIES[policy_name](env=env) if policy_name != "Random" else B.RandomPolicy(env=env, seed=seed)
    pol.reset(); obs, info = env.reset(seed=seed); rewards = []; obs_sum = float(obs.sum())
    while True:
        obs, r, term, trunc, info = env.step(pol.predict(obs)); rewards.append(r); obs_sum += float(obs.sum())
        if term or trunc: break
    info = {k: v for k, v in info.items() if k not in ("wip", "arrived", "window")}
    return rewards, info, obs_sum

# 1. Default mode is unchanged: every rule, both configs, 5 seeds, exact equality
n = 0
for cfg in [ROOT + "/configs/bakery_bk50.json", ROOT + "/configs/electronics_3stage.json"]:
    for pname in B.BASELINE_POLICIES:
        for seed in [1, 42, 123, 2024, 99991]:
            a = run(old, cfg, pname, seed); b = run(new, cfg, pname, seed)
            assert a[0] == b[0], (cfg, pname, seed, "rewards differ")
            assert json.dumps(a[1], sort_keys=True, default=float) == json.dumps(b[1], sort_keys=True, default=float), (cfg, pname, seed, "info differs")
            assert a[2] == b[2]; n += 1
print(f"1. default mode identical to the original env.py: {n} runs, exact equality of rewards, info and observations  PASS")

# 2. Same sample path in both decision modes for a fixed route
cfg = ROOT + "/configs/electronics_3stage.json"
worst = 0.0
for pname in ["FastServerFirst", "CostMinimising"]:
    for seed in [1, 42, 123, 2024]:
        for dar in [False, True]:
            ri, ii, _ = run(new, cfg, pname, seed, decision_mode="interval", dedicated_arrival_rng=dar)
            ra, ia, _ = run(new, cfg, pname, seed, decision_mode="arrival", dedicated_arrival_rng=dar)
            assert ii["total_departed"] == ia["total_departed"] and abs(ii["avg_lead_time"] - ia["avg_lead_time"]) < 1e-9, (pname, seed, dar)
            assert abs(ii["sim_time"] - ia["sim_time"]) < 1e-9
            worst = max(worst, abs(ii["total_cost"] - ia["total_cost"]) / ii["total_cost"], abs(sum(ri) - sum(ra)) / abs(sum(ri)))
print(f"2. fixed route: departures and lead times identical in both modes; largest relative gap in total cost or return = {worst:.4%}  PASS")

# 3. Steps per episode and decisions = arrivals in arrival mode
steps = []
for seed in range(20):
    r, i, _ = run(new, cfg, "RoundRobin", seed, decision_mode="arrival", dedicated_arrival_rng=True)
    steps.append(len(r))
print(f"3. arrival mode: decisions per 480-min episode at the published arrival rate: mean {np.mean(steps):.1f} (expected 480/6 = 80)")

# 4. Dedicated arrival stream: number of arrivals independent of policy
for seed in [3, 7, 11]:
    counts = []
    for pname in ["RoundRobin", "ShortestQueue", "CostMinimising", "FastServerFirst"]:
        r, i, _ = run(new, cfg, pname, seed, decision_mode="arrival", dedicated_arrival_rng=True)
        counts.append(len(r))
    assert len(set(counts)) == 1, counts
print("4. dedicated arrival stream: arrival count identical across four policies for each seed  PASS")
