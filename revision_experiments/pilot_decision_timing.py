"""
Pilot for the T-26-0724 revision: decision timing versus discounting.

One load-controlled cell (electronics topology, bottleneck load 0.85), the
submitted reward, the submitted routing problem (complete route fixed at
entry), and a 2 x 2 design:

    arm  decision timing   discount            horizon in simulated time
    A    every minute      0.95 per minute     ~20 min   (as submitted)
    B    per arrival       0.95**IAT           ~20 min   (timing only)
    C    every minute      0.99**(1/IAT)       ~100 arrivals (discount only)
    D    per arrival       0.99 per arrival    ~100 arrivals (both)

IAT is the mean inter-arrival time of the cell, so A/B and C/D discount the
same amount of simulated time per unit of clock time.

Every policy (rules and agents) sees the same observation vector at each of
its decisions and is evaluated on the same held-out test seeds, with arrival
times drawn from a dedicated stream so they do not depend on the policy.

Usage (from the repository root):
    python revision_experiments/pilot_decision_timing.py cell
    python revision_experiments/pilot_decision_timing.py rules
    python revision_experiments/pilot_decision_timing.py train --arm A --algo PPO --seed 42
    python revision_experiments/pilot_decision_timing.py table
"""

import argparse
import copy
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from env import FlexFlowSimEnv, load_config  # noqa: E402
import baselines as B  # noqa: E402

OUT = os.path.join(HERE, "pilot_out")
CELL_PATH = os.path.join(ROOT, "configs", "electronics_3stage_load085.json")
BASE_CFG = os.path.join(ROOT, "configs", "electronics_3stage.json")

LOAD = 0.85
WEIGHTS = (0.33, 0.33, 0.34)          # Balanced scenario, as submitted
TRAIN_EPISODES = 500                   # as submitted
TRAIN_SEEDS = [42, 123, 256]
N_CHECKPOINTS = 10
N_VAL = 15
N_TEST = 50

# Held-out seeds: validation and test sets are disjoint from each other and
# are never used for training.
_rs = np.random.default_rng(20261204)
VAL_SEEDS = [int(s) for s in _rs.integers(10**6, 2**31, size=N_VAL)]
TEST_SEEDS = [int(s) for s in _rs.integers(10**6, 2**31, size=N_TEST)]
assert not set(VAL_SEEDS) & set(TEST_SEEDS)


# ─────────────────────────────────────────────────────────────────────
# Cell construction
# ─────────────────────────────────────────────────────────────────────
def stage_capacities(cfg):
    """Nominal capacity of each stage in jobs per minute (sum of 1/mean)."""
    return [sum(1.0 / float(s["service_time"]["mean"]) for s in st["servers"])
            for st in cfg["stages"]]


def build_cell():
    cfg = load_config(BASE_CFG)
    caps = stage_capacities(cfg)
    bottleneck = int(np.argmin(caps))
    iat = 1.0 / (LOAD * caps[bottleneck])
    cfg = copy.deepcopy(cfg)
    cfg["arrival"]["mean"] = round(iat, 4)
    cfg["dedicated_arrival_rng"] = True
    cfg["_metadata"] = {
        "name": "Electronics 3-stage, load-controlled pilot cell",
        "bottleneck_stage": cfg["stages"][bottleneck].get("name", bottleneck),
        "bottleneck_load": LOAD,
        "stage_loads": [round(1.0 / iat / c, 3) for c in caps],
        "notes": "Arrival mean derived from stage capacity; everything else "
                 "as in electronics_3stage.json.",
    }
    # Normalisation constants: same procedure as calibrate.py (random-policy
    # rollouts, interval mode), with 20 seeded episodes instead of 5.
    cal = copy.deepcopy(cfg)
    cal["norm_constants"] = [1.0, 1.0, 1.0]
    env = FlexFlowSimEnv(config=cal, weights=WEIGHTS)
    pol = B.RandomPolicy(env=env, seed=777)
    seeds = np.random.default_rng(777).integers(0, 2**31, size=20)
    cost, dep, lt = [], [], []
    for s in seeds:
        obs, info = env.reset(seed=int(s))
        while True:
            obs, r, term, trunc, info = env.step(pol.predict(obs))
            if term or trunc:
                break
        cost.append(info["total_cost"]); dep.append(info["total_departed"])
        lt.append(info["avg_lead_time"])
    cfg["norm_constants"] = [float(round(np.mean(cost), -1)),
                             float(round(np.mean(dep), 0)),
                             float(round(np.mean(dep) * np.mean(lt), -1))]
    with open(CELL_PATH, "w") as f:
        json.dump(cfg, f, indent=2)
    print("cell written:", CELL_PATH)
    print("  mean inter-arrival:", cfg["arrival"]["mean"], "min;",
          "stage loads:", cfg["_metadata"]["stage_loads"])
    print("  norm_constants:", cfg["norm_constants"])
    return cfg


def cell_iat():
    return float(load_config(CELL_PATH)["arrival"]["mean"])


def arms():
    iat = cell_iat()
    return {
        "A": {"mode": "interval", "gamma": 0.95, "label": "every minute, 0.95/min (as submitted)"},
        "B": {"mode": "arrival", "gamma": 0.95 ** iat, "label": "per arrival, same horizon as A"},
        "C": {"mode": "interval", "gamma": 0.99 ** (1.0 / iat), "label": "every minute, same horizon as D"},
        "D": {"mode": "arrival", "gamma": 0.99, "label": "per arrival, 0.99/arrival"},
    }


def make_env(mode):
    return FlexFlowSimEnv(config=CELL_PATH, weights=WEIGHTS, decision_mode=mode)


# ─────────────────────────────────────────────────────────────────────
# Evaluation (identical for rules and agents)
# ─────────────────────────────────────────────────────────────────────
def run_episodes(act, env, seeds, on_reset=None):
    rows = []
    for s in seeds:
        if on_reset:
            on_reset()
        obs, info = env.reset(seed=int(s))
        ret, n_dec = 0.0, 0
        while True:
            obs, r, term, trunc, info = env.step(act(obs))
            ret += r; n_dec += 1
            if term or trunc:
                break
        dep = info["total_departed"]
        rows.append({
            "seed": int(s), "return": ret, "throughput": dep,
            "total_cost": info["total_cost"],
            "cost_per_unit": info["total_cost"] / max(dep, 1),
            "lead_time_departed": info["avg_lead_time"],
            "unfinished": info["wip"], "decisions": n_dec,
        })
    return rows


def summarise(rows):
    keys = ["return", "throughput", "total_cost", "cost_per_unit",
            "lead_time_departed", "unfinished"]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def agent_act(model):
    return lambda obs: int(model.predict(obs, deterministic=True)[0])


# ─────────────────────────────────────────────────────────────────────
# Rules
# ─────────────────────────────────────────────────────────────────────
def eval_rules():
    os.makedirs(OUT, exist_ok=True)
    out = {}
    for mode in ["interval", "arrival"]:
        env = make_env(mode)
        for name, cls in B.BASELINE_POLICIES.items():
            pol = cls(env=env, seed=4242) if name == "Random" else cls(env=env)
            rows = run_episodes(pol.predict, env, TEST_SEEDS, on_reset=pol.reset)
            out[f"{name}|{mode}"] = {"rule": name, "mode": mode,
                                     "summary": summarise(rows), "rows": rows}
            s = out[f"{name}|{mode}"]["summary"]
            print(f"{mode:8s} {name:16s} return={s['return']:7.3f} tp={s['throughput']:5.1f} "
                  f"cpu={s['cost_per_unit']:6.1f} unfinished={s['unfinished']:5.1f}")
    with open(os.path.join(OUT, "rules.json"), "w") as f:
        json.dump(out, f)


# ─────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────
def hyperparams(algo, steps_per_episode, gamma):
    """Submitted hyperparameters (train.py); only gamma and the per-episode
    step count differ between arms."""
    if algo == "DQN":
        return dict(learning_rate=5e-4, buffer_size=100_000,
                    learning_starts=max(1000, steps_per_episode * 2),
                    batch_size=256, gamma=gamma, target_update_interval=500,
                    exploration_fraction=0.5, exploration_initial_eps=1.0,
                    exploration_final_eps=0.05, train_freq=4, gradient_steps=1,
                    policy_kwargs={"net_arch": [64, 64]})
    return dict(learning_rate=3e-4, n_steps=min(2048, steps_per_episode),
                batch_size=64, n_epochs=10, gamma=gamma, gae_lambda=0.95,
                clip_range=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
                policy_kwargs={"net_arch": [64, 64]})


def train(arm, algo, seed, n_steps_override=None, tag_suffix=""):
    import torch
    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.callbacks import BaseCallback
    torch.set_num_threads(1)

    spec = arms()[arm]
    mode, gamma = spec["mode"], spec["gamma"]
    tag = f"{arm}_{algo}_s{seed}{tag_suffix}"
    run_dir = os.path.join(OUT, "models", tag)
    os.makedirs(run_dir, exist_ok=True)

    env = make_env(mode)
    val_env = make_env(mode)
    cfg = load_config(CELL_PATH)
    if mode == "interval":
        steps_per_ep = int(cfg["max_time"] / cfg["dt"])
    else:
        steps_per_ep = int(round(cfg["max_time"] / cfg["arrival"]["mean"]))
    total_steps = TRAIN_EPISODES * steps_per_ep
    eval_every = total_steps // N_CHECKPOINTS

    hp = hyperparams(algo, steps_per_ep, gamma)
    if n_steps_override and algo == "PPO":
        hp["n_steps"] = n_steps_override
    model = {"DQN": DQN, "PPO": PPO}[algo]("MlpPolicy", env, verbose=0, seed=seed, **hp)

    class Tracker(BaseCallback):
        def __init__(self):
            super().__init__(0)
            self.cur = 0.0; self.n_ep = 0; self.ep_returns = []
            self.best_train = -np.inf; self.best_train_ep = 0
            self.val_curve = []; self.best_val = -np.inf; self.best_val_step = 0

        def _on_step(self):
            self.cur += float(self.locals["rewards"][0])
            if self.locals["dones"][0]:
                self.n_ep += 1; self.ep_returns.append(self.cur)
                if self.cur > self.best_train:        # selection rule as submitted
                    self.best_train = self.cur; self.best_train_ep = self.n_ep
                    self.model.save(os.path.join(run_dir, "best_train_episode"))
                self.cur = 0.0
            if self.num_timesteps % eval_every == 0:   # held-out validation
                score = summarise(run_episodes(agent_act(self.model), val_env, VAL_SEEDS))["return"]
                self.val_curve.append([int(self.num_timesteps), self.n_ep, score])
                if score > self.best_val:
                    self.best_val = score; self.best_val_step = int(self.num_timesteps)
                    self.model.save(os.path.join(run_dir, "best_validation"))
            return True

    cb = Tracker()
    t0 = time.time()
    model.learn(total_timesteps=total_steps, callback=cb)
    train_time = time.time() - t0
    model.save(os.path.join(run_dir, "final"))

    test_env = make_env(mode)
    Algo = {"DQN": DQN, "PPO": PPO}[algo]
    results = {}
    for sel in ["best_validation", "final", "best_train_episode"]:
        m = Algo.load(os.path.join(run_dir, sel))
        rows = run_episodes(agent_act(m), test_env, TEST_SEEDS)
        # routing concentration: share of decisions sent to the modal route
        results[sel] = {"summary": summarise(rows), "rows": rows}

    log = {"arm": arm, "algo": algo, "seed": seed, "mode": mode, "gamma": gamma,
           "tag": tag, "steps_per_episode": steps_per_ep, "total_steps": total_steps,
           "hyperparameters": {k: (v if not isinstance(v, dict) else v) for k, v in hp.items()},
           "train_time_s": train_time, "episodes_trained": cb.n_ep,
           "best_train_episode": cb.best_train_ep, "best_train_return": cb.best_train,
           "validation_curve": cb.val_curve, "best_validation_step": cb.best_val_step,
           "episode_returns": cb.ep_returns, "test": results}
    with open(os.path.join(OUT, f"run_{tag}.json"), "w") as f:
        json.dump(log, f)
    s = results["best_validation"]["summary"]
    print(f"{tag}: {train_time:.0f}s  val-selected test return={s['return']:.3f} "
          f"tp={s['throughput']:.1f} cpu={s['cost_per_unit']:.1f} unfinished={s['unfinished']:.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["cell", "rules", "train"])
    ap.add_argument("--arm", default="A")
    ap.add_argument("--algo", default="PPO")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-steps", type=int, default=None)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    if a.task == "cell":
        build_cell()
    elif a.task == "rules":
        eval_rules()
    else:
        train(a.arm, a.algo, a.seed, a.n_steps, a.suffix)
