"""
Steady-state training and evaluation of RL agents (T-26-0724 revision).

Agents are trained on long episodes (20 shifts) so that they experience
congested states, with one decision per arrival, a long discount horizon and
validation-based model selection (the protocol of arm D in the pilot). The
routing problem and the reward are those of the submission.

Model selection and testing use the steady-state protocol: warm-up deleted,
statistics on the measurement window, lead time over all jobs arriving in the
window. Test replications use the same seeds as the rules in
steady_state_eval.py, so agents and rules face identical arrival streams.

Usage (repository root):
    python revision_experiments/steady_train.py --algo PPO --seed 42
    python revision_experiments/steady_train.py --table
"""
import argparse
import glob
import json
import os
import shutil
import time

import numpy as np

import measure as M
from env import FlexFlowSimEnv, load_config

# One output folder per information level (measure.INFO)
OUT = os.path.join(M.HERE, "steady_out" if M.INFO == "queue" else f"steady_out_{M.INFO}")
GRID = os.path.join(M.ROOT, "configs", "grid")
DEFAULT_CELL = "electronics_2x3x2_load085"
# First test-replication seed per cell. The electronics block is the one used
# for the rules in steady_state_eval.py, so agents and rules share arrivals.
SEED_BLOCK = {  # first test seed of each cell; replication r uses block + r
    "bakery_2x2_load070": 10_000, "bakery_2x2_load085": 11_000, "bakery_2x2_load095": 12_000,
    "electronics_2x3x2_load085": 20_000, "electronics_2x3x2_load070": 21_000, "electronics_2x3x2_load095": 22_000,
    "cn_j10c5c1_load085": 110_000, "cn_j10c5c1_load070": 111_000,
    "cn_j10c5d1_load085": 120_000, "cn_j10c5d1_load070": 121_000,
    "cn_j15c5c1_load085": 130_000, "cn_j15c5c1_load070": 131_000,
}
RULES = ["ShortestQueue", "LeastUtilised", "ProportionalRandom"]
TRAIN_EPISODE_MIN = 9_600           # 20 shifts per training episode
# Training budget in simulated arrivals. 150,000 in the first tests; the pilot
# of 12 December (four runs at 600,000) showed that 150,000 is too few:
# validation stopped improving near 360,000 on the electronics instance and
# was still improving at 600,000 on the 243-route instance.
TOTAL_DECISIONS = 600_000
N_CHECKPOINTS = 10
# PPO learns a stochastic policy. Because the route is fixed at entry, the
# state of later stages is out of date when the job gets there, and always
# taking the most likely action can overload one machine (first tests: no
# model stable at 243 routes with the most likely action, all stable with
# sampled actions). Validation and test therefore sample PPO actions; pass
# --deterministic to reproduce the earlier runs. DQN is always greedy.
SAMPLE_PPO_ACTIONS = True
# Objective of the revision: operating cost plus a holding cost per job in
# the system (measure.HOLDING_COST). It is the training reward and the score
# for validation and tuning. --submitted-reward restores the published
# three-term reward and the Balanced score of the earlier runs.
REWARD_MODE = "holding"
VAL = dict(warmup=3_000, window=8_000, cooldown=1_000, reps=3)
TEST = dict(warmup=6_000, window=20_000, cooldown=3_000, reps=10)
TRAIN_SEEDS = [42, 123, 256, 512, 1024]
# Model selection. Validation uses the protocol of the test (same warm-up,
# window and number of replications) on seeds of its own. Only a checkpoint
# that is stable on the validation runs (completion fraction of at least
# 99.5%) can be chosen; among those, the one with the lowest total cost. If
# no checkpoint is stable, the one with the highest completion fraction is
# kept. Every run also tests the model that the short validation runs of the
# earlier protocol would choose ("best_validation_short") and the last
# checkpoint ("final"), so the effect of the selection rule can be reported.
#
# Why: in the pilot of 12 December (243 routes, flat encoding) the short runs
# chose a model that completed 98.5% of the jobs in the test. A check on
# saved checkpoints of the same cell (13 December) showed that longer or more
# validation runs do not remove the problem: some flat-encoding checkpoints
# have rare bad episodes, which ten validation runs often miss. Validation
# ranked the checkpoints well for the factorised encoding (rank correlation
# with the test 0.88 to 0.95) and poorly for the flat one (0.02 to 0.35).
# The rule below is therefore the protocol set before the grid, not a cure;
# each validation run's cost is kept in the log so that this can be reported.
VAL_LONG_REPS = TEST["reps"]
VAL_LONG_SEED0, VAL_SEED0 = 7_100_000, 7_000_000
STABLE = 0.995
# run_grid.py --smoke sets FFS_SMOKE=1: a tiny protocol in a separate output
# folder, to check that every stage runs. Its numbers mean nothing.
SMOKE = bool(os.environ.get("FFS_SMOKE"))
if SMOKE:
    OUT += "_smoke"
    VAL = dict(warmup=200, window=600, cooldown=100, reps=2)
    TEST = dict(warmup=300, window=1_200, cooldown=200, reps=4)
    VAL_LONG_REPS = 2
# Ablation of the training protocol (decision timing by discount), the 2 x 2
# design of the pilot carried to steady state. The base protocol is arm D:
# one decision per arrival, discount 0.99 per arrival. IAT is the mean
# inter-arrival time of the cell in minutes.
#   A  decision every minute, discount 0.95 per minute      (as submitted)
#   B  decision per arrival,  discount 0.95**IAT per arrival (discount changed)
#   C  decision every minute, discount 0.99**(1/IAT) per minute (timing changed)
ARMS = {"A": ("interval", lambda iat: 0.95), "B": ("arrival", lambda iat: 0.95 ** iat),
        "C": ("interval", lambda iat: 0.99 ** (1.0 / iat))}


def hyperparams(algo, decisions_per_episode, setup="revised"):
    """Hyperparameters by learning setup.

    "submitted": those of the submission, with the discount (0.99 per
    decision) and the update interval (512 decisions) of the first pilot.
    "revised": the setup of the results. It was chosen on validation runs of
    the largest instance (verification_out/pilot_learning_setup.csv) and changes, for PPO:
      count_divisor  the network sees job counts / 2, not / 50 (count_scale.py)
      activation     ReLU, not tanh. The value of a queue grows faster than its
                     length; tanh units flatten out instead, which makes one more
                     job in the longest queue look cheap (training then drifted
                     into overload when the inputs were scaled up)
      n_envs         eight parallel lines of 256 decisions per update (2,048)
      learning_rate  falls linearly to zero
      start          the untrained policy routes in proportion to machine capacity
    and for DQN, which has ReLU units already, the count divisor only."""
    if setup not in ("revised", "submitted"):
        raise ValueError(setup)
    if algo == "DQN":
        return dict(learning_rate=5e-4, buffer_size=100_000,
                    learning_starts=max(1000, decisions_per_episode * 2),
                    batch_size=256, gamma=0.99, target_update_interval=500,
                    exploration_fraction=0.5, exploration_initial_eps=1.0,
                    exploration_final_eps=0.05, train_freq=4, gradient_steps=1,
                    policy_kwargs={"net_arch": [64, 64]}, activation="ReLU",
                    count_divisor=2.0 if setup == "revised" else 50.0)
    hp = dict(learning_rate=3e-4, n_steps=512, batch_size=64, n_epochs=10,
              gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
              vf_coef=0.5, max_grad_norm=0.5, policy_kwargs={"net_arch": [64, 64]},
              n_envs=1, activation="Tanh", count_divisor=50.0, learning_rate_schedule="constant", start="uniform")
    if setup == "revised":
        hp.update(n_steps=256, n_envs=8, activation="ReLU", count_divisor=2.0,
                  learning_rate_schedule="linear to zero", start="capacity")
    return hp


def build(algo, env, make_env, hp, seed, cell):
    """The Stable-Baselines3 model for a hyperparameter dictionary."""
    import torch
    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from count_scale import CountScale
    hp = dict(hp)
    n_envs, start, divisor = hp.pop("n_envs", 1), hp.pop("start", "uniform"), hp.pop("count_divisor")
    pk = dict(hp["policy_kwargs"], activation_fn=getattr(torch.nn, hp.pop("activation")))
    if divisor != float(cell["max_queue"]):
        pk.update(features_extractor_class=CountScale, features_extractor_kwargs=dict(
            machines=env._total_servers, divisor=divisor, max_queue=float(cell["max_queue"])))
    hp["policy_kwargs"] = pk
    if hp.pop("learning_rate_schedule", "constant") != "constant":
        rate = hp["learning_rate"]
        hp["learning_rate"] = lambda left: rate * left
    model = {"PPO": PPO, "DQN": DQN}[algo]("MlpPolicy", env if n_envs == 1 else DummyVecEnv([make_env] * n_envs),
                                           verbose=0, seed=seed, **hp)
    if start == "capacity":
        with torch.no_grad():
            model.policy.action_net.bias.copy_(torch.as_tensor(capacity_logits(cell), dtype=torch.float32))
    return model


def for_load(cell, proto):
    """Protocol for a cell. At a bottleneck load of 0.95 the transient is
    long: the largest MSER-5 truncation point is 12,815 minutes (runs of
    80,000 minutes, warmup_mser.py). The test warm-up there is 30,000
    minutes, more than twice that point, and the tuning and validation
    warm-ups are 15,000."""
    if not cell.endswith("load095"):
        return proto
    return dict(proto, warmup=30_000 if proto["window"] >= TEST["window"] else 15_000)


def test_protocol(cell):
    return for_load(cell, TEST)


def load_cell(cell, action_mode="flat"):
    cfg = load_config(os.path.join(GRID, cell + ".json"))
    cfg["action_mode"] = action_mode
    cfg["decision_mode"] = "arrival"
    cfg["observe_committed"] = M.INFO == "committed"
    if REWARD_MODE == "holding":
        cfg["reward_mode"] = "holding"
        cfg["holding_cost"] = M.HOLDING_COST
    return cfg


def window_runs(model, cell_cfg, proto, seeds, rule=None, mode="arrival"):
    """Steady-state replications of a trained model, or of a rule when
    `rule` is given (stage-wise form). mode="interval" tests a model trained
    with one decision per minute in that same mode."""
    cfg = M.with_window(cell_cfg, proto["warmup"], proto["window"], proto["cooldown"],
                        dt=60 if mode == "arrival" else 1)
    norm = cell_cfg["norm_constants"]
    fact = cell_cfg.get("action_mode", "flat") == "factorised"
    rows = []
    det = not (SAMPLE_PPO_ACTIONS and model is not None and type(model).__name__ == "PPO")
    for s in seeds:
        if rule is None and not det:
            import torch
            torch.manual_seed(int(s))          # reproducible sampling per replication
        if rule is not None:
            fac = M.rule_factory(rule, 3_000_000 + s, stagewise=True)
        elif fact:
            fac = lambda env: (None, lambda obs: model.predict(obs, deterministic=det)[0])
        else:
            fac = lambda env: (None, lambda obs: int(model.predict(obs, deterministic=det)[0]))
        w = M.run_once(cfg, fac, s, mode=mode)["window"]
        rows.append({"seed": int(s), "completion_fraction": w["completion_fraction"],
                     "throughput_rate": w["throughput_rate"], "lead_time": w["lead_time"],
                     "time_avg_wip": w["time_avg_wip"], "cost_rate": w["cost_rate"],
                     "cost_per_unit": w["cost_per_unit"],
                     "balanced_reward_per_480min": M.balanced_rate(w, norm),
                     "total_cost_rate": M.total_cost_rate(w), "wip_drift": M.wip_drift(w)})
    return rows


def rules(cell):
    os.makedirs(OUT, exist_ok=True)
    cfg = load_cell(cell)
    proto = test_protocol(cell)
    seeds = [SEED_BLOCK[cell] + r for r in range(proto["reps"])]
    out = {r: window_runs(None, cfg, proto, seeds, rule=r) for r in RULES}
    with open(os.path.join(OUT, f"rules_{cell}.json"), "w") as f:
        json.dump(out, f)
    for r, rows in out.items():
        print(f"{cell} {r:18s} lead time {np.mean([x['lead_time'] for x in rows]):7.1f}  "
              f"cost/unit {np.mean([x['cost_per_unit'] for x in rows]):6.1f}  "
              f"total cost rate {np.mean([x['total_cost_rate'] for x in rows]):7.2f}  "
              f"completion {np.mean([x['completion_fraction'] for x in rows]):.3f}", flush=True)


def choose(curve):
    """Checkpoints chosen by the two selection rules, and the stable ones.
    Rule of the revision: the stable checkpoint with the best score on the
    validation runs of test length; with no stable checkpoint, the one with
    the highest completion fraction. Short rule: the best score on the short
    validation runs."""
    stable = [c for c in curve if c["completion"] >= STABLE]
    best = (max(stable, key=lambda c: c["score"]) if stable
            else max(curve, key=lambda c: (c["completion"], c["score"])))
    short = max(curve, key=lambda c: c["score_short"])
    return best, short, stable


def capacity_logits(cfg):
    """Output biases for which a policy with zero weights routes in
    proportion to machine capacity, for either action encoding."""
    shares = [np.array([1.0 / float(m["service_time"]["mean"]) for m in st["servers"]]) for st in cfg["stages"]]
    logs = [np.log(x / x.sum()) for x in shares]
    if cfg.get("action_mode", "flat") == "factorised":
        return np.concatenate(logs)
    total = np.zeros(1)
    for x in logs:                            # routes are listed with the last stage changing fastest
        total = (total[:, None] + x[None, :]).ravel()
    return total


def train(algo, seed, total=TOTAL_DECISIONS, cell_name=DEFAULT_CELL, action_mode="flat",
          gamma=None, decision_mode="arrival", variant="", setup="revised"):
    """One training run. `total` is the budget in simulated arrivals. With
    decision_mode="arrival" (the protocol of the revision) that is the number
    of decisions. With "interval" (one decision per minute, as submitted) the
    run takes total * IAT steps, and the PPO update interval and minibatch
    are scaled by IAT, so that an update covers the same simulated time and
    takes the same number of gradient steps as in the base protocol.
    `variant` is appended to the run tag so that runs do not overwrite the
    main grid."""
    import torch
    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.callbacks import BaseCallback
    torch.set_num_threads(1)
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
    if action_mode == "factorised" and algo != "PPO":
        raise ValueError("the factorised action space is supported for PPO only")
    cell = load_cell(cell_name, action_mode)
    iat = float(cell["arrival"]["mean"])
    tcfg = dict(cell); tcfg["max_time"] = float(TRAIN_EPISODE_MIN); tcfg["dt"] = 1.0
    make_env = lambda: FlexFlowSimEnv(config=tcfg, weights=M.BALANCED, decision_mode=decision_mode)
    env = make_env()
    per_ep = int(round(TRAIN_EPISODE_MIN / iat))
    hp = hyperparams(algo, per_ep, setup)
    steps = int(total)
    if decision_mode == "interval":
        if algo != "PPO" or action_mode != "flat":
            raise ValueError("interval timing is supported for PPO with the flat encoding only")
        k = max(1, int(round(iat)))
        hp["n_steps"], hp["batch_size"] = hp["n_steps"] * k, hp["batch_size"] * k
        steps = int(round(total * iat))
    if gamma is not None:
        hp["gamma"] = float(gamma)
    Algo = {"PPO": PPO, "DQN": DQN}[algo]
    model = build(algo, env, make_env, hp, seed, cell)
    tag = f"{cell_name}_{algo}_{action_mode}_s{seed}" + (f"__{variant}" if variant else "")
    run_dir = os.path.join(OUT, "models", tag)
    os.makedirs(run_dir, exist_ok=True)
    val_short = for_load(cell_name, VAL)
    val_long = dict(test_protocol(cell_name), reps=VAL_LONG_REPS)
    short_seeds = [VAL_SEED0 + i for i in range(val_short["reps"])]
    long_seeds = [VAL_LONG_SEED0 + i for i in range(val_long["reps"])]
    eval_every = max(steps // N_CHECKPOINTS, 1)

    class Cb(BaseCallback):
        def __init__(self):
            super().__init__(0); self.curve = []

        def _on_step(self):
            if len(self.curve) < N_CHECKPOINTS and self.num_timesteps >= eval_every * (len(self.curve) + 1):
                with torch.random.fork_rng(devices=[]):      # validation leaves the training stream alone
                    short = window_runs(self.model, cell, val_short, short_seeds, mode=decision_mode)
                    long = window_runs(self.model, cell, val_long, long_seeds, mode=decision_mode)
                k = len(self.curve) + 1
                self.model.save(os.path.join(run_dir, f"ckpt_{k:02d}"))
                self.curve.append({"checkpoint": k, "step": int(self.num_timesteps),
                                   "costs": [r["total_cost_rate"] for r in long],
                                   "costs_short": [r["total_cost_rate"] for r in short],
                                   "score": M.selection_score(long),
                                   "completion": float(np.mean([r["completion_fraction"] for r in long])),
                                   "lead_time": float(np.mean([r["lead_time"] for r in long])),
                                   "score_short": M.selection_score(short),
                                   "completion_short": float(np.mean([r["completion_fraction"] for r in short]))})
            return True

    cb = Cb(); t0 = time.time()
    model.learn(total_timesteps=steps, callback=cb)
    train_time = time.time() - t0
    model.save(os.path.join(run_dir, "final"))
    best, short, stable = choose(cb.curve)
    picks = {"best_validation": best, "best_validation_short": short}
    for sel, c in picks.items():
        shutil.copyfile(os.path.join(run_dir, f"ckpt_{c['checkpoint']:02d}.zip"), os.path.join(run_dir, sel + ".zip"))
    test_seeds = [SEED_BLOCK[cell_name] + r for r in range(TEST["reps"])]
    tested, test = {}, {}
    for sel, c in picks.items():                      # the two rules often choose the same checkpoint
        if c["checkpoint"] not in tested:
            tested[c["checkpoint"]] = window_runs(Algo.load(os.path.join(run_dir, sel)), cell,
                                                  test_protocol(cell_name), test_seeds, mode=decision_mode)
        test[sel] = tested[c["checkpoint"]]
    test["final"] = window_runs(Algo.load(os.path.join(run_dir, "final")), cell, test_protocol(cell_name),
                                test_seeds, mode=decision_mode)
    log = {"cell": cell_name, "action_mode": action_mode, "routes": int(np.prod(env._servers_per_stage)),
           "servers_per_stage": list(env._servers_per_stage),
           "algo": algo, "seed": seed, "tag": tag, "variant": variant, "total_decisions": int(total),
           "simulated_arrivals_budget": int(total), "train_steps": steps, "decision_mode": decision_mode,
           "mean_interarrival_min": iat,
           "train_episode_min": TRAIN_EPISODE_MIN, "setup": setup, "hyperparameters": hp,
           "ppo_test_actions": "sampled" if (SAMPLE_PPO_ACTIONS and algo == "PPO") else "most likely",
           "information": M.INFO, "validation_rng": "isolated", "reward_mode": REWARD_MODE, "holding_cost": M.HOLDING_COST,
           "train_time_s": train_time, "validation_curve": cb.curve,
           "best_validation_step": best["step"], "best_validation_short_step": short["step"],
           "stable_checkpoints": len(stable),
           "validation": {"selection": dict(val_long, seeds=long_seeds, stable_at=STABLE),
                          "short": dict(val_short, seeds=short_seeds)},
           "test": test}
    with open(os.path.join(OUT, f"run_{tag}.json"), "w") as f:
        json.dump(log, f)
    b = test["best_validation"]
    print(f"{tag}: {train_time:.0f}s  selected step {best['step']} ({len(stable)} of {len(cb.curve)} checkpoints "
          f"stable; the short runs would choose step {short['step']})  test lead time "
          f"{np.mean([r['lead_time'] for r in b]):.1f}  cost/unit {np.mean([r['cost_per_unit'] for r in b]):.1f}  "
          f"total cost rate {np.mean([r['total_cost_rate'] for r in b]):7.2f}  "
          f"completion {np.mean([r['completion_fraction'] for r in b]):.3f}", flush=True)
    print("   validation curve (score):", [round(c["score"], 2) for c in cb.curve], flush=True)


def table():
    import pandas as pd
    recs = []
    for p in sorted(glob.glob(os.path.join(OUT, "run_*.json"))):
        r = json.load(open(p))
        for sel, rows in r["test"].items():
            d = pd.DataFrame(rows).drop(columns=["seed"]).mean(numeric_only=True).to_dict()
            d["total_cost_rate"] = d["cost_rate"] + M.HOLDING_COST * d["time_avg_wip"]
            name = f"{r['algo']} {r['action_mode']}" + (f" [{r['variant']}]" if r.get("variant") else "")
            recs.append({"cell": r["cell"], "routes": r["routes"], "policy": name,
                         "seed": r["seed"], "selection": sel, "train_min": r["train_time_s"] / 60,
                         "stable": bool(d["completion_fraction"] >= STABLE), **d})
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(OUT, "steady_agents_by_seed.csv"), index=False)
    # selection rule: the checkpoint chosen on validation runs against the last one
    df.groupby(["cell", "policy", "selection"]).agg(
        models=("lead_time", "size"), stable_models=("stable", "sum"),
        total_cost_rate=("total_cost_rate", "mean"), total_cost_rate_sd=("total_cost_rate", "std"),
        lead_time=("lead_time", "mean")).reset_index().to_csv(os.path.join(OUT, "steady_selection.csv"), index=False)
    g = df[df.selection == "best_validation"].groupby(["cell", "routes", "policy"]).agg(
        models=("lead_time", "size"), stable_models=("stable", "sum"),
        lead_time=("lead_time", "mean"), lead_time_sd=("lead_time", "std"),
        cost_per_unit=("cost_per_unit", "mean"),
        total_cost_rate=("total_cost_rate", "mean"), total_cost_rate_sd=("total_cost_rate", "std"),
        balanced=("balanced_reward_per_480min", "mean"),
        train_min=("train_min", "mean")).reset_index()
    rr = []
    for p in sorted(glob.glob(os.path.join(OUT, "rules_*.json"))):
        cell = os.path.basename(p)[len("rules_"):-len(".json")].split("__")[0]
        for rule, rows in json.load(open(p)).items():
            d = pd.DataFrame(rows).mean(numeric_only=True)
            rr.append({"cell": cell, "policy": rule, "lead_time": d["lead_time"], "cost_per_unit": d["cost_per_unit"],
                       "total_cost_rate": d["cost_rate"] + M.HOLDING_COST * d["time_avg_wip"],
                       "balanced": d.get("balanced_reward_per_480min", float("nan")),
                       "stable_models": int(d["completion_fraction"] > 0.995)})
    out = pd.concat([g, pd.DataFrame(rr)], ignore_index=True).sort_values(["cell", "total_cost_rate"], ascending=[True, True])
    out.to_csv(os.path.join(OUT, "steady_summary.csv"), index=False)
    pd.set_option("display.width", 240)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="PPO"); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--total", type=int, default=TOTAL_DECISIONS)
    ap.add_argument("--cell", default=DEFAULT_CELL)
    ap.add_argument("--action-mode", default="flat", choices=["flat", "factorised"])
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--rules", action="store_true")
    ap.add_argument("--deterministic", action="store_true",
                    help="test PPO with the most likely action (earlier runs)")
    ap.add_argument("--submitted-reward", action="store_true",
                    help="train on the published three-term reward and select on the Balanced score (earlier runs)")
    ap.add_argument("--arm", choices=sorted(ARMS), help="ablation arm of the training protocol (see ARMS)")
    ap.add_argument("--gamma", type=float, help="discount per decision (default 0.99)")
    ap.add_argument("--decision-mode", default="arrival", choices=["arrival", "interval"])
    ap.add_argument("--setup", default="revised", choices=["revised", "submitted"], help="learning setup, see hyperparams()")
    ap.add_argument("--variant", default="", help="suffix of the run tag, for runs outside the main grid")
    a = ap.parse_args()
    if a.arm:
        iat = float(load_config(os.path.join(GRID, a.cell + ".json"))["arrival"]["mean"])
        a.decision_mode, a.gamma = ARMS[a.arm][0], ARMS[a.arm][1](iat)
        a.variant = a.variant or f"abl{a.arm}"
    if a.deterministic:
        SAMPLE_PPO_ACTIONS = False
    if a.submitted_reward:
        REWARD_MODE = "submitted"
        M.OBJECTIVE = "balanced"
    if a.table:
        table()
    elif a.rules:
        rules(a.cell)
    else:
        train(a.algo, a.seed, a.total, a.cell, a.action_mode, gamma=a.gamma,
              decision_mode=a.decision_mode, variant=a.variant, setup=a.setup)
