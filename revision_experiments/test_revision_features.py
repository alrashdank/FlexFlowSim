"""
Tests of the features added on 5 December (T-26-0724 revision): the
holding-cost reward, the parts of the measurement window, and the long-run
check. Run from the repository root:

    python revision_experiments/test_revision_features.py
"""
import json
import os

import numpy as np

import measure as M
import steady_train as S
from env import FlexFlowSimEnv

CELL = "electronics_2x3x2_load085"


def check(name, ok, detail=""):
    print(f"{name}: {detail}  {'PASS' if ok else 'FAIL'}")
    assert ok, name


def main():
    cfg0 = S.load_cell(CELL)

    # 1. The parts of the window add up to the window average.
    for parts in (2, 3, 5):
        cfg = M.with_window(cfg0, 3_000, 9_000, 1_000, dt=60, parts=parts)
        w = M.run_once(cfg, M.rule_factory("ShortestQueue", 1, stagewise=True), 123)["window"]
        gap = abs(float(np.mean(w["wip_parts"])) - w["time_avg_wip"])
        check(f"1. window in {parts} parts", len(w["wip_parts"]) == parts and gap < 1e-9,
              f"mean of parts minus window average = {gap:.1e}")

    # 2. The holding-cost rewards sum to minus the total cost divided by the scale factor.
    cfg = M.with_window(cfg0, 0, 9_000, 0)
    cfg["reward_mode"], cfg["dt"] = "holding", 1.0
    env = FlexFlowSimEnv(config=cfg, decision_mode="arrival")
    pol = M.make_rule("ShortestQueue", env, 1, True)
    pol.reset()
    obs, info = env.reset(seed=7)
    total = 0.0
    while True:
        obs, r, term, trunc, info = env.step(pol.predict(obs))
        total += r
        if term or trunc:
            break
    w = info["window"]
    exact = -(w["cost_rate"] + M.HOLDING_COST * w["time_avg_wip"]) * w["length"] / 1000.0
    check("2. holding-cost reward", abs(total / exact - 1.0) < 0.02,
          f"sum of rewards {total:.2f}, exact {exact:.2f}, ratio {total / exact:.4f}")

    # 3. The default reward is the published one.
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw = json.load(open(os.path.join(root, "configs", "grid", CELL + ".json")))
    env = FlexFlowSimEnv(config=raw)
    check("3. default reward mode", "reward_mode" not in raw and env._reward_mode == "submitted",
          f"a configuration without the key uses the {env._reward_mode} reward")

    # 4. The long-run verdict flags growth and passes a stationary policy.
    rng = np.random.default_rng(0)
    common = rng.normal(0.0, 0.10, 10)
    ctrl = [{"seed": i, "wip_first": 30.0, "wip_last": 30.0 * np.exp(common[i])} for i in range(10)]
    same = [{"seed": i, "wip_first": 20.0, "wip_last": 20.0 * np.exp(0.8 * common[i] + rng.normal(0, 0.02))}
            for i in range(10)]
    grow = [{"seed": i, "wip_first": 20.0, "wip_last": 20.0 * np.exp(0.3 + 0.8 * common[i] + rng.normal(0, 0.02))}
            for i in range(10)]
    a, b = M.long_run_verdict(same, ctrl), M.long_run_verdict(grow, ctrl)
    check("4. long-run check", (not a["late_growth"]) and b["late_growth"] and abs(a["adjusted_change"]) < 0.05,
          f"stationary {a['adjusted_change']:+.3f} +- {a['adjusted_hw']:.3f}, growing {b['adjusted_change']:+.3f} +- {b['adjusted_hw']:.3f}")

    # 5. The warm-up is longer at a load of 0.95.
    check("5. protocol by load", S.test_protocol("bakery_2x2_load095")["warmup"] == 30_000
          and S.test_protocol(CELL)["warmup"] == 6_000 and S.for_load("bakery_2x2_load095", S.VAL)["warmup"] == 15_000)

    # 6. Selection: only a stable checkpoint can be chosen; without one, the most complete.
    c = lambda k, score, done, short: {"checkpoint": k, "score": score, "completion": done, "score_short": short}
    curve = [c(1, -50.0, 1.000, -45.0), c(2, -40.0, 0.980, -30.0), c(3, -44.0, 0.999, -41.0)]
    best, short, stable = S.choose(curve)
    none = S.choose([c(1, -90.0, 0.90, -80.0), c(2, -70.0, 0.97, -85.0)])[0]
    check("6. selection rule", best["checkpoint"] == 3 and short["checkpoint"] == 2 and len(stable) == 2
          and none["checkpoint"] == 2, f"chosen {best['checkpoint']}, short rule {short['checkpoint']}, "
          f"no stable checkpoint -> {none['checkpoint']}")
    check("7. validation protocol", S.VAL_LONG_REPS == S.TEST["reps"], f"{S.VAL_LONG_REPS} validation replications")


if __name__ == "__main__":
    main()
