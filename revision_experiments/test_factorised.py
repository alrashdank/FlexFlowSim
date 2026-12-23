"""Checks for the factorised action space and the stage-wise rules.

1. Each deterministic rule gives identical statistics in three forms:
   published rule + flat actions, stage-wise rule + flat actions, and
   stage-wise rule + factorised actions.
2. Capacity-proportional random routing gives identical statistics in all
   three forms for the same seed.
Usage (repository root): python revision_experiments/test_factorised.py
"""
import copy
import json
import os

import measure as M
from env import load_config

def stats(cfg, name, stagewise, seed):
    w = M.run_once(cfg, M.rule_factory(name, 4242, stagewise), seed)["window"]
    return json.dumps(w, sort_keys=True)

def main():
    n = 0
    for fname in ["electronics_3stage.json", "bakery_bk50.json"]:
        base = M.with_window(M.with_load(load_config(os.path.join(M.ROOT, "configs", fname)), 0.85), 500, 3000, 500, dt=60)
        fact = copy.deepcopy(base); fact["action_mode"] = "factorised"; fact["decision_mode"] = "arrival"
        for name in ["ShortestQueue", "LeastUtilised", "RoundRobin", "FastServerFirst", "SPT", "LPT",
                     "CostMinimising", "ProportionalRandom"]:
            for seed in [11, 12, 13]:
                a = stats(base, name, False, seed); b = stats(base, name, True, seed); c = stats(fact, name, True, seed)
                assert a == b == c, (fname, name, seed)
                n += 1
    print(f"factorised action space and stage-wise rules: {n} cases identical in all three forms  PASS")

if __name__ == "__main__":
    main()
