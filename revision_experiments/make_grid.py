"""
Load-by-topology grid generator (T-26-0724 revision).

For every topology and target bottleneck load, writes a configuration whose
arrival rate is derived from the capacity of the bottleneck stage
(arrival rate = load x smallest stage capacity), so cells of different size
are compared at the same load. Reward normalisation constants are
recalibrated per cell with the procedure of calibrate.py (random-policy
rollouts over a 480-minute shift), using 20 seeded episodes.

Add a topology by dropping its base JSON into configs/ and listing it in
TOPOLOGIES. Usage (repository root): python revision_experiments/make_grid.py
"""
import copy
import json
import os

import numpy as np

import measure as M
import baselines as B
from env import FlexFlowSimEnv, load_config

TOPOLOGIES = {            # name -> base configuration (relative to configs/)
    "bakery_2x2": "bakery_bk50.json",
    "electronics_2x3x2": "electronics_3stage.json",
}
# Carlier-Neron hybrid flow shop instances with the overlay published in the
# FlexFlowSim-NS repository (paper5/cn_robustness/cn_make_configs.py); the
# stationary configurations are copied unchanged into configs/cn/.
for _f in sorted(os.listdir(os.path.join(M.ROOT, "configs", "cn"))) if os.path.isdir(os.path.join(M.ROOT, "configs", "cn")) else []:
    TOPOLOGIES["cn_" + _f.replace(".json", "")] = os.path.join("cn", _f)
LOADS = [0.70, 0.85, 0.95]
GRID_DIR = os.path.join(M.ROOT, "configs", "grid")


def calibrate(cfg, episodes=20, seed=777):
    cal = copy.deepcopy(cfg)
    cal["norm_constants"] = [1.0, 1.0, 1.0]
    env = FlexFlowSimEnv(config=cal)
    pol = B.RandomPolicy(env=env, seed=seed)
    cost, dep, lt = [], [], []
    for s in np.random.default_rng(seed).integers(0, 2**31, size=episodes):
        obs, info = env.reset(seed=int(s))
        while True:
            obs, r, term, trunc, info = env.step(pol.predict(obs))
            if term or trunc:
                break
        cost.append(info["total_cost"]); dep.append(info["total_departed"]); lt.append(info["avg_lead_time"])
    return [float(round(np.mean(cost), -1)), float(round(np.mean(dep), 0)),
            float(round(np.mean(dep) * np.mean(lt), -1))]


def main():
    os.makedirs(GRID_DIR, exist_ok=True)
    index = []
    for name, fname in TOPOLOGIES.items():
        base = load_config(os.path.join(M.ROOT, "configs", fname))
        for load in LOADS:
            if name.startswith("cn_") and load > 0.90:
                continue
            cfg = M.with_load(base, load)
            cfg.pop("breakdowns", None)
            cfg["arrival"]["mean"] = round(cfg["arrival"]["mean"], 4)
            cfg["norm_constants"] = calibrate(cfg)
            cfg["_metadata"]["base_config"] = fname
            out = os.path.join(GRID_DIR, f"{name}_load{int(round(load * 100)):03d}.json")
            with open(out, "w") as f:
                json.dump(cfg, f, indent=2)
            n_actions = int(np.prod([len(st["servers"]) for st in cfg["stages"]]))
            index.append({"cell": os.path.basename(out), "topology": name, "load": load,
                          "servers_per_stage": [len(st["servers"]) for st in cfg["stages"]],
                          "route_actions": n_actions, "arrival_mean_min": cfg["arrival"]["mean"],
                          "stage_loads": cfg["_metadata"]["stage_loads"],
                          "norm_constants": cfg["norm_constants"]})
            print(index[-1])
    with open(os.path.join(GRID_DIR, "index.json"), "w") as f:
        json.dump(index, f, indent=1)


if __name__ == "__main__":
    main()
