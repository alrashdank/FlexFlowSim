"""
Policy diagnostics for the selected PPO models and two rules (T-26-0724 revision).

For every decision inside the measurement window the script records, stage
by stage, which machine the policy chose and compares it with two simple
choices made from the same observation:
  - the machine with the smallest expected delay (n + 1) m,
  - the machine with the fewest jobs.
For PPO it also records how random the policy is at each stage: the
probability of its most likely machine and the entropy of its choice,
divided by the entropy of a uniform choice (0 = always the same machine,
1 = uniform). PPO actions are sampled, as in the test. Nothing is retrained.

Usage (repository root):
    python revision_experiments/policy_diagnostics.py --procs 4
Writes steady_out/diagnostics.json and steady_out/tables/diagnostics.csv.
"""
import argparse
import csv
import glob
import json
import os
from multiprocessing import Pool

import numpy as np

import measure as M
import policy_spec as P
import steady_train as S


def _theta(cell):
    """Noise parameter chosen for the cell by the grid, or None."""
    path = os.path.join(S.OUT, "tables", "searched.csv")
    if not os.path.exists(path):
        return None
    for r in csv.DictReader(open(path)):
        if r["cell"] == cell and r.get("noise_parameter") not in (None, ""):
            return float(r["noise_parameter"])
    return None


class _Recorder:
    """Wraps an act function and accumulates the diagnostics."""

    def __init__(self, env, t0, t1):
        ref = M.StageWiseRule(env, "ShortestExpectedDelay")
        self.env, self.t0, self.t1 = env, t0, t1
        self.idx, self.mean, self.maxq = ref._idx, ref._mean, ref._maxq
        k = [len(i) for i in self.idx]
        self.n = 0
        self.count = [np.zeros(x) for x in k]
        self.sed = np.zeros(len(k))
        self.sq = np.zeros(len(k))
        self.pmax = np.zeros(len(k))
        self.ent = np.zeros(len(k))
        self.has_probs = False

    def note(self, obs, route, probs=None):
        now = self.env._simpy_env.now
        if not (self.t0 <= now < self.t1):
            return
        ns = self.env._total_servers
        nsys = np.asarray(obs[:ns], dtype=np.float64) * self.maxq + np.asarray(obs[ns:], dtype=np.float64)
        self.n += 1
        for si, idx in enumerate(self.idx):
            j = int(route[si])
            self.count[si][j] += 1
            self.sed[si] += j == int(np.argmin((nsys[idx] + 1.0) * np.asarray(self.mean[si])))
            self.sq[si] += j == int(np.argmin(nsys[idx]))
            if probs is not None:
                p = np.clip(np.asarray(probs[si], dtype=np.float64), 1e-12, 1.0)
                self.pmax[si] += p.max()
                self.ent[si] += float(-(p * np.log(p)).sum() / np.log(len(p))) if len(p) > 1 else 0.0
                self.has_probs = True

    def result(self):
        n = max(self.n, 1)
        cap = [list((1.0 / np.asarray(m)) / (1.0 / np.asarray(m)).sum()) for m in self.mean]
        out = {"decisions": self.n,
               "share": [list(c / n) for c in self.count],
               "capacity_share": cap,
               "agree_expected_delay": list(self.sed / n),
               "agree_shortest_queue": list(self.sq / n)}
        if self.has_probs:
            out["prob_most_likely"] = list(self.pmax / n)
            out["relative_entropy"] = list(self.ent / n)
        return out


def _one(args):
    kind, name, cell, seed = args
    t = S.test_protocol(cell)
    box = {}
    if kind == "model":
        import torch
        from stable_baselines3 import PPO
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        model = PPO.load(name)
        fact = "_factorised_" in name
        cfg0 = S.load_cell(cell, "factorised" if fact else "flat")

        def fac(env):
            rec = box["rec"] = _Recorder(env, t["warmup"], t["warmup"] + t["window"])
            tuples = None if fact else np.asarray(env._action_tuples)

            def act(obs):
                obs_t, _ = model.policy.obs_to_tensor(obs)
                with torch.no_grad():
                    dist = model.policy.get_distribution(obs_t)
                    a = dist.get_actions(deterministic=False)[0].cpu().numpy()
                if fact:
                    probs = [d.probs[0].cpu().numpy() for d in dist.distribution]
                    route = tuple(int(x) for x in np.asarray(a).ravel())
                    rec.note(obs, route, probs)
                    return np.asarray(a)
                p = dist.distribution.probs[0].cpu().numpy()
                probs = [np.bincount(tuples[:, si], weights=p, minlength=len(idx)) for si, idx in enumerate(rec.idx)]
                rec.note(obs, tuples[int(a)], probs)
                return int(a)
            return None, act
        label = os.path.basename(os.path.dirname(name))
    else:
        cfg0 = S.load_cell(cell, "flat")
        inner = P.factory(name, seed)

        def fac(env):
            rec = box["rec"] = _Recorder(env, t["warmup"], t["warmup"] + t["window"])
            reset, predict = inner(env)
            tuples = np.asarray(env._action_tuples)

            def act(obs):
                a = predict(obs)
                route = tuples[int(a)] if np.ndim(a) == 0 else tuple(int(x) for x in np.ravel(a))
                rec.note(obs, route)
                return a
            return reset, act
        label = name
    cfg = M.with_window(cfg0, t["warmup"], t["window"], t["cooldown"], dt=60)
    w = M.run_once(cfg, fac, seed)["window"]
    row = {"kind": kind, "policy": label, "cell": cell, "seed": int(seed),
           "completion_fraction": w["completion_fraction"], "total_cost_rate": M.total_cost_rate(w)}
    row.update(box["rec"].result())
    return row


def _group(row):
    if row["kind"] != "model":
        return "noisy rule" if row["policy"].startswith("noisy:") else row["policy"]
    return "PPO factorised" if "_factorised_" in row["policy"] else "PPO flat"


def table(rows):
    """One line per cell, policy group and stage: means over models and replications."""
    by = {}
    for r in rows:
        by.setdefault((r["cell"], _group(r)), []).append(r)
    out = []
    for (cell, grp), rr in sorted(by.items()):
        for si in range(len(rr[0]["share"])):
            dev = [max(abs(a - b) for a, b in zip(r["share"][si], r["capacity_share"][si])) for r in rr]
            line = {"cell": cell, "policy": grp, "stage": si + 1, "machines": len(rr[0]["share"][si]),
                    "runs": len(rr), "models": len({r["policy"] for r in rr}),
                    "agree_expected_delay": round(float(np.mean([r["agree_expected_delay"][si] for r in rr])), 4),
                    "agree_shortest_queue": round(float(np.mean([r["agree_shortest_queue"][si] for r in rr])), 4),
                    "largest_gap_to_capacity_share": round(float(np.mean(dev)), 4),
                    "prob_most_likely": "", "relative_entropy": ""}
            if "relative_entropy" in rr[0]:
                line["prob_most_likely"] = round(float(np.mean([r["prob_most_likely"][si] for r in rr])), 4)
                line["relative_entropy"] = round(float(np.mean([r["relative_entropy"][si] for r in rr])), 4)
            out.append(line)
    os.makedirs(os.path.join(S.OUT, "tables"), exist_ok=True)
    with open(os.path.join(S.OUT, "tables", "diagnostics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=None, help="default: every cell that has PPO models")
    ap.add_argument("--reps", type=int, default=3, help="test replications per model or rule (first of the ten)")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="first N models only (for a quick test)")
    a = ap.parse_args()
    dirs = sorted(d for d in glob.glob(os.path.join(S.OUT, "models", "*_PPO_*_s*"))
                  if "__" not in os.path.basename(d))
    if a.cells:
        dirs = [d for d in dirs if any(os.path.basename(d).startswith(c + "_PPO_") for c in a.cells)]
    if a.limit:
        dirs = dirs[:a.limit]
    jobs, cells = [], []
    for d in dirs:
        cell = os.path.basename(d).split("_PPO_")[0]
        if cell not in cells:
            cells.append(cell)
        jobs += [("model", os.path.join(d, "best_validation"), cell, S.SEED_BLOCK[cell] + r) for r in range(a.reps)]
    for cell in cells:
        th = _theta(cell)
        specs = ["ShortestQueue"] + ([f"noisy:{th}"] if th is not None else [])
        jobs += [("rule", s, cell, S.SEED_BLOCK[cell] + r) for s in specs for r in range(a.reps)]
    print(f"{len(dirs)} models in {len(cells)} cells, {len(jobs)} runs")
    with Pool(a.procs) as pool:
        rows = pool.map(_one, jobs, chunksize=2)
    with open(os.path.join(S.OUT, "diagnostics.json"), "w") as f:
        json.dump(rows, f)
    for r in table(rows):
        print(f"  {r['cell']:26s} {r['policy']:15s} stage {r['stage']}  agrees with expected delay {r['agree_expected_delay']:.2f}"
              f"  shortest queue {r['agree_shortest_queue']:.2f}  entropy {r['relative_entropy']}")


if __name__ == "__main__":
    main()
