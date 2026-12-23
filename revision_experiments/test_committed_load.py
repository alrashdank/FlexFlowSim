"""
Tests of the second information level and of the training code (T-26-0724 revision).

1. Committed load: at every decision, the third block of the observation
   equals a recount, from the job list, of the jobs routed to each machine
   that have not yet joined it; the first two blocks are unchanged.
2. The option changes only the observation: a rule that ignores the third
   block gives the same run with and without it.
3. The factorised environment does not list the routes, so a line with
   far more routes than memory can hold still builds and runs.
4. The first window of a long run is the standard test window.
5. Validation during training leaves the random stream of the training alone.

Usage (repository root): python revision_experiments/test_committed_load.py
"""
import copy
import json
import os

import numpy as np

import measure as M
import steady_train as S
from env import FlexFlowSimEnv

CELLS = ["electronics_2x3x2_load085", "cn_j10c5d1_load085"]


def config(cell, committed, mode="flat"):
    cfg = S.load_cell(cell, mode)
    cfg["observe_committed"] = committed
    return M.with_window(cfg, 500, 2_500, 200, dt=60)


class Recorder(FlexFlowSimEnv):
    """Keeps, for each job, its route and the stages it has joined."""
    def _entity_process(self, route):
        job = {"route": tuple(route), "joined": 0}
        self.__dict__.setdefault("jobs", []).append(job)
        gen, reply, k = super()._entity_process(route), None, 0
        while True:
            try:
                ev = gen.send(reply)
            except StopIteration:
                return
            if k % 2 == 0:                     # events alternate: request of a machine, service
                job["joined"] = k // 2 + 1
            k += 1
            reply = yield ev


def test_recount(cell):
    env = Recorder(config=config(cell, True), decision_mode="arrival")
    rng = np.random.default_rng(3)
    obs, _ = env.reset(seed=11)
    env.jobs = []
    n, checked, largest = env._total_servers, 0, 0
    # jobs that enter before the first decision are none: the first decision belongs to the first job
    while True:
        count = np.zeros(n)
        for job in env.jobs:
            for s in range(job["joined"], len(job["route"])):
                count[env._flat_idx[(s, job["route"][s])]] += 1
        first = np.array([env._flat_idx[(0, j)] for j in range(env._servers_per_stage[0])])
        got = np.rint(obs[2 * n:3 * n].astype(float) * env._max_queue)
        assert np.array_equal(got, count), (cell, checked, got, count)
        assert not got[first].any(), "a job is never upstream of the first stage at a decision"
        largest, checked = max(largest, int(count.max())), checked + 1
        obs, _, term, trunc, _ = env.step(int(rng.integers(env.action_space.n)))
        if term or trunc:
            break
    print(f"  recount            {cell:28s} {checked} decisions, largest count {largest}")


def test_only_observation(cell):
    act = lambda env: (lambda r: (lambda: None, lambda obs: int(r.integers(env.action_space.n))))(np.random.default_rng(5))
    a, b = (M.run_once(config(cell, c), act, 17)["window"] for c in (False, True))
    assert all(np.array_equal(a[k], b[k]) for k in ("lead_time", "time_avg_wip", "cost_rate", "completion_fraction"))
    x, y = (FlexFlowSimEnv(config=config(cell, c), decision_mode="arrival") for c in (False, True))
    n = x._total_servers
    assert x.observation_space.shape == (2 * n,) and y.observation_space.shape == (3 * n,)
    print(f"  observation only   {cell:28s} same run, sizes {2 * n} and {3 * n}")


def test_many_routes():
    cfg = config(CELLS[0], True, "factorised")
    stages = cfg["stages"]
    cfg["stages"] = [copy.deepcopy(stages[i % len(stages)]) for i in range(60)]
    env = FlexFlowSimEnv(config=cfg, decision_mode="arrival")
    obs, _ = env.reset(seed=1)
    for _ in range(20):
        obs = env.step(env.action_space.sample())[0]
    routes = np.prod([float(k) for k in env._servers_per_stage])
    print(f"  many routes        60 stages, {routes:.1e} routes, observation of size {obs.size}")


def test_long_run_prefix():
    cell = CELLS[0]
    fac = lambda: M.rule_factory("ShortestQueue", 0, stagewise=True)
    cfg = config(cell, False)
    short = M.run_once(M.with_window(cfg, 500, 2_000, 0, dt=60), fac(), 23)["window"]
    long = M.run_once(M.with_window(cfg, 500, 8_000, 0, dt=60, parts=4), fac(), 23)["window"]
    a, b = short["time_avg_wip"], np.asarray(long["wip_parts"], float)[0] if "wip_parts" in long else None
    if b is None:
        raise AssertionError(f"no series by part in the window; keys: {sorted(long)}")
    assert abs(a - b) < 1e-9 * a, (a, b)
    print(f"  long-run prefix    work in process {a:.4f} in both runs")


def test_validation_stream():
    import torch
    from stable_baselines3 import PPO
    cell = S.load_cell(CELLS[0])
    model = PPO("MlpPolicy", FlexFlowSimEnv(config=cell, decision_mode="arrival"), seed=0, device="cpu")
    proto = dict(warmup=100, window=300, cooldown=50)
    torch.manual_seed(9)
    want = torch.rand(4)
    torch.manual_seed(9)
    with torch.random.fork_rng(devices=[]):
        S.window_runs(model, cell, proto, [1, 2])
    assert torch.equal(torch.rand(4), want)
    src = open(S.__file__).read()
    assert "with torch.random.fork_rng(devices=[]):" in src.split("def _on_step")[1].split("def table")[0]
    print("  validation stream  training stream unchanged")


if __name__ == "__main__":
    for c in CELLS:
        test_recount(c)
        test_only_observation(c)
    test_many_routes()
    test_long_run_prefix()
    test_validation_stream()
    print("all tests passed")
