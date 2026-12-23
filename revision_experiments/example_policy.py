"""
Example of a user policy for benchmark.py (T-26-0724 revision).

    python benchmark.py --cell electronics_2x3x2_load085 --policy revision_experiments.example_policy:make_policy

The factory receives the environment and returns an object with predict(obs).
The observation holds, for every machine, the queue length divided by
max_queue (first half of the vector) and a busy flag (second half). With the
flat encoding, predict returns the index of a complete route; the mapping
from a tuple of machine indices to that index is env._route_index.
"""
import numpy as np


class FewestJobsFirstListed:
    """At each stage, join the machine with the fewest jobs (ties to the first listed)."""

    def __init__(self, env):
        self.env = env
        self.dims = env._servers_per_stage
        self.n = env._total_servers
        self.maxq = float(env.cfg.get("max_queue", 50))

    def predict(self, obs):
        jobs = obs[:self.n] * self.maxq + obs[self.n:2 * self.n]
        route, start = [], 0
        for m in self.dims:
            route.append(int(np.argmin(jobs[start:start + m])))
            start += m
        return self.env._route_index[tuple(route)]


def make_policy(env):
    return FewestJobsFirstListed(env)
