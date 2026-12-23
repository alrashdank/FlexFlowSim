"""
FlexFlowSim — N-Stage, M-Server Heterogeneous Flow Shop Environment
====================================================================

Gymnasium-compatible discrete-event simulation (SimPy backend) for
multi-objective reinforcement learning research in manufacturing routing.

Generalises the 2-stage/4-server environment from Paper 2 to:
  - Arbitrary number of stages (N >= 1)
  - Arbitrary number of servers per stage (M_i >= 1)
  - Configurable service time distributions (normal, exponential, lognormal, uniform)
  - JSON-driven parameterisation (no hard-coded values)

Action space:
  Discrete(prod(M_i)) — each action maps to a tuple of server indices,
  one per stage. E.g. with [2, 3] servers: 6 actions mapping to
  (stage1_server, stage2_server) tuples.

Observation space:
  Box(0, 1, shape=(2 * sum(M_i),)) — normalised queue lengths and
  in-service flags for every server across all stages.

Reward:
  Weighted linear scalarisation of three objectives (all continuous per step):
    r_cost = -(cost_rate × dt) / norm[0]        [minimise cost]
    r_tp   = (departure_rate × dt) / norm[1]     [maximise throughput]
    r_lt   = -(WIP × dt) / norm[2]               [minimise lead time / WIP]
    R = scale × (w_cost × r_cost + w_tp × r_tp + w_lt × r_lt)

Reference:
  Babor & Hitzmann (2022), DOI: 10.17632/dhgbssb8ns.2 (bakery config)
  Therkelsen et al. (2014), J. Food Engineering (cost ratios)
"""

import json
import math
import warnings
from itertools import product as cartesian_product
from pathlib import Path

import gymnasium as gym
import numpy as np
import simpy
from gymnasium import spaces


# ═══════════════════════════════════════════════════════════════════
# SERVICE TIME SAMPLERS
# ═══════════════════════════════════════════════════════════════════

def _make_sampler(dist_cfg, rng):
    """Return a callable(rng) -> float for the given distribution config."""
    dist = dist_cfg["distribution"].lower()
    if dist == "exponential":
        mu = float(dist_cfg["mean"])
        return lambda: max(rng.exponential(mu), 1e-6)
    elif dist == "normal":
        mu = float(dist_cfg["mean"])
        sigma = float(dist_cfg["std"])
        min_val = float(dist_cfg.get("min", 0.1))
        return lambda: max(rng.normal(mu, sigma), min_val)
    elif dist == "lognormal":
        mu = float(dist_cfg["mean"])
        sigma = float(dist_cfg["std"])
        return lambda: max(rng.lognormal(mu, sigma), 1e-6)
    elif dist == "uniform":
        lo = float(dist_cfg["low"])
        hi = float(dist_cfg["high"])
        return lambda: rng.uniform(lo, hi)
    else:
        raise ValueError(f"Unknown distribution: {dist}")


# ═══════════════════════════════════════════════════════════════════
# CONFIG LOADING
# ═══════════════════════════════════════════════════════════════════

def load_config(path):
    """Load and validate a FlexFlowSim JSON config file."""
    with open(path) as f:
        cfg = json.load(f)

    required = ["stages", "arrival", "waiting_cost", "max_time", "dt",
                 "max_queue", "norm_constants"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"Config missing keys: {missing}")

    for i, stage in enumerate(cfg["stages"]):
        if "servers" not in stage or len(stage["servers"]) < 1:
            raise ValueError(f"Stage {i} must have at least 1 server")
        for j, srv in enumerate(stage["servers"]):
            if "service_time" not in srv:
                raise ValueError(f"Stage {i}, Server {j}: missing 'service_time'")
            if "processing_cost" not in srv:
                raise ValueError(f"Stage {i}, Server {j}: missing 'processing_cost'")

    return cfg


# ═══════════════════════════════════════════════════════════════════
# ENVIRONMENT
# ═══════════════════════════════════════════════════════════════════

class FlexFlowSimEnv(gym.Env):
    """
    N-stage, M-server heterogeneous flow shop with MORL reward.

    Parameters
    ----------
    config : dict or str or Path
        Environment configuration. If str/Path, loaded from JSON file.
    weights : tuple of float
        (w_cost, w_throughput, w_leadtime) for reward scalarisation.
    reward_scale : float
        Multiplicative scale for the scalarised reward (default 10.0).
    seed : int, optional
        Random seed.
    decision_mode : {"interval", "arrival"}, optional
        "interval" (default, the published behaviour): one action every dt
        minutes, applied to every job arriving in that interval.
        "arrival": one action per arriving job, taken at its arrival instant;
        the complete route is still fixed at entry. Overrides the
        "decision_mode" config key.
    dedicated_arrival_rng : bool, optional
        If True, inter-arrival times come from their own random stream, so
        the arrival sequence for a given seed does not depend on the routing
        policy. Default False (the published behaviour: one shared stream).
        Overrides the "dedicated_arrival_rng" config key.
    action_mode : {"flat", "factorised"}, optional
        "flat" (default, the published behaviour): one discrete action per
        complete route, so the action count is the product of the servers
        per stage. "factorised": one choice per stage (MultiDiscrete), so the
        action dimensions grow with the sum of the servers per stage. The
        routing problem is the same in both: the complete route is fixed at
        entry. Requires decision_mode="arrival". Overrides the "action_mode"
        config key.
    warmup, cooldown : float, optional
        Measurement window, in minutes. Window statistics are collected only
        on [warmup, max_time - cooldown): jobs are "measured" if they arrive
        in the window, and the run continues through the cool-down so that
        measured jobs can finish under normal congestion. Defaults 0 and 0
        (window = whole run). Override the "measurement" config key
        ({"warmup": w, "cooldown": c}). The window statistics are exact
        time integrals and are returned in info["window"] at the end of the
        run; they do not alter the simulation or the published metrics.
    """

    metadata = {"render_modes": []}

    def __init__(self, config, weights=(0.33, 0.33, 0.34),
                 reward_scale=10.0, seed=None,
                 decision_mode=None, dedicated_arrival_rng=None,
                 warmup=None, cooldown=None, action_mode=None):
        super().__init__()

        # Load config
        if isinstance(config, (str, Path)):
            self.cfg = load_config(config)
        else:
            self.cfg = config

        self.weights = np.array(weights, dtype=np.float32)
        self.reward_scale = reward_scale

        # Parse stage/server structure
        self._stages = self.cfg["stages"]
        self._n_stages = len(self._stages)
        self._servers_per_stage = [len(s["servers"]) for s in self._stages]
        self._total_servers = sum(self._servers_per_stage)

        # Build action map: action_index -> tuple of server indices per stage.
        # The factorised encoding needs no list of complete routes.
        amode = (action_mode if action_mode is not None
                 else self.cfg.get("action_mode", "flat"))
        self._action_mode = str(amode).lower()
        self._action_tuples = [] if self._action_mode == "factorised" else list(
            cartesian_product(*(range(m) for m in self._servers_per_stage))
        )
        self._n_actions = math.prod(self._servers_per_stage)

        # Flat server index mapping: (stage_idx, local_srv_idx) -> flat_idx
        self._flat_idx = {}
        idx = 0
        for si, n_srv in enumerate(self._servers_per_stage):
            for sj in range(n_srv):
                self._flat_idx[(si, sj)] = idx
                idx += 1

        # Spaces
        self.action_space = (None if self._action_mode == "factorised"   # set below
                             else spaces.Discrete(self._n_actions))
        # Opt-in: observe_committed adds, per machine, the jobs already routed
        # to it that are still at an earlier stage. The controller fixed those
        # routes itself, so this is known information. Default: not observed.
        self._observe_committed = bool(self.cfg.get("observe_committed", False))
        # queue_lens + in_service flags (+ committed jobs still upstream)
        obs_dim = (3 if self._observe_committed else 2) * self._total_servers
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        # System params
        self._arrival_cfg = self.cfg["arrival"]
        self._waiting_cost = float(self.cfg["waiting_cost"])
        self._max_time = float(self.cfg["max_time"])
        self._dt = float(self.cfg["dt"])
        self._max_queue = float(self.cfg["max_queue"])
        self._norm = [float(n) for n in self.cfg["norm_constants"]]
        # Reward (opt-in). "submitted": the published three-term reward.
        # "holding": minus (operating cost + holding_cost per job in the
        # system), integrated since the previous decision and divided by
        # reward_divisor. The default keeps the published behaviour.
        self._reward_mode = self.cfg.get("reward_mode", "submitted")
        self._holding_cost = float(self.cfg.get("holding_cost", 1.0))
        self._reward_divisor = float(self.cfg.get("reward_divisor", 1000.0))

        # Per-server cost arrays (flat)
        self._processing_cost = np.zeros(self._total_servers)
        self._idle_cost = np.zeros(self._total_servers)
        for si, stage in enumerate(self._stages):
            for sj, srv in enumerate(stage["servers"]):
                fi = self._flat_idx[(si, sj)]
                self._processing_cost[fi] = float(srv["processing_cost"])
                self._idle_cost[fi] = float(srv.get("idle_cost", 1.0))

        # RNG
        self._rng = np.random.default_rng(seed)
        self._current_action = 0

        # Opt-in options (defaults reproduce the published behaviour)
        mode = (decision_mode if decision_mode is not None
                else self.cfg.get("decision_mode", "interval"))
        self._decision_mode = str(mode).lower()
        if self._decision_mode not in ("interval", "arrival"):
            raise ValueError(f"Unknown decision_mode: {mode}")
        dar = (dedicated_arrival_rng if dedicated_arrival_rng is not None
               else self.cfg.get("dedicated_arrival_rng", False))
        self._dedicated_arrival_rng = bool(dar)

        if self._action_mode not in ("flat", "factorised"):
            raise ValueError(f"Unknown action_mode: {amode}")
        self._servers_per_stage = [len(st["servers"]) for st in self._stages]
        self._route_index = {r: a for a, r in enumerate(self._action_tuples)}
        if self._action_mode == "factorised":
            if self._decision_mode != "arrival":
                raise ValueError('action_mode="factorised" requires '
                                 'decision_mode="arrival"')
            self.action_space = spaces.MultiDiscrete(self._servers_per_stage)

        meas = self.cfg.get("measurement", {})
        self._warmup = float(warmup if warmup is not None else meas.get("warmup", 0.0))
        self._cooldown = float(cooldown if cooldown is not None else meas.get("cooldown", 0.0))
        if (self._warmup < 0 or self._cooldown < 0
                or self._warmup + self._cooldown >= self._max_time):
            raise ValueError("warmup and cooldown must be non-negative and "
                             "leave a non-empty measurement window")
        self._w_start = self._warmup
        self._w_end = self._max_time - self._cooldown
        # Stationarity diagnostic: the window is split into equal parts and
        # the time-average work in process is kept for each (default 2).
        self._w_parts = max(int(meas.get("parts", 2)), 1)
        self._w_part = (self._w_end - self._w_start) / self._w_parts

    @property
    def decision_mode(self):
        return self._decision_mode

    @property
    def n_stages(self):
        return self._n_stages

    @property
    def servers_per_stage(self):
        return list(self._servers_per_stage)

    @property
    def n_actions(self):
        return self._n_actions

    @property
    def action_map(self):
        return list(self._action_tuples)

    # ─────────────────────────────────────────────────────────────
    # RESET
    # ─────────────────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._simpy_env = simpy.Environment()
        self._resources = [
            simpy.Resource(self._simpy_env, capacity=1)
            for _ in range(self._total_servers)
        ]

        # State tracking (flat arrays indexed by flat server index)
        self._queue_len = np.zeros(self._total_servers, dtype=np.float64)
        self._in_service = np.zeros(self._total_servers, dtype=np.float64)
        self._upstream = np.zeros(self._total_servers, dtype=np.float64)
        self._departures = 0
        self._current_action = 0

        # Cost accumulators
        self._acc_processing = 0.0
        self._acc_idle = 0.0
        self._acc_waiting = 0.0

        # Lead time tracking
        self._lt_sum = 0.0
        self._lt_count = 0

        # Utilisation tracking
        self._busy_time = np.zeros(self._total_servers, dtype=np.float64)

        # Measurement-window statistics (exact time integrals, per server)
        self._win_t = [0.0] * self._total_servers
        self._win_queue = [0.0] * self._total_servers
        self._win_busy = [0.0] * self._total_servers
        self._win_wip_part = [0.0] * self._w_parts   # work-in-process integral per part of the window
        self._win_arrived = 0
        self._win_departed = 0
        self._win_completed = 0
        self._win_lt_sum = 0.0
        self._arrived_total = 0

        # Build service time samplers (must be rebuilt each reset for RNG state)
        self._samplers = {}
        for si, stage in enumerate(self._stages):
            for sj, srv in enumerate(stage["servers"]):
                fi = self._flat_idx[(si, sj)]
                self._samplers[fi] = _make_sampler(srv["service_time"], self._rng)

        # Arrival sampler
        if self._dedicated_arrival_rng:
            arrival_rng = np.random.default_rng(
                int(self._rng.integers(0, 2**62)))
        else:
            arrival_rng = self._rng
        self._arrival_sampler = _make_sampler(self._arrival_cfg, arrival_rng)

        if self._decision_mode == "arrival":
            # One decision per arriving job: run until the first arrival.
            self._awaiting_decision = False
            self._route_evt = None
            self._decision_evt = self._simpy_env.event()
            self._simpy_env.process(self._arrival_process_per_arrival())
            self._advance_to_decision()
            return self._get_obs(), self._get_info()

        # Start simulation
        self._simpy_env.process(self._arrival_process())
        self._simpy_env.run(until=self._dt)
        self._accumulate_costs(self._dt)

        return self._get_obs(), self._get_info()

    # ─────────────────────────────────────────────────────────────
    # STEP
    # ─────────────────────────────────────────────────────────────
    def step(self, action):
        if self._decision_mode == "arrival":
            return self._step_per_arrival(action)

        self._current_action = int(action)
        t_start = self._simpy_env.now
        t_end = t_start + self._dt
        dep_before = self._departures

        self._simpy_env.run(until=t_end)
        dt_actual = max(self._simpy_env.now - t_start, 1e-9)

        self._accumulate_costs(dt_actual)
        new_departures = self._departures - dep_before
        reward = self._compute_reward(dt_actual, new_departures)

        truncated = self._simpy_env.now >= self._max_time
        obs = self._get_obs()
        info = self._get_info()
        info["new_departures"] = new_departures
        if truncated:
            info["window"] = self.window_stats()

        return obs, reward, False, truncated, info

    # ─────────────────────────────────────────────────────────────
    # PER-ARRIVAL DECISIONS (opt-in, decision_mode="arrival")
    # ─────────────────────────────────────────────────────────────
    def _step_per_arrival(self, action):
        """Route the job that is waiting at the entry, then advance the
        simulation to the next arrival (or to max_time)."""
        if self._action_mode == "factorised":
            route = tuple(int(a) for a in np.asarray(action).ravel())
        else:
            self._current_action = int(action)
            route = self._action_tuples[int(action)]
        dep_before = self._departures

        if self._awaiting_decision:
            self._awaiting_decision = False
            self._decision_evt = self._simpy_env.event()
            self._route_evt.succeed(route)

        reward = self._advance_to_decision()

        truncated = self._simpy_env.now >= self._max_time
        obs = self._get_obs()
        info = self._get_info()
        info["new_departures"] = self._departures - dep_before
        if truncated:
            info["window"] = self.window_stats()
        return obs, reward, False, truncated, info

    def _advance_to_decision(self):
        """Advance until a job arrives and needs a route, or until max_time.

        Costs and reward are accumulated on the same dt grid as the interval
        mode (slices are additionally cut at arrival instants), so totals and
        returns are comparable between the two modes.
        """
        reward = 0.0
        dt = self._dt
        sim = self._simpy_env
        while not self._awaiting_decision:
            t0 = sim.now
            if t0 >= self._max_time:
                break
            t_tick = min((math.floor(t0 / dt + 1e-9) + 1) * dt, self._max_time)
            dep_before = self._departures
            tick = sim.timeout(max(t_tick - t0, 0.0))
            sim.run(until=simpy.AnyOf(sim, [self._decision_evt, tick]))
            dt_actual = sim.now - t0
            if dt_actual > 0.0:
                self._accumulate_costs(dt_actual)
                reward += self._compute_reward(
                    dt_actual, self._departures - dep_before)
        return reward

    def _arrival_process_per_arrival(self):
        while True:
            iat = self._arrival_sampler()
            yield self._simpy_env.timeout(iat)
            # Hand control to the agent at the arrival instant; the arriving
            # job is not yet in any queue when the observation is taken.
            self._route_evt = self._simpy_env.event()
            self._awaiting_decision = True
            self._decision_evt.succeed()
            server_route = yield self._route_evt
            self._simpy_env.process(self._entity_process(server_route))

    # ─────────────────────────────────────────────────────────────
    # SIMPY PROCESSES
    # ─────────────────────────────────────────────────────────────
    def _arrival_process(self):
        while True:
            iat = self._arrival_sampler()
            yield self._simpy_env.timeout(iat)
            server_route = self._action_tuples[self._current_action]
            self._simpy_env.process(self._entity_process(server_route))

    _stage_router = None

    def set_stage_router(self, fn):
        """Reference experiments only. With fn(stage_idx) -> local server
        index, the server is chosen when the job reaches each stage, on the
        state at that moment, instead of following the route fixed at entry.
        The default (None) keeps the published behaviour."""
        self._stage_router = fn

    def _entity_process(self, server_route):
        """Entity flows through stages sequentially, using the pre-assigned server at each stage."""
        arrival_time = self._simpy_env.now
        self._arrived_total += 1
        measured = self._w_start <= arrival_time < self._w_end
        if measured:
            self._win_arrived += 1

        if self._stage_router is None:          # committed jobs still upstream of each machine
            for stage_idx, local_srv_idx in enumerate(server_route):
                self._upstream[self._flat_idx[(stage_idx, local_srv_idx)]] += 1

        for stage_idx, local_srv_idx in enumerate(server_route):
            if self._stage_router is not None:
                local_srv_idx = self._stage_router(stage_idx)
            fi = self._flat_idx[(stage_idx, local_srv_idx)]

            if self._stage_router is None:
                self._upstream[fi] -= 1
            self._win_flush(fi)
            self._queue_len[fi] += 1
            with self._resources[fi].request() as req:
                yield req
                self._win_flush(fi)
                self._queue_len[fi] -= 1
                self._in_service[fi] += 1
                svc_time = self._samplers[fi]()
                yield self._simpy_env.timeout(svc_time)
                self._win_flush(fi)
                self._in_service[fi] -= 1

        # Departure (after last stage)
        self._departures += 1
        self._lt_sum += self._simpy_env.now - arrival_time
        self._lt_count += 1
        now = self._simpy_env.now
        if self._w_start <= now < self._w_end:
            self._win_departed += 1
        if measured:
            self._win_completed += 1
            self._win_lt_sum += now - arrival_time

    # ─────────────────────────────────────────────────────────────
    # MEASUREMENT WINDOW (exact, event-driven; does not affect the run)
    # ─────────────────────────────────────────────────────────────
    def _win_flush(self, fi):
        """Integrate server fi's queue length and busy state up to now,
        restricted to the measurement window. Call before changing them."""
        now = self._simpy_env.now
        a = self._win_t[fi] if self._win_t[fi] > self._w_start else self._w_start
        b = now if now < self._w_end else self._w_end
        if b > a:
            self._win_queue[fi] += self._queue_len[fi] * (b - a)
            if self._in_service[fi] > 0:
                self._win_busy[fi] += b - a
            w = self._queue_len[fi] + (1.0 if self._in_service[fi] > 0 else 0.0)
            if w:
                k = min(int((a - self._w_start) / self._w_part), self._w_parts - 1)
                while True:
                    edge = self._w_start + (k + 1) * self._w_part
                    if b <= edge or k == self._w_parts - 1:
                        self._win_wip_part[k] += w * (b - a)
                        break
                    self._win_wip_part[k] += w * (edge - a)
                    a = edge
                    k += 1
        self._win_t[fi] = now

    def window_stats(self):
        """Statistics for the measurement window [warmup, max_time - cooldown).

        Time averages are exact integrals of the piecewise-constant state.
        "lead_time" is the mean over measured jobs (those arriving in the
        window) that have departed so far; "completion_fraction" says how
        many of them that is.
        """
        for fi in range(self._total_servers):
            self._win_flush(fi)
        now = self._simpy_env.now
        length = max(min(now, self._w_end) - self._w_start, 1e-9)
        busy = np.array(self._win_busy)
        queue = np.array(self._win_queue)
        proc = float(busy @ self._processing_cost)
        idle = float((length - busy) @ self._idle_cost)
        wait = self._waiting_cost * float(queue.sum())
        cost = proc + idle + wait
        done = self._win_completed
        # Stationarity diagnostic: time-average work in process in each part
        # of the window (defined once the window has ended).
        ended = now >= self._w_end
        parts = [float(x / max(self._w_part, 1e-9)) if ended else float("nan") for x in self._win_wip_part]
        return {
            "wip_parts": parts,
            "start": self._w_start, "end": self._w_end, "length": length,
            "arrived": self._win_arrived,
            "departed": self._win_departed,
            "completed": done,
            "completion_fraction": done / max(self._win_arrived, 1),
            "lead_time": self._win_lt_sum / done if done else 0.0,
            "throughput_rate": self._win_departed / length,
            "cost": cost, "cost_rate": cost / length,
            "processing_cost": proc, "idle_cost": idle, "waiting_cost": wait,
            "cost_per_unit": cost / max(self._win_departed, 1),
            "time_avg_wip": float((queue.sum() + busy.sum()) / length),
            "utilisation": (busy / length).tolist(),
            "time_avg_queue": (queue / length).tolist(),
        }

    # ─────────────────────────────────────────────────────────────
    # COST & UTILISATION
    # ─────────────────────────────────────────────────────────────
    def _accumulate_costs(self, dt):
        for i in range(self._total_servers):
            busy = min(self._in_service[i], 1.0)
            self._acc_processing += busy * self._processing_cost[i] * dt
            self._acc_idle += (1.0 - busy) * self._idle_cost[i] * dt
            self._busy_time[i] += busy * dt
        self._acc_waiting += self._waiting_cost * np.sum(self._queue_len) * dt

    # ─────────────────────────────────────────────────────────────
    # REWARD
    # ─────────────────────────────────────────────────────────────
    def _compute_reward(self, dt, new_departures):
        norm = self._norm

        # Cost rate
        cost_rate = 0.0
        for i in range(self._total_servers):
            busy = min(self._in_service[i], 1.0)
            cost_rate += busy * self._processing_cost[i]
            cost_rate += (1.0 - busy) * self._idle_cost[i]
        cost_rate += self._waiting_cost * np.sum(self._queue_len)

        # Throughput rate (running average)
        t = max(self._simpy_env.now, 0.01)
        departure_rate = self._departures / t

        # WIP (instantaneous)
        wip = np.sum(self._queue_len) + np.sum(np.minimum(self._in_service, 1.0))

        if self._reward_mode == "holding":
            return float(-(cost_rate + self._holding_cost * wip) * dt / self._reward_divisor)

        # Normalised components
        r_cost = -(cost_rate * dt) / max(norm[0], 1e-9)
        r_tp = (departure_rate * dt) / max(norm[1], 1e-9)
        r_lt = -(wip * dt) / max(norm[2], 1e-9)

        w = self.weights
        return float(self.reward_scale * (w[0] * r_cost + w[1] * r_tp + w[2] * r_lt))

    # ─────────────────────────────────────────────────────────────
    # OBSERVATION
    # ─────────────────────────────────────────────────────────────
    def _get_obs(self):
        mq, n = self._max_queue, self._total_servers
        obs = np.zeros(self.observation_space.shape[0], dtype=np.float32)
        for i in range(n):
            obs[i] = np.clip(self._queue_len[i] / mq, 0, 1)
            obs[n + i] = np.clip(self._in_service[i], 0, 1)
            if self._observe_committed:
                obs[2 * n + i] = np.clip(self._upstream[i] / mq, 0, 1)
        return obs

    # ─────────────────────────────────────────────────────────────
    # INFO
    # ─────────────────────────────────────────────────────────────
    def _get_info(self):
        total_cost = self._acc_processing + self._acc_idle + self._acc_waiting
        avg_lt = self._lt_sum / self._lt_count if self._lt_count > 0 else 0.0
        t = max(self._simpy_env.now, 1e-9)

        # Per-server utilisation
        util = [self._busy_time[i] / t for i in range(self._total_servers)]

        # Per-stage utilisation (average across servers in that stage)
        stage_util = []
        for si in range(self._n_stages):
            stage_utils = [util[self._flat_idx[(si, sj)]]
                           for sj in range(self._servers_per_stage[si])]
            stage_util.append(float(np.mean(stage_utils)))

        return {
            "total_cost": total_cost,
            "processing_cost": self._acc_processing,
            "idle_cost": self._acc_idle,
            "waiting_cost": self._acc_waiting,
            "total_departed": self._departures,
            "avg_lead_time": avg_lt,
            "lt_count": self._lt_count,
            "wip": float(np.sum(self._queue_len) + np.sum(self._in_service)),
            "arrived": self._arrived_total,
            "sim_time": self._simpy_env.now,
            "utilisation": util,
            "stage_utilisation": stage_util,
        }

    # ─────────────────────────────────────────────────────────────
    # UTILITIES
    # ─────────────────────────────────────────────────────────────
    def describe(self):
        """Print a human-readable summary of the environment configuration."""
        lines = [
            f"FlexFlowSim Environment",
            f"  Stages: {self._n_stages}",
            f"  Servers per stage: {self._servers_per_stage}",
            f"  Total servers: {self._total_servers}",
            f"  Action space: Discrete({self._n_actions})",
            f"  Observation space: Box(shape=({2 * self._total_servers},))",
            f"  Arrival: {self._arrival_cfg}",
            f"  Max time: {self._max_time}, dt: {self._dt}",
            f"  Norm constants: {self._norm}",
            f"  Weights: {self.weights.tolist()}",
        ]
        for si, stage in enumerate(self._stages):
            name = stage.get("name", f"Stage {si+1}")
            lines.append(f"\n  {name}:")
            for sj, srv in enumerate(stage["servers"]):
                sname = srv.get("name", f"Server {sj+1}")
                dist = srv["service_time"]
                pcost = srv["processing_cost"]
                lines.append(f"    {sname}: {dist}, proc_cost={pcost}")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════
# BACKWARD COMPATIBILITY WRAPPER
# ═══════════════════════════════════════════════════════════════════

class MultiServerMORLEnv(FlexFlowSimEnv):
    """
    Drop-in replacement for the Paper 2 environment.

    Accepts the old-style params dict and converts to FlexFlowSim config.
    """

    _LEGACY_DEFAULTS = {
        "interarrival_mu": 1.8,
        "service_mu": [2.0, 5.0, 2.0, 5.0],
        "processing_cost": [15.0, 3.0, 15.0, 3.0],
        "idle_cost": [1.0, 1.0, 1.0, 1.0],
        "waiting_cost": 0.1,
        "norm_constants": [25000.0, 330.0, 56000.0],
        "dt": 0.2,
        "max_time": 1000.0,
        "max_queue": 50.0,
    }

    def __init__(self, weights=(0.33, 0.33, 0.34), params=None, seed=None):
        p = {**self._LEGACY_DEFAULTS, **(params or {})}
        config = self._convert_legacy(p)
        super().__init__(config=config, weights=weights, seed=seed)

    @staticmethod
    def _convert_legacy(p):
        """Convert Paper 2 flat params to FlexFlowSim config."""
        smu = p["service_mu"]
        pcost = p["processing_cost"]
        icost = p["idle_cost"]

        def _srv(idx):
            return {
                "name": f"Server {idx + 1}",
                "service_time": {"distribution": "exponential", "mean": smu[idx]},
                "processing_cost": pcost[idx],
                "idle_cost": icost[idx],
            }

        return {
            "stages": [
                {"name": "Stage 1", "servers": [_srv(0), _srv(1)]},
                {"name": "Stage 2", "servers": [_srv(2), _srv(3)]},
            ],
            "arrival": {"distribution": "exponential", "mean": p["interarrival_mu"]},
            "waiting_cost": p["waiting_cost"],
            "max_time": p["max_time"],
            "dt": p["dt"],
            "max_queue": p["max_queue"],
            "norm_constants": p["norm_constants"],
        }


# ═══════════════════════════════════════════════════════════════════
# SMOKE TEST
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=== Backward Compatibility (Paper 2 style) ===")
    env = MultiServerMORLEnv(weights=(0.33, 0.33, 0.34), seed=42)
    print(env.describe())
    obs, info = env.reset()
    total_reward = 0
    for step in range(100):
        obs, reward, _, truncated, info = env.step(env.action_space.sample())
        total_reward += reward
        if truncated:
            break
    print(f"\nSteps: {step+1}, Reward: {total_reward:.4f}, Dep: {info['total_departed']}")
    print(f"Utilisation: {[f'{u:.3f}' for u in info['utilisation']]}")
    print("Legacy smoke test PASSED\n")

    # Test with JSON config if available
    import os
    bakery_cfg = os.path.join(os.path.dirname(__file__), "configs", "bakery_bk50.json")
    if os.path.exists(bakery_cfg):
        print("=== Bakery BK50 Config ===")
        env2 = FlexFlowSimEnv(config=bakery_cfg, weights=(0.33, 0.33, 0.34), seed=42)
        print(env2.describe())
        obs, info = env2.reset()
        total_reward = 0
        for step in range(100):
            obs, reward, _, truncated, info = env2.step(env2.action_space.sample())
            total_reward += reward
            if truncated:
                break
        print(f"\nSteps: {step+1}, Reward: {total_reward:.4f}, Dep: {info['total_departed']}")
        print(f"Utilisation: {[f'{u:.3f}' for u in info['utilisation']]}")
        print("Bakery smoke test PASSED")
