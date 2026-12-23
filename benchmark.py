"""
FlexFlowSim steady-state routing benchmark: evaluate one policy on one cell.

A cell is an instance at a bottleneck load (configs/grid). The protocol is
fixed: the route is chosen when the job enters, one decision per arrival;
each replication has a warm-up, a measurement window and a cool-down; all
policies are tested on the same replications of a cell.

    python benchmark.py --list
    python benchmark.py --cell electronics_2x3x2_load085 --policy ShortestQueue
    python benchmark.py --cell cn_j10c5d1_load085 --policy noisy:32
    python benchmark.py --cell electronics_2x3x2_load085 --policy "expr:add(mul(n, m), m)"
    python benchmark.py --cell electronics_2x3x2_load085 --policy revision_experiments.example_policy:make_policy

Policy forms
    <RuleName>          a built-in rule (ShortestQueue, ShortestExpectedDelay, ProportionalRandom, ...)
    noisy:<theta>       shortest expected delay with noise growing along the line
    expr:<expression>   a priority function of n, m, c, s, e (see revision_experiments/gp_rules.py)
    model:<path>        a saved Stable-Baselines3 model (PPO: actions sampled; DQN: greedy)
    <module>:<factory>  your own policy: factory(env) returns an object with predict(obs),
                        and optionally reset(). predict returns the index of a complete route
                        (flat encoding) or, with --action-mode factorised, one machine index per stage.

Information level (--information)
    queue       jobs waiting and in service at every machine (default)
    committed   the same, plus the jobs already routed to a machine that are still
                upstream of it. The observation then has a third block, one entry per machine.
The reference results of the same level are printed next to the new policy.

The objective is the long-run cost per minute: operating cost plus a holding
cost of 1 per job in the system (lower is better). A policy is stable when at
least 99.5% of the jobs that arrive in the window complete; a built-in rule that
ignores the state must also offer every machine a load below 1.

A completion fraction near one does not exclude slow growth of the queues or
late degradation. Add --long to run the long-run check: the window is three
times as long, split in three, and the work in process in the last third is
compared with the first third. Capacity-proportional random routing, which
is stationary by construction, is run on the same replications as a control
variate for the fluctuation of the arrivals. A policy is flagged for late
growth when the adjusted change is above 10% and its 95% interval lies
above zero.
"""
import argparse
import csv
import importlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "revision_experiments"))

if "--information" in sys.argv[:-1]:        # read before measure.py is loaded
    os.environ["FFS_INFO"] = sys.argv[sys.argv.index("--information") + 1]

import measure as M            # noqa: E402
import policy_spec as P        # noqa: E402
import steady_train as S       # noqa: E402

REFERENCE = os.path.join(HERE, "benchmark_reference.csv")


def evaluate(cell, spec, action_mode=None, reps=None, window=None):
    cfg0 = S.load_cell(cell, action_mode or P.action_mode(spec))
    proto = dict(S.test_protocol(cell))
    if window:
        proto["window"] = int(window)
    cfg = M.with_window(cfg0, proto["warmup"], proto["window"], proto["cooldown"], dt=60)
    rows = []
    for r in range(reps or proto["reps"]):
        seed = S.SEED_BLOCK[cell] + r
        w = M.run_once(cfg, P.factory(spec, seed), seed)["window"]
        rows.append({"seed": int(seed), "completion_fraction": w["completion_fraction"],
                     "lead_time": w["lead_time"], "time_avg_wip": w["time_avg_wip"],
                     "throughput_rate": w["throughput_rate"], "cost_rate": w["cost_rate"],
                     "cost_per_unit": w["cost_per_unit"], "total_cost_rate": M.total_cost_rate(w),
                     "wip_drift": M.wip_drift(w)})
    return rows, proto


def long_check(cell, spec, action_mode=None, reps=None):
    """Long-run check of the policy against the reference rule on the same replications."""
    proto = S.test_protocol(cell)
    seeds = [S.SEED_BLOCK[cell] + r for r in range(reps or proto["reps"])]
    pol = M.long_run(S.load_cell(cell, action_mode or P.action_mode(spec)), proto, seeds, lambda s: P.factory(spec, s))
    ref = M.long_run(S.load_cell(cell), proto, seeds, lambda s: P.factory(M.LONG_REFERENCE, s))
    return M.long_run_verdict(pol, ref)


def summary(rows, cell, spec):
    out = {}
    for k in ["total_cost_rate", "lead_time", "time_avg_wip", "cost_per_unit"]:
        out[k], out[k + "_hw"] = M.mean_ci([r[k] for r in rows])
    out["completion_fraction"] = float(np.mean([r["completion_fraction"] for r in rows]))
    out["largest_machine_load"] = M.largest_machine_load(spec, S.load_cell(cell))
    out["stable"] = M.is_stable(spec, S.load_cell(cell), out["completion_fraction"])
    out["drift"] = M.stationarity([r["wip_drift"] for r in rows])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list the cells")
    ap.add_argument("--cell")
    ap.add_argument("--policy")
    ap.add_argument("--information", choices=["queue", "committed"], default="queue", help="what a policy observes")
    ap.add_argument("--action-mode", choices=["flat", "factorised"], help="default: flat (factorised for a factorised saved model)")
    ap.add_argument("--long", action="store_true", help="also run the long-run stationarity check")
    ap.add_argument("--reps", type=int, help="replications (default: the protocol's 10)")
    ap.add_argument("--window", type=int, help="window length in minutes (default: the protocol's 20,000)")
    ap.add_argument("--out", help="write the per-replication results to this JSON file")
    a = ap.parse_args()
    try:                                    # quiet exit when the output is piped to head
        import signal
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    except (AttributeError, ValueError):
        pass
    if a.list or not (a.cell and a.policy):
        for cell in sorted(S.SEED_BLOCK):
            cfg = S.load_cell(cell)
            dims = [len(st["servers"]) for st in cfg["stages"]]
            print(f"{cell:28s} machines per stage {dims}  routes {int(np.prod(dims)):4d}  "
                  f"test seeds {S.SEED_BLOCK[cell]}..{S.SEED_BLOCK[cell] + S.TEST['reps'] - 1}")
        return
    rows, proto = evaluate(a.cell, a.policy, a.action_mode, a.reps, a.window)
    s = summary(rows, a.cell, a.policy)
    print(f"cell {a.cell}   policy {a.policy}   warm-up {proto['warmup']}  window {proto['window']}  "
          f"cool-down {proto['cooldown']}  replications {len(rows)}")
    print(f"  total cost per minute  {s['total_cost_rate']:8.2f} +- {s['total_cost_rate_hw']:.2f}   (objective, lower is better)")
    print(f"  lead time (min)        {s['lead_time']:8.1f} +- {s['lead_time_hw']:.1f}")
    print(f"  work in process        {s['time_avg_wip']:8.2f} +- {s['time_avg_wip_hw']:.2f}")
    print(f"  operating cost per job {s['cost_per_unit']:8.1f} +- {s['cost_per_unit_hw']:.1f}")
    print(f"  completion fraction    {s['completion_fraction']:8.3f}   {'stable' if s['stable'] else 'UNSTABLE'}")
    if s["largest_machine_load"] is not None:
        print(f"  largest machine load   {s['largest_machine_load']:8.3f}   (from the routing fractions)")
    d = s["drift"]
    print(f"  drift between halves   {d['mean']:+8.3f} +- {d['half_width']:.3f}   (quick indicator; --long runs the check)")
    if a.long:
        v = long_check(a.cell, a.policy, a.action_mode, a.reps)
        s["long_run"] = v
        print(f"long-run check: window {M.LONG_FACTOR * proto['window']} in {M.LONG_PARTS} parts, "
              f"work in process in the last part against the first")
        print(f"  change                 {v['change']:+8.3f} +- {v['change_hw']:.3f}")
        print(f"  adjusted with {M.LONG_REFERENCE} on the same replications")
        print(f"                         {v['adjusted_change']:+8.3f} +- {v['adjusted_hw']:.3f}   "
              f"{'LATE GROWTH' if v['late_growth'] else 'no late growth found'}")
        print(f"  largest ratio in a replication {v['largest_ratio']:.2f}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"cell": a.cell, "policy": a.policy, "protocol": proto, "rows": rows, "summary": s}, f, indent=1)
    if os.path.exists(REFERENCE):
        ref = [r for r in csv.DictReader(open(REFERENCE)) if r["cell"] == a.cell and r["information"] == a.information]
        if ref:
            print("\nreference results for this cell (benchmark_reference.csv):")
            unstable = [r for r in ref if not r["total_cost_rate"]]
            for r in sorted([r for r in ref if r not in unstable], key=lambda r: float(r["total_cost_rate"])):
                print(f"  {r['policy']:44s} {float(r['total_cost_rate']):8.2f}   lead time {float(r['lead_time']):7.1f}   {r['runs']}   {r['kind']}")
            if unstable:
                print(f"  not shown, unstable in this cell: {', '.join(r['policy'] for r in unstable)}")


if __name__ == "__main__":
    main()
