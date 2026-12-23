"""
The whole experiment grid of the revision in one resumable script (T-26-0724).

    python revision_experiments/run_grid.py --dry-run                 # list the jobs, run nothing
    python revision_experiments/run_grid.py --smoke --procs 4         # tiny end-to-end test, a few minutes
    python revision_experiments/run_grid.py --procs 4 --stages check warmup rules searched reference tradeoff
    python revision_experiments/run_grid.py --procs 4 --stages learn --seeds 42     # one training seed first
    python revision_experiments/run_grid.py --procs 4                 # everything, in order

Information level: --info queue (default) or --info committed. With "committed"
the observation also holds, per machine, the jobs already routed to it that
are still at an earlier stage (measure.INFO). The two levels are two separate
grids with the same code, cells, seeds and protocol; the warm-up study and the
ablation of the training protocol are run once, at the level "queue". Run both:
    python revision_experiments/run_grid.py --procs 4 --info committed
    python revision_experiments/run_grid.py --procs 4 --info queue

Stages, in the order they run:
    check      tests of the code; library versions written to environment.json
    warmup     MSER-5 warm-up truncation points on the grid cells
    rules      fixed rules and the published baselines on the test replications of every cell
    searched   rules found by search: shortest expected delay and the composite rule (CMA-ES),
               the noisy rule (grid), the evolved rule (genetic programming)
    reference  the rule applied at each stage with current information
    tradeoff   best rule as the holding cost varies (bakery and electronics)
    learn      PPO (flat and factorised) and DQN, five training seeds, 600,000 simulated arrivals each
    budget     PPO with four times the budget on the 243-route cell, where training had not converged
    setup      PPO with the learning setup of the submission on the same cell, for comparison
    ablation   training protocol on the electronics cell: decision timing by discount, arms A, B and C
    longrun    long-run check of every reported policy
    greedy     selected PPO models tested with the most likely action
    diagnose   agreement of PPO and two rules with the smallest expected delay
    tables     summary tables, benchmark_reference.csv and grid_results_<level>.zip

Design (manuscript, experimental design):
    cells for all policies   5 instances x bottleneck loads 0.70 and 0.85     (10 cells)
    cells for rules only     bakery and electronics at load 0.95              (2 cells)
    learning methods         PPO flat, PPO factorised on the 10 cells; DQN flat on bakery and electronics
    training seeds           42, 123, 256, 512, 1024
    test                     10 replications per cell, the same for every policy

Every job writes a log under <out>/_grid/logs and a stamp under <out>/_grid/done
when it succeeds. A second call skips stamped jobs, so the script can be stopped
and started again; --force runs them again. A failed job does not stop the
others: the script ends with the list of failures and a non-zero exit code.
<out> is revision_experiments/steady_out, or steady_out_committed with
--info committed (with _smoke at the end for --smoke).
"""
import argparse
import glob
import json
import os
import platform
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable

STAGES = ["check", "warmup", "rules", "searched", "reference", "tradeoff",
          "learn", "budget", "setup", "ablation", "longrun", "greedy", "diagnose", "tables"]
SMALL = ["bakery_2x2", "electronics_2x3x2"]
CN = ["cn_j10c5c1", "cn_j10c5d1", "cn_j15c5c1"]
LEARN_CELLS = [f"{i}_load{l}" for l in ("085", "070") for i in SMALL + CN]
RULE_CELLS = LEARN_CELLS + [f"{i}_load095" for i in SMALL]
DQN_CELLS = [c for c in LEARN_CELLS if c.split("_load")[0] in SMALL]
BUDGET_CELLS = ["cn_j10c5d1_load085"]            # where training had not converged at the main budget
ABLATION_CELLS = ["electronics_2x3x2_load085"]   # the cell of the pilot on decision timing
TRADEOFF_CELLS = [f"{i}_load{l}" for i in SMALL for l in ("085", "070")]
SEEDS = [42, 123, 256, 512, 1024]
TRAINING_CODE = 2     # raised when steady_train.py changes what a training run gives, so that models are trained again


def script(name):
    return os.path.join(HERE, name)


def jobs(a, out):
    """The job list. A job is (stage, name, command, wide). A wide job uses all
    processes itself and runs alone; the others run side by side. A command
    may be a function, called when the job starts (it needs earlier results)."""
    smoke = a.smoke
    learn = ["bakery_2x2_load085", "cn_j10c5c1_load085"] if smoke else LEARN_CELLS
    rule_cells = learn if smoke else RULE_CELLS
    dqn = ["bakery_2x2_load085"] if smoke else DQN_CELLS
    budget = ["cn_j10c5c1_load085"] if smoke else (a.budget_cells or BUDGET_CELLS)
    ablation = ["bakery_2x2_load085"] if smoke else (a.ablation_cells or ABLATION_CELLS)
    tradeoff = ["bakery_2x2_load085"] if smoke else TRADEOFF_CELLS
    seeds = a.seeds or ([42, 123] if smoke else SEEDS)
    if a.cells:
        keep = lambda cs: [c for c in cs if c in a.cells]
        learn, rule_cells, dqn, budget, ablation, tradeoff = map(keep, (learn, rule_cells, dqn, budget, ablation, tradeoff))
    total = 2_000 if smoke else a.total
    alt = 4_000 if smoke else a.alt_total
    pop, gens = (6, 2) if smoke else (a.gp_pop, a.gp_gens)
    n = str(a.procs)
    J = []

    # check
    if a.published_env and os.path.exists(a.published_env):
        J.append(("check", "test_env_regression", [PY, script("test_env_regression.py"), a.published_env], False))
    J.append(("check", "test_factorised", [PY, script("test_factorised.py")], False))
    J.append(("check", "test_revision_features", [PY, script("test_revision_features.py")], False))
    J.append(("check", "test_committed_load", [PY, script("test_committed_load.py")], False))

    # warmup
    wm = [PY, script("warmup_mser.py"), "--procs", n] + (["--reps", "4"] if smoke else [])
    low = [c for c in rule_cells if not c.endswith("load095")]
    high = [c for c in rule_cells if c.endswith("load095")]
    if a.info == "committed":                 # one warm-up study serves both levels, and so does
        low, high, ablation = [], [], []      # the ablation, which is about the training protocol
    if low:
        J.append(("warmup", "warmup_load070_085", wm + ["--horizon", "2000" if smoke else "20000", "--cells"] + low, True))
    if high:
        J.append(("warmup", "warmup_load095", wm + ["--horizon", "80000", "--cells"] + high, True))

    # rules, searched rules, trade-off: one job per cell and script
    for c in rule_cells:
        J.append(("rules", f"rules__{c}", [PY, script("steady_train.py"), "--rules", "--cell", c], False))
        J.append(("rules", f"baselines__{c}", [PY, script("baseline_rules.py"), "--cells", c], False))
        J.append(("searched", f"noisy__{c}", [PY, script("noisy_sed.py"), "--cells", c, "--procs", "1"], False))
        J.append(("searched", f"composite__{c}", [PY, script("tuned_rules.py"), "--cells", c, "--procs", "1"], False))
    for c in rule_cells:                      # the long searches last, so the short ones report first
        J.append(("searched", f"evolved__{c}", [PY, script("gp_rules.py"), "--cells", c, "--procs", "1",
                                                "--pop", str(pop), "--gens", str(gens)], False))
    if rule_cells:
        J.append(("reference", "per_stage_reference",
                  [PY, script("per_stage_reference.py"), "--procs", n, "--cells"] + rule_cells, True))
    for c in tradeoff:
        J.append(("tradeoff", f"tradeoff__{c}", [PY, script("holding_tradeoff.py"), "--cells", c, "--procs", "1"], False))

    # learning methods: seed by seed, so that an interrupted grid still covers every cell
    train = [PY, script("steady_train.py")]
    for s in seeds:
        for c in learn:
            for mode in ("flat", "factorised"):
                J.append(("learn", f"learn__{c}_PPO_{mode}_s{s}",
                          train + ["--algo", "PPO", "--seed", str(s), "--cell", c, "--action-mode", mode,
                                   "--total", str(total)], False))
            if c in dqn:
                J.append(("learn", f"learn__{c}_DQN_flat_s{s}",
                          train + ["--algo", "DQN", "--seed", str(s), "--cell", c, "--action-mode", "flat",
                                   "--total", str(total)], False))
    if alt != total:
        tagv = f"b{alt // 1000}k"
        for s in seeds:
            for c in budget:
                for mode in ("flat", "factorised"):
                    J.append(("budget", f"budget__{c}_PPO_{mode}_s{s}__{tagv}",
                              train + ["--algo", "PPO", "--seed", str(s), "--cell", c, "--action-mode", mode,
                                       "--total", str(alt), "--variant", tagv], False))
    for s in seeds:
        for c in budget:
            J.append(("setup", f"setup__{c}_PPO_factorised_s{s}__submitted",
                      train + ["--algo", "PPO", "--seed", str(s), "--cell", c, "--action-mode", "factorised",
                               "--total", str(total), "--setup", "submitted", "--variant", "submitted"], False))
    for s in seeds:
        for c in ablation:
            for arm in ("B", "A", "C"):
                J.append(("ablation", f"ablation__{c}_PPO_flat_s{s}__abl{arm}",
                          train + ["--algo", "PPO", "--seed", str(s), "--cell", c, "--action-mode", "flat",
                                   "--total", str(total), "--arm", arm], False))

    # long-run check of every reported policy of a cell
    def longrun(cell):
        def cmd():
            specs = ["ShortestQueue", "ShortestExpectedDelay"]
            p = os.path.join(out, f"noisy_{cell}.json")
            if os.path.exists(p):
                specs.append(f"noisy:{json.load(open(p))['theta']}")
            p = os.path.join(out, f"tuning_{cell}.json")
            if os.path.exists(p):
                w = json.load(open(p))["weights_service_cost"]
                specs.append(f"composite:{w[0]},{w[1]}")
            p = os.path.join(out, f"gp_{cell}.json")
            if os.path.exists(p):
                specs.append("expr:" + json.load(open(p))["chosen"]["expression"])
            for d in sorted(glob.glob(os.path.join(out, "models", f"{cell}_*"))):
                # models of the ablation were trained and are tested with another decision timing
                if "__abl" not in os.path.basename(d) and os.path.exists(os.path.join(d, "best_validation.zip")):
                    specs.append("model:" + os.path.join(d, "best_validation"))
            return [PY, script("long_run_check.py"), "--cells", cell, "--procs", "1", "--fresh", "--policies"] + specs
        return cmd
    for c in rule_cells:
        J.append(("longrun", f"longrun__{c}", longrun(c), False))

    # tests of the selected PPO models; policy_diagnostics.py needs tables/searched.csv
    if learn:
        J.append(("greedy", "greedy_eval", [PY, script("greedy_eval.py"), "--procs", n], True))
        J.append(("diagnose", "searched_table", [PY, script("grid_tables.py")], True))
        J.append(("diagnose", "policy_diagnostics", [PY, script("policy_diagnostics.py"), "--procs", n], True))

    # tables
    J.append(("tables", "table_agents", [PY, script("steady_train.py"), "--table"], False))
    J.append(("tables", "benchmark_reference", [PY, script("make_reference.py")], False))
    J.append(("tables", "grid_tables", [PY, script("grid_tables.py")], False))
    return [j for j in J if j[0] in a.stages and (not a.only or a.only in j[1])]


def environment(out):
    """Library versions and machine, for the record. Fails at once when a
    package the grid needs is missing."""
    import importlib
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "processor": platform.processor()}
    missing = []
    for mod in ["numpy", "scipy", "pandas", "simpy", "gymnasium", "torch", "stable_baselines3", "cma", "deap"]:
        try:
            info[mod] = getattr(importlib.import_module(mod), "__version__", "unknown")
        except Exception as e:                                   # noqa: BLE001
            missing.append(mod)
            info[mod] = f"MISSING ({type(e).__name__})"
    try:
        info["git_commit"] = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40"], cwd=ROOT, capture_output=True,
                                            text=True).stdout.strip()
    except Exception:                                            # noqa: BLE001
        info["git_commit"] = "unknown"
    with open(os.path.join(out, "_grid", "environment.json"), "w") as f:
        json.dump(info, f, indent=1)
    print("environment:", ", ".join(f"{k} {v}" for k, v in info.items() if k not in ("platform", "processor")), flush=True)
    if missing:
        sys.exit(f"missing packages: {', '.join(missing)}. Run: pip install -r revision_experiments/requirements.txt")


def run(job, a, out, t_start):
    stage, name, cmd, wide = job
    stamp = os.path.join(out, "_grid", "done", name + ".json")
    if callable(cmd):
        cmd = cmd()
    # A finished job is skipped only when its command has not changed. The
    # long-run check of a cell lists the saved models, so it runs again when
    # new models have appeared, and tests of saved models run again when a
    # model is newer than the test. Models trained with an earlier version of
    # the training code are trained again. The tables are always rebuilt.
    if os.path.exists(stamp) and not a.force and stage != "tables":
        try:
            old = json.load(open(stamp))
            same = old.get("command") == cmd
            if stage in ("learn", "budget", "setup", "ablation"):
                same = same and old.get("training_code", 1) == TRAINING_CODE
            elif stage in ("longrun", "greedy", "diagnose"):       # tests of saved models
                cell = name.split("__")[1] if "__" in name else ""
                models = glob.glob(os.path.join(out, "models", cell + "*", "best_validation.zip"))
                same = same and not any(os.path.getmtime(m) > os.path.getmtime(stamp) for m in models)
        except (ValueError, OSError):
            same = False
        if same:
            return name, "skipped", 0.0
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    if stage == "check":                           # the tests set their own level
        env.pop("FFS_INFO", None)
    if a.smoke and stage != "check":
        env["FFS_SMOKE"] = "1"
    else:
        env.pop("FFS_SMOKE", None)
    t0 = time.time()
    with open(os.path.join(out, "_grid", "logs", name + ".log"), "w") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    secs = time.time() - t0
    if code == 0:
        with open(stamp, "w") as f:
            json.dump({"command": cmd, "seconds": secs, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "training_code": TRAINING_CODE}, f, indent=1)
    print(f"[{stage}] {name}: {'ok' if code == 0 else 'FAILED (see the log)'}  {secs / 60:.1f} min  "
          f"(grid running for {(time.time() - t_start) / 60:.0f} min)", flush=True)
    return name, "ok" if code == 0 else "failed", secs


def bundle(out, smoke):
    """Everything except the saved models, in one file to hand over."""
    info = os.environ.get("FFS_INFO", "queue")
    target = os.path.join(ROOT, f"grid_results_{info}{'_smoke' if smoke else ''}.zip")
    extra = os.path.join(HERE, "verification_out", "warmup_mser_grid.json")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for base, dirs, files in os.walk(out):
            dirs[:] = [d for d in dirs if d != "models"]
            for f in files:
                p = os.path.join(base, f)
                z.write(p, os.path.relpath(p, HERE))
        if os.path.exists(extra) and not smoke:
            z.write(extra, os.path.relpath(extra, HERE))
    print(f"results without the saved models: {target} ({os.path.getsize(target) / 1e6:.1f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 2, help="jobs side by side (default: all cores)")
    ap.add_argument("--info", choices=["queue", "committed"], default="queue", help="what every policy observes")
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    ap.add_argument("--total", type=int, default=600_000, help="training budget in simulated arrivals")
    ap.add_argument("--alt-total", type=int, default=2_400_000, help="budget of the 'budget' stage")
    ap.add_argument("--budget-cells", nargs="+", help=f"cells of the 'budget' stage (default {BUDGET_CELLS})")
    ap.add_argument("--ablation-cells", nargs="+", help=f"cells of the 'ablation' stage (default {ABLATION_CELLS})")
    ap.add_argument("--gp-pop", type=int, default=40)
    ap.add_argument("--gp-gens", type=int, default=15)
    ap.add_argument("--cells", nargs="+", help="restrict the grid to these cells")
    ap.add_argument("--seeds", nargs="+", type=int, help="restrict the training seeds")
    ap.add_argument("--only", help="run only the jobs whose name contains this text")
    ap.add_argument("--published-env", help="path to the published env.py, for the regression test")
    ap.add_argument("--smoke", action="store_true", help="tiny protocol and budgets in a separate output folder")
    ap.add_argument("--force", action="store_true", help="run stamped jobs again")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.published_env:
        a.published_env = os.path.abspath(a.published_env)
        if not os.path.exists(a.published_env):
            sys.exit(f"--published-env: no file at {a.published_env}")
    os.environ["FFS_INFO"] = a.info                # read by measure.py, also in the jobs
    if a.smoke:
        os.environ["FFS_SMOKE"] = "1"
    sys.path.insert(0, HERE)
    import steady_train as S                       # after FFS_SMOKE is set: S.OUT is the output folder
    out = S.OUT
    todo = jobs(a, out)
    counts = {st: sum(1 for j in todo if j[0] == st) for st in STAGES}
    print("jobs: " + ", ".join(f"{st} {n}" for st, n in counts.items() if n) + f"; information level {a.info}; output in {out}", flush=True)
    if a.dry_run:
        try:                                    # quiet exit when the list is piped to head
            import signal
            signal.signal(signal.SIGPIPE, signal.SIG_DFL)
        except (AttributeError, ValueError):
            pass
        for stage, name, cmd, wide in todo:
            done = os.path.exists(os.path.join(out, "_grid", "done", name + ".json"))
            print(f"  {stage:10s} {name}{'  (done)' if done else ''}")
        return
    for d in ("logs", "done"):
        os.makedirs(os.path.join(out, "_grid", d), exist_ok=True)
    environment(out)
    t_start, failed = time.time(), []
    for stage in STAGES:
        batch = [j for j in todo if j[0] == stage]
        if not batch:
            continue
        results = [run(j, a, out, t_start) for j in batch if j[3]]
        with ThreadPoolExecutor(max_workers=max(a.procs, 1)) as pool:
            results += list(pool.map(lambda j: run(j, a, out, t_start), [j for j in batch if not j[3]]))
        bad = [n for n, status, _ in results if status == "failed"]
        failed += bad
        print(f"== stage {stage}: {sum(1 for r in results if r[1] == 'ok')} ok, "
              f"{sum(1 for r in results if r[1] == 'skipped')} already done, {len(bad)} failed", flush=True)
        if stage == "check" and bad:
            sys.exit("the checks failed; nothing else was started. Logs: " + os.path.join(out, "_grid", "logs"))
    if "tables" in a.stages:
        bundle(out, a.smoke)
    print(f"finished in {(time.time() - t_start) / 3600:.2f} h", flush=True)
    if failed:
        sys.exit("failed jobs: " + ", ".join(failed))


if __name__ == "__main__":
    main()
