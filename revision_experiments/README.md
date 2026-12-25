# Benchmark experiments: protocol, grid, verification and tables

This folder holds the experiments of the benchmark described in the front page of the repository (manuscript T-26-0724).

Everything here is opt-in. With default arguments `env.py` and `baselines.py`
reproduce the published version exactly (checked by `test_env_regression.py`).

Install the two extra packages once:

    pip install -r revision_experiments/requirements.txt

## The whole grid in one script

`run_grid.py` runs every experiment of the revision in order, with as many
jobs side by side as you give it. It can be stopped and started again: a job
that finished is not run twice, unless its command has changed (the long-run
check and the tests of saved models run again when new models have appeared). The tables are
rebuilt on every call that includes the `tables` stage.

    python revision_experiments/run_grid.py --dry-run                  # list the jobs
    python revision_experiments/run_grid.py --smoke --procs 4          # tiny end-to-end test, a few minutes
    python revision_experiments/run_grid.py --procs 4 --info queue --published-env <path to the published env.py>
    python revision_experiments/run_grid.py --procs 4 --info committed

`--info` is the information level: what every rule and every learned policy
observes. `queue` (default) is the published observation, the jobs waiting and
in service at each machine. `committed` adds, per machine, the jobs already
routed to it that are still at an earlier stage. The route is fixed at entry,
so the controller knows these jobs. For the rules, the number of jobs n at a
machine then includes them. The two levels are two separate grids with the
same code, seeds and protocol, in `steady_out` and `steady_out_committed`. The
warm-up study and the ablation are run once, at the level `queue`. Single
scripts read the level from the environment variable `FFS_INFO`;
`benchmark.py` has `--information`.

Stages: `check`, `warmup`, `rules`, `searched`, `reference`, `tradeoff`,
`learn`, `budget`, `setup`, `ablation`, `longrun`, `greedy`, `diagnose`, `tables` (`--stages` selects some;
`--seeds 42` restricts the training seeds; `--only <text>` selects jobs by
name). Logs and stamps are in `steady_out/_grid`. The last stage writes the
tables to `steady_out/tables` and packs everything except the saved models
into `grid_results_<level>.zip` in the repository root. `--smoke` uses a tiny
protocol and writes to `steady_out_smoke`; its numbers mean nothing.

| Design element | Value |
|---|---|
| Cells for all policies | bakery, electronics, j10c5c1, j10c5d1, j15c5c1 at bottleneck loads 0.70 and 0.85 |
| Cells for rules only | bakery and electronics at load 0.95 |
| Learning methods | PPO flat and factorised on the 10 cells; DQN flat on bakery and electronics |
| Training seeds | 42, 123, 256, 512, 1024 |
| Training budget | 600,000 simulated arrivals; 2,400,000 on j10c5d1 at load 0.85 in the `budget` stage |
| Evolved rule | population 40, 15 generations, on every cell |
| Learning setup | `revised` (`steady_train.hyperparams`), chosen on validation runs: `verification_out/pilot_learning_setup.csv` |
| Comparison of setups | `setup` stage: the setup of the submission on j10c5d1 at load 0.85, PPO factorised |
| Ablation | electronics at load 0.85: arms A, B, C of `steady_train.ARMS` against the main runs |

## Single steps

Run from the repository root, in this order.

| Step | Command | What it does |
|---|---|---|
| 1 | `python revision_experiments/test_env_regression.py <path to the published env.py>` | Default behaviour unchanged (80 runs, exact equality) |
| 2 | `python revision_experiments/test_factorised.py` | Flat and factorised action encodings give identical statistics |
| 3 | `python revision_experiments/verify_queueing.py` | Verification against the Jackson network and M/G/1 results |
| 4 | `python revision_experiments/verify_recheck.py 0.85` | Repeat of the Jackson check with 400 new replications at one load |
| 4b | `python revision_experiments/verify_jsq.py` | Check C: state-dependent routing against a Markov chain |
| 5 | `python revision_experiments/warmup_mser.py` | MSER-5 warm-up truncation points (`--cells <cell> --horizon <minutes>` for a grid cell) |
| 6 | `python revision_experiments/make_grid.py` | Load-controlled configurations in `configs/grid/` |
| 7 | `python revision_experiments/steady_state_eval.py` | Rules in steady state across loads |
| 8 | `python revision_experiments/steady_train.py --rules --cell <cell>` | Rules on the test replications of one cell |
| 8b | `python revision_experiments/baseline_rules.py --cells <cell>` | Published baselines with their stability status |
| 9 | `python revision_experiments/steady_train.py --algo PPO --seed 42 --cell <cell> --action-mode factorised` | One training run (also `--algo DQN`, `--action-mode flat`) |
| 10 | `python revision_experiments/tuned_rules.py --cells <cell>` | Shortest expected delay and the composite rule tuned by CMA-ES |
| 10b | `python revision_experiments/noisy_sed.py --cells <cell>` | Shortest expected delay with noise growing along the line (one parameter) |
| 10c | `python revision_experiments/per_stage_reference.py --cells <cell>` | Reference: the rule applied at each stage with current state |
| 11 | `python revision_experiments/gp_rules.py --procs 4` | Rule evolved by genetic programming |
| 12 | `python revision_experiments/stochastic_eval.py --cells <cell>` | Re-test saved PPO models with sampled actions |
| 13 | `python revision_experiments/long_run_check.py --cells <cell>` | Long-run check of every saved model (add `--policies` for rules, `--report` to reprint) |
| 14 | `python revision_experiments/holding_tradeoff.py --cells <cell>` | Best rule as the holding cost varies (bakery and electronics) |
| 15 | `python revision_experiments/steady_train.py --table` | Summary table of all policies |
| 16 | `python revision_experiments/make_reference.py` | Rebuild `benchmark_reference.csv` from the result files |
| 17 | `python revision_experiments/test_revision_features.py` | Tests of the holding-cost reward, the window parts and the long-run check |
| 17b | `python revision_experiments/test_committed_load.py` | Tests of the committed-load observation, the route list, the long run and the random stream of the training |
| 18 | `python revision_experiments/grid_tables.py` | Tables of the grid in `steady_out/tables` |
| 19 | `python revision_experiments/paper_tables.py` | The results tables of the paper and the figures quoted in its text, in `steady_out/paper`, `steady_out_committed/paper` and, for the comparison of the two levels, `paper` |

`pilot_decision_timing.py` is the earlier single-shift pilot (decision timing
against discount factor); it is kept for the record.

Validation and test sample PPO actions by default (`SAMPLE_PPO_ACTIONS` in
`steady_train.py`); `--deterministic` reproduces the earlier runs, which took
the most likely action.

## Objective (5 December)

The objective is the long-run operating cost per minute plus a holding cost
of 1 per job in the system (`measure.HOLDING_COST`, `measure.total_cost_rate`);
lower is better. Tuning, model selection and the tables use it
(`measure.selection_score`). Learning methods are trained on it directly:
`steady_train.py` sets `reward_mode = "holding"` in the configuration, and the
reward is minus the cost accrued between decisions divided by 1,000.
`--submitted-reward` restores the published reward and the earlier score. A
configuration without the `reward_mode` key uses the published reward, so the
default behaviour of `env.py` is unchanged.

## Protocol by load

Test: warm-up 6,000, window 20,000, cool-down 3,000 minutes, 10 replications;
at a bottleneck load of 0.95 the warm-up is 30,000 (`steady_train.for_load`),
more than twice the largest MSER-5 truncation point found there (12,815
minutes, in runs of 80,000 minutes). Tuning uses shorter runs (warm-up 3,000,
window 8,000; warm-up 15,000 at a load of 0.95).

## Training budget and model selection (12 and 13 December)

A pilot of four runs showed that 150,000 simulated arrivals are too few:
validation stopped improving near 360,000 on the electronics instance and was
still improving at 600,000 on the 243-route instance. The budget is now
600,000 (`steady_train.TOTAL_DECISIONS`).

Model selection: at ten checkpoints the policy is evaluated with the protocol
of the test (same warm-up, window and 10 replications) on seeds of its own.
Only a checkpoint that is stable on those runs (completion fraction of at
least 99.5%) can be chosen; among those, the one with the lowest total cost
(`steady_train.choose`). Every run also tests the model that the short
validation runs of the earlier protocol would choose
(`best_validation_short`) and the last checkpoint (`final`); the comparison
is in `steady_out/steady_selection.csv`. The ten checkpoints of a run are
kept in its model folder, and the log keeps the cost of every validation run.

This rule is the protocol set before the grid, not a cure. In the pilot the
short runs chose a model that completed 98.5% of the jobs in the test (243
routes, flat encoding). A check on saved checkpoints of that cell showed that
longer or more validation runs do not remove the problem: some flat-encoding
checkpoints have rare bad episodes that ten validation runs often miss.
Validation ranked the checkpoints well for the factorised encoding (rank
correlation with the test 0.88 to 0.95) and poorly for the flat one (0.02 to
0.35).

## Ablation of the training protocol

`steady_train.py --arm A|B|C` trains PPO (flat encoding) with another
decision timing or discount; the main runs are arm D. A: one decision per
minute, discount 0.95 per minute (as submitted). B: one decision per arrival,
discount 0.95**IAT. C: one decision per minute, discount 0.99**(1/IAT). IAT
is the mean inter-arrival time of the cell. The budget is the same number of
simulated arrivals in every arm; with one decision per minute the update
interval and the minibatch are scaled by IAT. Models are tested with the
timing they were trained with.

## Long-run check

A completion fraction near one does not exclude slow growth of the queues, and
a learned policy can degrade late. `long_run_check.py` runs each policy on the
test replications with a window of 60,000 minutes in three parts and compares
the work in process in the last part with the first. Capacity-proportional
random routing on the same replications is the control variate. A policy is
flagged for late growth when the adjusted change is above 10% and its 95%
interval lies above zero (`measure.long_run_verdict`).

## Benchmark entry point

`benchmark.py` in the repository root evaluates one policy on one cell with
the fixed protocol and prints it next to the reference results:

    python benchmark.py --list
    python benchmark.py --cell cn_j10c5d1_load085 --policy noisy:32 --long
    python benchmark.py --cell electronics_2x3x2_load085 --policy revision_experiments.example_policy:make_policy

A policy is a built-in rule name, `noisy:<theta>`, `expr:<expression>`,
`model:<path to a saved model>` or `<module>:<function>` for your own code
(`example_policy.py` shows the interface).

Results are written under `revision_experiments/` in `*_out/` folders. The
result files behind the tables of the paper are part of the release; trained
models are not, because of their size, and `run_grid.py` rebuilds them.
`steady_out/environment.json` records the library versions of the runs.

## Two checks added after the grid (patch v11)

- `greedy_eval.py` tests every selected PPO model of the main runs with the
  most likely action instead of sampled actions, on the same test
  replications, and writes `steady_out/greedy_eval.json` and
  `steady_out/tables/greedy.csv`. It needs the saved models in
  `steady_out/models` and retrains nothing.
  `python revision_experiments/greedy_eval.py --procs 4`
- `warmup_sensitivity.py` compares the standard warm-up with longer ones on
  the same seeds, for the cell where the MSER-5 margin is smallest.
  `python revision_experiments/warmup_sensitivity.py --cell bakery_2x2_load085 --reps 400 --procs 4`
- `policy_diagnostics.py` (patch v12) records, for the selected PPO models
  and for two rules, which machine is chosen at each stage, how often that
  choice agrees with the smallest expected delay and with the shortest
  queue, and how random the PPO policy is at each stage. It writes
  `steady_out/diagnostics.json` and `steady_out/tables/diagnostics.csv`.
  `python revision_experiments/policy_diagnostics.py --procs 4`
