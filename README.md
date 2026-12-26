# FlexFlowSim

**A verified, load-controlled simulation benchmark for routing policies in hybrid flow shops**

[![tests](https://github.com/alrashdank/FlexFlowSim/actions/workflows/tests.yml/badge.svg?branch=simulation-revision)](https://github.com/alrashdank/FlexFlowSim/actions/workflows/tests.yml)

FlexFlowSim is a discrete-event simulator (SimPy) with a Gymnasium interface for one routing problem: a line of stages in series, several machines of different speed and cost at each stage, random arrivals and service times, and a controller that fixes the complete route of every job when it enters. This branch, `simulation-revision`, turns the simulator into a benchmark:

- **Instances.** Five lines with 4 to 243 routes per job, each at controlled loads of the bottleneck stage (0.70, 0.85 and, for two lines, 0.95).
- **A fixed measurement protocol.** Warm-up, measurement window and cool-down; the same arrivals for every policy; a stated stability criterion; a long-run check for late growth of the queues.
- **Reference results.** Simple rules, three rules obtained by search, and policies learned with PPO and DQN, at two information levels: queue lengths only, and queue lengths plus the jobs already routed to a machine that are still upstream of it.

The article that describes the benchmark is under review; its reference will be added here. The `main` branch holds the earlier published version and is unchanged.

## Quick start

    git clone -b simulation-revision https://github.com/alrashdank/FlexFlowSim.git
    cd FlexFlowSim
    pip install -r requirements.txt -r revision_experiments/requirements.txt

    python benchmark.py --list
    python benchmark.py --cell electronics_2x3x2_load085 --policy ShortestExpectedDelay --information committed

The second command runs one policy on one instance with the protocol of the benchmark and prints it next to the reference results. It takes a few seconds:

    cell electronics_2x3x2_load085   policy ShortestExpectedDelay   warm-up 6000  window 20000  cool-down 3000  replications 10
      total cost per minute     15.91 +- 0.97   (objective, lower is better)
      lead time (min)            59.2 +- 5.0
      work in process            7.73 +- 0.78
      operating cost per job     62.8 +- 0.5
      completion fraction       1.000   stable

    reference results for this cell (benchmark_reference.csv):
      PerStageShortestQueue                           15.44   lead time    56.2   10 replications   reference: machine chosen at each stage (not a policy of the benchmark)
      LeastUtilised                                   15.73   lead time    58.5   10 replications   rule
      GeneticProgramming                              15.77   lead time    58.5   10 replications   searched rule
      TunedComposite                                  15.85   lead time    59.1   10 replications   searched rule
      ShortestExpectedDelay                           15.91   lead time    59.2   10 replications   rule
      PPO factorised                                  16.25   lead time    62.1   5 stable of 5 models   learned
      DQN flat                                        17.70   lead time    72.7   3 stable of 5 models   learned
      not shown, unstable in this cell: RoundRobin, Random, FastServerFirst, SPT, LPT, CostMinimising

(Some lines of the listing are left out here.) To test your own policy, write a function that receives the environment and returns an object with `predict(obs)`, and pass it as `<module>:<function>`:

    python benchmark.py --cell cn_j10c5d1_load085 --policy revision_experiments.example_policy:make_policy

`revision_experiments/example_policy.py` shows the interface. `python benchmark.py --help` lists the other forms of a policy (a built-in rule, a priority expression, a saved Stable-Baselines3 model) and the option `--long` for the long-run check.

## What has been verified

The simulator is checked against results that are known exactly:

| Check | Against | Result |
|---|---|---|
| A | Product-form (Jackson) network with exponential service, three loads | Pooled estimates within 0.72% for utilisation, 0.17% for throughput and 1.62% for work in process and lead time; single queue lengths, the noisiest quantities, within 4.03% |
| B | M/G/1 results for the service-time distribution of the experiments, first stage | Mean queue length within 1.05%, utilisation within 0.36% |
| C | Markov chain for shortest-queue routing to two machines | All 18 quantities inside their 95% intervals, largest error 0.81% |

Checks A and B use 20 independent experiments of 10 replications per load, and the share of their 95% intervals that contain the exact value lies between 0.917 and 0.967. The exact value lies inside the pooled 95% interval for 47 of the 54 quantities in check A and for 7 of the 8 in check B; a repeat with 400 new replications is consistent with sampling variation. The checks can be rerun with `verify_queueing.py`, `verify_recheck.py` and `verify_jsq.py` in `revision_experiments/`. The verification covers the model of events, routing, queues and accounting. It is not a validation against a real plant.

Four test scripts run on every change to this branch: the default behaviour of `env.py` equals the published version exactly, the two action encodings give identical statistics, and the added features and the committed-jobs observation behave as specified.

## Reference results

Total cost per minute (operating cost plus a holding cost of 1 per job in the system; lower is better), mean over 10 test replications. Learned policies: mean over the stable models of five training seeds, cheaper of the two action encodings.

| Instance | Load | Routes | Shortest queue | Randomised rule | PPO | Shortest expected delay, with committed jobs | PPO, with committed jobs | Machine chosen at each stage (reference) |
|---|---|---|---|---|---|---|---|---|
| Bakery | 0.70 | 4 | 6.58 | 6.58 | 6.37 | 6.34 | 6.33 | 6.32 |
| Bakery | 0.85 | 4 | 9.67 | 9.54 | 9.53 | 9.63 | 9.53 | 9.55 |
| Electronics | 0.70 | 12 | 12.69 | 12.55 | 12.03 | 11.80 | 11.78 | 11.55 |
| Electronics | 0.85 | 12 | 17.60 | 17.47 | 16.60 | 15.91 | 16.25 | 15.44 |
| j10c5c1 | 0.70 | 162 | 19.46 | 18.78 | 18.54 | 17.54 | 17.83 | 16.84 |
| j10c5c1 | 0.85 | 162 | 25.86 | 24.17 | 24.41 | 21.99 | 22.99 | 20.93 |
| j10c5d1 | 0.70 | 243 | 32.28 | 27.59 | 28.04 | 24.23 | 24.96 | 22.66 |
| j10c5d1 | 0.85 | 243 | 53.65 | 39.36 | 42.52 | 31.78 | 34.47 | 29.04 |
| j15c5c1 | 0.70 | 162 | 21.96 | 20.43 | 20.28 | 18.97 | 19.35 | 18.09 |
| j15c5c1 | 0.85 | 162 | 29.95 | 26.27 | 26.67 | 23.67 | 24.73 | 22.27 |

Columns 4 to 6 observe queue lengths only. The last column is not a policy of the benchmark: it chooses the machine when the job reaches each stage. On j10c5d1 at 0.85 the PPO value with queue lengths only is the mean of three stable models of five. The randomised rule is named `noisy` in the code. All policies, intervals and loads are in `benchmark_reference.csv` and in the tables under `revision_experiments/steady_out/paper`, `revision_experiments/steady_out_committed/paper`.

Two things stand out. Counting the jobs already routed to a machine matters more than the choice between a rule and a learned policy, and four of the simple rules distributed with the earlier version have no steady state at any of these loads.

## Reproducing the results

    python revision_experiments/paper_tables.py        # every table from the released result files, in seconds
    python revision_experiments/run_grid.py --dry-run  # the list of all experiments
    python revision_experiments/run_grid.py --smoke --procs 4   # a tiny end-to-end test, a few minutes

`run_grid.py` reruns every experiment and can be stopped and started again. The 240 main training runs took 13 to 34 minutes each, 77 hours of computing in total, on a machine with four cores. The result files behind every table are part of this branch; trained models are not. `revision_experiments/README.md` documents every step and the protocol.

## Limits

- One job type, Poisson arrivals, no setups, due dates, breakdowns or blocking in the benchmark.
- The route is fixed when the job enters. Choosing the machine at each stage is included only as a reference.
- The largest instance has five stages and 15 machines.
- The bakery line takes its parameters from published production data (Babor and Hitzmann, 2022). No instance has been validated against a real line.
- The results for learned policies depend on the training set-up. Two set-ups are reported; the pilot runs behind the choice are in `revision_experiments/verification_out/pilot_learning_setup.csv`.

## How to cite

Please cite the repository (see `CITATION.cff`) until the article is published. An earlier study used an extended version of the simulator:

Alrashdan KR. Routing under machine breakdowns: a benchmark of dispatching rules, bandits, and reinforcement learning for multi-server flow shops. *J King Saud Univ Eng Sci* 2026; 38: 55.

## Repository layout

    benchmark.py              evaluate one policy on one instance with the fixed protocol
    benchmark_reference.csv   reference results of all policies
    env.py, baselines.py      simulator and simple rules (default behaviour as published)
    configs/grid/             instances at controlled loads
    revision_experiments/     experiments, verification, tests, result files and the table script
    docs/                     a page that runs the benchmark in a web browser (see docs/README.md)
    app.py, train.py, evaluate.py, calibrate.py   earlier version (dashboard and single-shift experiments)

## Earlier version

The files of the earlier version remain and behave as published. With default arguments `env.py` and `baselines.py` reproduce the published version exactly (`revision_experiments/test_env_regression.py`). That version trains and evaluates on single shifts with a weighted reward; the benchmark above measures in steady state with a single stated objective. Its documentation follows.

### Features

- **JSON-driven configuration**: Define arbitrary N-stage, M-server flow shop topologies without writing code
- **Four service-time distributions**: Normal (with minimum clamp), exponential, lognormal, uniform
- **Eight built-in dispatching rules**: RoundRobin, Random, ShortestQueue, LeastUtilised, FastServerFirst, SPT, LPT, CostMinimising
- **DQN and PPO agents** via Stable-Baselines3 with multi-seed training
- **Multi-objective reward**: Weighted scalarisation of cost rate, throughput rate, and WIP-based congestion penalty
- **Statistical evaluation**: Kruskal-Wallis tests, Cliff's delta effect sizes, multi-seed aggregation
- **Interactive dashboard**: Six-tab Streamlit interface (Configure, Train, Evaluate, Simulate, Sensitivity, Compare)
- **Reproducible**: Seeded at environment, algorithm, and evaluation levels; all logs exportable

### Installation

#### Requirements

- Python 3.10+
- pip

#### Setup

```bash
git clone https://github.com/alrashdank/FlexFlowSim.git
cd FlexFlowSim
pip install -r requirements.txt
```

#### Quick Start (Dashboard)

```bash
streamlit run app.py
```

Or on Windows, double-click `FlexFlowSim.bat`.

### Repository Structure

```
FlexFlowSim/
├── env.py              # FlexFlowSimEnv: SimPy + Gymnasium wrapper
├── baselines.py        # Eight dispatching-rule policies
├── train.py            # Multi-seed training harness (DQN, PPO)
├── evaluate.py         # Statistical evaluation (Kruskal-Wallis, Cliff's delta)
├── calibrate.py        # Reward normalisation constant calibration
├── app.py              # Streamlit dashboard (~1100 lines, 6 tabs)
├── configs/
│   ├── bakery_bk50.json          # 2-stage bakery (real-data calibrated)
│   └── electronics_3stage.json   # 3-stage electronics assembly (synthetic)
├── requirements.txt
├── FlexFlowSim.bat     # Windows one-click launcher
├── LICENSE             # MIT
└── README.md
```

### Usage

#### Command-Line Training

```bash
# Train DQN and PPO on the bakery configuration, 500 episodes, 5 seeds
python train.py --config configs/bakery_bk50.json --algo DQN PPO --episodes 500 --seeds 42 123 256 512 1024

# Train on the electronics configuration
python train.py --config configs/electronics_3stage.json --algo DQN PPO --episodes 500 --seeds 42 123 256 512 1024
```

#### Command-Line Evaluation

```bash
# Evaluate all methods (baselines + trained RL agents)
python evaluate.py --config configs/bakery_bk50.json --episodes 50
```

#### Custom Configuration

Create a JSON file specifying your flow shop topology:

```json
{
  "arrival": { "distribution": "exponential", "mean": 9.6 },
  "shift_length": 480,
  "dt": 1.0,
  "max_queue": 50,
  "waiting_cost": 0.1,
  "stages": [
    {
      "name": "Stage 1",
      "servers": [
        {
          "name": "Server A",
          "service_time": { "distribution": "normal", "mean": 14.2, "std": 5.8 },
          "processing_cost": 1.5,
          "idle_cost": 0.5
        },
        {
          "name": "Server B",
          "service_time": { "distribution": "normal", "mean": 16.7, "std": 6.5 },
          "processing_cost": 1.0,
          "idle_cost": 0.5
        }
      ]
    }
  ]
}
```

### Case Studies

#### Bakery (2x2, 4 actions)
Calibrated from the BK50 dataset (Babor & Hitzmann, 2022). Two stages (Kneading, Baking), two servers each. Service times from real production data; cost ratios from energy-consumption literature.

#### Electronics Assembly (3x(2,3,2), 12 actions)
Synthetic three-stage line (PCB Mounting, Soldering, Quality Testing) with seven servers. Designed to test scaling behaviour with heterogeneous cost-speed trade-offs across stages.

### Objective Weights

Four predefined scenarios are included:

| Scenario | Cost | Throughput | WIP |
|---|---|---|---|
| CostFocus | 0.8 | 0.1 | 0.1 |
| ThroughputFocus | 0.1 | 0.8 | 0.1 |
| LeadTimeFocus | 0.1 | 0.1 | 0.8 |
| Balanced | 0.33 | 0.33 | 0.34 |

Custom weight scenarios can be defined through the dashboard or passed programmatically.

## Acknowledgements

The bakery line uses the BK50 dataset of Babor and Hitzmann (2022), available at [https://doi.org/10.17632/dhgbssb8ns.2](https://doi.org/10.17632/dhgbssb8ns.2) under CC BY 4.0. The larger instances take their numbers of machines and mean processing times from the benchmark set of Carlier and Néron (2000).

## Licence

MIT. See [LICENSE](LICENSE).

## Paper 4 experiment package (Metric Reversal study, v7)

The paper4_experiments/ directory contains the evaluation layer for "Metric Reversal in Manufacturing Routing: How Fixed-Horizon Accounting Creates an Apparent PPO Advantage" (v7). The study uses the two environments committed in configs/: Bakery (bakery_bk50.json, real-data calibrated) and Electronics (electronics_3stage.json). An earlier 5-Stage Hard stress configuration was removed from the study as unreproducible: its configuration file was never committed to this repository and could not be reconstructed from records.

Scripts (run from the repository root, python3 <script>):

drain_experiment.py - fixed-horizon vs drain-to-empty accounting protocol (DrainEnv, paired evaluation seeds 9999+i).
redrain3.py - final drain protocol: dedicated arrival RNG so arrival streams are policy-invariant by construction; produced the Bakery canon drain_results.json.
env_drain.py - the same protocol on a further environment; produced drain_electronics.json (Electronics replication, Section 4.2).
gamma_experiment.py - discount-factor robustness at gamma = 0.99 and 0.999; produced gamma_results_g099.json / gamma_results_g0999.json (Section 4.9).
optuna_canonical.py - Optuna-selected hyperparameters retrained and evaluated under the canonical seeds under both accountings; produced optuna_canonical.json (Table 5 row and note).

Policy binaries: model_g099_s*.zip, model_g0999_s*.zip, model_electronics_s*.zip, model_optuna_s*.zip (five training seeds each: 42, 123, 256, 512, 1024). The gamma = 0.95 Bakery baseline policies evaluated in drain_results.json can be regenerated with drain_experiment.py A (identical seeds and protocol).

Manuscript numbers are injected at build time from these JSONs; no manuscript number exists without a source file in this directory.
