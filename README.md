# Dynamic Lockdown Policy Optimization under Delayed Epidemiological Information Using Q-Learning and SIR

University course project by Rahaf Sobh, Deema Otman, Layla Hallumi and Reem Ali. The project studies whether a tabular Q-learning agent can balance infection control and economic cost when epidemiological reports arrive late, and whether a recent infection-trend feature improves decisions under that information delay.

The synthetic city has 10,000 residents and a hospital with 50 beds; demand is modeled as 5% of active infections. Each simulated day, an agent chooses no, partial or strict lockdown. Fixed and threshold-based policies are comparison baselines.

The study includes an initial SIR simulation and Q-learning model, development-only hyperparameter tuning and baseline comparison, a preliminary delayed-observation experiment, reward sensitivity, and a final frozen-policy robustness experiment. The final experiment trains on the default outbreak and evaluates the same saved Q-tables under changed reporting delays and two reserved epidemic scenarios.

## Key findings

- In the original development baseline comparison, the selected threshold rule had a slightly greater mean reward than tuned Q-learning (-96.13 vs. -96.74), while tuned Q-learning had fewer overflow days and less total overflow. This is a descriptive result, not evidence of a reliable difference.
- On the final held-out evaluation grid, Q-learning without the trend feature achieved the greatest mean reward of the compared policy categories (-131.21); the trend-enabled version scored -181.30, and the threshold scored -186.04. The threshold had lower economic cost.
- The trend feature improved reward in 79 of 150 matched held-out comparisons, but its mean paired difference was negative (-50.08). Its usefulness depends on the training and evaluation conditions.
- At a seven-day evaluation delay, no-trend agents trained with that delay obtained mean held-out reward -148.72 versus -299.93 for agents trained without delay. At zero evaluation delay, zero-delay training performed better than seven-day training.

The final results are descriptive averages over a fixed synthetic evaluation grid, not claims of optimality, statistical significance or real-world effectiveness. See [ROBUSTNESS_RESULTS.md](ROBUSTNESS_RESULTS.md) for the complete frozen-policy experiment protocol and interpretation.

## Synthetic parameters

Population size, hospital capacity, and the hospitalization rate are project requirements.

These values are provisional synthetic assumptions, not empirically validated parameters:

- initial infected people: 10
- initial recovered people: 0
- recovery fraction gamma: 0.10 per day
- simulation length: 180 days after day zero
- lockdown effects:

| Action | Id | Beta | Daily economic cost |
| --- | --- | --- | --- |
| No lockdown | 0 | 0.30 | 0 |
| Partial lockdown | 1 | 0.18 | 1 |
| Strict lockdown | 2 | 0.08 | 3 |

Do not read the output as a forecast or as policy advice.

## Project layout

```text
Pandemic-RL/
├── config.py              # SIR parameters and lockdown actions
├── sir_model.py           # one-day SIR update
├── simulation.py          # constant-action run and CSV export
├── visualization.py       # SIR and hospital charts
├── main.py                # no-lockdown demonstration
├── rl_config.py           # reward weights and state bins
├── environment.py         # discrete-state epidemic environment
├── demo_environment.py    # short environment demonstration
├── training_config.py     # provisional Q-learning hyperparameters
├── q_learning.py          # tabular Q-learning agent
├── train.py               # training loop and saved outputs
├── evaluate_agent.py      # greedy evaluation of a trained agent
├── tuning_config.py       # tuning grids and fixed scenarios
├── hyperparameter_tuning.py
├── policies.py             # fixed, threshold, and greedy Q-learning policies
├── comparison_config.py    # comparison scenarios, seeds, and thresholds
├── compare_policies.py
├── delayed_config.py       # reporting delay and trend settings
├── delayed_environment.py  # delayed observations over the existing SIR update
├── delayed_experiments.py  # matched-delay development experiments
├── reward_sensitivity.py   # varying the reward weights
├── robustness_experiments.py # frozen-policy delay and scenario shifts
├── final_analysis.py       # validate saved results and reproduce figures
├── ROBUSTNESS_RESULTS.md   # final experiment notes and findings
├── tests/test_sir_model.py
├── tests/test_environment.py
├── tests/test_q_learning.py
├── tests/test_training.py
├── tests/test_hyperparameter_tuning.py
├── tests/test_policies.py
├── tests/test_policy_comparison.py
├── tests/test_delayed_observations.py
├── tests/test_reward_sensitivity.py
├── tests/test_robustness.py
├── results/               # selected research records, models and figures
├── requirements.txt
└── README.md
```

## Setup

From this directory, in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For Git Bash on Windows, use `source .venv/Scripts/activate` instead of the PowerShell activation command.

## Run the basic model and tests

```powershell
python main.py
python demo_environment.py
python train.py
python evaluate_agent.py
python -m pytest
```

A short training check can override the episode count:

```powershell
python train.py --episodes 10 --seed 42
```

`python main.py` simulates 180 days with no lockdown. It writes:

- `results/no_lockdown_simulation.csv`
- `results/sir_compartments.png`
- `results/hospital_demand.png`

The merged implementation passed all 212 tests on Windows using Python 3.11.4. Tests include reproducibility checks that do not depend on locally generated Phase 3 artifacts.

Day zero is the initial state and is included in those files. Its economic cost is 0 because no action has been applied yet. Printed metrics skip day zero:

- peak active infections
- peak hospital demand
- number of days with hospital demand above 50
- total economic cost

## SIR update

Each simulated day uses the current susceptible (`S`), infected (`I`), and recovered (`R`) counts:

```text
new_infections = beta * S * I / N
new_recoveries = gamma * I
S = S - new_infections
I = I + new_infections - new_recoveries
R = R + new_recoveries
```

`N` is the total population. The lockdown action chooses `beta`. Compartment values stay as floating-point numbers. If a flow would make a compartment negative, that flow is reduced to the people actually available, and the same reduced flow is used in every equation. That keeps `S + I + R = N`.

Hospital demand on a day is `0.05 * I`. Overflow is demand above 50 beds, or zero when demand is within capacity.

## Reinforcement learning environment

`EpidemicEnvironment` calls `SIRModel` once per day. It does not reimplement the epidemic equations. The agent-facing state is a pair of bin indices:

```text
(infected_bin, susceptible_bin)
```

The default cuts are provisional research choices, not measured thresholds.

| Fraction | Interior boundaries | Bins |
| --- | --- | --- |
| Infected, I / N | 0.01, 0.05, 0.10, 0.15, 0.25 | 6 |
| Susceptible, S / N | 0.20, 0.40, 0.60, 0.80 | 5 |

There are 30 possible pairs. A value equal to a boundary belongs to the bin that starts at that boundary. This replaces the continuous SIR state with a coarse approximation. The number of days remaining is not part of the state, so the same pair can occur on different days.

The reward after an action uses the resulting hospital overflow and that action's daily economic cost. In the default case:

```text
reward = -(1.0 * hospital_overflow + 1.0 * daily_economic_cost)
```

Both weights are configurable in `RLConfig`; reward sensitivity changes the relative penalty for overflow while retaining a separate economic cost term. An episode lasts `duration_days` steps and then `step` refuses further actions until `reset`. `python demo_environment.py` walks through all three lockdown actions and then checks that a default episode ends at step 180.

## Tabular Q-learning

`QLearningAgent` stores one Q-value for each visited tuple state and action id. Action ids do not need to be consecutive. The default hyperparameters in `TrainingConfig` are provisional:

| Setting | Value |
| --- | --- |
| Episodes | 3000 |
| Learning rate | 0.10 |
| Discount factor | 0.99 |
| Initial epsilon | 1.0 |
| Minimum epsilon | 0.05 |
| Epsilon decay per episode | 0.998 |
| Random seed | 42 |

The discount factor is the reinforcement-learning discount. It is separate from the epidemiological recovery fraction gamma. During training the agent chooses actions with epsilon-greedy exploration and breaks Q-value ties at random. Evaluation uses a deterministic greedy choice and does not change the Q-table. On a terminal day the update uses the reward only; it does not bootstrap from the next state. The standard tabular update is:

```text
Q(s, a) <- Q(s, a) + alpha * [r + gamma_RL * max_a'(Q(s', a')) - Q(s, a)]
```


`python train.py` writes `results/training_history.csv`, `results/q_table.json`, `results/training_metadata.json`, and the training charts. `python evaluate_agent.py` reloads that table, runs one greedy episode, and writes the daily trajectory plus hospital-demand and action charts. The trajectory records both `state_before` and `state_after`. Loaded Q-tables are rejected when a state dimension or bin falls outside the environment's boundaries.

## Hyperparameter search

`python hyperparameter_tuning.py --smoke` checks the pipeline on two short runs. `python hyperparameter_tuning.py` runs the development search. Tables and charts go to `results/tuning/` and do not replace the Phase 3 files or the default hyperparameters.

The search is one-factor-at-a-time around learning rate 0.10, discount factor 0.99, epsilon decay 0.998, and 3000 episodes, followed by a few combinations of the stronger levels. It is not a full grid and does not guarantee a globally optimal configuration. Every compared configuration uses the same seeds, 42, 123, 456, 789, and 2026. Development scenarios, chosen before the runs, are the default outbreak, 40 initial infections, and faster transmission rates. Scenarios with 100 initial infections and slower transmission are reserved from selection and evaluated only in the final frozen-policy experiment.

The selection score is the mean undiscounted greedy reward across those scenarios and seeds. No seed is discarded. Overflow days and economic cost are reported separately. Standard deviations across seeds and across scenarios are reported separately. Repeating the same greedy evaluation does not add independent evidence, because the simulator is deterministic. Reward weights, state boundaries, population, recovery fraction, and action costs stay fixed.

The selected development configuration is learning rate 0.05, discount factor 0.90, epsilon decay 0.998 and 1,500 episodes. These settings are used in the later reporting-delay experiments; the original default configuration remains available for comparison.

The repository keeps the small research record: `results/tuning/aggregated_results.csv`, `results/tuning/hyperparameter_ranking.csv`, `results/tuning/selected_configuration.json`, and `results/tuning/experiment_metadata.json`. Per-run logs and charts stay local and are not required to read the selected configuration.

## Baseline comparison

`python compare_policies.py` compares three fixed lockdowns, one selected threshold rule, the original Q-learning configuration, and the tuned configuration. The threshold candidates are 2.5% and 5%, 3% and 7%, 5% and 8%, 5% and 10%, and 7.5% and 10%. The selected pair is 7.5% and 10%, the one with the highest mean undiscounted reward on the development scenarios. Each deterministic policy is evaluated once per scenario. Q-learning is trained separately for seeds 42, 123, 456, 789, and 2026, then evaluated without exploration. Held-out scenarios are not used.

Tables and charts go to `results/comparison/` and do not replace earlier results. The repository keeps `aggregated_comparison.csv`, `selected_threshold.json`, and `comparison_metadata.json`. Per-run logs, saved Q-tables, and charts stay local.

## Delayed observations

`python delayed_experiments.py --smoke` checks the pipeline. `python delayed_experiments.py` runs the preliminary development comparison. Reporting delays are 0, 1, 3, 5, and 7 days. On day `t` the decision may use observations only through day `t - delay`; earlier decisions use the day-zero observation. The SIR update is unchanged. Rewards and evaluation metrics use the true post-action state. Training assumes the reward is available immediately.

The ordinary delayed state is `(infected_bin, susceptible_bin)`. With the trend enabled, the state adds a bin for whether the delayed infection fraction decreased, stayed within 0.5 percentage points, or increased over a three-day lookback. If the lookback reaches past day zero, day zero is used. If the delay leaves only day zero, the change is zero and the trend is stable. The default boundaries give 30 states, or 90 when the trend bin is included.

Q-learning is trained separately for each delay, each trend setting, each development scenario, and each tuning seed, using the selected hyperparameters. The selected threshold rule is evaluated once per scenario at the same delays and sees only the delayed infection fraction. Fixed rules ignore the observation. This preliminary comparison trains for each reporting condition; it is not a test of a frozen policy facing an unexpected delay. Held-out scenarios are not used in this phase.

Results go to `results/delayed_observations/` and do not replace earlier files. The repository keeps `aggregated_delayed_results.csv` and `experiment_metadata.json`.

## Reward sensitivity

`reward_sensitivity.py` investigates how the relative importance of hospital overflow and economic cost changes policy performance. The development study compares Q-learning with and without the trend feature against a fixed threshold policy under different reporting delays and reward weights. Compare policies within the same reward-weight setting; raw reward values at different weights are not directly comparable. The separate health and economy metrics are useful for analyzing the trade-off.

```bash
python reward_sensitivity.py --smoke
python reward_sensitivity.py --help
```

The recorded full development results are under [results/reward_sensitivity/development_20261217_010407_145366/](results/reward_sensitivity/development_20261217_010407_145366/), including the individual results, aggregate results, paired trend differences and experiment metadata. Held-out scenarios are reserved for the final frozen-policy evaluation.

## Frozen-policy robustness and held-out evaluation

The final fixed protocol trains **30 agents** on the default synthetic epidemic only: three training reporting delays (0, 3 and 7 days), two state representations (with and without trend), and five seeds (42, 123, 456, 789 and 2026). Training uses the selected 1,500-episode configuration. The saved policies then evaluate greedily, with no exploration, retraining or Q-table updates, at reporting delays of 0, 1, 3, 5 and 7 days.

| Evaluation phase | Scenarios | Q-learning rows | Threshold rows | Fixed rows | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| Development | Default, 40 initial infections, faster transmission | 450 | 15 | 9 | 474 |
| Held-out | 100 initial infections, slower transmission | 300 | 10 | 6 | 316 |

The 7.5% / 10% threshold was selected from earlier development experiments. Fixed policies do not depend on reporting delay and are evaluated once per scenario. The final reward weights are both 1. No held-out result is used for model selection or tuning.

### Reproduce the final figures without retraining

All 30 model Q-tables, protocol, individual results, aggregate results and analysis outputs from the recorded run are included in the repository. From the project root, run:

```bash
python final_analysis.py results/robustness/development_20261218_231629_440872 --output-dir results/robustness/analysis_recheck
```

Choose an unused output directory if running again; the analysis script intentionally does not overwrite existing output. It verifies model hashes, evaluation counts, metrics, aggregate means and matched comparisons against the saved files. The recorded run was validated with 30 matching model hashes and 790 evaluation rows. Analysis requires no new training.

### Run a new robustness experiment

```bash
python robustness_experiments.py --smoke
python robustness_experiments.py --development
```

Review the completed development run. To evaluate the reserved scenarios using those saved models, replace RUN_DIRECTORY in the next command with the new development run path printed by the script:

```bash
python robustness_experiments.py --held-out RUN_DIRECTORY
python final_analysis.py RUN_DIRECTORY
```

The already-recorded full run is not overwritten. Smoke runs are for pipeline testing only and must not be used as final experimental evidence.

### Held-out results

Means over the specified held-out grid; higher reward and lower overflow/cost are preferred. The rows use the same two epidemic scenarios, with each observation-dependent policy evaluated across the five evaluation delays. Q-learning additionally averages over the three training delays and five training seeds. Costs are synthetic units.

| Policy | Mean reward | Overflow days | Overflow bed-days | Peak infections | Economic cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q-learning without trend | -131.21 | 4.61 | 38.43 | 972.16 | 92.78 |
| Q-learning with trend | -181.30 | 8.42 | 96.00 | 1084.51 | 85.29 |
| Threshold | -186.04 | 10.00 | 123.14 | 1289.20 | 62.90 |
| Fixed partial | -302.10 | 14.50 | 122.10 | 863.25 | 180.00 |
| Fixed strict | -540.00 | 0.00 | 0.00 | 53.76 | 540.00 |
| Fixed none | -1742.90 | 36.00 | 1742.90 | 2708.55 | 0.00 |

Final analysis figures:

![Reward across training and evaluation delays](results/robustness/development_20261218_231629_440872/final_analysis/reward_delay_curves.png)

![Held-out health and economic trade-offs](results/robustness/development_20261218_231629_440872/final_analysis/heldout_adaptive_tradeoff.png)

![Paired reward differences with versus without trend](results/robustness/development_20261218_231629_440872/final_analysis/paired_trend_heatmaps.png)

See [ROBUSTNESS_RESULTS.md](ROBUSTNESS_RESULTS.md) and the [complete recorded experimental outputs](results/robustness/development_20261218_231629_440872/) for the underlying tables and protocol.

## Scientific limitations

- The SIR simulator is deterministic for a given initial state and sequence of actions.
- The final frozen-policy experiment evaluates two held-out synthetic scenarios, providing limited evidence within the specified grid rather than universal generalization. Earlier matched-scenario training experiments are not held-out tests.
- State discretization loses information.
- Remaining episode time is not currently part of the state.
- The reward penalizes overflow magnitude and economic cost. The number of overflow days is a separate evaluation metric.
- A successful training run does not prove that the learned policy is optimal.
- A delayed report is not the same as delaying the reward. This project still treats the reward as immediate.
- Adding an infection trend changes the state grid from 30 to 90 bins, potentially changing coverage and sample efficiency; it does not guarantee improved decisions.
- Delayed, discretized observations and omitted remaining time may violate the Markov assumption of the agent-facing state; no general convergence guarantee is claimed.
- Repeated evaluations reuse the same trained agents and deterministic simulator, so evaluation rows are not independent replicates. Five seeds and two reserved scenarios support descriptive comparisons, not statistical-significance claims.
- No real-world calibration or validation is provided. The results should not be used as recommendations for actual lockdown policy.

## Reference

Lazebnik, T., Shami, L., & Bunimovich-Mendrazitsky, S. (2023). A hybrid mathematical model for an optimal border closure policy during a pandemic. *International Journal of Applied Mathematics and Computer Science, 33*(4), 583–601. [https://doi.org/10.34768/amcs-2023-0042](https://doi.org/10.34768/amcs-2023-0042).

The course project is inspired by the epidemiological and economic policy optimization problem in that work, rather than an implementation or reproduction of its international tourism model. Our specific focus is reporting delay and the value of a trend feature in a small tabular RL setting.
