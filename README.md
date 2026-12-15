# Dynamic Lockdown Policy Optimization under Delayed Epidemiological Information Using Q-Learning and SIR

University course project. Phase 1 is a discrete-time SIR simulation with three lockdown actions. Phase 2 wraps that model in a small environment that returns a discrete state and a reward. Phase 3 trains a tabular Q-learning agent on that environment. A staged hyperparameter search selects a development configuration without replacing those defaults. Fixed and threshold baselines are compared with the original and tuned Q-learning policies on the development scenarios. A preliminary experiment trains Q-learning under reporting delays, with and without an infection trend. Held-out evaluation is not implemented yet.

The simulation uses a population of 10,000 and a hospital with 50 beds. Hospital demand is 5% of the active infected compartment.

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
├── delayed_experiments.py
├── tests/test_sir_model.py
├── tests/test_environment.py
├── tests/test_q_learning.py
├── tests/test_training.py
├── tests/test_hyperparameter_tuning.py
├── tests/test_policies.py
├── tests/test_policy_comparison.py
├── tests/test_delayed_observations.py
├── results/               # generated CSV and PNG files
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

## Run

```powershell
python main.py
python demo_environment.py
python train.py
python evaluate_agent.py
python -m pytest

A short training check can override the episode count:

```powershell
python train.py --episodes 10 --seed 42
```
```

`python main.py` simulates 180 days with no lockdown. It writes:

- `results/no_lockdown_simulation.csv`
- `results/sir_compartments.png`
- `results/hospital_demand.png`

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

The reward after an action uses the resulting hospital overflow and that action's daily economic cost:

```text
reward = -(1.0 * hospital_overflow + 1.0 * daily_economic_cost)
```

Both weights are configurable in `RLConfig`. An episode lasts `duration_days` steps and then `step` refuses further actions until `reset`. `python demo_environment.py` walks through all three lockdown actions and then checks that a default episode ends at step 180.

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

The discount factor is the reinforcement-learning discount. It is separate from the epidemiological recovery fraction gamma. During training the agent chooses actions with epsilon-greedy exploration and breaks Q-value ties at random. Evaluation uses a deterministic greedy choice and does not change the Q-table. On a terminal day the update uses the reward only; it does not bootstrap from the next state.

`python train.py` writes `results/training_history.csv`, `results/q_table.json`, `results/training_metadata.json`, and the training charts. `python evaluate_agent.py` reloads that table, runs one greedy episode, and writes the daily trajectory plus hospital-demand and action charts. The trajectory records both `state_before` and `state_after`. Loaded Q-tables are rejected when a state dimension or bin falls outside the environment's boundaries.

## Hyperparameter search

`python hyperparameter_tuning.py --smoke` checks the pipeline on two short runs. `python hyperparameter_tuning.py` runs the development search. Tables and charts go to `results/tuning/` and do not replace the Phase 3 files or the default hyperparameters.

The search is one-factor-at-a-time around learning rate 0.10, discount factor 0.99, epsilon decay 0.998, and 3000 episodes, followed by a few combinations of the stronger levels. It is not a full grid and does not guarantee a globally optimal configuration. Every compared configuration uses the same seeds, 42, 123, 456, 789, and 2026. Development scenarios, chosen before the runs, are the default outbreak, 40 initial infections, and faster transmission rates. Held-out scenarios with 100 initial infections and slower transmission are stored for a later evaluation and are not used for selection.

The selection score is the mean undiscounted greedy reward across those scenarios and seeds. No seed is discarded. Overflow days and economic cost are reported separately. Standard deviations across seeds and across scenarios are reported separately. Repeating the same greedy evaluation does not add independent evidence, because the simulator is deterministic. Reward weights, state boundaries, population, recovery fraction, and action costs stay fixed.

The repository keeps the small research record: `results/tuning/aggregated_results.csv`, `results/tuning/hyperparameter_ranking.csv`, `results/tuning/selected_configuration.json`, and `results/tuning/experiment_metadata.json`. Per-run logs and charts stay local and are not required to read the selected configuration.

## Baseline comparison

`python compare_policies.py` compares three fixed lockdowns, one selected threshold rule, the original Q-learning configuration, and the tuned configuration. The threshold candidates are 2.5% and 5%, 3% and 7%, 5% and 8%, 5% and 10%, and 7.5% and 10%. The selected pair is the one with the highest mean undiscounted reward on the development scenarios. Each deterministic policy is evaluated once per scenario. Q-learning is trained separately for seeds 42, 123, 456, 789, and 2026, then evaluated without exploration. Held-out scenarios are not used.

Tables and charts go to `results/comparison/` and do not replace earlier results. The repository keeps `aggregated_comparison.csv`, `selected_threshold.json`, and `comparison_metadata.json`. Per-run logs, saved Q-tables, and charts stay local.

## Delayed observations

`python delayed_experiments.py --smoke` checks the pipeline. `python delayed_experiments.py` runs the preliminary development comparison. Reporting delays are 0, 1, 3, 5, and 7 days. On day `t` the decision may use observations only through day `t - delay`; earlier decisions use the day-zero observation. The SIR update is unchanged. Rewards and evaluation metrics use the true post-action state. Training assumes the reward is available immediately.

The ordinary delayed state is `(infected_bin, susceptible_bin)`. With the trend enabled, the state adds a bin for whether the delayed infection fraction decreased, stayed within 0.5 percentage points, or increased over a three-day lookback. If the lookback reaches past day zero, day zero is used. If the delay leaves only day zero, the change is zero and the trend is stable. The default boundaries give 30 states, or 90 when the trend bin is included.

Q-learning is trained separately for each delay, each trend setting, each development scenario, and each tuning seed, using the selected hyperparameters. The selected threshold rule is evaluated once per scenario at the same delays and sees only the delayed infection fraction. Fixed rules ignore the observation. This is not a test of a policy trained without delay and then faced with an unexpected delay. Held-out scenarios are not used.

Results go to `results/delayed_observations/` and do not replace earlier files. The repository keeps `aggregated_delayed_results.csv` and `experiment_metadata.json`.

## Scientific limitations

- The SIR simulator is deterministic for a given initial state and sequence of actions.
- Training on the default scenario does not demonstrate generalization to other epidemic scenarios.
- State discretization loses information.
- Remaining episode time is not currently part of the state.
- The reward penalizes overflow magnitude and economic cost. The number of overflow days is a separate evaluation metric.
- A successful training run does not prove that the learned policy is optimal.
- A delayed report is not the same as delaying the reward. This project still treats the reward as immediate.
- Adding an infection trend does not by itself imply a better policy.
