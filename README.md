# Dynamic Lockdown Policy Optimization under Delayed Epidemiological Information Using Q-Learning and SIR

University course project. Phase 1 implements a discrete-time SIR epidemic simulation with three constant lockdown actions. Q-learning, rewards, delayed observations, and policy comparisons are not part of this phase.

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
├── config.py              # parameters and lockdown actions
├── sir_model.py           # one-day SIR update
├── simulation.py          # constant-action run and CSV export
├── visualization.py       # SIR and hospital charts
├── main.py                # no-lockdown demonstration
├── tests/test_sir_model.py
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
python -m pytest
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
