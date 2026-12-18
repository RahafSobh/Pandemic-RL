# Frozen-policy robustness and held-out evaluation

Recorded run: `results/robustness/development_20261218_231629_440872`.

## Protocol

Thirty tabular Q-learning agents were trained only on the default synthetic
outbreak: reporting delays of 0, 3 and 7 days, with and without the infection
trend state feature, and seeds 42, 123, 456, 789 and 2026. Each training ran
1,500 episodes with learning rate 0.05, discount factor 0.90, epsilon decay
0.998 and minimum epsilon 0.05. The previously selected 7.5% / 10% threshold
policy and three fixed lockdown policies were comparison baselines.

The trained Q-tables were frozen and evaluated greedily at reporting delays
0, 1, 3, 5 and 7 days. The development grid contained the default,
more-initial-infections and faster-transmission scenarios. The held-out grid
contained two distinct scenarios: 100 initial infections and slower
transmission. The three fixed policies were evaluated once per scenario
because they do not depend on reporting delay.

| Phase | Q-learning | Threshold | Fixed | Total |
|---|---:|---:|---:|---:|
| Development | 450 | 15 | 9 | 474 |
| Held-out | 300 | 10 | 6 | 316 |

No additional training or hyperparameter selection was performed on the
held-out scenarios. Rewards charge actual hospital overflow and economic
cost with weights 1 and 1. All episodes span 180 days.

## Held-out results

These descriptive means equally weight the specified scenario/delay/seed grid
for each policy. Greater (less negative) reward is better. Cost is in
synthetic units; overflow is in bed-days.

| Policy | Reward | Overflow days | Overflow bed-days | Cost |
|---|---:|---:|---:|---:|
| Q-learning without trend | -131.21 | 4.61 | 38.43 | 92.78 |
| Q-learning with trend | -181.30 | 8.42 | 96.00 | 85.29 |
| Threshold | -186.04 | 10.00 | 123.14 | 62.90 |
| Fixed partial | -302.10 | 14.50 | 122.10 | 180.00 |
| Fixed strict | -540.00 | 0.00 | 0.00 | 540.00 |
| Fixed none | -1742.90 | 36.00 | 1742.90 | 0.00 |

Q-learning without trend had the greatest mean reward across this particular
held-out grid, not necessarily in every condition. Strict lockdown avoided
overflow but had high economic cost. The threshold baseline had lower
economic cost than the learned policies but more overflow.

Adding the trend feature improved reward in 79 of 150 matched held-out
comparisons, reduced it in 67 and tied in four, with a mean paired difference
of -50.08. On development data the corresponding counts were 104, 118 and 3
(out of 225), and the mean difference was -110.72. In the held-out grid,
training with a three-day delay yielded positive mean effects of the trend
feature at evaluation delays 0, 1 and 3, but negative effects at 5 and 7.
The feature therefore did not guarantee improved generalization.

Training on a seven-day delay helped the no-trend agents tolerate a seven-day
evaluation delay: mean held-out reward was -148.72 rather than -299.93 for
agents trained with zero delay. At zero evaluation delay, the reverse
comparison favored zero-delay training (-76.64 versus -110.63). These
are observed trade-offs, not a post-hoc choice of a new final policy.

## Reproducing the figures and tables

From the project root, with the requirements installed and the recorded
development and held-out results available, run:

```bash
python final_analysis.py results/robustness/development_20261218_231629_440872
```

The script checks the saved model hashes, evaluation counts, metrics,
aggregate means, paired comparisons and matching baseline references. It
generates a new `final_analysis/` directory within the run folder. To avoid
overwriting the existing outputs, specify a different `--output-dir` when
running again. No retraining is required.

The three figures show the delay-shift reward curves, the paired trend
effect, and the health-economy trade-off. The accompanying CSVs contain the
underlying numerical summaries.

## Limitations

The SIR dynamics, hospitalization fractions, transmission rates and economic
costs are synthetic. Only two held-out scenarios and five training seeds were
evaluated. Test episodes reuse trained agents and are deterministic for
fixed actions and configurations, so the 316 rows are not independent
replicates. The reported averages and paired differences are descriptive,
not statistical significance claims or evidence of real-world policy
efficacy. The analysis verifies saved output consistency rather than
independently repeating all training and evaluation runs.
