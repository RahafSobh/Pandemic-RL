"""Compare fixed, threshold, and Q-learning lockdown policies.

Development scenarios and seeds come from the hyperparameter search. Held-out
scenarios are rejected. Deterministic policies are evaluated once per scenario.
Q-learning policies are trained once per seed, then evaluated with exploration
disabled. A saved Q-table is loaded only when its metadata matches the requested
scenario and hyperparameters exactly.

The reward function is unchanged. Outputs go under ``results/comparison`` and
do not replace earlier result files.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from comparison_config import (
    COMPARISON_DIR,
    DETERMINISTIC_EVALUATION_NOTE,
    DEVELOPMENT_SCENARIOS,
    HELD_OUT_SCENARIOS,
    OBSERVATION_NOTE,
    ORIGINAL_Q_NAME,
    ORIGINAL_Q_POLICY_ID,
    REFERENCE_THRESHOLD,
    SELECTION_CRITERION,
    THRESHOLD_CANDIDATES,
    TUNED_Q_NAME,
    TUNED_Q_POLICY_ID,
    TUNING_SEEDS,
    assert_development_scenarios,
    original_training_config,
    tuned_training_config,
)
from config import RESULTS_DIR
from environment import EpidemicEnvironment
from policies import FixedPolicy, QLearningPolicy, ThresholdPolicy, observe
from q_learning import QLearningAgent
from rl_config import DEFAULT_RL_CONFIG
from train import build_metadata, configs_from_metadata, load_metadata, train_agent
from training_config import TrainingConfig
from tuning_config import build_scenario
from evaluate_agent import validate_q_table_for_environment
from visualization import (
    plot_action_timelines,
    plot_grouped_curves,
    plot_labeled_scatter,
    plot_named_bars,
)


PHASE3_METADATA = RESULTS_DIR / "training_metadata.json"
PHASE3_Q_TABLE = RESULTS_DIR / "q_table.json"
METRIC_COLUMNS = (
    "peak_active_infections",
    "peak_hospital_demand",
    "days_exceeding_capacity",
    "total_hospital_overflow",
    "total_economic_cost",
    "total_reward",
    "days_no_lockdown",
    "days_partial_lockdown",
    "days_strict_lockdown",
    "lockdown_level_changes",
)


def evaluate_lockdown_policy(
    environment: EpidemicEnvironment,
    policy: FixedPolicy | ThresholdPolicy | QLearningPolicy,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Run one episode and summarize it with the shared comparison metrics.

    The action is chosen from ``observe`` before ``step``. Diagnostic fields in
    the step result are recorded after the action; they are not given to the policy.
    """
    environment.reset()
    rows: list[dict[str, float | int | str]] = []
    done = False
    while not done:
        observation = observe(environment)
        action = policy.select_action(observation)
        _state, reward, done, info = environment.step(action)
        rows.append(
            {
                "day": info["day"],
                "action": action,
                "lockdown_action": info["lockdown_action"],
                "infected": info["infected"],
                "hospital_demand": info["hospital_demand"],
                "hospital_overflow": info["hospital_overflow"],
                "daily_economic_cost": info["daily_economic_cost"],
                "reward": float(reward),
                "infection_fraction_at_decision": observation.infection_fraction,
            }
        )
    trajectory = pd.DataFrame(rows)
    return trajectory, summarize_trajectory(trajectory)


def summarize_trajectory(trajectory: pd.DataFrame) -> dict[str, float | int]:
    """Aggregate one finished episode. Day zero is already absent."""
    if trajectory.empty:
        raise ValueError("A comparison episode must contain at least one day.")
    overflow = trajectory["hospital_overflow"].astype(float)
    infected = trajectory["infected"].astype(float)
    demand = trajectory["hospital_demand"].astype(float)
    actions = [int(action) for action in trajectory["action"]]
    changes = sum(1 for previous, current in zip(actions, actions[1:]) if previous != current)
    names = trajectory["lockdown_action"].astype(str)
    return {
        "peak_active_infections": float(infected.max()),
        "peak_hospital_demand": float(demand.max()),
        "days_exceeding_capacity": int((overflow > 0.0).sum()),
        "total_hospital_overflow": float(overflow.sum()),
        "total_economic_cost": float(trajectory["daily_economic_cost"].astype(float).sum()),
        "total_reward": float(trajectory["reward"].astype(float).sum()),
        "days_no_lockdown": int((names == "no_lockdown").sum()),
        "days_partial_lockdown": int((names == "partial_lockdown").sum()),
        "days_strict_lockdown": int((names == "strict_lockdown").sum()),
        "lockdown_level_changes": int(changes),
    }


def search_thresholds(scenarios: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate every candidate pair once on each development scenario."""
    assert_development_scenarios(scenarios)
    rows: list[dict[str, object]] = []
    for lower, upper in THRESHOLD_CANDIDATES:
        policy = ThresholdPolicy(lower, upper)
        for scenario_name in scenarios:
            _trajectory, summary = evaluate_lockdown_policy(
                EpidemicEnvironment(build_scenario(scenario_name)),
                policy,
            )
            rows.append(
                {
                    "policy_id": policy.policy_id,
                    "lower": lower,
                    "upper": upper,
                    "is_reference": (lower, upper) == REFERENCE_THRESHOLD,
                    "scenario": scenario_name,
                    **summary,
                }
            )
    detail = pd.DataFrame(rows)
    summary_rows: list[dict[str, object]] = []
    for policy_id, group in detail.groupby("policy_id", sort=False):
        first = group.iloc[0]
        summary_rows.append(
            {
                "policy_id": policy_id,
                "lower": float(first["lower"]),
                "upper": float(first["upper"]),
                "is_reference": bool(first["is_reference"]),
                "mean_reward": float(group["total_reward"].mean()),
                "mean_days_exceeding_capacity": float(group["days_exceeding_capacity"].mean()),
                "mean_total_hospital_overflow": float(group["total_hospital_overflow"].mean()),
                "mean_total_economic_cost": float(group["total_economic_cost"].mean()),
            }
        )
    return detail, pd.DataFrame(summary_rows)


def select_threshold_pair(summary: pd.DataFrame) -> pd.Series:
    """Return the candidate with the highest mean reward.

    Ties prefer the 5% / 10% reference pair, then the smaller thresholds.
    Cost and overflow are not used to break a tie.
    """
    if summary.empty:
        raise ValueError("Threshold selection requires at least one candidate.")
    ranked = summary.sort_values(
        ["mean_reward", "is_reference", "lower", "upper"],
        ascending=[False, False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return ranked.iloc[0]


def aggregate_policy_results(results: pd.DataFrame) -> pd.DataFrame:
    """Mean metrics per policy. Seed spread is omitted for deterministic policies."""
    rows: list[dict[str, object]] = []
    for policy_id, group in results.groupby("policy_id", sort=False):
        first = group.iloc[0]
        scenario_means = group.groupby("scenario")["total_reward"].mean()
        seed_variability = bool(first["seed_variability_applies"])
        seed_std = None
        independent_seeds = 0
        if seed_variability:
            seed_means = group.groupby("seed")["total_reward"].mean()
            independent_seeds = int(seed_means.shape[0])
            seed_std = _sample_std(seed_means)
        row: dict[str, object] = {
            "policy_id": policy_id,
            "policy_name": first["policy_name"],
            "family": first["family"],
            "n_runs": int(len(group)),
            "n_scenarios": int(group["scenario"].nunique()),
            "independent_training_seeds": independent_seeds,
            "seed_variability_applies": seed_variability,
            "mean_reward": float(group["total_reward"].mean()),
            "std_reward_across_seeds": seed_std,
            "std_reward_across_scenarios": _sample_std(scenario_means),
            "min_reward": float(group["total_reward"].min()),
            "max_reward": float(group["total_reward"].max()),
        }
        for column in METRIC_COLUMNS:
            if column == "total_reward":
                continue
            row[f"mean_{column}"] = float(group[column].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def rank_policies(aggregated: pd.DataFrame) -> pd.DataFrame:
    """Rank by mean undiscounted reward. Ties break on policy id."""
    ranked = aggregated.sort_values(
        ["mean_reward", "policy_id"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranked.insert(0, "rank", ranked.index + 1)
    return ranked


def run_comparison(
    output_dir: Path | str = COMPARISON_DIR,
    scenarios: tuple[str, ...] | None = None,
    seeds: tuple[int, ...] | None = None,
    original_config_for_seed=original_training_config,
    tuned_config_for_seed=tuned_training_config,
) -> dict[str, object]:
    """Select a threshold pair, compare the policies, and write the outputs."""
    destination = assert_comparison_output_dir(output_dir)
    selected_scenarios = tuple(DEVELOPMENT_SCENARIOS if scenarios is None else scenarios)
    selected_seeds = tuple(TUNING_SEEDS if seeds is None else seeds)
    assert_development_scenarios(selected_scenarios)
    if not selected_seeds:
        raise ValueError("At least one Q-learning seed is required.")

    started = time.perf_counter()
    search_detail, search_summary = search_thresholds(selected_scenarios)
    selected_threshold = select_threshold_pair(search_summary)
    search_detail.to_csv(destination / "threshold_search.csv", index=False)

    records: list[_Record] = []
    for policy in _baseline_policies(selected_threshold):
        for scenario_name in selected_scenarios:
            records.append(_evaluate_record(policy, scenario_name, seed=None, training=None, q_source=""))

    for policy_id, policy_name, config_for_seed in (
        (ORIGINAL_Q_POLICY_ID, ORIGINAL_Q_NAME, original_config_for_seed),
        (TUNED_Q_POLICY_ID, TUNED_Q_NAME, tuned_config_for_seed),
    ):
        for scenario_name in selected_scenarios:
            for seed in selected_seeds:
                training = config_for_seed(seed)
                agent, q_source = _obtain_agent(destination, scenario_name, policy_id, training)
                policy = QLearningPolicy(agent, policy_id, policy_name)
                records.append(
                    _evaluate_record(policy, scenario_name, seed=seed, training=training, q_source=q_source)
                )
                _checkpoint(destination, records)

    frame = pd.DataFrame([record.row for record in records])
    aggregated = aggregate_policy_results(frame)
    ranking = rank_policies(aggregated)
    elapsed = time.perf_counter() - started
    _write_tables(destination, frame, ranking, selected_threshold, search_summary, selected_scenarios, selected_seeds, elapsed)
    _write_charts(destination, records, ranking, selected_scenarios)
    winner = ranking.iloc[0]
    return {
        "experiments": int(len(frame)),
        "output_dir": destination,
        "elapsed_seconds": elapsed,
        "selected_threshold": (float(selected_threshold["lower"]), float(selected_threshold["upper"])),
        "best_policy_id": str(winner["policy_id"]),
        "best_mean_reward": float(winner["mean_reward"]),
    }


def assert_comparison_output_dir(output_dir: Path | str) -> Path:
    """Refuse a directory that would replace Phase 3 or tuning results."""
    resolved = Path(output_dir).resolve()
    protected = {RESULTS_DIR.resolve(), (RESULTS_DIR / "tuning").resolve()}
    if resolved in protected:
        raise ValueError("Comparison outputs cannot overwrite Phase 3 or tuning results.")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def load_matching_trained_agent(
    scenario_name: str,
    training: TrainingConfig,
    metadata_path: Path = PHASE3_METADATA,
    q_table_path: Path = PHASE3_Q_TABLE,
) -> QLearningAgent | None:
    """Load a Q-table only when the saved metadata is the requested experiment."""
    if not metadata_path.exists() or not q_table_path.exists():
        return None
    simulation, rl_config, saved_training = configs_from_metadata(load_metadata(metadata_path))
    if simulation != build_scenario(scenario_name):
        return None
    if rl_config != DEFAULT_RL_CONFIG or saved_training != training:
        return None
    environment = EpidemicEnvironment(simulation, rl_config)
    agent = QLearningAgent(environment.available_actions, training)
    agent.load(q_table_path)
    validate_q_table_for_environment(agent, environment)
    return agent


def main() -> None:
    """Run the development-scenario comparison and print the ranking."""
    arguments = _parse_args()
    summary = run_comparison(arguments.output_dir)
    print(f"Experiments: {summary['experiments']}")
    print(f"Elapsed seconds: {summary['elapsed_seconds']:.2f}")
    lower, upper = summary["selected_threshold"]
    print(f"Selected threshold: {lower:.3f}, {upper:.3f}")
    print(f"Best policy: {summary['best_policy_id']}")
    print(f"Best mean reward: {summary['best_mean_reward']:.4f}")
    print(f"Output directory: {summary['output_dir']}")


class _Record:
    def __init__(self, row: dict[str, object], trajectory: pd.DataFrame) -> None:
        self.row = row
        self.trajectory = trajectory

    @property
    def scenario(self) -> str:
        return str(self.row["scenario"])

    @property
    def policy_id(self) -> str:
        return str(self.row["policy_id"])

    @property
    def reward(self) -> float:
        return float(self.row["total_reward"])


def _baseline_policies(selected_threshold: pd.Series) -> list[FixedPolicy | ThresholdPolicy]:
    return [
        FixedPolicy(0),
        FixedPolicy(1),
        FixedPolicy(2),
        ThresholdPolicy(float(selected_threshold["lower"]), float(selected_threshold["upper"])),
    ]


def _evaluate_record(policy, scenario_name: str, seed: int | None, training: TrainingConfig | None, q_source: str) -> _Record:
    environment = EpidemicEnvironment(build_scenario(scenario_name))
    trajectory, summary = evaluate_lockdown_policy(environment, policy)
    family = "q_learning" if isinstance(policy, QLearningPolicy) else "threshold" if isinstance(policy, ThresholdPolicy) else "fixed"
    row: dict[str, object] = {
        "policy_id": policy.policy_id,
        "policy_name": policy.name,
        "family": family,
        "scenario": scenario_name,
        "seed": seed,
        "seed_variability_applies": isinstance(policy, QLearningPolicy),
        "threshold_lower": policy.lower if isinstance(policy, ThresholdPolicy) else None,
        "threshold_upper": policy.upper if isinstance(policy, ThresholdPolicy) else None,
        "episodes": None if training is None else training.episodes,
        "learning_rate": None if training is None else training.learning_rate,
        "discount_factor": None if training is None else training.discount_factor,
        "epsilon_decay": None if training is None else training.epsilon_decay,
        "q_table_source": q_source,
        **summary,
    }
    print(
        f"{policy.policy_id} | scenario={scenario_name} | seed={seed if seed is not None else 'deterministic'} | "
        f"reward={summary['total_reward']:.2f} | overflow_days={summary['days_exceeding_capacity']} | "
        f"cost={summary['total_economic_cost']:.2f} | source={q_source or 'rule'}"
    )
    return _Record(row, trajectory)


def _obtain_agent(
    destination: Path,
    scenario_name: str,
    policy_id: str,
    training: TrainingConfig,
) -> tuple[QLearningAgent, str]:
    environment = EpidemicEnvironment(build_scenario(scenario_name))
    cached = destination / "q_tables" / f"{policy_id}__{scenario_name}__seed{training.seed}.json"
    metadata_path = cached.with_suffix(".metadata.json")
    if _saved_agent_matches(scenario_name, training, metadata_path, cached):
        agent = QLearningAgent(environment.available_actions, training)
        agent.load(cached)
        validate_q_table_for_environment(agent, environment)
        return agent, "comparison_checkpoint"
    matched = load_matching_trained_agent(scenario_name, training)
    if matched is not None:
        _store_agent(environment, matched, cached, metadata_path)
        return matched, "phase3_artifact"
    agent = QLearningAgent(environment.available_actions, training)
    train_agent(environment, agent, progress=False)
    _store_agent(environment, agent, cached, metadata_path)
    return agent, "retrained"


def _store_agent(
    environment: EpidemicEnvironment,
    agent: QLearningAgent,
    q_table_path: Path,
    metadata_path: Path,
) -> None:
    q_table_path.parent.mkdir(parents=True, exist_ok=True)
    agent.save(q_table_path)
    metadata_path.write_text(
        json.dumps(build_metadata(environment, agent.config), indent=2),
        encoding="utf-8",
    )


def _saved_agent_matches(
    scenario_name: str,
    training: TrainingConfig,
    metadata_path: Path,
    q_table_path: Path,
) -> bool:
    if not metadata_path.exists() or not q_table_path.exists():
        return False
    try:
        simulation, rl_config, saved_training = configs_from_metadata(load_metadata(metadata_path))
    except ValueError:
        return False
    return (
        simulation == build_scenario(scenario_name)
        and rl_config == DEFAULT_RL_CONFIG
        and saved_training == training
    )


def _checkpoint(destination: Path, records: list[_Record]) -> None:
    pd.DataFrame([record.row for record in records]).to_csv(destination / "comparison_results.csv", index=False)


def _write_tables(
    destination: Path,
    results: pd.DataFrame,
    ranking: pd.DataFrame,
    selected_threshold: pd.Series,
    search_summary: pd.DataFrame,
    scenarios: tuple[str, ...],
    seeds: tuple[int, ...],
    elapsed: float,
) -> None:
    results.to_csv(destination / "comparison_results.csv", index=False)
    ranking.to_csv(destination / "aggregated_comparison.csv", index=False)
    candidates = []
    for _, candidate in search_summary.sort_values("mean_reward", ascending=False).iterrows():
        candidates.append(
            {
                "lower": float(candidate["lower"]),
                "upper": float(candidate["upper"]),
                "is_reference": bool(candidate["is_reference"]),
                "mean_reward": float(candidate["mean_reward"]),
                "mean_days_exceeding_capacity": float(candidate["mean_days_exceeding_capacity"]),
                "mean_total_hospital_overflow": float(candidate["mean_total_hospital_overflow"]),
                "mean_total_economic_cost": float(candidate["mean_total_economic_cost"]),
                "selected": bool(candidate["policy_id"] == selected_threshold["policy_id"]),
            }
        )
    selected_payload = {
        "lower": float(selected_threshold["lower"]),
        "upper": float(selected_threshold["upper"]),
        "policy_id": str(selected_threshold["policy_id"]),
        "mean_reward": float(selected_threshold["mean_reward"]),
        "selection_criterion": SELECTION_CRITERION,
        "candidates": candidates,
        "development_scenarios": list(scenarios),
        "held_out_scenarios_not_used": list(HELD_OUT_SCENARIOS),
    }
    (destination / "selected_threshold.json").write_text(
        json.dumps(selected_payload, indent=2),
        encoding="utf-8",
    )
    metadata = {
        "elapsed_seconds": elapsed,
        "selection_criterion": SELECTION_CRITERION,
        "deterministic_evaluation": DETERMINISTIC_EVALUATION_NOTE,
        "observation": OBSERVATION_NOTE,
        "development_scenarios": list(scenarios),
        "held_out_scenarios_not_used": list(HELD_OUT_SCENARIOS),
        "seeds": list(seeds),
        "reward_weights_unchanged": {
            "hospital_overflow_penalty_weight": DEFAULT_RL_CONFIG.hospital_overflow_penalty_weight,
            "economic_cost_penalty_weight": DEFAULT_RL_CONFIG.economic_cost_penalty_weight,
        },
        "chart_note": (
            "Curves show one actual episode per policy. For Q-learning, the plotted "
            "seed is the trained seed whose reward is closest to that policy's mean "
            "reward in the same scenario. Bars use the mean across scenarios and, "
            "for Q-learning, across seeds."
        ),
        "limitations": [
            "The threshold list is not every possible pair.",
            "Held-out scenarios were not used to select or compare policies.",
            "A higher mean reward on these scenarios does not prove an optimal policy.",
            "Mean reward and hospital overflow can rank policies differently. The reward function was not changed.",
            "Repeating a deterministic evaluation does not create independent evidence.",
        ],
    }
    (destination / "comparison_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def _write_charts(
    destination: Path,
    records: list[_Record],
    ranking: pd.DataFrame,
    scenarios: tuple[str, ...],
) -> None:
    for scenario_name in scenarios:
        curves = _representative_curves(records, scenario_name)
        capacity = build_scenario(scenario_name).hospital_capacity
        plot_grouped_curves(
            curves,
            "hospital_demand",
            destination / f"{scenario_name}_hospital_demand.png",
            "Beds demanded",
            f"Hospital demand, {scenario_name}",
            hline=capacity,
            hline_label=f"Hospital capacity ({capacity:g} beds)",
        )
        plot_grouped_curves(
            curves,
            "infected",
            destination / f"{scenario_name}_infections.png",
            "Active infections",
            f"Active infections, {scenario_name}",
        )
        plot_action_timelines(
            curves,
            destination / f"{scenario_name}_actions.png",
            f"Lockdown actions, {scenario_name}",
        )
    labels = [str(name) for name in ranking["policy_name"]]
    reward_errors: list[float | None] = []
    for _, row in ranking.iterrows():
        if bool(row["seed_variability_applies"]) and row["std_reward_across_seeds"] is not None:
            reward_errors.append(float(row["std_reward_across_seeds"]))
        else:
            reward_errors.append(None)
    plot_named_bars(
        labels,
        [float(value) for value in ranking["mean_reward"]],
        destination / "reward_comparison.png",
        "Mean undiscounted reward",
        "Reward by policy",
        reward_errors,
    )
    plot_named_bars(
        labels,
        [float(value) for value in ranking["mean_total_economic_cost"]],
        destination / "economic_cost_comparison.png",
        "Mean economic cost",
        "Economic cost by policy",
    )
    plot_named_bars(
        labels,
        [float(value) for value in ranking["mean_total_hospital_overflow"]],
        destination / "hospital_overflow_comparison.png",
        "Mean hospital overflow (bed-days)",
        "Hospital overflow by policy",
    )
    plot_labeled_scatter(
        [float(value) for value in ranking["mean_total_economic_cost"]],
        [float(value) for value in ranking["mean_total_hospital_overflow"]],
        labels,
        destination / "cost_vs_overflow.png",
        "Mean economic cost",
        "Mean hospital overflow (bed-days)",
        "Economic cost and hospital overflow",
    )


def _representative_curves(records: list[_Record], scenario_name: str) -> pd.DataFrame:
    relevant = [record for record in records if record.scenario == scenario_name]
    pieces: list[pd.DataFrame] = []
    seen: list[str] = []
    for record in relevant:
        if record.policy_id not in seen:
            seen.append(record.policy_id)
    for policy_id in seen:
        group = [record for record in relevant if record.policy_id == policy_id]
        target = sum(record.reward for record in group) / len(group)
        chosen = min(
            group,
            key=lambda record: (
                abs(record.reward - target),
                -1 if record.row["seed"] is None else int(record.row["seed"]),
            ),
        )
        seed = chosen.row["seed"]
        label = chosen.row["policy_name"] if seed is None else f"{chosen.row['policy_name']} (seed {seed})"
        piece = chosen.trajectory.copy()
        piece["series"] = label
        pieces.append(piece)
    return pd.concat(pieces, ignore_index=True)


def _sample_std(values: pd.Series) -> float | None:
    if len(values) < 2:
        return None
    return float(values.std(ddof=1))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare baseline and Q-learning lockdown policies.")
    parser.add_argument("--output-dir", type=Path, default=COMPARISON_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    main()
