"""Preliminary comparison of reporting delay, with and without an infection trend.

Development scenarios only. Each Q-learning agent is trained under the observation
setting used for its greedy evaluation. The selected threshold policy is evaluated
once per scenario at the same delays, using the delayed infection fraction.
Held-out scenarios are not used. Outputs stay under ``results/delayed_observations``.
"""

import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd

from compare_policies import summarize_trajectory
from comparison_config import assert_development_scenarios, tuned_training_config
from config import RESULTS_DIR
from delayed_config import (
    EXPERIMENT_SCOPE_NOTE,
    INSUFFICIENT_HISTORY_NOTE,
    REPORTING_DELAYS,
    REWARD_TIMING_NOTE,
    DEVELOPMENT_SCENARIOS,
    HELD_OUT_SCENARIOS,
    TUNING_SEEDS,
    ObservationConfig,
)
from delayed_environment import DelayedObservationEnvironment
from policies import QLearningPolicy, ThresholdPolicy, observe
from q_learning import QLearningAgent
from rl_config import DEFAULT_RL_CONFIG
from train import build_metadata, train_agent
from training_config import TrainingConfig
from tuning_config import build_scenario
from visualization import plot_delay_comparison


DELAY_DIR = RESULTS_DIR / "delayed_observations"
SECONDS_PER_1500_EPISODES = 5.2
Q_NO_TREND = "q_no_trend"
Q_TREND = "q_trend"
THRESHOLD = "threshold"
METRIC_FIELDS = (
    "total_reward",
    "peak_active_infections",
    "peak_hospital_demand",
    "days_exceeding_capacity",
    "total_hospital_overflow",
    "total_economic_cost",
    "lockdown_level_changes",
    "state_coverage",
    "state_action_coverage",
    "unseen_state_encounters",
)


def run_delayed_experiment(
    output_dir: Path | str = DELAY_DIR,
    scenarios: tuple[str, ...] | None = None,
    seeds: tuple[int, ...] | None = None,
    delays: tuple[int, ...] | None = None,
    episodes: int | None = None,
) -> dict[str, object]:
    """Train and evaluate the preliminary delay comparison."""
    destination = assert_delay_output_dir(output_dir)
    selected_scenarios = tuple(DEVELOPMENT_SCENARIOS if scenarios is None else scenarios)
    selected_seeds = tuple(TUNING_SEEDS if seeds is None else seeds)
    selected_delays = tuple(REPORTING_DELAYS if delays is None else delays)
    assert_development_scenarios(selected_scenarios)
    _validate_delays(selected_delays)
    if not selected_seeds:
        raise ValueError("At least one training seed is required.")

    reference = tuned_training_config(selected_seeds[0])
    episode_count = reference.episodes if episodes is None else episodes
    if isinstance(episode_count, bool) or not isinstance(episode_count, int) or episode_count <= 0:
        raise ValueError(f"episodes must be a positive integer, got {episode_count!r}.")

    started = time.perf_counter()
    q_runs = len(selected_delays) * 2 * len(selected_scenarios) * len(selected_seeds)
    threshold_runs = len(selected_delays) * len(selected_scenarios)
    estimate = q_runs * SECONDS_PER_1500_EPISODES * (episode_count / 1500)
    print(
        f"Planned Q-learning trainings: {q_runs}. Threshold evaluations: {threshold_runs}. "
        f"Rough time estimate: {estimate / 60:.1f} minutes."
    )

    planned_ids = {
        _config_id(policy_id, delay, episode_count)
        for policy_id in (Q_NO_TREND, Q_TREND, THRESHOLD)
        for delay in selected_delays
    }
    rows = _load_checkpoint(destination, planned_ids)
    done = {_row_key(row) for row in rows}
    threshold_policy = _selected_threshold_policy()

    for delay in selected_delays:
        for use_trend, policy_id, policy_name in (
            (False, Q_NO_TREND, "Q-learning"),
            (True, Q_TREND, "Q-learning with trend"),
        ):
            for scenario_name in selected_scenarios:
                for seed in selected_seeds:
                    config_id = _config_id(policy_id, delay, episode_count)
                    if (config_id, scenario_name, seed) in done:
                        print(f"{config_id} | scenario={scenario_name} | seed={seed} | resumed")
                        continue
                    training = _training_for_seed(reference, episode_count, seed)
                    environment = _make_environment(scenario_name, delay, use_trend)
                    agent = QLearningAgent(environment.available_actions, training)
                    train_agent(environment, agent, progress=False)
                    policy = QLearningPolicy(agent, policy_id, policy_name)
                    summary = evaluate_delayed_policy(environment, policy)
                    summary.update(_coverage(agent, environment))
                    row = _result_row(
                        config_id, policy_id, policy_name, delay, use_trend, scenario_name, seed, training, summary
                    )
                    rows.append(row)
                    done.add((config_id, scenario_name, seed))
                    _write_checkpoint(destination, rows)
                    _print_row(row)

        for scenario_name in selected_scenarios:
            config_id = _config_id(THRESHOLD, delay, episode_count)
            if (config_id, scenario_name, None) in done:
                print(f"{config_id} | scenario={scenario_name} | seed=deterministic | resumed")
                continue
            environment = _make_environment(scenario_name, delay, False)
            summary = evaluate_delayed_policy(environment, threshold_policy)
            summary["state_coverage"] = None
            summary["state_action_coverage"] = None
            summary["unseen_state_encounters"] = None
            row = _result_row(
                config_id,
                THRESHOLD,
                threshold_policy.name,
                delay,
                False,
                scenario_name,
                None,
                None,
                summary,
            )
            rows.append(row)
            done.add((config_id, scenario_name, None))
            _write_checkpoint(destination, rows)
            _print_row(row)

    frame = pd.DataFrame(rows)
    aggregated = aggregate_delay_results(frame)
    elapsed = time.perf_counter() - started
    _write_outputs(destination, frame, aggregated, selected_scenarios, selected_seeds, selected_delays, episode_count, elapsed)
    return {
        "experiments": int(len(frame)),
        "elapsed_seconds": elapsed,
        "output_dir": destination,
    }


def evaluate_delayed_policy(environment: DelayedObservationEnvironment, policy) -> dict[str, float | int | None]:
    """Evaluate one policy. Metrics use the true post-action state.

    The action is chosen from the delayed observation only. Unseen states are
    counted for Q-learning, whose visited set was recorded during training.
    """
    environment.reset()
    rows: list[dict[str, float | int | str]] = []
    unseen = 0
    counted_unseen = isinstance(policy, QLearningPolicy)
    done = False
    while not done:
        observation = observe(environment)
        if counted_unseen and observation.discrete_state not in policy.agent.visited_states:
            unseen += 1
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
            }
        )
    summary: dict[str, float | int | None] = dict(summarize_trajectory(pd.DataFrame(rows)))
    if counted_unseen:
        summary["unseen_state_encounters"] = unseen
    return summary


def aggregate_delay_results(results: pd.DataFrame) -> pd.DataFrame:
    """Mean metrics by policy and delay. Seed spread is omitted for the threshold rule."""
    rows: list[dict[str, object]] = []
    grouped = results.groupby(["policy_id", "delay"], sort=False)
    for (policy_id, delay), group in grouped:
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
            "delay": int(delay),
            "trend_enabled": bool(first["trend_enabled"]),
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
        for field in METRIC_FIELDS:
            if field == "total_reward":
                continue
            row[f"mean_{field}"] = _mean_or_none(group[field])
        rows.append(row)
    aggregated = pd.DataFrame(rows)
    return aggregated.sort_values(["delay", "policy_id"], kind="mergesort").reset_index(drop=True)


def assert_delay_output_dir(output_dir: Path | str) -> Path:
    """Refuse directories that hold earlier experiment results."""
    resolved = Path(output_dir).resolve()
    protected = {
        RESULTS_DIR.resolve(),
        (RESULTS_DIR / "tuning").resolve(),
        (RESULTS_DIR / "comparison").resolve(),
    }
    if resolved in protected:
        raise ValueError("Delayed-observation outputs cannot overwrite earlier experiment results.")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def main() -> None:
    """Run the smoke pipeline or the preliminary development comparison."""
    arguments = _parse_args()
    if arguments.smoke:
        summary = run_delayed_experiment(
            arguments.output_dir,
            scenarios=("default",),
            seeds=(42,),
            delays=(0, 1),
            episodes=2,
        )
    else:
        summary = run_delayed_experiment(arguments.output_dir)
    print(f"Experiments: {summary['experiments']}")
    print(f"Elapsed seconds: {summary['elapsed_seconds']:.2f}")
    print(f"Output directory: {summary['output_dir']}")


def _make_environment(scenario_name: str, delay: int, use_trend: bool) -> DelayedObservationEnvironment:
    return DelayedObservationEnvironment(
        build_scenario(scenario_name),
        DEFAULT_RL_CONFIG,
        ObservationConfig(delay_days=delay, use_trend=use_trend),
    )


def _training_for_seed(reference: TrainingConfig, episodes: int, seed: int) -> TrainingConfig:
    return TrainingConfig(
        episodes=episodes,
        learning_rate=reference.learning_rate,
        discount_factor=reference.discount_factor,
        initial_epsilon=reference.initial_epsilon,
        minimum_epsilon=reference.minimum_epsilon,
        epsilon_decay=reference.epsilon_decay,
        seed=seed,
    )


def _selected_threshold_policy() -> ThresholdPolicy:
    payload = json.loads((RESULTS_DIR / "comparison" / "selected_threshold.json").read_text(encoding="utf-8"))
    return ThresholdPolicy(float(payload["lower"]), float(payload["upper"]))


def _coverage(agent: QLearningAgent, environment: DelayedObservationEnvironment) -> dict[str, float]:
    possible_states = environment.number_of_states
    possible_pairs = possible_states * len(agent.actions)
    return {
        "state_coverage": len(agent.visited_states) / possible_states,
        "state_action_coverage": len(agent.visited_state_actions) / possible_pairs,
    }


def _config_id(policy_id: str, delay: int, episodes: int) -> str:
    return f"{policy_id}|delay={delay}|episodes={episodes}"


def _result_row(
    config_id: str,
    policy_id: str,
    policy_name: str,
    delay: int,
    use_trend: bool,
    scenario_name: str,
    seed: int | None,
    training: TrainingConfig | None,
    summary: dict[str, float | int | None],
) -> dict[str, object]:
    return {
        "config_id": config_id,
        "policy_id": policy_id,
        "policy_name": policy_name,
        "delay": delay,
        "trend_enabled": use_trend,
        "scenario": scenario_name,
        "seed": seed,
        "seed_variability_applies": training is not None,
        "episodes": None if training is None else training.episodes,
        "learning_rate": None if training is None else training.learning_rate,
        "discount_factor": None if training is None else training.discount_factor,
        "epsilon_decay": None if training is None else training.epsilon_decay,
        **summary,
    }


def _print_row(row: dict[str, object]) -> None:
    seed = row["seed"]
    print(
        f"{row['config_id']} | scenario={row['scenario']} | "
        f"seed={seed if seed is not None else 'deterministic'} | "
        f"reward={float(row['total_reward']):.2f} | "
        f"overflow_days={row['days_exceeding_capacity']} | "
        f"cost={float(row['total_economic_cost']):.2f}"
    )


def _write_checkpoint(destination: Path, rows: list[dict[str, object]]) -> None:
    pd.DataFrame(rows).to_csv(destination / "experiment_results.csv", index=False)


def _load_checkpoint(destination: Path, valid_ids: set[str]) -> list[dict[str, object]]:
    path = destination / "experiment_results.csv"
    if not path.exists() or not valid_ids:
        return []
    frame = pd.read_csv(path)
    if "config_id" not in frame.columns:
        return []
    matched = frame.loc[frame["config_id"].isin(valid_ids)]
    return matched.to_dict(orient="records")


def _row_key(row: dict[str, object]) -> tuple[str, str, int | None]:
    seed = row["seed"]
    if seed is None or (isinstance(seed, float) and math.isnan(seed)):
        parsed_seed = None
    else:
        parsed_seed = int(seed)
    return (str(row["config_id"]), str(row["scenario"]), parsed_seed)


def _write_outputs(
    destination: Path,
    results: pd.DataFrame,
    aggregated: pd.DataFrame,
    scenarios: tuple[str, ...],
    seeds: tuple[int, ...],
    delays: tuple[int, ...],
    episodes: int,
    elapsed: float,
) -> None:
    results.to_csv(destination / "experiment_results.csv", index=False)
    aggregated.to_csv(destination / "aggregated_delayed_results.csv", index=False)
    metadata = {
        "elapsed_seconds": elapsed,
        "episodes": episodes,
        "delays": list(delays),
        "development_scenarios": list(scenarios),
        "held_out_scenarios_not_used": list(HELD_OUT_SCENARIOS),
        "seeds": list(seeds),
        "reward_timing": REWARD_TIMING_NOTE,
        "insufficient_history": INSUFFICIENT_HISTORY_NOTE,
        "experiment_scope": EXPERIMENT_SCOPE_NOTE,
        "reward_weights": {
            "hospital_overflow_penalty_weight": DEFAULT_RL_CONFIG.hospital_overflow_penalty_weight,
            "economic_cost_penalty_weight": DEFAULT_RL_CONFIG.economic_cost_penalty_weight,
        },
        "state_boundaries": {
            "infection_boundaries": list(DEFAULT_RL_CONFIG.infection_boundaries),
            "susceptible_boundaries": list(DEFAULT_RL_CONFIG.susceptible_boundaries),
        },
        "trend": {
            "lookback_days": 3,
            "stability_threshold": 0.005,
            "categories": ["decreasing", "approximately_stable", "increasing"],
        },
        "chart_note": (
            "The reward chart's error bars are the standard deviation across training seeds. "
            "The threshold policy is evaluated once per scenario, so it has no seed bar."
        ),
        "limitations": [
            "The reward is immediate even though the epidemiological report is delayed.",
            "The trend stability threshold is a provisional research choice.",
            "Held-out scenarios were not used.",
            "A trend feature does not necessarily improve the reward.",
            "This is not the later robustness test of an unexpected delay.",
        ],
    }
    reference = tuned_training_config(seeds[0])
    metadata["q_learning_hyperparameters"] = {
        "episodes": episodes,
        "learning_rate": reference.learning_rate,
        "discount_factor": reference.discount_factor,
        "initial_epsilon": reference.initial_epsilon,
        "minimum_epsilon": reference.minimum_epsilon,
        "epsilon_decay": reference.epsilon_decay,
    }
    # Keep one example of the training metadata shape, including the observation block.
    example_environment = _make_environment(scenarios[0], delays[0], False)
    example_training = _training_for_seed(reference, episodes, seeds[0])
    training_metadata = build_metadata(example_environment, example_training)
    training_metadata["observation"] = example_environment.observation_config.to_metadata()
    training_metadata["scenario_name"] = scenarios[0]
    metadata["example_training_metadata"] = training_metadata
    (destination / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    _write_charts(destination, aggregated)


def _write_charts(destination: Path, aggregated: pd.DataFrame) -> None:
    chart_frame = aggregated.copy()
    chart_frame["series"] = chart_frame["policy_name"]
    charts = (
        ("mean_reward", "std_reward_across_seeds", "Mean undiscounted reward", "reward_vs_delay.png"),
        ("mean_peak_active_infections", None, "Mean peak active infections", "infections_vs_delay.png"),
        ("mean_peak_hospital_demand", None, "Mean peak hospital demand", "hospital_demand_vs_delay.png"),
        ("mean_days_exceeding_capacity", None, "Mean days above hospital capacity", "overflow_days_vs_delay.png"),
        ("mean_total_hospital_overflow", None, "Mean hospital overflow (bed-days)", "overflow_vs_delay.png"),
        ("mean_total_economic_cost", None, "Mean economic cost", "economic_cost_vs_delay.png"),
        ("mean_state_coverage", None, "Mean state coverage", "state_coverage_vs_delay.png"),
        ("mean_unseen_state_encounters", None, "Mean unseen states during evaluation", "unseen_states_vs_delay.png"),
        ("mean_lockdown_level_changes", None, "Mean lockdown-level changes", "policy_changes_vs_delay.png"),
    )
    for column, error_column, ylabel, filename in charts:
        plot_delay_comparison(
            chart_frame,
            column,
            destination / filename,
            ylabel,
            ylabel,
            error_column,
        )


def _mean_or_none(values: pd.Series) -> float | None:
    numeric = pd.to_numeric(values, errors="coerce")
    if not bool(numeric.notna().any()):
        return None
    return float(numeric.mean())


def _sample_std(values: pd.Series) -> float | None:
    if len(values) < 2:
        return None
    return float(values.std(ddof=1))


def _validate_delays(delays: tuple[int, ...]) -> None:
    if not delays:
        raise ValueError("At least one reporting delay is required.")
    for delay in delays:
        if isinstance(delay, bool) or not isinstance(delay, int) or delay < 0:
            raise ValueError(f"delay must be an integer greater than or equal to 0, got {delay!r}.")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare lockdown policies under delayed observations.")
    parser.add_argument("--smoke", action="store_true", help="Run two short delays on the default scenario.")
    parser.add_argument("--output-dir", type=Path, default=DELAY_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    main()
