"""Staged hyperparameter search for the tabular Q-learning agent.

Outputs are written under ``results/tuning`` so the original Phase 3 files in
``results`` stay untouched. The selected configuration is saved beside the
tuning tables. It does not replace ``TrainingConfig`` defaults.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from config import RESULTS_DIR
from environment import EpidemicEnvironment
from evaluate_agent import evaluate_policy
from q_learning import QLearningAgent
from rl_config import DEFAULT_RL_CONFIG
from training_config import DEFAULT_TRAINING_CONFIG
from tuning_config import (
    DETERMINISTIC_EVALUATION_NOTE,
    DEVELOPMENT_SCENARIOS,
    HELD_OUT_SCENARIOS,
    REFERENCE_DISCOUNT_FACTOR,
    REFERENCE_EPSILON_DECAY,
    REFERENCE_EPISODES,
    REFERENCE_LEARNING_RATE,
    SEARCH_PROCEDURE,
    SELECTION_CRITERION,
    TUNING_SEEDS,
    ExperimentSpec,
    build_scenario,
    ofat_specs,
    reference_spec,
    smoke_specs,
)
from visualization import plot_factor_comparison, plot_metric_scatter


TUNING_DIR = RESULTS_DIR / "tuning"
PHASE3_FILENAMES = (
    "training_history.csv",
    "q_table.json",
    "training_metadata.json",
    "training_reward.png",
    "training_overflow_days.png",
    "training_economic_cost.png",
    "training_epsilon.png",
    "evaluation_trajectory.csv",
    "evaluation_summary.json",
    "evaluation_hospital_demand.png",
    "evaluation_actions.png",
    "no_lockdown_simulation.csv",
    "sir_compartments.png",
    "hospital_demand.png",
)
FACTORS = ("learning_rate", "discount_factor", "epsilon_decay", "episodes")
REFERENCE_VALUES = {
    "learning_rate": REFERENCE_LEARNING_RATE,
    "discount_factor": REFERENCE_DISCOUNT_FACTOR,
    "epsilon_decay": REFERENCE_EPSILON_DECAY,
    "episodes": REFERENCE_EPISODES,
}


def assert_tuning_output_dir(output_dir: Path | str) -> Path:
    """Refuse a directory that would replace the original Phase 3 results."""
    resolved = Path(output_dir).resolve()
    results = RESULTS_DIR.resolve()
    if resolved == results:
        raise ValueError("Tuning outputs cannot be written directly into the Phase 3 results directory.")
    for name in PHASE3_FILENAMES:
        if (resolved / name).resolve() == (results / name).resolve():
            raise ValueError(f"Tuning output would overwrite Phase 3 file {name}.")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def run_experiment(spec: ExperimentSpec, scenario_name: str, seed: int) -> dict[str, object]:
    """Train one configuration and evaluate it once with exploration disabled."""
    if scenario_name in HELD_OUT_SCENARIOS:
        raise ValueError(f"{scenario_name} is held out and cannot be used for tuning.")
    environment = EpidemicEnvironment(build_scenario(scenario_name))
    agent = QLearningAgent(environment.available_actions, spec.to_training_config(seed))
    started = time.perf_counter()
    history = train_quietly(environment, agent)
    training_seconds = time.perf_counter() - started
    recent = history["total_reward"].tail(min(100, len(history)))
    visited_states = len(agent.visited_states)
    visited_pairs = len(agent.visited_state_actions)
    _trajectory, summary = evaluate_policy(environment, agent)
    possible_states = environment.number_of_states
    possible_pairs = possible_states * len(agent.actions)
    return {
        "config_id": spec.config_id,
        "stage": spec.stage,
        "factor": spec.factor,
        "learning_rate": spec.learning_rate,
        "discount_factor": spec.discount_factor,
        "epsilon_decay": spec.epsilon_decay,
        "episodes": spec.episodes,
        "seed": seed,
        "scenario": scenario_name,
        "training_seconds": training_seconds,
        "mean_reward_last_100": float(recent.mean()),
        "greedy_reward": float(summary["total_reward"]),
        "peak_active_infections": float(summary["peak_active_infections"]),
        "peak_hospital_demand": float(summary["peak_hospital_demand"]),
        "days_exceeding_capacity": int(summary["days_exceeding_capacity"]),
        "total_hospital_overflow": float(summary["total_hospital_overflow"]),
        "total_economic_cost": float(summary["total_economic_cost"]),
        "visited_states": visited_states,
        "visited_state_actions": visited_pairs,
        "state_coverage": visited_states / possible_states,
        "state_action_coverage": visited_pairs / possible_pairs,
        "unseen_state_encounters": int(summary["unseen_state_encounters"]),
    }


def aggregate_results(results: pd.DataFrame) -> pd.DataFrame:
    """Mean, sample standard deviation, and range for each configuration.

    Seed variability is the standard deviation of per-seed means. Each per-seed
    mean averages the development scenarios for that seed. Scenario variability
    is the standard deviation of per-scenario means. Those are different from
    the spread of the individual runs.
    """
    rows: list[dict[str, object]] = []
    for config_id, group in results.groupby("config_id", sort=False):
        first = group.iloc[0]
        seed_means = group.groupby("seed")["greedy_reward"].mean()
        scenario_means = group.groupby("scenario")["greedy_reward"].mean()
        rows.append(
            {
                "config_id": config_id,
                "stage": first["stage"],
                "learning_rate": first["learning_rate"],
                "discount_factor": first["discount_factor"],
                "epsilon_decay": first["epsilon_decay"],
                "episodes": int(first["episodes"]),
                "n_runs": int(len(group)),
                "n_seeds": int(group["seed"].nunique()),
                "n_scenarios": int(group["scenario"].nunique()),
                "mean_reward": float(group["greedy_reward"].mean()),
                "std_reward_across_seeds": _sample_std(seed_means),
                "std_reward_across_scenarios": _sample_std(scenario_means),
                "min_reward": float(group["greedy_reward"].min()),
                "max_reward": float(group["greedy_reward"].max()),
                "mean_peak_active_infections": float(group["peak_active_infections"].mean()),
                "mean_peak_hospital_demand": float(group["peak_hospital_demand"].mean()),
                "mean_days_exceeding_capacity": float(group["days_exceeding_capacity"].mean()),
                "mean_total_hospital_overflow": float(group["total_hospital_overflow"].mean()),
                "mean_total_economic_cost": float(group["total_economic_cost"].mean()),
                "mean_state_coverage": float(group["state_coverage"].mean()),
                "mean_state_action_coverage": float(group["state_action_coverage"].mean()),
                "mean_unseen_state_encounters": float(group["unseen_state_encounters"].mean()),
                "mean_training_seconds": float(group["training_seconds"].mean()),
            }
        )
    return pd.DataFrame(rows)


def rank_configurations(aggregated: pd.DataFrame) -> pd.DataFrame:
    """Rank by mean greedy reward. Ties break on config id, not on cost or overflow."""
    ranked = aggregated.sort_values(
        ["mean_reward", "config_id"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranked.insert(0, "rank", ranked.index + 1)
    return ranked


def promising_combinations(results: pd.DataFrame, limit: int = 3) -> list[ExperimentSpec]:
    """A few joint settings suggested by the one-factor results.

    The best level of each factor is combined. Pairwise combinations of those
    levels are added when they differ from the reference. Configurations that
    were already run are omitted. At most ``limit`` new configurations are
    returned.
    """
    if results.empty:
        return []
    best = {factor: _best_level(results, factor) for factor in FACTORS}
    proposals = [reference_spec()]
    proposals.append(_spec_from_levels(best, "combination", "joint_best"))
    for index, left in enumerate(FACTORS):
        for right in FACTORS[index + 1 :]:
            levels = dict(REFERENCE_VALUES)
            levels[left] = best[left]
            levels[right] = best[right]
            proposals.append(_spec_from_levels(levels, "combination", f"{left}+{right}"))
    if _best_level(results, "learning_rate") == REFERENCE_LEARNING_RATE:
        second_learning_rate = _level_at_rank(results, "learning_rate", 1)
        second_discount = _level_at_rank(results, "discount_factor", 1)
        if second_learning_rate is not None and second_discount is not None:
            levels = dict(REFERENCE_VALUES)
            levels["learning_rate"] = second_learning_rate
            levels["discount_factor"] = second_discount
            proposals.append(_spec_from_levels(levels, "combination", "second_learning_rate+second_discount"))

    already = set(results["config_id"])
    selected: list[ExperimentSpec] = []
    seen: set[str] = set()
    for proposal in proposals:
        if proposal.stage != "combination":
            continue
        if proposal.config_id in already or proposal.config_id in seen:
            continue
        selected.append(proposal)
        seen.add(proposal.config_id)
        if len(selected) == limit:
            break
    return selected


def run_tuning(mode: str = "full", output_dir: Path | str = TUNING_DIR) -> dict[str, object]:
    """Run the staged search and write tables, charts, and the selected configuration."""
    if mode not in {"full", "smoke"}:
        raise ValueError("mode must be 'full' or 'smoke'.")
    destination = assert_tuning_output_dir(output_dir)
    if mode == "smoke":
        stage_one = smoke_specs()
        scenarios = ("default",)
        seeds = (42,)
    else:
        stage_one = ofat_specs()
        scenarios = DEVELOPMENT_SCENARIOS
        seeds = TUNING_SEEDS

    stage_one_ids = {spec.config_id for spec in stage_one}
    loaded = _load_checkpoint(destination, stage_one_ids)
    results = _run_grid(
        stage_one,
        scenarios,
        seeds,
        completed=0,
        total=len(stage_one) * len(scenarios) * len(seeds),
        existing=loaded,
        checkpoint_path=destination / "experiment_results.csv",
    )
    if mode == "full":
        combinations = promising_combinations(pd.DataFrame(results))
        combination_ids = {spec.config_id for spec in combinations}
        saved_combinations = _load_checkpoint(destination, combination_ids)
        combination_rows = _run_grid(
            combinations,
            scenarios,
            seeds,
            completed=len(results),
            total=len(results) + len(combinations) * len(scenarios) * len(seeds),
            existing=saved_combinations,
            checkpoint_path=destination / "experiment_results.csv",
            carried=results,
        )
        results.extend(combination_rows)
    frame = pd.DataFrame(results)
    aggregated = aggregate_results(frame)
    ranking = rank_configurations(aggregated)
    selected = ranking.iloc[0]
    _write_tables(destination, frame, aggregated, ranking, selected, mode, scenarios, seeds)
    _write_charts(destination, frame, ranking)
    return {
        "mode": mode,
        "experiments": int(len(frame)),
        "output_dir": destination,
        "selected_config_id": str(selected["config_id"]),
        "selected_mean_reward": float(selected["mean_reward"]),
    }


def main() -> None:
    """Run smoke tuning or the full development-scenario search."""
    arguments = _parse_args()
    mode = "smoke" if arguments.smoke else "full"
    started = time.perf_counter()
    summary = run_tuning(mode, arguments.output_dir)
    elapsed = time.perf_counter() - started
    print(f"Tuning mode: {summary['mode']}")
    print(f"Experiments: {summary['experiments']}")
    print(f"Elapsed seconds: {elapsed:.2f}")
    print(f"Selected config: {summary['selected_config_id']}")
    print(f"Selected mean reward: {summary['selected_mean_reward']:.4f}")
    print(f"Output directory: {summary['output_dir']}")


def _run_grid(
    specs: list[ExperimentSpec],
    scenarios: tuple[str, ...],
    seeds: tuple[int, ...],
    completed: int,
    total: int,
    existing: list[dict[str, object]] | None = None,
    checkpoint_path: Path | None = None,
    carried: list[dict[str, object]] | None = None,
) -> list[dict[str, object]]:
    rows = list(existing or [])
    done = {(str(row["config_id"]), str(row["scenario"]), int(row["seed"])) for row in rows}
    for spec in specs:
        for scenario_name in scenarios:
            for seed in seeds:
                completed += 1
                key = (spec.config_id, scenario_name, seed)
                if key in done:
                    print(f"Run {completed}/{total} | {spec.config_id} | scenario={scenario_name} | seed={seed} | resumed")
                    continue
                row = run_experiment(spec, scenario_name, seed)
                rows.append(row)
                done.add(key)
                if checkpoint_path is not None:
                    pd.DataFrame((carried or []) + rows).to_csv(checkpoint_path, index=False)
                print(
                    f"Run {completed}/{total} | {spec.config_id} | "
                    f"scenario={scenario_name} | seed={seed} | "
                    f"reward={float(row['greedy_reward']):.2f} | "
                    f"overflow_days={row['days_exceeding_capacity']} | "
                    f"cost={float(row['total_economic_cost']):.2f}"
                )
    return rows


def _load_checkpoint(destination: Path, valid_ids: set[str]) -> list[dict[str, object]]:
    path = destination / "experiment_results.csv"
    if not path.exists() or not valid_ids:
        return []
    frame = pd.read_csv(path)
    if "config_id" not in frame.columns:
        return []
    matched = frame.loc[frame["config_id"].isin(valid_ids)]
    return matched.to_dict(orient="records")


def train_quietly(environment: EpidemicEnvironment, agent: QLearningAgent) -> pd.DataFrame:
    """Train without the per-episode progress lines used by a single training run."""
    from train import train_agent

    return train_agent(environment, agent, progress=False)


def _write_tables(
    destination: Path,
    results: pd.DataFrame,
    aggregated: pd.DataFrame,
    ranking: pd.DataFrame,
    selected: pd.Series,
    mode: str,
    scenarios: tuple[str, ...],
    seeds: tuple[int, ...],
) -> None:
    results.to_csv(destination / "experiment_results.csv", index=False)
    aggregated.to_csv(destination / "aggregated_results.csv", index=False)
    ranking.to_csv(destination / "hyperparameter_ranking.csv", index=False)
    selected_payload = {
        "does_not_replace_project_defaults": True,
        "selection_criterion": SELECTION_CRITERION,
        "config_id": selected["config_id"],
        "hyperparameters": {
            "episodes": int(selected["episodes"]),
            "learning_rate": float(selected["learning_rate"]),
            "discount_factor": float(selected["discount_factor"]),
            "initial_epsilon": DEFAULT_TRAINING_CONFIG.initial_epsilon,
            "minimum_epsilon": DEFAULT_TRAINING_CONFIG.minimum_epsilon,
            "epsilon_decay": float(selected["epsilon_decay"]),
        },
        "mean_reward": float(selected["mean_reward"]),
        "std_reward_across_seeds": float(selected["std_reward_across_seeds"]),
        "std_reward_across_scenarios": float(selected["std_reward_across_scenarios"]),
        "min_reward": float(selected["min_reward"]),
        "max_reward": float(selected["max_reward"]),
        "mean_days_exceeding_capacity": float(selected["mean_days_exceeding_capacity"]),
        "mean_total_hospital_overflow": float(selected["mean_total_hospital_overflow"]),
        "mean_total_economic_cost": float(selected["mean_total_economic_cost"]),
        "project_default_hyperparameters": {
            "episodes": DEFAULT_TRAINING_CONFIG.episodes,
            "learning_rate": DEFAULT_TRAINING_CONFIG.learning_rate,
            "discount_factor": DEFAULT_TRAINING_CONFIG.discount_factor,
            "epsilon_decay": DEFAULT_TRAINING_CONFIG.epsilon_decay,
            "seed": DEFAULT_TRAINING_CONFIG.seed,
        },
    }
    (destination / "selected_configuration.json").write_text(
        json.dumps(selected_payload, indent=2),
        encoding="utf-8",
    )
    metadata = {
        "mode": mode,
        "search_procedure": SEARCH_PROCEDURE,
        "selection_criterion": SELECTION_CRITERION,
        "deterministic_evaluation": DETERMINISTIC_EVALUATION_NOTE,
        "development_scenarios": [
            _scenario_description(name) for name in scenarios
        ],
        "held_out_scenarios_not_used": [
            _scenario_description(name) for name in HELD_OUT_SCENARIOS
        ],
        "seeds": list(seeds),
        "reward_weights": {
            "hospital_overflow_penalty_weight": DEFAULT_RL_CONFIG.hospital_overflow_penalty_weight,
            "economic_cost_penalty_weight": DEFAULT_RL_CONFIG.economic_cost_penalty_weight,
        },
        "state_boundaries": {
            "infection_boundaries": list(DEFAULT_RL_CONFIG.infection_boundaries),
            "susceptible_boundaries": list(DEFAULT_RL_CONFIG.susceptible_boundaries),
        },
        "fixed_during_tuning": [
            "population",
            "gamma",
            "hospital_capacity",
            "hospitalization_rate",
            "reward_weights",
            "state_boundaries",
            "action_costs",
        ],
    }
    (destination / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )


def _write_charts(destination: Path, results: pd.DataFrame, ranking: pd.DataFrame) -> None:
    labels = {
        "learning_rate": "Learning rate",
        "discount_factor": "Discount factor",
        "epsilon_decay": "Epsilon decay",
        "episodes": "Training episodes",
    }
    for factor, label in labels.items():
        summary = _factor_summary(results, factor)
        if summary.empty:
            continue
        plot_factor_comparison(
            list(summary["level"]),
            list(summary["mean_reward"]),
            list(summary["std_across_seeds"]),
            destination / f"{factor}_comparison.png",
            label,
            f"{label}: mean reward across seeds",
        )
    plot_metric_scatter(
        [float(value) for value in ranking["mean_total_economic_cost"]],
        [float(value) for value in ranking["mean_reward"]],
        destination / "reward_vs_economic_cost.png",
        "Mean economic cost",
        "Mean greedy reward",
        "Reward and economic cost by configuration",
    )
    plot_metric_scatter(
        [float(value) for value in ranking["mean_days_exceeding_capacity"]],
        [float(value) for value in ranking["mean_reward"]],
        destination / "reward_vs_hospital_overflow.png",
        "Mean days exceeding hospital capacity",
        "Mean greedy reward",
        "Reward and hospital overflow days by configuration",
    )


def _factor_summary(results: pd.DataFrame, factor: str) -> pd.DataFrame:
    subset = results
    for other, reference_value in REFERENCE_VALUES.items():
        if other == factor:
            continue
        subset = subset.loc[subset[other] == reference_value]
    rows: list[dict[str, object]] = []
    for level, group in subset.groupby(factor, sort=True):
        seed_means = group.groupby("seed")["greedy_reward"].mean()
        rows.append(
            {
                "level": level,
                "mean_reward": float(group["greedy_reward"].mean()),
                "std_across_seeds": _sample_std(seed_means),
            }
        )
    return pd.DataFrame(rows)


def _best_level(results: pd.DataFrame, factor: str) -> float | int:
    summary = _factor_summary(results, factor).sort_values(
        ["mean_reward", "level"],
        ascending=[False, True],
        kind="mergesort",
    )
    if summary.empty:
        return REFERENCE_VALUES[factor]
    return summary.iloc[0]["level"]


def _level_at_rank(results: pd.DataFrame, factor: str, index: int) -> float | int | None:
    summary = _factor_summary(results, factor).sort_values(
        ["mean_reward", "level"],
        ascending=[False, True],
        kind="mergesort",
    )
    if len(summary) <= index:
        return None
    return summary.iloc[index]["level"]


def _spec_from_levels(levels: dict[str, float | int], stage: str, factor: str) -> ExperimentSpec:
    return ExperimentSpec(
        stage=stage,
        factor=factor,
        learning_rate=float(levels["learning_rate"]),
        discount_factor=float(levels["discount_factor"]),
        epsilon_decay=float(levels["epsilon_decay"]),
        episodes=int(levels["episodes"]),
    )


def _sample_std(values: pd.Series) -> float:
    if len(values) < 2:
        return 0.0
    return float(values.std(ddof=1))


def _scenario_description(name: str) -> dict[str, object]:
    config = build_scenario(name)
    return {
        "name": name,
        "initial_infected": config.initial_infected,
        "betas": [action.beta for action in config.actions],
        "daily_economic_costs": [action.daily_economic_cost for action in config.actions],
        "used_for_selection": name in DEVELOPMENT_SCENARIOS,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune tabular Q-learning hyperparameters.")
    parser.add_argument("--smoke", action="store_true", help="Run two tiny configurations.")
    parser.add_argument("--output-dir", type=Path, default=TUNING_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    main()
