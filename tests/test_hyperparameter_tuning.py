"""Tests for the staged hyperparameter search and its safeguards."""

import json

import pandas as pd
import pytest

from config import DEFAULT_CONFIG, RESULTS_DIR
from environment import EpidemicEnvironment
from evaluate_agent import evaluate_policy, validate_q_table_for_environment
from hyperparameter_tuning import (
    aggregate_results,
    assert_tuning_output_dir,
    promising_combinations,
    rank_configurations,
    run_experiment,
    run_tuning,
)
from q_learning import QLearningAgent
from rl_config import DEFAULT_RL_CONFIG
from train import train_agent
from training_config import DEFAULT_TRAINING_CONFIG, TrainingConfig
from tuning_config import (
    DEVELOPMENT_SCENARIOS,
    HELD_OUT_SCENARIOS,
    TUNING_SEEDS,
    build_scenario,
    ofat_specs,
    reference_spec,
    smoke_specs,
)


def test_ofat_configurations_are_valid_and_include_the_reference_once() -> None:
    specs = ofat_specs()
    assert len(specs) == 10
    assert len({spec.config_id for spec in specs}) == 10
    assert specs[0].config_id == reference_spec().config_id
    for spec in specs:
        for seed in TUNING_SEEDS:
            config = spec.to_training_config(seed)
            assert config.seed == seed
            assert config.initial_epsilon == 1.0
            assert config.minimum_epsilon == 0.05
            assert 0 < config.learning_rate <= 1
            assert 0 <= config.discount_factor <= 1


def test_same_seed_repeats_the_greedy_evaluation() -> None:
    spec = smoke_specs()[0]
    first = run_experiment(spec, "default", 42)
    second = run_experiment(spec, "default", 42)
    assert first["greedy_reward"] == second["greedy_reward"]
    assert first["days_exceeding_capacity"] == second["days_exceeding_capacity"]
    assert first["seed"] == 42


def test_aggregation_separates_seed_and_scenario_spread() -> None:
    frame = pd.DataFrame(
        [
            _row("A", seed=1, scenario="s1", reward=10),
            _row("A", seed=1, scenario="s2", reward=0),
            _row("A", seed=2, scenario="s1", reward=0),
            _row("A", seed=2, scenario="s2", reward=0),
            _row("B", seed=1, scenario="s1", reward=3),
            _row("B", seed=1, scenario="s2", reward=3),
            _row("B", seed=2, scenario="s1", reward=3),
            _row("B", seed=2, scenario="s2", reward=3),
        ]
    )
    aggregated = aggregate_results(frame).set_index("config_id")
    assert aggregated.loc["A", "mean_reward"] == pytest.approx(2.5)
    assert aggregated.loc["A", "std_reward_across_seeds"] == pytest.approx(3.5355339059)
    assert aggregated.loc["A", "std_reward_across_scenarios"] == pytest.approx(3.5355339059)
    assert aggregated.loc["A", "min_reward"] == 0
    assert aggregated.loc["A", "max_reward"] == 10
    assert aggregated.loc["B", "mean_reward"] == pytest.approx(3.0)
    assert aggregated.loc["B", "std_reward_across_seeds"] == pytest.approx(0.0)


def test_ranking_uses_mean_reward_rather_than_the_best_seed() -> None:
    frame = pd.DataFrame(
        [
            _row("lucky_seed", seed=1, scenario="s1", reward=10),
            _row("lucky_seed", seed=2, scenario="s1", reward=0),
            _row("steady", seed=1, scenario="s1", reward=6),
            _row("steady", seed=2, scenario="s1", reward=6),
        ]
    )
    ranking = rank_configurations(aggregate_results(frame))
    assert list(ranking["config_id"]) == ["steady", "lucky_seed"]
    assert list(ranking["rank"]) == [1, 2]
    assert ranking.iloc[0]["mean_days_exceeding_capacity"] == pytest.approx(1.0)


def test_promising_combinations_join_factor_levels_that_were_not_run_together() -> None:
    rows = []
    rows.append(_reference_row(reward=0))
    rows.append(_reference_row(reward=5, learning_rate=0.30))
    rows.append(_reference_row(reward=4, discount_factor=0.90))
    combinations = promising_combinations(pd.DataFrame(rows))
    assert combinations
    assert combinations[0].learning_rate == pytest.approx(0.30)
    assert combinations[0].discount_factor == pytest.approx(0.90)
    assert combinations[0].config_id not in {row["config_id"] for row in rows}


def test_training_coverage_and_unseen_evaluation_states() -> None:
    from config import SimulationConfig

    environment = EpidemicEnvironment(SimulationConfig(duration_days=2))
    agent = QLearningAgent(environment.available_actions, _short_training())
    train_agent(environment, agent, progress=False)
    assert 1 <= len(agent.visited_states) <= 2
    assert 1 <= len(agent.visited_state_actions) <= 2
    possible_pairs = environment.number_of_states * len(agent.actions)
    assert possible_pairs == 90
    coverage = len(agent.visited_state_actions) / possible_pairs
    assert 0 < coverage <= 2 / 90

    agent.visited_states.clear()
    trajectory, summary = evaluate_policy(environment, agent)
    assert summary["unseen_state_encounters"] == 2
    assert trajectory.iloc[0]["state_before"] == trajectory.iloc[0]["discrete_state"]
    assert trajectory.iloc[0]["state_after"] == trajectory.iloc[1]["state_before"]


def test_q_table_must_match_environment_state_boundaries() -> None:
    environment = EpidemicEnvironment()
    agent = QLearningAgent(environment.available_actions, _short_training())
    agent.q_table[(0, 4)] = {0: 0.0, 1: 0.0, 2: 0.0}
    validate_q_table_for_environment(agent, environment)
    agent.q_table[(6, 0)] = {0: 0.0, 1: 0.0, 2: 0.0}
    with pytest.raises(ValueError):
        validate_q_table_for_environment(agent, environment)
    del agent.q_table[(6, 0)]
    agent.q_table[(0, 4, 1)] = {0: 0.0, 1: 0.0, 2: 0.0}
    with pytest.raises(ValueError):
        validate_q_table_for_environment(agent, environment)


def test_tuning_outputs_do_not_replace_phase3_results(tmp_path, monkeypatch) -> None:
    # The Phase 3 table is a local training artifact, so the byte check uses an
    # isolated fixture. The real results directory is still refused, and it is
    # left unchanged whether or not that artifact is already present.
    with pytest.raises(ValueError):
        assert_tuning_output_dir(RESULTS_DIR)
    preserved = tmp_path / "phase3_results"
    preserved.mkdir()
    original = preserved / "q_table.json"
    original.write_bytes(b'{"actions": [0, 1, 2], "q_table": []}\n')
    before = original.read_bytes()
    real_q_table = RESULTS_DIR / "q_table.json"
    real_before = real_q_table.read_bytes() if real_q_table.exists() else None
    monkeypatch.setattr("hyperparameter_tuning.RESULTS_DIR", preserved)
    with pytest.raises(ValueError):
        assert_tuning_output_dir(preserved)
    summary = run_tuning("smoke", tmp_path / "tuning")
    assert original.read_bytes() == before
    if real_before is None:
        assert not real_q_table.exists()
    else:
        assert real_q_table.read_bytes() == real_before
    assert summary["experiments"] == 2
    output_dir = tmp_path / "tuning"
    for name in (
        "experiment_results.csv",
        "aggregated_results.csv",
        "hyperparameter_ranking.csv",
        "selected_configuration.json",
        "experiment_metadata.json",
    ):
        assert (output_dir / name).exists()
    selected = json.loads((output_dir / "selected_configuration.json").read_text(encoding="utf-8"))
    assert selected["does_not_replace_project_defaults"] is True
    metadata = json.loads((output_dir / "experiment_metadata.json").read_text(encoding="utf-8"))
    held_out_names = {item["name"] for item in metadata["held_out_scenarios_not_used"]}
    assert held_out_names == set(HELD_OUT_SCENARIOS)
    assert set(DEVELOPMENT_SCENARIOS).isdisjoint(held_out_names)


def test_recorded_tuning_artifacts_match_the_aggregated_ranking() -> None:
    root = RESULTS_DIR / "tuning"
    aggregated = pd.read_csv(root / "aggregated_results.csv")
    saved_ranking = pd.read_csv(root / "hyperparameter_ranking.csv")
    ranking = rank_configurations(aggregated)
    selected = json.loads((root / "selected_configuration.json").read_text(encoding="utf-8"))
    assert list(saved_ranking["config_id"]) == list(ranking["config_id"])
    assert selected["config_id"] == ranking.iloc[0]["config_id"]
    assert selected["mean_reward"] == pytest.approx(ranking.iloc[0]["mean_reward"])
    assert selected["does_not_replace_project_defaults"] is True
    assert selected["hyperparameters"]["episodes"] == 1500
    assert selected["hyperparameters"]["learning_rate"] == pytest.approx(0.05)
    assert selected["hyperparameters"]["discount_factor"] == pytest.approx(0.90)
    assert selected["hyperparameters"]["epsilon_decay"] == pytest.approx(0.998)


def test_previous_project_defaults_remain_in_place() -> None:
    assert DEFAULT_CONFIG.population == 10_000
    assert DEFAULT_CONFIG.initial_infected == pytest.approx(10.0)
    assert DEFAULT_CONFIG.gamma == pytest.approx(0.10)
    assert DEFAULT_CONFIG.hospital_capacity == pytest.approx(50.0)
    assert DEFAULT_CONFIG.hospitalization_rate == pytest.approx(0.05)
    assert DEFAULT_CONFIG.duration_days == 180
    assert DEFAULT_TRAINING_CONFIG.episodes == 3000
    assert DEFAULT_TRAINING_CONFIG.learning_rate == pytest.approx(0.10)
    assert DEFAULT_TRAINING_CONFIG.discount_factor == pytest.approx(0.99)
    assert DEFAULT_TRAINING_CONFIG.initial_epsilon == pytest.approx(1.0)
    assert DEFAULT_TRAINING_CONFIG.minimum_epsilon == pytest.approx(0.05)
    assert DEFAULT_TRAINING_CONFIG.epsilon_decay == pytest.approx(0.998)
    assert DEFAULT_TRAINING_CONFIG.seed == 42
    assert DEFAULT_RL_CONFIG.hospital_overflow_penalty_weight == pytest.approx(1.0)
    assert DEFAULT_RL_CONFIG.economic_cost_penalty_weight == pytest.approx(1.0)
    faster = build_scenario("faster_transmission")
    assert [action.daily_economic_cost for action in faster.actions] == [0.0, 1.0, 3.0]
    with pytest.raises(ValueError):
        run_experiment(reference_spec(), "heldout_many_initial_infections", 42)


def _short_training() -> TrainingConfig:
    return TrainingConfig(
        episodes=1,
        learning_rate=0.10,
        discount_factor=0.99,
        initial_epsilon=0.0,
        minimum_epsilon=0.0,
        epsilon_decay=1.0,
        seed=1,
    )


def _row(config_id: str, seed: int, scenario: str, reward: float) -> dict[str, object]:
    return {
        "config_id": config_id,
        "stage": "ofat",
        "learning_rate": 0.10,
        "discount_factor": 0.99,
        "epsilon_decay": 0.998,
        "episodes": 3000,
        "seed": seed,
        "scenario": scenario,
        "greedy_reward": reward,
        "peak_active_infections": 1.0,
        "peak_hospital_demand": 1.0,
        "days_exceeding_capacity": 1,
        "total_hospital_overflow": 1.0,
        "total_economic_cost": 1.0,
        "state_coverage": 0.1,
        "state_action_coverage": 0.1,
        "unseen_state_encounters": 0,
        "training_seconds": 0.1,
    }


def _reference_row(reward: float, learning_rate: float = 0.10, discount_factor: float = 0.99) -> dict[str, object]:
    row = _row("temporary", seed=42, scenario="default", reward=reward)
    row["learning_rate"] = learning_rate
    row["discount_factor"] = discount_factor
    row["config_id"] = (
        f"lr={learning_rate:.2f}|discount={discount_factor:.2f}|decay=0.998|episodes=3000"
    )
    return row
