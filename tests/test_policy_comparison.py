"""Tests for fair policy comparison, metrics, and output isolation."""

import json

import pandas as pd
import pytest

from compare_policies import (
    aggregate_policy_results,
    assert_comparison_output_dir,
    evaluate_lockdown_policy,
    load_matching_trained_agent,
    rank_policies,
    run_comparison,
    search_thresholds,
    select_threshold_pair,
    summarize_trajectory,
)
from comparison_config import DEVELOPMENT_SCENARIOS, HELD_OUT_SCENARIOS, tuned_training_config
from config import RESULTS_DIR, SimulationConfig
from environment import EpidemicEnvironment
from evaluate_agent import evaluate_policy
from policies import FixedPolicy, ThresholdPolicy
from q_learning import QLearningAgent
from rl_config import DEFAULT_RL_CONFIG
from train import save_training_outputs, train_agent
from training_config import DEFAULT_TRAINING_CONFIG, TrainingConfig
from tuning_config import DEVELOPMENT_SCENARIOS as TUNING_SCENARIOS
from tuning_config import build_scenario


def test_summary_counts_lockdown_days_and_level_changes() -> None:
    trajectory = pd.DataFrame(
        [
            _day(0, "no_lockdown", infected=10, demand=1, overflow=0, cost=0, reward=0),
            _day(2, "strict_lockdown", infected=20, demand=4, overflow=1, cost=3, reward=-4),
            _day(2, "strict_lockdown", infected=15, demand=3, overflow=0, cost=3, reward=-3),
        ]
    )
    summary = summarize_trajectory(trajectory)
    assert summary["days_no_lockdown"] == 1
    assert summary["days_partial_lockdown"] == 0
    assert summary["days_strict_lockdown"] == 2
    assert summary["lockdown_level_changes"] == 1
    assert summary["total_reward"] == pytest.approx(-7)
    assert summary["total_economic_cost"] == pytest.approx(6)
    assert summary["total_hospital_overflow"] == pytest.approx(1)
    assert summary["days_exceeding_capacity"] == 1
    assert summary["peak_active_infections"] == pytest.approx(20)
    assert summary["peak_hospital_demand"] == pytest.approx(4)


def test_episode_metrics_match_the_existing_greedy_evaluation() -> None:
    environment = EpidemicEnvironment(SimulationConfig(duration_days=4))
    config = _short_training(seed=5)
    agent = QLearningAgent(environment.available_actions, config)
    train_agent(environment, agent, progress=False)
    from policies import QLearningPolicy

    _trajectory, summary = evaluate_lockdown_policy(
        environment,
        QLearningPolicy(agent, "q_learning_original", "Original Q-learning"),
    )
    _q_trajectory, q_summary = evaluate_policy(environment, agent)
    for key in (
        "peak_active_infections",
        "peak_hospital_demand",
        "days_exceeding_capacity",
        "total_hospital_overflow",
        "total_economic_cost",
        "total_reward",
    ):
        assert summary[key] == pytest.approx(q_summary[key])
    assert (
        summary["days_no_lockdown"]
        + summary["days_partial_lockdown"]
        + summary["days_strict_lockdown"]
    ) == 4


def test_development_scenarios_match_tuning_and_held_out_scenarios_are_rejected(tmp_path) -> None:
    assert DEVELOPMENT_SCENARIOS == TUNING_SCENARIOS
    assert set(DEVELOPMENT_SCENARIOS).isdisjoint(HELD_OUT_SCENARIOS)
    more = build_scenario("more_initial_infections")
    faster = build_scenario("faster_transmission")
    assert more.initial_infected == pytest.approx(40.0)
    assert [action.beta for action in faster.actions] == pytest.approx([0.36, 0.22, 0.10])
    assert [action.daily_economic_cost for action in faster.actions] == [0.0, 1.0, 3.0]
    environment = EpidemicEnvironment(more)
    assert environment.rl_config == DEFAULT_RL_CONFIG
    with pytest.raises(ValueError):
        run_comparison(tmp_path / "heldout", scenarios=("heldout_many_initial_infections",), seeds=(1,))


def test_same_seed_reproduces_the_greedy_result() -> None:
    first = _trained_reward(seed=9)
    second = _trained_reward(seed=9)
    assert first == second


def test_threshold_selection_uses_mean_reward_and_keeps_a_tied_reference() -> None:
    summary = pd.DataFrame(
        [
            _candidate("weak", 0.05, 0.10, True, -50),
            _candidate("strong", 0.03, 0.07, False, -5),
        ]
    )
    selected = select_threshold_pair(summary)
    assert selected["policy_id"] == "strong"
    tied = pd.DataFrame(
        [
            _candidate("other", 0.025, 0.05, False, -5),
            _candidate("reference", 0.05, 0.10, True, -5),
        ]
    )
    assert select_threshold_pair(tied)["policy_id"] == "reference"


def test_deterministic_baselines_are_not_repeated_for_every_seed(tmp_path, monkeypatch) -> None:
    calls: list[str] = []
    original = evaluate_lockdown_policy

    def record(environment, policy):
        calls.append(policy.policy_id)
        return original(environment, policy)

    monkeypatch.setattr("compare_policies.evaluate_lockdown_policy", record)
    run_comparison(
        tmp_path / "once",
        scenarios=("default",),
        seeds=(1, 2),
        original_config_for_seed=_short_training,
        tuned_config_for_seed=_short_training,
    )
    assert calls.count("fixed_no_lockdown") == 1
    assert calls.count("fixed_partial_lockdown") == 1
    assert calls.count("fixed_strict_lockdown") == 1
    assert calls.count("q_learning_original") == 2
    assert calls.count("q_learning_tuned") == 2
    threshold_calls = [policy_id for policy_id in calls if policy_id.startswith("threshold|")]
    assert len(threshold_calls) == len(set(threshold_calls)) + 1


def test_saved_q_table_is_reused_only_for_the_same_configuration(tmp_path) -> None:
    environment = EpidemicEnvironment()
    config = _short_training(seed=4)
    agent = QLearningAgent(environment.available_actions, config)
    history = train_agent(environment, agent, progress=False)
    paths = save_training_outputs(environment, agent, history, tmp_path)
    loaded = load_matching_trained_agent(
        "default",
        config,
        metadata_path=paths["metadata"],
        q_table_path=paths["q_table"],
    )
    assert loaded is not None
    assert load_matching_trained_agent(
        "default",
        _short_training(seed=5),
        metadata_path=paths["metadata"],
        q_table_path=paths["q_table"],
    ) is None
    assert load_matching_trained_agent(
        "faster_transmission",
        config,
        metadata_path=paths["metadata"],
        q_table_path=paths["q_table"],
    ) is None


def test_comparison_outputs_stay_outside_earlier_results(tmp_path, monkeypatch) -> None:
    # The Phase 3 table is a local training artifact, so the byte check uses an
    # isolated fixture. The committed tuning file and the real results directory
    # stay protected whether or not that artifact is already present.
    with pytest.raises(ValueError):
        assert_comparison_output_dir(RESULTS_DIR)
    with pytest.raises(ValueError):
        assert_comparison_output_dir(RESULTS_DIR / "tuning")
    preserved = tmp_path / "phase3_results"
    (preserved / "tuning").mkdir(parents=True)
    q_table = preserved / "q_table.json"
    q_table.write_bytes(b'{"actions": [0, 1, 2], "q_table": []}\n')
    q_before = q_table.read_bytes()
    selected = RESULTS_DIR / "tuning" / "selected_configuration.json"
    selected_before = selected.read_bytes()
    real_q_table = RESULTS_DIR / "q_table.json"
    real_before = real_q_table.read_bytes() if real_q_table.exists() else None
    monkeypatch.setattr("compare_policies.RESULTS_DIR", preserved)
    monkeypatch.setattr("compare_policies.PHASE3_Q_TABLE", q_table)
    monkeypatch.setattr("compare_policies.PHASE3_METADATA", preserved / "training_metadata.json")
    summary = run_comparison(
        tmp_path / "comparison",
        scenarios=("default",),
        seeds=(3,),
        original_config_for_seed=_short_training,
        tuned_config_for_seed=_short_training,
    )
    assert q_table.read_bytes() == q_before
    assert selected.read_bytes() == selected_before
    if real_before is None:
        assert not real_q_table.exists()
    else:
        assert real_q_table.read_bytes() == real_before
    assert summary["experiments"] == 6
    output_dir = tmp_path / "comparison"
    for name in ("comparison_results.csv", "aggregated_comparison.csv", "selected_threshold.json", "comparison_metadata.json"):
        assert (output_dir / name).exists()
    ranking = pd.read_csv(output_dir / "aggregated_comparison.csv")
    fixed = ranking.loc[ranking["policy_id"] == "fixed_no_lockdown"].iloc[0]
    learned = ranking.loc[ranking["policy_id"] == "q_learning_original"].iloc[0]
    assert fixed["n_runs"] == 1
    assert bool(fixed["seed_variability_applies"]) is False
    assert learned["n_runs"] == 1
    assert bool(learned["seed_variability_applies"]) is True
    metadata = json.loads((output_dir / "comparison_metadata.json").read_text(encoding="utf-8"))
    assert set(metadata["held_out_scenarios_not_used"]) == set(HELD_OUT_SCENARIOS)
    assert set(metadata["development_scenarios"]).isdisjoint(HELD_OUT_SCENARIOS)
    assert DEFAULT_TRAINING_CONFIG.episodes == 3000
    assert DEFAULT_TRAINING_CONFIG.learning_rate == pytest.approx(0.10)
    tuned = tuned_training_config(42)
    assert tuned.episodes == 1500
    assert tuned.learning_rate == pytest.approx(0.05)
    assert tuned.discount_factor == pytest.approx(0.90)
    assert tuned.seed == 42
    assert selected.read_bytes() == selected_before


def test_threshold_search_is_reproducible_and_reports_every_candidate() -> None:
    _detail, first = search_thresholds(("default",))
    _detail_again, second = search_thresholds(("default",))
    assert list(first["policy_id"]) == list(second["policy_id"])
    assert list(first["mean_reward"]) == pytest.approx(list(second["mean_reward"]))
    assert len(first) == 5
    selected = select_threshold_pair(first)
    assert selected["mean_reward"] == pytest.approx(first["mean_reward"].max())


def test_recorded_comparison_artifacts_agree() -> None:
    ranking = pd.read_csv(RESULTS_DIR / "comparison" / "aggregated_comparison.csv")
    rewards = [float(value) for value in ranking["mean_reward"]]
    assert rewards == sorted(rewards, reverse=True)
    selected = json.loads((RESULTS_DIR / "comparison" / "selected_threshold.json").read_text(encoding="utf-8"))
    metadata = json.loads((RESULTS_DIR / "comparison" / "comparison_metadata.json").read_text(encoding="utf-8"))
    assert selected["policy_id"] == ranking.iloc[0]["policy_id"]
    assert selected["mean_reward"] == max(candidate["mean_reward"] for candidate in selected["candidates"])
    assert ranking.loc[ranking["family"] == "fixed", "n_runs"].eq(3).all()
    assert ranking.loc[ranking["family"] == "q_learning", "n_runs"].eq(15).all()
    assert ranking.loc[ranking["family"] == "q_learning", "independent_training_seeds"].eq(5).all()
    assert set(metadata["held_out_scenarios_not_used"]).isdisjoint(metadata["development_scenarios"])
    tuned = ranking.loc[ranking["policy_id"] == "q_learning_tuned"].iloc[0]
    original = ranking.loc[ranking["policy_id"] == "q_learning_original"].iloc[0]
    assert float(tuned["mean_reward"]) == pytest.approx(-96.74364526320498)
    assert float(original["mean_reward"]) == pytest.approx(-125.81379010179253)


def test_ranking_does_not_use_overflow_to_overrule_reward() -> None:
    frame = pd.DataFrame(
        [
            _policy_row("costly", reward=-1, overflow=100, scenario="default"),
            _policy_row("costly", reward=-1, overflow=100, scenario="other"),
            _policy_row("cheaper_worse_reward", reward=-20, overflow=0, scenario="default"),
            _policy_row("cheaper_worse_reward", reward=-20, overflow=0, scenario="other"),
        ]
    )
    ranking = rank_policies(aggregate_policy_results(frame))
    assert list(ranking["policy_id"]) == ["costly", "cheaper_worse_reward"]


def _short_training(seed: int) -> TrainingConfig:
    return TrainingConfig(
        episodes=1,
        learning_rate=0.10,
        discount_factor=0.99,
        initial_epsilon=0.0,
        minimum_epsilon=0.0,
        epsilon_decay=1.0,
        seed=seed,
    )


def _trained_reward(seed: int) -> float:
    environment = EpidemicEnvironment(SimulationConfig(duration_days=3))
    config = TrainingConfig(
        episodes=2,
        learning_rate=0.2,
        discount_factor=0.9,
        initial_epsilon=1.0,
        minimum_epsilon=0.0,
        epsilon_decay=0.5,
        seed=seed,
    )
    agent = QLearningAgent(environment.available_actions, config)
    train_agent(environment, agent, progress=False)
    from policies import QLearningPolicy

    _trajectory, summary = evaluate_lockdown_policy(
        environment,
        QLearningPolicy(agent, "q_learning_original", "Original Q-learning"),
    )
    return float(summary["total_reward"])


def _day(action: int, name: str, infected: float, demand: float, overflow: float, cost: float, reward: float) -> dict:
    return {
        "action": action,
        "lockdown_action": name,
        "infected": infected,
        "hospital_demand": demand,
        "hospital_overflow": overflow,
        "daily_economic_cost": cost,
        "reward": reward,
    }


def _candidate(policy_id: str, lower: float, upper: float, is_reference: bool, reward: float) -> dict:
    return {
        "policy_id": policy_id,
        "lower": lower,
        "upper": upper,
        "is_reference": is_reference,
        "mean_reward": reward,
    }


def _policy_row(policy_id: str, reward: float, overflow: float, scenario: str) -> dict:
    return {
        "policy_id": policy_id,
        "policy_name": policy_id,
        "family": "fixed",
        "scenario": scenario,
        "seed": None,
        "seed_variability_applies": False,
        "total_reward": reward,
        "peak_active_infections": 1.0,
        "peak_hospital_demand": 1.0,
        "days_exceeding_capacity": 1,
        "total_hospital_overflow": overflow,
        "total_economic_cost": 1.0,
        "days_no_lockdown": 1,
        "days_partial_lockdown": 0,
        "days_strict_lockdown": 0,
        "lockdown_level_changes": 0,
    }
