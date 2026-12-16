"""Tests for delayed observations, infection trends, and the preliminary comparison."""

import json

import pandas as pd
import pytest

from config import NO_LOCKDOWN, RESULTS_DIR, STRICT_LOCKDOWN, SimulationConfig
from delayed_config import (
    TREND_DECREASING,
    TREND_INCREASING,
    TREND_STABLE,
    ObservationConfig,
    observation_config_from_metadata,
    trend_bin,
)
from delayed_environment import DelayedObservationEnvironment, assert_delay_q_table_compatible
from delayed_experiments import (
    aggregate_delay_results,
    assert_delay_output_dir,
    evaluate_delayed_policy,
    run_delayed_experiment,
)
from environment import EpidemicEnvironment
from policies import FixedPolicy, PolicyObservation, QLearningPolicy, ThresholdPolicy, observe
from q_learning import QLearningAgent
from rl_config import DEFAULT_RL_CONFIG
from train import train_agent
from training_config import DEFAULT_TRAINING_CONFIG, TrainingConfig


def test_trend_bin_treats_the_threshold_as_stable() -> None:
    assert trend_bin(-0.006, 0.005) == TREND_DECREASING
    assert trend_bin(-0.005, 0.005) == TREND_STABLE
    assert trend_bin(0.0, 0.005) == TREND_STABLE
    assert trend_bin(0.005, 0.005) == TREND_STABLE
    assert trend_bin(0.006, 0.005) == TREND_INCREASING


def test_observation_config_validation() -> None:
    with pytest.raises(ValueError):
        ObservationConfig(delay_days=-1)
    with pytest.raises(ValueError):
        ObservationConfig(delay_days=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ObservationConfig(trend_lookback_days=0)
    with pytest.raises(ValueError):
        ObservationConfig(trend_stability_threshold=0.0)
    with pytest.raises(ValueError):
        observation_config_from_metadata({"observation": {"delay_days": 1}})


def test_zero_delay_matches_the_original_environment() -> None:
    config = SimulationConfig(duration_days=6)
    plain = EpidemicEnvironment(config)
    delayed = DelayedObservationEnvironment(config, observation_config=ObservationConfig(delay_days=0))
    assert delayed.number_of_states == 30
    assert delayed.reset() == plain.reset()
    done = False
    while not done:
        assert delayed.current_state() == plain.current_state()
        assert delayed.current_infection_fraction() == pytest.approx(plain.current_infection_fraction())
        delayed_step = delayed.step(NO_LOCKDOWN)
        plain_step = plain.step(NO_LOCKDOWN)
        assert delayed_step[0] == plain_step[0]
        assert delayed_step[1] == pytest.approx(plain_step[1])
        assert delayed_step[3]["infected"] == pytest.approx(plain_step[3]["infected"])
        done = bool(delayed_step[2])


def test_zero_delay_training_learns_the_same_table() -> None:
    config = SimulationConfig(duration_days=4)
    training = _short_training(seed=7, episodes=2, epsilon=0.3)
    plain = EpidemicEnvironment(config)
    delayed = DelayedObservationEnvironment(config, observation_config=ObservationConfig())
    plain_agent = QLearningAgent(plain.available_actions, training)
    delayed_agent = QLearningAgent(delayed.available_actions, training)
    train_agent(plain, plain_agent, progress=False)
    train_agent(delayed, delayed_agent, progress=False)
    assert plain_agent.q_table == delayed_agent.q_table


def test_observation_uses_only_the_allowed_day_and_not_the_future() -> None:
    delay = 3
    environment = DelayedObservationEnvironment(
        SimulationConfig(duration_days=12),
        observation_config=ObservationConfig(delay_days=delay),
    )
    environment.reset()
    true_fractions: list[float] = []
    observed: list[float] = []
    done = False
    while not done:
        true_fractions.append(environment.model.infected / environment.simulation_config.population)
        observed.append(environment.current_infection_fraction())
        _state, _reward, done, info = environment.step(NO_LOCKDOWN)
        assert info["infected"] == pytest.approx(environment.model.infected)
    for day, fraction in enumerate(observed):
        assert fraction == pytest.approx(true_fractions[max(0, day - delay)])
        if day + 1 < len(true_fractions):
            assert fraction != pytest.approx(true_fractions[day + 1])


def test_hidden_current_infection_is_not_the_delayed_observation() -> None:
    environment = DelayedObservationEnvironment(
        SimulationConfig(duration_days=40),
        observation_config=ObservationConfig(delay_days=7),
    )
    threshold = ThresholdPolicy(0.05, 0.10)
    environment.reset()
    found = False
    done = False
    while not done:
        delayed_fraction = environment.current_infection_fraction()
        true_fraction = environment.model.infected / environment.simulation_config.population
        delayed_action = threshold.select_action(observe(environment))
        true_action = threshold.select_action(PolicyObservation((0, 0), true_fraction))
        if true_fraction >= 0.10 and delayed_fraction < 0.05:
            assert delayed_action == NO_LOCKDOWN
            assert true_action == STRICT_LOCKDOWN
            found = True
            break
        _state, _reward, done, _info = environment.step(NO_LOCKDOWN)
    assert found


def test_early_days_and_short_trend_history_use_day_zero() -> None:
    environment = DelayedObservationEnvironment(
        SimulationConfig(duration_days=8),
        observation_config=ObservationConfig(delay_days=5, use_trend=True, trend_stability_threshold=1e-6),
    )
    environment.reset()
    initial = environment.current_infection_fraction()
    assert environment.current_state()[2] == TREND_STABLE
    for _ in range(4):
        environment.step(NO_LOCKDOWN)
        assert environment.current_infection_fraction() == pytest.approx(initial)
        assert environment.current_state()[2] == TREND_STABLE
        assert environment.model.infected / environment.simulation_config.population != pytest.approx(initial)


def test_trend_uses_the_delayed_lookback_and_three_categories() -> None:
    growing = DelayedObservationEnvironment(
        SimulationConfig(duration_days=8),
        observation_config=ObservationConfig(delay_days=0, use_trend=True, trend_stability_threshold=1e-8),
    )
    growing.reset()
    assert len(growing.current_state()) == 3
    assert growing.number_of_states == 90
    for _ in range(3):
        growing.step(NO_LOCKDOWN)
    assert growing.current_state()[2] == TREND_INCREASING

    declining = DelayedObservationEnvironment(
        SimulationConfig(duration_days=8),
        observation_config=ObservationConfig(delay_days=0, use_trend=True, trend_stability_threshold=1e-8),
    )
    declining.reset()
    for _ in range(3):
        declining.step(STRICT_LOCKDOWN)
    assert declining.current_state()[2] == TREND_DECREASING

    wide = DelayedObservationEnvironment(
        SimulationConfig(duration_days=8),
        observation_config=ObservationConfig(delay_days=0, use_trend=True, trend_stability_threshold=1.0),
    )
    wide.reset()
    for _ in range(3):
        wide.step(NO_LOCKDOWN)
    assert wide.current_state()[2] == TREND_STABLE


def test_reward_uses_the_true_post_action_state() -> None:
    config = SimulationConfig(duration_days=5)
    plain = EpidemicEnvironment(config)
    delayed = DelayedObservationEnvironment(config, observation_config=ObservationConfig(delay_days=4))
    plain.reset()
    delayed.reset()
    done = False
    while not done:
        _plain_state, plain_reward, plain_done, plain_info = plain.step(NO_LOCKDOWN)
        _delayed_state, delayed_reward, done, delayed_info = delayed.step(NO_LOCKDOWN)
        assert delayed_reward == pytest.approx(plain_reward)
        assert delayed_info["hospital_overflow"] == pytest.approx(plain_info["hospital_overflow"])
        assert delayed_info["infected"] == pytest.approx(plain_info["infected"])
        assert delayed.current_infection_fraction() != pytest.approx(plain.current_infection_fraction())
        assert plain_done == done


def test_fixed_policy_is_unchanged_by_delay_and_threshold_is_not() -> None:
    short = SimulationConfig(duration_days=15)
    no_delay = evaluate_delayed_policy(
        DelayedObservationEnvironment(short, observation_config=ObservationConfig(delay_days=0)),
        FixedPolicy(STRICT_LOCKDOWN),
    )
    with_delay = evaluate_delayed_policy(
        DelayedObservationEnvironment(short, observation_config=ObservationConfig(delay_days=7)),
        FixedPolicy(STRICT_LOCKDOWN),
    )
    assert no_delay["total_reward"] == pytest.approx(with_delay["total_reward"])
    assert no_delay["total_hospital_overflow"] == pytest.approx(with_delay["total_hospital_overflow"])
    assert no_delay["lockdown_level_changes"] == 0

    threshold = ThresholdPolicy(0.05, 0.10)
    prompt = evaluate_delayed_policy(
        DelayedObservationEnvironment(SimulationConfig(duration_days=40), observation_config=ObservationConfig(0)),
        threshold,
    )
    late = evaluate_delayed_policy(
        DelayedObservationEnvironment(SimulationConfig(duration_days=40), observation_config=ObservationConfig(7)),
        threshold,
    )
    assert prompt["total_reward"] != pytest.approx(late["total_reward"])


def test_reset_restores_the_day_zero_observation() -> None:
    environment = DelayedObservationEnvironment(
        SimulationConfig(duration_days=5),
        observation_config=ObservationConfig(delay_days=2, use_trend=True),
    )
    environment.reset()
    initial_state = environment.current_state()
    initial_fraction = environment.current_infection_fraction()
    environment.step(NO_LOCKDOWN)
    environment.step(NO_LOCKDOWN)
    environment.reset()
    assert environment.current_state() == initial_state
    assert environment.current_infection_fraction() == pytest.approx(initial_fraction)
    assert environment.model.day == 0


def test_repeated_runs_with_the_same_seed_match() -> None:
    first = _trained_reward(seed=4, delay=2, use_trend=True)
    second = _trained_reward(seed=4, delay=2, use_trend=True)
    assert first == second


def test_incompatible_q_tables_and_metadata_are_rejected() -> None:
    environment = DelayedObservationEnvironment(
        observation_config=ObservationConfig(delay_days=3, use_trend=True),
    )
    agent = QLearningAgent(environment.available_actions, _short_training(1, 1, 0.0))
    agent.q_table[(0, 4)] = {0: 0.0, 1: 0.0, 2: 0.0}
    with pytest.raises(ValueError):
        assert_delay_q_table_compatible(agent, environment, _metadata(ObservationConfig(delay_days=3, use_trend=True)))
    agent.q_table.clear()
    agent.q_table[(0, 4, 3)] = {0: 0.0, 1: 0.0, 2: 0.0}
    with pytest.raises(ValueError):
        assert_delay_q_table_compatible(agent, environment, _metadata(ObservationConfig(delay_days=3, use_trend=True)))
    agent.q_table.clear()
    agent.q_table[(0, 4, TREND_STABLE)] = {0: 0.0, 1: 0.0, 2: 0.0}
    assert_delay_q_table_compatible(agent, environment, _metadata(ObservationConfig(delay_days=3, use_trend=True)))
    with pytest.raises(ValueError):
        assert_delay_q_table_compatible(agent, environment, _metadata(ObservationConfig(delay_days=0, use_trend=True)))
    with pytest.raises(ValueError):
        assert_delay_q_table_compatible(agent, environment, {})


def test_delay_outputs_do_not_replace_earlier_results(tmp_path, monkeypatch) -> None:
    # The Phase 3 table is a local training artifact, so the byte check uses an
    # isolated fixture. The committed threshold file and the real results
    # directory stay protected whether or not that artifact is already present.
    with pytest.raises(ValueError):
        assert_delay_output_dir(RESULTS_DIR)
    with pytest.raises(ValueError):
        assert_delay_output_dir(RESULTS_DIR / "tuning")
    with pytest.raises(ValueError):
        assert_delay_output_dir(RESULTS_DIR / "comparison")
    preserved = tmp_path / "phase3_results"
    (preserved / "comparison").mkdir(parents=True)
    (preserved / "tuning").mkdir()
    q_table = preserved / "q_table.json"
    q_table.write_bytes(b'{"actions": [0, 1, 2], "q_table": []}\n')
    q_before = q_table.read_bytes()
    selected = preserved / "comparison" / "selected_threshold.json"
    real_selected = RESULTS_DIR / "comparison" / "selected_threshold.json"
    selected_before = real_selected.read_bytes()
    selected.write_bytes(selected_before)
    real_q_table = RESULTS_DIR / "q_table.json"
    real_before = real_q_table.read_bytes() if real_q_table.exists() else None
    monkeypatch.setattr("delayed_experiments.RESULTS_DIR", preserved)
    with pytest.raises(ValueError):
        run_delayed_experiment(tmp_path / "heldout", scenarios=("heldout_many_initial_infections",), seeds=(1,), delays=(0,), episodes=1)
    summary = run_delayed_experiment(
        tmp_path / "delayed",
        scenarios=("default",),
        seeds=(1,),
        delays=(0,),
        episodes=1,
    )
    assert summary["experiments"] == 3
    assert q_table.read_bytes() == q_before
    assert selected.read_bytes() == selected_before
    assert real_selected.read_bytes() == selected_before
    if real_before is None:
        assert not real_q_table.exists()
    else:
        assert real_q_table.read_bytes() == real_before
    output_dir = tmp_path / "delayed"
    for name in ("experiment_results.csv", "aggregated_delayed_results.csv", "experiment_metadata.json"):
        assert (output_dir / name).exists()
    metadata = json.loads((output_dir / "experiment_metadata.json").read_text(encoding="utf-8"))
    assert "heldout_many_initial_infections" in metadata["held_out_scenarios_not_used"]
    assert "heldout_many_initial_infections" not in metadata["development_scenarios"]
    assert "not reused under a new delay" in metadata["experiment_scope"]
    assert DEFAULT_TRAINING_CONFIG.episodes == 3000
    assert DEFAULT_RL_CONFIG.hospital_overflow_penalty_weight == pytest.approx(1.0)


def test_recorded_delay_results_match_zero_delay_reference_scores() -> None:
    frame = pd.read_csv(RESULTS_DIR / "delayed_observations" / "aggregated_delayed_results.csv")
    metadata = json.loads(
        (RESULTS_DIR / "delayed_observations" / "experiment_metadata.json").read_text(encoding="utf-8")
    )
    zero_q = frame[(frame["policy_id"] == "q_no_trend") & (frame["delay"] == 0)].iloc[0]
    zero_threshold = frame[(frame["policy_id"] == "threshold") & (frame["delay"] == 0)].iloc[0]
    assert float(zero_q["mean_reward"]) == pytest.approx(-96.74364526320498)
    assert float(zero_q["std_reward_across_seeds"]) == pytest.approx(4.310134159363284)
    assert float(zero_threshold["mean_reward"]) == pytest.approx(-96.12744047575575)
    assert set(int(delay) for delay in frame["delay"]) == {0, 1, 3, 5, 7}
    assert frame.loc[frame["policy_id"] == "q_no_trend", "n_runs"].eq(15).all()
    assert frame.loc[frame["policy_id"] == "threshold", "n_runs"].eq(3).all()
    trend_is_better = []
    for delay in (0, 1, 3, 5, 7):
        trend_reward = float(frame[(frame["policy_id"] == "q_trend") & (frame["delay"] == delay)]["mean_reward"].iloc[0])
        plain_reward = float(frame[(frame["policy_id"] == "q_no_trend") & (frame["delay"] == delay)]["mean_reward"].iloc[0])
        trend_is_better.append(trend_reward > plain_reward)
    assert not all(trend_is_better)
    assert "heldout_many_initial_infections" in metadata["held_out_scenarios_not_used"]
    assert "heldout_many_initial_infections" not in metadata["development_scenarios"]


def test_aggregation_keeps_seed_spread_separate_from_scenarios() -> None:
    frame = pd.DataFrame(
        [
            _row("q_no_trend", delay=0, scenario="s1", seed=1, reward=0),
            _row("q_no_trend", delay=0, scenario="s2", seed=1, reward=0),
            _row("q_no_trend", delay=0, scenario="s1", seed=2, reward=10),
            _row("q_no_trend", delay=0, scenario="s2", seed=2, reward=0),
            _row("threshold", delay=0, scenario="s1", seed=None, reward=4, learned=False),
            _row("threshold", delay=0, scenario="s2", seed=None, reward=6, learned=False),
        ]
    )
    aggregated = aggregate_delay_results(frame).set_index("policy_id")
    assert aggregated.loc["q_no_trend", "mean_reward"] == pytest.approx(2.5)
    assert aggregated.loc["q_no_trend", "std_reward_across_seeds"] == pytest.approx(3.5355339059)
    assert aggregated.loc["threshold", "n_runs"] == 2
    assert aggregated.loc["threshold", "independent_training_seeds"] == 0
    assert pd.isna(aggregated.loc["threshold", "std_reward_across_seeds"])


def _short_training(seed: int, episodes: int, epsilon: float) -> TrainingConfig:
    return TrainingConfig(
        episodes=episodes,
        learning_rate=0.1,
        discount_factor=0.9,
        initial_epsilon=epsilon,
        minimum_epsilon=0.0,
        epsilon_decay=0.5,
        seed=seed,
    )


def _trained_reward(seed: int, delay: int, use_trend: bool) -> float:
    environment = DelayedObservationEnvironment(
        SimulationConfig(duration_days=4),
        observation_config=ObservationConfig(delay_days=delay, use_trend=use_trend),
    )
    agent = QLearningAgent(environment.available_actions, _short_training(seed, 2, 1.0))
    train_agent(environment, agent, progress=False)
    summary = evaluate_delayed_policy(environment, QLearningPolicy(agent, "q_trend", "Q-learning with trend"))
    return float(summary["total_reward"])


def _metadata(config: ObservationConfig) -> dict[str, object]:
    return {"observation": config.to_metadata()}


def _row(policy_id: str, delay: int, scenario: str, seed: int | None, reward: float, learned: bool = True) -> dict:
    return {
        "policy_id": policy_id,
        "policy_name": policy_id,
        "delay": delay,
        "trend_enabled": policy_id == "q_trend",
        "scenario": scenario,
        "seed": seed,
        "seed_variability_applies": learned,
        "total_reward": reward,
        "peak_active_infections": 1.0,
        "peak_hospital_demand": 1.0,
        "days_exceeding_capacity": 1,
        "total_hospital_overflow": 1.0,
        "total_economic_cost": 1.0,
        "lockdown_level_changes": 0,
        "state_coverage": 0.1 if learned else None,
        "state_action_coverage": 0.1 if learned else None,
        "unseen_state_encounters": 0 if learned else None,
    }
