"""Tests for fixed, threshold, and greedy Q-learning policies."""

import pytest

from config import NO_LOCKDOWN, PARTIAL_LOCKDOWN, STRICT_LOCKDOWN, SimulationConfig
from environment import EpidemicEnvironment
from compare_policies import evaluate_lockdown_policy
from policies import FixedPolicy, PolicyObservation, QLearningPolicy, ThresholdPolicy
from q_learning import QLearningAgent
from training_config import TrainingConfig


def test_fixed_policy_repeats_its_action() -> None:
    policy = FixedPolicy(NO_LOCKDOWN)
    low = PolicyObservation((5, 4), 0.99)
    high_state = PolicyObservation((0, 0), 0.0)
    assert policy.select_action(low) == NO_LOCKDOWN
    assert policy.select_action(high_state) == NO_LOCKDOWN
    assert policy.policy_id == "fixed_no_lockdown"
    assert FixedPolicy(PARTIAL_LOCKDOWN).select_action(low) == PARTIAL_LOCKDOWN
    assert FixedPolicy(STRICT_LOCKDOWN).select_action(low) == STRICT_LOCKDOWN


def test_fixed_policy_rejects_an_unknown_action() -> None:
    with pytest.raises(ValueError):
        FixedPolicy(9)


def test_threshold_boundaries_follow_the_stated_intervals() -> None:
    policy = ThresholdPolicy(0.05, 0.10)
    assert policy.select_action(_fraction(0.049999)) == NO_LOCKDOWN
    assert policy.select_action(_fraction(0.05)) == PARTIAL_LOCKDOWN
    assert policy.select_action(_fraction(0.099999)) == PARTIAL_LOCKDOWN
    assert policy.select_action(_fraction(0.10)) == STRICT_LOCKDOWN
    assert policy.select_action(_fraction(0.20)) == STRICT_LOCKDOWN

    tighter = ThresholdPolicy(0.025, 0.05)
    assert tighter.select_action(_fraction(0.025)) == PARTIAL_LOCKDOWN
    assert tighter.select_action(_fraction(0.05)) == STRICT_LOCKDOWN


def test_threshold_validation_rejects_unordered_or_non_finite_values() -> None:
    for lower, upper in ((0.10, 0.05), (0.05, 0.05), (-0.01, 0.10), (0.05, 1.5), (float("nan"), 0.10)):
        with pytest.raises(ValueError):
            ThresholdPolicy(lower, upper)


def test_threshold_uses_the_infection_fraction_and_ignores_the_discrete_state() -> None:
    policy = ThresholdPolicy(0.05, 0.10)
    low_fraction = PolicyObservation((5, 0), 0.04)
    high_fraction = PolicyObservation((0, 4), 0.12)
    assert policy.select_action(low_fraction) == NO_LOCKDOWN
    assert policy.select_action(high_fraction) == STRICT_LOCKDOWN


def test_policies_reject_the_environment_object() -> None:
    environment = EpidemicEnvironment()
    policy = ThresholdPolicy(0.05, 0.10)
    with pytest.raises(TypeError):
        policy.select_action(environment)  # type: ignore[arg-type]


def test_q_learning_policy_is_greedy_and_does_not_change_the_table() -> None:
    environment = EpidemicEnvironment(SimulationConfig(duration_days=2))
    agent = QLearningAgent(
        environment.available_actions,
        TrainingConfig(
            episodes=1,
            learning_rate=0.1,
            discount_factor=0.99,
            initial_epsilon=1.0,
            minimum_epsilon=1.0,
            epsilon_decay=1.0,
            seed=1,
        ),
    )
    agent.q_table[(0, 4)] = {0: 0.0, 1: 3.0, 2: 1.0}
    before = {state: dict(values) for state, values in agent.q_table.items()}
    policy = QLearningPolicy(agent, "q_learning_original", "Original Q-learning")
    first = policy.select_action(PolicyObservation((0, 4), 0.0))
    second = policy.select_action(PolicyObservation((0, 4), 0.99))
    assert first == PARTIAL_LOCKDOWN
    assert second == PARTIAL_LOCKDOWN
    assert agent.q_table == before


def test_evaluation_uses_the_infection_fraction_from_before_the_step() -> None:
    environment = EpidemicEnvironment()
    trajectory, summary = evaluate_lockdown_policy(environment, FixedPolicy(NO_LOCKDOWN))
    assert trajectory.iloc[0]["infection_fraction_at_decision"] == pytest.approx(0.001)
    assert trajectory.iloc[0]["infected"] / 10_000 != pytest.approx(0.001)
    assert summary["days_no_lockdown"] == 180
    assert summary["total_economic_cost"] == pytest.approx(0.0)
    assert summary["lockdown_level_changes"] == 0
    assert summary["peak_active_infections"] == pytest.approx(3127.3145113677665)
    assert summary["peak_hospital_demand"] == pytest.approx(156.36572556838834)
    assert summary["days_exceeding_capacity"] == 35


def _fraction(value: float) -> PolicyObservation:
    return PolicyObservation((0, 0), value)
