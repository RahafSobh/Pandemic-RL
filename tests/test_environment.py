"""Tests for discrete states, rewards, and episode control."""

import pytest

from config import (
    NO_LOCKDOWN,
    PARTIAL_LOCKDOWN,
    STRICT_LOCKDOWN,
    LockdownAction,
    SimulationConfig,
)
from environment import (
    EpidemicEnvironment,
    calculate_reward,
    discretize_fraction,
    discretize_state,
)
from rl_config import (
    DEFAULT_INFECTION_BOUNDARIES,
    DEFAULT_SUSCEPTIBLE_BOUNDARIES,
    RLConfig,
)
from sir_model import SIRModel


ZERO_BETA_ACTIONS = (
    LockdownAction(NO_LOCKDOWN, "no_lockdown", beta=0.0, daily_economic_cost=0.0),
    LockdownAction(PARTIAL_LOCKDOWN, "partial_lockdown", beta=0.0, daily_economic_cost=1.0),
    LockdownAction(STRICT_LOCKDOWN, "strict_lockdown", beta=0.0, daily_economic_cost=3.0),
)


def test_initialization_and_reset_return_the_day_zero_state() -> None:
    environment = EpidemicEnvironment()
    state = environment.reset()

    assert state == (0, 4)
    assert environment.model.day == 0
    assert environment.model.infected == pytest.approx(10.0)
    assert environment.model.susceptible == pytest.approx(9_990.0)
    assert environment.available_actions == (NO_LOCKDOWN, PARTIAL_LOCKDOWN, STRICT_LOCKDOWN)
    assert environment.number_of_states == 30
    assert environment.rl_config.infection_bin_count == 6
    assert environment.rl_config.susceptible_bin_count == 5

    environment.step(STRICT_LOCKDOWN)
    restored = environment.reset()
    assert restored == (0, 4)
    assert environment.model.day == 0
    assert environment.model.infected == pytest.approx(10.0)


def test_discretize_state_uses_infected_and_susceptible_fractions() -> None:
    state = discretize_state(susceptible=9_990.0, infected=10.0, population=10_000.0)
    assert state == (0, 4)
    assert state == discretize_state(9_990.0, 10.0, 10_000.0, RLConfig())


@pytest.mark.parametrize(
    ("fraction", "expected_bin"),
    [
        (0.0, 0),
        (0.009, 0),
        (0.01, 1),
        (0.049, 1),
        (0.05, 2),
        (0.10, 3),
        (0.15, 4),
        (0.249, 4),
        (0.25, 5),
        (1.0, 5),
    ],
)
def test_infection_bin_boundaries_belong_to_the_upper_bin(fraction: float, expected_bin: int) -> None:
    assert discretize_fraction(fraction, DEFAULT_INFECTION_BOUNDARIES) == expected_bin


@pytest.mark.parametrize(
    ("fraction", "expected_bin"),
    [
        (0.0, 0),
        (0.199, 0),
        (0.20, 1),
        (0.40, 2),
        (0.60, 3),
        (0.799, 3),
        (0.80, 4),
        (1.0, 4),
    ],
)
def test_susceptible_bin_boundaries_belong_to_the_upper_bin(
    fraction: float,
    expected_bin: int,
) -> None:
    assert discretize_fraction(fraction, DEFAULT_SUSCEPTIBLE_BOUNDARIES) == expected_bin


def test_discrete_states_stay_inside_the_valid_grid() -> None:
    environment = EpidemicEnvironment()
    environment.reset()
    infection_bins = environment.rl_config.infection_bin_count
    susceptible_bins = environment.rl_config.susceptible_bin_count

    for action in environment.available_actions:
        for _ in range(environment.simulation_config.duration_days):
            state, _, done, _ = environment.step(action)
            infected_bin, susceptible_bin = state
            assert 0 <= infected_bin < infection_bins
            assert 0 <= susceptible_bin < susceptible_bins
        assert done is True
        environment.reset()


@pytest.mark.parametrize(
    ("action", "name", "cost"),
    [
        (NO_LOCKDOWN, "no_lockdown", 0.0),
        (PARTIAL_LOCKDOWN, "partial_lockdown", 1.0),
        (STRICT_LOCKDOWN, "strict_lockdown", 3.0),
    ],
)
def test_all_three_lockdown_actions_are_accepted(action: int, name: str, cost: float) -> None:
    environment = EpidemicEnvironment()
    environment.reset()
    _, reward, done, info = environment.step(action)

    assert info["lockdown_action"] == name
    assert info["daily_economic_cost"] == pytest.approx(cost)
    assert info["day"] == 1
    assert done is False
    assert reward == pytest.approx(-(float(info["hospital_penalty"]) + float(info["economic_penalty"])))


@pytest.mark.parametrize("invalid_action", [-1, 3, 1.5, "no_lockdown", None, True])
def test_invalid_action_is_rejected_without_advancing_time(invalid_action: object) -> None:
    environment = EpidemicEnvironment()
    environment.reset()
    with pytest.raises(ValueError):
        environment.step(invalid_action)  # type: ignore[arg-type]
    assert environment.model.day == 0
    assert environment.current_state() == (0, 4)


def test_hospital_economic_and_combined_penalties_use_post_action_outcomes() -> None:
    simulation = SimulationConfig(
        initial_infected=2_000.0,
        gamma=0.0,
        actions=ZERO_BETA_ACTIONS,
    )
    environment = EpidemicEnvironment(simulation)
    environment.reset()

    _, reward, _, info = environment.step(PARTIAL_LOCKDOWN)

    assert info["infected"] == pytest.approx(2_000.0)
    assert info["hospital_demand"] == pytest.approx(100.0)
    assert info["hospital_overflow"] == pytest.approx(50.0)
    assert info["hospital_penalty"] == pytest.approx(50.0)
    assert info["economic_penalty"] == pytest.approx(1.0)
    assert info["daily_economic_cost"] == pytest.approx(1.0)
    assert reward == pytest.approx(-51.0)
    assert info["reward"] == pytest.approx(reward)
    assert calculate_reward(50.0, 1.0) == pytest.approx((-51.0, 50.0, 1.0))


def test_overflow_penalty_is_zero_when_demand_is_within_capacity() -> None:
    environment = EpidemicEnvironment()
    environment.reset()
    _, reward, _, info = environment.step(NO_LOCKDOWN)

    assert float(info["hospital_demand"]) < environment.simulation_config.hospital_capacity
    assert info["hospital_overflow"] == pytest.approx(0.0)
    assert info["hospital_penalty"] == pytest.approx(0.0)
    assert info["economic_penalty"] == pytest.approx(0.0)
    assert reward == pytest.approx(0.0)


def test_custom_reward_weights_scale_each_penalty() -> None:
    simulation = SimulationConfig(
        initial_infected=2_000.0,
        gamma=0.0,
        actions=ZERO_BETA_ACTIONS,
    )
    rl_config = RLConfig(hospital_overflow_penalty_weight=2.0, economic_cost_penalty_weight=4.0)
    environment = EpidemicEnvironment(simulation, rl_config)
    environment.reset()

    _, reward, _, info = environment.step(STRICT_LOCKDOWN)

    assert info["hospital_penalty"] == pytest.approx(2.0 * 50.0)
    assert info["economic_penalty"] == pytest.approx(4.0 * 3.0)
    assert reward == pytest.approx(-(100.0 + 12.0))


def test_episode_lasts_exactly_the_configured_number_of_days() -> None:
    environment = EpidemicEnvironment(SimulationConfig(duration_days=4))
    environment.reset()
    done = False
    for day in range(1, 5):
        _, _, done, info = environment.step(NO_LOCKDOWN)
        assert info["day"] == day
        assert done is (day == 4)
    assert done is True


def test_default_episode_terminates_after_180_steps() -> None:
    environment = EpidemicEnvironment()
    environment.reset()
    done = False
    steps = 0
    while not done:
        _, _, done, info = environment.step(NO_LOCKDOWN)
        steps += 1
    assert steps == 180
    assert info["day"] == 180
    assert done is True


def test_step_after_termination_is_rejected_until_reset() -> None:
    environment = EpidemicEnvironment(SimulationConfig(duration_days=2))
    environment.reset()
    environment.step(NO_LOCKDOWN)
    _, _, done, info = environment.step(PARTIAL_LOCKDOWN)
    assert done is True
    finished_day = info["day"]
    finished_infected = info["infected"]

    with pytest.raises(RuntimeError):
        environment.step(STRICT_LOCKDOWN)
    assert environment.model.day == finished_day
    assert environment.model.infected == pytest.approx(float(finished_infected))

    restored = environment.reset()
    assert restored == (0, 4)
    assert environment.model.day == 0
    _, _, done_again, next_info = environment.step(STRICT_LOCKDOWN)
    assert done_again is False
    assert next_info["day"] == 1
    assert next_info["lockdown_action"] == "strict_lockdown"


def test_population_is_conserved_across_environment_steps() -> None:
    environment = EpidemicEnvironment()
    environment.reset()
    population = float(environment.simulation_config.population)
    for step_index in range(12):
        _, _, _, info = environment.step(step_index % 3)
        total = float(info["susceptible"]) + float(info["infected"]) + float(info["recovered"])
        assert total == pytest.approx(population, abs=1e-6)


def test_environment_transitions_match_direct_sir_model_transitions() -> None:
    environment = EpidemicEnvironment()
    model = SIRModel()
    environment.reset()
    model.reset()
    actions = (NO_LOCKDOWN, PARTIAL_LOCKDOWN, STRICT_LOCKDOWN, STRICT_LOCKDOWN, NO_LOCKDOWN)

    for action in actions:
        state, reward, _, info = environment.step(action)
        observation = model.step(action)
        for key in ("day", "lockdown_action"):
            assert info[key] == observation[key]
        for key in (
            "susceptible",
            "infected",
            "recovered",
            "hospital_demand",
            "hospital_overflow",
            "daily_economic_cost",
        ):
            assert info[key] == pytest.approx(observation[key])
        assert state == discretize_state(
            float(observation["susceptible"]),
            float(observation["infected"]),
            model.config.population,
        )
        expected_reward, hospital_penalty, economic_penalty = calculate_reward(
            float(observation["hospital_overflow"]),
            float(observation["daily_economic_cost"]),
        )
        assert reward == pytest.approx(expected_reward)
        assert info["hospital_penalty"] == pytest.approx(hospital_penalty)
        assert info["economic_penalty"] == pytest.approx(economic_penalty)


@pytest.mark.parametrize(
    "bad_config",
    [
        {"hospital_overflow_penalty_weight": -0.1},
        {"hospital_overflow_penalty_weight": float("nan")},
        {"hospital_overflow_penalty_weight": float("inf")},
        {"economic_cost_penalty_weight": -1},
        {"economic_cost_penalty_weight": float("nan")},
        {"economic_cost_penalty_weight": float("-inf")},
        {"economic_cost_penalty_weight": True},
        {"infection_boundaries": ()},
        {"infection_boundaries": (0.0, 0.5)},
        {"infection_boundaries": (0.5, 1.0)},
        {"infection_boundaries": (0.2, 0.1)},
        {"infection_boundaries": (0.1, 0.1)},
        {"infection_boundaries": (float("nan"), 0.2)},
        {"infection_boundaries": (float("inf"),)},
        {"infection_boundaries": (0.2, True)},
        {"susceptible_boundaries": (0.8, 0.2)},
        {"susceptible_boundaries": (-0.1, 0.5)},
        {"susceptible_boundaries": (0.2, 0.4, 1.0)},
    ],
)
def test_invalid_rl_configuration_is_rejected(bad_config: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        RLConfig(**bad_config)  # type: ignore[arg-type]


def test_zero_reward_weights_are_accepted() -> None:
    config = RLConfig(hospital_overflow_penalty_weight=0, economic_cost_penalty_weight=0.0)
    assert config.hospital_overflow_penalty_weight == 0
    assert config.number_of_states == 30
