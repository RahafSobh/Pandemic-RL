"""Tests for the discrete SIR update, hospital metrics, and constant-policy run."""

from dataclasses import replace

import pytest

from config import (
    NO_LOCKDOWN,
    PARTIAL_LOCKDOWN,
    STRICT_LOCKDOWN,
    LockdownAction,
    SimulationConfig,
)
from simulation import run_constant_policy, summarize_run
from sir_model import SIRModel


def test_population_is_conserved_for_every_lockdown_action() -> None:
    model = SIRModel()
    population = float(model.config.population)

    for action in (NO_LOCKDOWN, PARTIAL_LOCKDOWN, STRICT_LOCKDOWN):
        model.reset()
        for _ in range(model.config.duration_days):
            stats = model.step(action)
            total = float(stats["susceptible"]) + float(stats["infected"]) + float(stats["recovered"])
            assert total == pytest.approx(population, abs=1e-6)


def test_compartments_stay_non_negative() -> None:
    model = SIRModel()
    for action in (NO_LOCKDOWN, PARTIAL_LOCKDOWN, STRICT_LOCKDOWN):
        model.reset()
        for _ in range(model.config.duration_days):
            stats = model.step(action)
            assert float(stats["susceptible"]) >= 0.0
            assert float(stats["infected"]) >= 0.0
            assert float(stats["recovered"]) >= 0.0


def test_compartments_stay_non_negative_when_infection_flow_would_overshoot() -> None:
    extreme = (LockdownAction(0, "extreme", beta=2_000.0, daily_economic_cost=0.0),)
    model = SIRModel(SimulationConfig(actions=extreme, gamma=1.0))
    starting_susceptible = model.susceptible

    stats = model.step(0)

    assert stats["new_infections"] == pytest.approx(starting_susceptible)
    assert float(stats["susceptible"]) == pytest.approx(0.0)
    assert float(stats["infected"]) >= 0.0
    assert float(stats["recovered"]) >= 0.0
    total = float(stats["susceptible"]) + float(stats["infected"]) + float(stats["recovered"])
    assert total == pytest.approx(model.config.population)


def test_initialization_and_reset_restore_day_zero() -> None:
    model = SIRModel()
    initial = model.snapshot()

    assert model.day == 0
    assert initial["susceptible"] == pytest.approx(9_990.0)
    assert initial["infected"] == pytest.approx(10.0)
    assert initial["recovered"] == pytest.approx(0.0)
    assert initial["daily_economic_cost"] == 0.0
    assert initial["lockdown_action"] == "none"

    model.step(NO_LOCKDOWN)
    model.step(STRICT_LOCKDOWN)
    restored = model.reset()

    assert model.day == 0
    assert restored["susceptible"] == pytest.approx(initial["susceptible"])
    assert restored["infected"] == pytest.approx(initial["infected"])
    assert restored["recovered"] == pytest.approx(initial["recovered"])
    assert restored["day"] == 0


def test_hospital_demand_is_five_percent_of_active_infections() -> None:
    model = SIRModel()
    initial = model.snapshot()
    assert initial["hospital_demand"] == pytest.approx(0.05 * float(initial["infected"]))

    stats = model.step(NO_LOCKDOWN)
    assert stats["hospital_demand"] == pytest.approx(0.05 * float(stats["infected"]))


def test_hospital_overflow_is_demand_above_capacity() -> None:
    below_capacity = SIRModel()
    quiet = below_capacity.snapshot()
    assert float(quiet["hospital_demand"]) < below_capacity.config.hospital_capacity
    assert quiet["hospital_overflow"] == 0.0

    crowded = SIRModel(SimulationConfig(initial_infected=2_000.0))
    snapshot = crowded.snapshot()
    assert snapshot["hospital_demand"] == pytest.approx(100.0)
    assert snapshot["hospital_overflow"] == pytest.approx(50.0)

    after_step = crowded.step(NO_LOCKDOWN)
    expected_overflow = max(
        0.0,
        float(after_step["hospital_demand"]) - crowded.config.hospital_capacity,
    )
    assert after_step["hospital_overflow"] == pytest.approx(expected_overflow)


@pytest.mark.parametrize(
    ("action", "beta", "cost"),
    [
        (NO_LOCKDOWN, 0.30, 0.0),
        (PARTIAL_LOCKDOWN, 0.18, 1.0),
        (STRICT_LOCKDOWN, 0.08, 3.0),
    ],
)
def test_each_lockdown_action_uses_its_configured_infection_rate(
    action: int,
    beta: float,
    cost: float,
) -> None:
    model = SIRModel()
    stats = model.step(action)

    susceptible = model.config.initial_susceptible
    infected = float(model.config.initial_infected)
    expected_infections = beta * susceptible * infected / model.config.population

    assert stats["beta"] == pytest.approx(beta)
    assert stats["daily_economic_cost"] == pytest.approx(cost)
    assert stats["new_infections"] == pytest.approx(expected_infections)
    assert stats["lockdown_action"] == model.config.actions[action].name


@pytest.mark.parametrize("invalid_action", [-1, 3, 1.5, "no_lockdown", None, True])
def test_invalid_action_is_rejected(invalid_action: object) -> None:
    model = SIRModel()
    with pytest.raises(ValueError):
        model.step(invalid_action)  # type: ignore[arg-type]


def test_no_new_infections_when_nobody_is_infected() -> None:
    model = SIRModel(SimulationConfig(initial_infected=0.0, initial_recovered=0.0))
    stats = model.step(NO_LOCKDOWN)

    assert stats["new_infections"] == 0.0
    assert stats["infected"] == 0.0
    assert stats["susceptible"] == pytest.approx(model.config.population)
    assert stats["recovered"] == 0.0


@pytest.mark.parametrize(
    "bad_config",
    [
        {"population": 0},
        {"population": -10},
        {"population": True},
        {"initial_infected": -1},
        {"initial_infected": 9_000, "initial_recovered": 2_000},
        {"hospital_capacity": -1},
        {"hospitalization_rate": 1.5},
        {"hospitalization_rate": -0.1},
        {"gamma": -0.2},
        {"duration_days": 0},
        {"actions": ()},
    ],
)
def test_invalid_configuration_is_rejected(bad_config: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SimulationConfig(**bad_config)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_config",
    [
        {"population": float("nan")},
        {"population": float("inf")},
        {"initial_infected": float("nan")},
        {"initial_infected": float("inf")},
        {"initial_infected": float("-inf")},
        {"initial_recovered": float("nan")},
        {"initial_recovered": float("inf")},
        {"hospital_capacity": float("nan")},
        {"hospital_capacity": float("inf")},
        {"hospitalization_rate": float("nan")},
        {"hospitalization_rate": float("inf")},
        {"gamma": float("nan")},
        {"gamma": float("inf")},
        {"duration_days": float("nan")},
        {"duration_days": float("-inf")},
        {
            "actions": (
                LockdownAction(0, "nan_beta", beta=float("nan"), daily_economic_cost=0.0),
            )
        },
        {
            "actions": (
                LockdownAction(0, "inf_beta", beta=float("inf"), daily_economic_cost=0.0),
            )
        },
        {
            "actions": (
                LockdownAction(0, "nan_cost", beta=0.2, daily_economic_cost=float("nan")),
            )
        },
        {
            "actions": (
                LockdownAction(0, "inf_cost", beta=0.2, daily_economic_cost=float("inf")),
            )
        },
    ],
)
def test_non_finite_configuration_is_rejected(bad_config: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SimulationConfig(**bad_config)  # type: ignore[arg-type]


@pytest.mark.parametrize("gamma", [1.01, 5.0, float("nan"), float("inf")])
def test_gamma_outside_unit_interval_is_rejected(gamma: float) -> None:
    with pytest.raises(ValueError):
        SimulationConfig(gamma=gamma)


def test_gamma_boundaries_are_accepted() -> None:
    assert SimulationConfig(gamma=0.0).gamma == 0.0
    assert SimulationConfig(gamma=1.0).gamma == 1.0


def test_constant_policy_records_day_zero_without_economic_cost(tmp_path) -> None:
    frame = run_constant_policy(STRICT_LOCKDOWN, output_csv=tmp_path / "strict.csv")

    assert list(frame.columns) == [
        "day",
        "susceptible",
        "infected",
        "recovered",
        "hospital_demand",
        "hospital_overflow",
        "lockdown_action",
        "daily_economic_cost",
    ]
    assert len(frame) == 181
    assert int(frame.loc[0, "day"]) == 0
    assert float(frame.loc[0, "daily_economic_cost"]) == 0.0
    assert frame.loc[0, "lockdown_action"] == "none"
    assert set(frame.loc[frame["day"] > 0, "lockdown_action"]) == {"strict_lockdown"}
    assert (tmp_path / "strict.csv").exists()

    summary = summarize_run(frame)
    assert summary["total_economic_cost"] == pytest.approx(180 * 3.0)


def test_custom_initial_population_is_restored_by_reset() -> None:
    config = replace(SimulationConfig(), initial_infected=25.0, initial_recovered=5.0)
    model = SIRModel(config)
    model.step(PARTIAL_LOCKDOWN)
    model.reset()

    assert model.susceptible == pytest.approx(9_970.0)
    assert model.infected == pytest.approx(25.0)
    assert model.recovered == pytest.approx(5.0)
