"""Synthetic configuration for the lockdown SIR simulation.

Population size, hospital capacity, and the hospitalization rate are fixed
project requirements. The infection rates (beta), recovery rate (gamma),
economic costs, initial number of infections, and simulation duration are
provisional synthetic assumptions chosen so the course project can run. They
are not empirically validated epidemiological or economic estimates, and they
must not be read as policy advice.
"""

import math
from dataclasses import dataclass
from pathlib import Path


# Discrete action ids. Future Q-learning code can use these same integers.
NO_LOCKDOWN = 0
PARTIAL_LOCKDOWN = 1
STRICT_LOCKDOWN = 2

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"


@dataclass(frozen=True)
class LockdownAction:
    """One discrete lockdown action and the synthetic effects it applies for one day.

    Attributes:
        action_id: Integer action used by the simulator and, later, by Q-learning.
        name: Short readable name stored in result tables.
        beta: Synthetic daily transmission coefficient used in the discrete SIR update.
        daily_economic_cost: Synthetic economic cost charged on each day the action is used.
    """

    action_id: int
    name: str
    beta: float
    daily_economic_cost: float


# Provisional synthetic transmission rates and costs, not measured parameters.
DEFAULT_ACTIONS: tuple[LockdownAction, ...] = (
    LockdownAction(NO_LOCKDOWN, "no_lockdown", beta=0.30, daily_economic_cost=0.0),
    LockdownAction(PARTIAL_LOCKDOWN, "partial_lockdown", beta=0.18, daily_economic_cost=1.0),
    LockdownAction(STRICT_LOCKDOWN, "strict_lockdown", beta=0.08, daily_economic_cost=3.0),
)


def _format_action_ids(actions: tuple[LockdownAction, ...]) -> str:
    return ", ".join(f"{item.action_id} ({item.name})" for item in actions)


def _require_finite_number(name: str, value: object) -> float:
    """Reject booleans, non-numbers, NaN, and infinities."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    return float(value)


def _require_positive_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a finite positive integer, got {value!r}.")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive integer, got {value!r}.")


def _require_non_negative_number(name: str, value: object) -> None:
    number = _require_finite_number(name, value)
    if number < 0:
        raise ValueError(
            f"{name} must be a finite number greater than or equal to 0, got {value!r}."
        )


def _require_unit_interval(name: str, value: object) -> None:
    number = _require_finite_number(name, value)
    if not 0 <= number <= 1:
        raise ValueError(f"{name} must be a finite number from 0 to 1, got {value!r}.")


def _validate_actions(actions: tuple[LockdownAction, ...]) -> None:
    if not isinstance(actions, tuple) or len(actions) == 0:
        raise ValueError("actions must be a non-empty tuple of LockdownAction values.")

    seen_ids: set[int] = set()
    seen_names: set[str] = set()
    for action in actions:
        if not isinstance(action, LockdownAction):
            raise ValueError(f"Each action must be a LockdownAction, got {action!r}.")
        if isinstance(action.action_id, bool) or not isinstance(action.action_id, int):
            raise ValueError(f"action_id must be an integer, got {action.action_id!r}.")
        if not isinstance(action.name, str) or not action.name.strip():
            raise ValueError(f"Action name must be a non-empty string, got {action.name!r}.")
        _require_non_negative_number(f"beta for {action.name}", action.beta)
        _require_non_negative_number(
            f"daily_economic_cost for {action.name}",
            action.daily_economic_cost,
        )
        if action.action_id in seen_ids:
            raise ValueError(f"Duplicate action id {action.action_id}.")
        if action.name in seen_names:
            raise ValueError(f"Duplicate action name {action.name!r}.")
        seen_ids.add(action.action_id)
        seen_names.add(action.name)


@dataclass(frozen=True)
class SimulationConfig:
    """Parameters of one SIR lockdown simulation.

    Attributes:
        population: Total number of people, N. Confirmed project requirement.
        initial_infected: Infected people at day zero. Provisional synthetic value.
        initial_recovered: Recovered people at day zero. Provisional synthetic value.
        hospital_capacity: Number of hospital beds. Confirmed project requirement.
        hospitalization_rate: Share of active infections that need a bed.
            Confirmed project requirement (5%).
        gamma: Synthetic daily recovery fraction in the closed interval from 0 to 1.
            Provisional, not an empirical estimate.
        duration_days: Number of days to simulate after day zero. Provisional.
        actions: Allowed lockdown actions. Betas and costs are provisional.
    """

    population: int = 10_000
    initial_infected: float = 10.0
    initial_recovered: float = 0.0
    hospital_capacity: float = 50.0
    hospitalization_rate: float = 0.05
    gamma: float = 0.10
    duration_days: int = 180
    actions: tuple[LockdownAction, ...] = DEFAULT_ACTIONS

    def __post_init__(self) -> None:
        """Reject configuration values that would make the SIR update meaningless."""
        _require_positive_int("population", self.population)
        _require_non_negative_number("initial_infected", self.initial_infected)
        _require_non_negative_number("initial_recovered", self.initial_recovered)
        if self.initial_infected + self.initial_recovered > self.population:
            raise ValueError(
                "initial_infected + initial_recovered cannot exceed population."
            )

        _require_non_negative_number("hospital_capacity", self.hospital_capacity)
        _require_unit_interval("hospitalization_rate", self.hospitalization_rate)
        _require_unit_interval("gamma", self.gamma)
        _require_positive_int("duration_days", self.duration_days)
        _validate_actions(self.actions)

    @property
    def initial_susceptible(self) -> float:
        """Susceptible people at day zero, so that S + I + R starts equal to N."""
        return float(self.population) - float(self.initial_infected) - float(self.initial_recovered)


DEFAULT_CONFIG = SimulationConfig()


def get_lockdown_action(
    action: int,
    config: SimulationConfig | None = None,
) -> LockdownAction:
    """Return the lockdown action for an integer id.

    Args:
        action: Integer action id such as ``NO_LOCKDOWN``.
        config: Configuration whose action table is searched. Defaults to the
            project configuration.

    Raises:
        ValueError: If ``action`` is not an integer id in the configuration.
    """
    selected = config if config is not None else DEFAULT_CONFIG
    if isinstance(action, bool) or not isinstance(action, int):
        raise ValueError(
            f"Action must be an integer id, got {action!r}. "
            f"Valid ids: {_format_action_ids(selected.actions)}."
        )

    for candidate in selected.actions:
        if candidate.action_id == action:
            return candidate

    raise ValueError(
        f"Unknown action {action}. Valid ids: {_format_action_ids(selected.actions)}."
    )
