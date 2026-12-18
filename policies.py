"""Lockdown policies that choose an action from the current observation.

A policy sees the discrete state used by Q-learning and the current infection
fraction I / N. It does not see hospital overflow, the reward, a future
compartment, or the next day's outcome. Those quantities are produced by the
environment only after the action is applied.

Fixed and threshold policies are deterministic. The Q-learning wrapper calls
the greedy action, so evaluation does not explore and does not change the table.
"""

import math
from dataclasses import dataclass

from config import NO_LOCKDOWN, PARTIAL_LOCKDOWN, STRICT_LOCKDOWN, get_lockdown_action
from environment import EpidemicEnvironment
from q_learning import QLearningAgent


@dataclass(frozen=True)
class PolicyObservation:
    """Information a policy may use when choosing the current day's action.

    ``infection_fraction`` and ``discrete_state`` are whatever the environment
    exposes at decision time. A delayed environment exposes the delayed values,
    not the hidden current compartments.
    """

    discrete_state: tuple[int, ...]
    infection_fraction: float


def observe(environment: EpidemicEnvironment) -> PolicyObservation:
    """Read the current public observation without advancing the epidemic."""
    return PolicyObservation(
        discrete_state=environment.current_state(),
        infection_fraction=environment.current_infection_fraction(),
    )


class FixedPolicy:
    """Apply one lockdown on every day."""

    def __init__(self, action: int) -> None:
        chosen = get_lockdown_action(action)
        self.action = chosen.action_id
        self.name = chosen.name.replace("_", " ").capitalize()
        if chosen.name == "no_lockdown":
            self.name = "No lockdown"
        elif chosen.name == "partial_lockdown":
            self.name = "Partial lockdown"
        elif chosen.name == "strict_lockdown":
            self.name = "Strict lockdown"
        self.policy_id = f"fixed_{chosen.name}"

    def select_action(self, observation: PolicyObservation) -> int:
        """Return the configured action. The observation is not used."""
        _require_observation(observation)
        return self.action


class ThresholdPolicy:
    """Choose a lockdown from the current infection fraction.

    Fractions below ``lower`` use no lockdown. Fractions from ``lower`` up to
    but not including ``upper`` use partial lockdown. Fractions at or above
    ``upper`` use strict lockdown.
    """

    def __init__(self, lower: float, upper: float) -> None:
        self.lower = _require_threshold("lower", lower)
        self.upper = _require_threshold("upper", upper)
        if self.lower >= self.upper:
            raise ValueError(
                f"The lower infection threshold must be below the upper one, got {lower!r} and {upper!r}."
            )
        self.policy_id = f"threshold|lower={self.lower:.3f}|upper={self.upper:.3f}"
        self.name = f"Threshold {_format_percent(self.lower)} / {_format_percent(self.upper)}"

    def select_action(self, observation: PolicyObservation) -> int:
        """Map the observed infection fraction to a lockdown. Other fields are ignored."""
        _require_observation(observation)
        fraction = observation.infection_fraction
        if fraction < self.lower:
            return NO_LOCKDOWN
        if fraction < self.upper:
            return PARTIAL_LOCKDOWN
        return STRICT_LOCKDOWN


class QLearningPolicy:
    """Greedy tabular Q-learning. Exploration stays off and the table is not updated."""

    def __init__(self, agent: QLearningAgent, policy_id: str, name: str) -> None:
        if not isinstance(agent, QLearningAgent):
            raise TypeError("agent must be a QLearningAgent.")
        if not isinstance(policy_id, str) or not policy_id.strip():
            raise ValueError("policy_id must be a non-empty string.")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string.")
        self.agent = agent
        self.policy_id = policy_id
        self.name = name

    def select_action(self, observation: PolicyObservation) -> int:
        """Choose the greedy action for the discrete state only."""
        _require_observation(observation)
        return self.agent.select_greedy_action(observation.discrete_state)


def _require_observation(observation: PolicyObservation) -> None:
    if not isinstance(observation, PolicyObservation):
        raise TypeError("Policies accept a PolicyObservation, not the environment or its model.")
    if not math.isfinite(observation.infection_fraction):
        raise ValueError(
            f"infection_fraction must be a finite number, got {observation.infection_fraction!r}."
        )


def _require_threshold(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} threshold must be a finite number, got {value!r}.")
    number = float(value)
    if not 0 < number <= 1:
        raise ValueError(f"{name} threshold must be greater than 0 and at most 1, got {value!r}.")
    return number


def _format_percent(fraction: float) -> str:
    percent = fraction * 100
    if percent == int(percent):
        return f"{int(percent)}%"
    return f"{percent:g}%"
