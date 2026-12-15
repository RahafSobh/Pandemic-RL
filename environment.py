"""Lightweight epidemic environment for later tabular Q-learning.

The environment does not duplicate the SIR equations. Every day is one call to
``SIRModel.step``. The agent sees only a discrete state. Hospital counts,
lockdown costs, and the reward breakdown stay in the diagnostic ``info``
dictionary so a later observation layer can hide or delay them without
changing the epidemic update.

Discretization replaces the continuous fractions ``I / N`` and ``S / N`` with
bin indices. That is a simplified approximation of the underlying SIR state.
The number of days left in the episode is not part of the state: the same
``(infected_bin, susceptible_bin)`` pair can occur on different days.
"""

import bisect
import math

from config import DEFAULT_CONFIG, SimulationConfig, get_lockdown_action
from rl_config import DEFAULT_RL_CONFIG, RLConfig
from sir_model import SIRModel


DiscreteState = tuple[int, int]


def discretize_fraction(fraction: float, boundaries: tuple[float, ...]) -> int:
    """Map one population fraction to a bin index.

    Each boundary is the closed lower edge of the next bin. Values below the
    first boundary fall in bin 0. A value equal to a boundary belongs to the
    bin that starts there, not to the bin below it.

    Args:
        fraction: Continuous share of the population, normally from 0 to 1.
        boundaries: Strictly increasing interior cut points.

    Returns:
        A bin index from 0 through ``len(boundaries)``, inclusive.

    Raises:
        ValueError: If ``fraction`` is not a finite number.
    """
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        raise ValueError(f"fraction must be a finite number, got {fraction!r}.")
    if not math.isfinite(fraction):
        raise ValueError(f"fraction must be a finite number, got {fraction!r}.")
    return bisect.bisect_right(boundaries, float(fraction))


def discretize_state(
    susceptible: float,
    infected: float,
    population: float,
    rl_config: RLConfig | None = None,
) -> DiscreteState:
    """Convert continuous susceptible and infected counts into a discrete state.

    The result is ``(infected_bin, susceptible_bin)``. Recovered people and the
    remaining episode length are intentionally omitted.

    Args:
        susceptible: Current susceptible count.
        infected: Current infected count.
        population: Total population N.
        rl_config: Bin boundaries. Defaults to the project RL configuration.

    Returns:
        The agent-facing discrete state.
    """
    selected = rl_config if rl_config is not None else DEFAULT_RL_CONFIG
    if not isinstance(selected, RLConfig):
        raise TypeError("rl_config must be an RLConfig or None.")
    if isinstance(population, bool) or not isinstance(population, (int, float)) or population <= 0:
        raise ValueError(f"population must be a positive number, got {population!r}.")

    infected_fraction = float(infected) / float(population)
    susceptible_fraction = float(susceptible) / float(population)
    return (
        discretize_fraction(infected_fraction, selected.infection_boundaries),
        discretize_fraction(susceptible_fraction, selected.susceptible_boundaries),
    )


def calculate_reward(
    hospital_overflow: float,
    daily_economic_cost: float,
    rl_config: RLConfig | None = None,
) -> tuple[float, float, float]:
    """Return ``(reward, hospital_penalty, economic_penalty)``.

    The reward charges the actual overflow and lockdown cost after the day's
    SIR update:

        reward = -(hospital_weight * hospital_overflow
                   + economic_weight * daily_economic_cost)
    """
    selected = rl_config if rl_config is not None else DEFAULT_RL_CONFIG
    hospital_penalty = float(selected.hospital_overflow_penalty_weight) * float(hospital_overflow)
    economic_penalty = float(selected.economic_cost_penalty_weight) * float(daily_economic_cost)
    reward = -(hospital_penalty + economic_penalty)
    return reward, hospital_penalty, economic_penalty


class EpidemicEnvironment:
    """One SIR episode whose actions are the configured lockdown levels.

    ``reset`` and ``step`` are the interface a later Q-learning agent can call.
    Baseline policies can use the same actions. A future observation layer can
    wrap ``step`` and change what the agent sees; it does not need to change
    ``SIRModel``.
    """

    def __init__(
        self,
        simulation_config: SimulationConfig | None = None,
        rl_config: RLConfig | None = None,
    ) -> None:
        """Create an environment and place it at day zero.

        Args:
            simulation_config: SIR parameters and the legal lockdown actions.
            rl_config: Reward weights and discretization boundaries.

        Raises:
            TypeError: If either configuration has the wrong type.
        """
        if simulation_config is None:
            simulation_config = DEFAULT_CONFIG
        if not isinstance(simulation_config, SimulationConfig):
            raise TypeError("simulation_config must be a SimulationConfig or None.")
        if rl_config is None:
            rl_config = DEFAULT_RL_CONFIG
        if not isinstance(rl_config, RLConfig):
            raise TypeError("rl_config must be an RLConfig or None.")

        self.simulation_config = simulation_config
        self.rl_config = rl_config
        self.model = SIRModel(simulation_config)
        self._episode_finished = False

    @property
    def available_actions(self) -> tuple[int, ...]:
        """Integer lockdown ids from the simulation configuration, in configured order."""
        return tuple(action.action_id for action in self.simulation_config.actions)

    @property
    def number_of_states(self) -> int:
        """Number of discrete ``(infected_bin, susceptible_bin)`` pairs."""
        return self.rl_config.number_of_states

    def reset(self) -> DiscreteState:
        """Return the epidemic to day zero and return that discrete state.

        Day zero has no lockdown cost. Calling ``reset`` is required before
        another ``step`` after an episode has finished.
        """
        self.model.reset()
        self._episode_finished = False
        return self.current_state()

    def step(self, action: int) -> tuple[DiscreteState, float, bool, dict[str, float | int | str]]:
        """Apply one lockdown for one day.

        Args:
            action: Integer id from ``available_actions``.

        Returns:
            ``(next_state, reward, done, info)``. ``next_state`` is the only
            agent-facing observation. ``info`` holds the continuous SIR
            diagnostics and the reward breakdown after this action.

        Raises:
            RuntimeError: If the episode has already finished.
            ValueError: If ``action`` is not a configured lockdown id.
        """
        if self._episode_finished:
            raise RuntimeError("The episode has finished. Call reset() before step().")

        get_lockdown_action(action, self.simulation_config)
        observation = self.model.step(action)
        reward, hospital_penalty, economic_penalty = calculate_reward(
            float(observation["hospital_overflow"]),
            float(observation["daily_economic_cost"]),
            self.rl_config,
        )
        done = self.model.day >= self.simulation_config.duration_days
        self._episode_finished = done
        info: dict[str, float | int | str] = {
            "day": observation["day"],
            "susceptible": observation["susceptible"],
            "infected": observation["infected"],
            "recovered": observation["recovered"],
            "hospital_demand": observation["hospital_demand"],
            "hospital_overflow": observation["hospital_overflow"],
            "lockdown_action": observation["lockdown_action"],
            "daily_economic_cost": observation["daily_economic_cost"],
            "hospital_penalty": hospital_penalty,
            "economic_penalty": economic_penalty,
            "reward": reward,
        }
        return self.current_state(), reward, done, info

    def current_state(self) -> DiscreteState:
        """Discretize the current SIR compartments without advancing time."""
        return discretize_state(
            self.model.susceptible,
            self.model.infected,
            self.simulation_config.population,
            self.rl_config,
        )

    def current_infection_fraction(self) -> float:
        """Return the current infected share I / N without advancing time.

        This is the infection level available at the moment an action is chosen.
        It does not include hospital overflow, a future compartment, or the reward.
        """
        return float(self.model.infected) / float(self.simulation_config.population)
