"""Epidemic environment whose decisions see a delayed observation.

The wrapped SIR update is unchanged. ``model.step`` still advances the true
compartments, and the reward still uses the true hospital overflow and lockdown
cost after that update. Training assumes the reward is available immediately.

At a decision on day ``t``, the observation is the recorded compartment fractions
from day ``t - delay``. Before that day exists, the day-zero observation is used.
The history stores one pair of fractions per simulated day.

Action selection must use ``current_state`` and ``current_infection_fraction``.
Those methods return the delayed view. They do not return the hidden current
infection level when the delay is positive.
"""

from config import SimulationConfig
from delayed_config import (
    TREND_BIN_COUNT,
    ObservationConfig,
    observation_config_from_metadata,
    trend_bin,
)
from environment import EpidemicEnvironment, discretize_state
from evaluate_agent import validate_q_table_for_environment
from q_learning import QLearningAgent
from rl_config import RLConfig


class DelayedObservationEnvironment(EpidemicEnvironment):
    """Same SIR episode, with optional reporting delay and an infection trend."""

    def __init__(
        self,
        simulation_config: SimulationConfig | None = None,
        rl_config: RLConfig | None = None,
        observation_config: ObservationConfig | None = None,
    ) -> None:
        super().__init__(simulation_config, rl_config)
        if observation_config is None:
            observation_config = ObservationConfig()
        if not isinstance(observation_config, ObservationConfig):
            raise TypeError("observation_config must be an ObservationConfig or None.")
        self.observation_config = observation_config
        self._history: list[tuple[float, float]] = []

    @property
    def trend_bin_count(self) -> int | None:
        """Number of trend categories, or None when the state has no trend bin."""
        if self.observation_config.use_trend:
            return TREND_BIN_COUNT
        return None

    @property
    def number_of_states(self) -> int:
        """30 infection-susceptible pairs, or 90 when the trend bin is included."""
        count = self.rl_config.number_of_states
        if self.observation_config.use_trend:
            return count * TREND_BIN_COUNT
        return count

    def reset(self) -> tuple[int, ...]:
        """Clear the observation history and return the day-zero observation."""
        self._history = []
        return super().reset()

    def current_state(self) -> tuple[int, ...]:
        """Discretize the delayed observation, optionally adding the trend bin."""
        self._sync_history()
        infected_fraction, susceptible_fraction = self._observed_fractions()
        population = float(self.simulation_config.population)
        infected_bin, susceptible_bin = discretize_state(
            susceptible_fraction * population,
            infected_fraction * population,
            population,
            self.rl_config,
        )
        if not self.observation_config.use_trend:
            return (infected_bin, susceptible_bin)
        return (infected_bin, susceptible_bin, self._trend_category())

    def current_infection_fraction(self) -> float:
        """Return the delayed infection fraction I / N, not the hidden current value."""
        self._sync_history()
        return self._observed_fractions()[0]

    def _sync_history(self) -> None:
        """Append the true fractions once on the day they occur."""
        if len(self._history) == self.model.day:
            population = float(self.simulation_config.population)
            self._history.append(
                (
                    float(self.model.infected) / population,
                    float(self.model.susceptible) / population,
                )
            )
        elif len(self._history) != self.model.day + 1:
            raise RuntimeError("Observation history is out of sync with the epidemic day.")

    def _observed_day(self) -> int:
        return max(0, self.model.day - self.observation_config.delay_days)

    def _observed_fractions(self) -> tuple[float, float]:
        return self._history[self._observed_day()]

    def _trend_category(self) -> int:
        observed_day = self._observed_day()
        earlier_day = max(0, observed_day - self.observation_config.trend_lookback_days)
        change = self._history[observed_day][0] - self._history[earlier_day][0]
        return trend_bin(change, self.observation_config.trend_stability_threshold)


def assert_delay_q_table_compatible(
    agent: QLearningAgent,
    environment: DelayedObservationEnvironment,
    metadata: dict[str, object],
) -> None:
    """Reject a table trained under a different delay, trend, or state shape.

    Metadata written before delayed observations existed is treated as delay 0
    without a trend. That table still has to match this environment's setting.
    """
    saved = observation_config_from_metadata(metadata)
    expected = environment.observation_config
    if saved != expected:
        raise ValueError(
            "Saved observation settings "
            f"(delay {saved.delay_days}, trend {saved.use_trend}) do not match "
            f"this environment (delay {expected.delay_days}, trend {expected.use_trend})."
        )
    validate_q_table_for_environment(agent, environment)
