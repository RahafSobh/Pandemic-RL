"""Observation delay and infection-trend settings.

These values describe what the decision rule is allowed to see. They do not
change the SIR update. The reward is still calculated from the true epidemic
state after each action, and training assumes that reward is available
immediately.

A delay of ``d`` days means that a decision on day ``t`` may use observations
from day ``t - d`` or earlier. Days before that history exists use the day-zero
observation. This preliminary experiment trains each agent under the same delay
it is evaluated on. It is not a test of a zero-delay policy that later faces an
unexpected delay.
"""

from dataclasses import dataclass

from tuning_config import DEVELOPMENT_SCENARIOS, HELD_OUT_SCENARIOS, TUNING_SEEDS


REPORTING_DELAYS: tuple[int, ...] = (0, 1, 3, 5, 7)
DEFAULT_TREND_LOOKBACK_DAYS = 3
# Provisional band, not a clinical threshold. A change inside this band over the
# lookback is called approximately stable.
DEFAULT_TREND_STABILITY_THRESHOLD = 0.005

TREND_DECREASING = 0
TREND_STABLE = 1
TREND_INCREASING = 2
TREND_BIN_COUNT = 3

INSUFFICIENT_HISTORY_NOTE = (
    "The trend uses the delayed infection fraction on the observed day minus "
    "the delayed fraction lookback days earlier. If that earlier day is before "
    "day zero, the day-zero fraction is used. If the delay itself leaves only "
    "the day-zero observation, the change is zero and the trend is stable."
)
REWARD_TIMING_NOTE = (
    "The reward is calculated from the true hospital overflow and economic cost "
    "after the action. Training assumes this reward is available immediately, "
    "even when the epidemiological observation is delayed."
)
EXPERIMENT_SCOPE_NOTE = (
    "Each Q-learning agent is trained and evaluated under one observation "
    "setting. A policy trained without delay is not reused under a new delay. "
    "Held-out scenarios are not used."
)


@dataclass(frozen=True)
class ObservationConfig:
    """What an action may be based on at the current decision time.

    Attributes:
        delay_days: How many days old the newest allowed observation is.
        use_trend: Whether the discrete state includes a trend bin.
        trend_lookback_days: Days between the two delayed fractions that form the change.
        trend_stability_threshold: Absolute change treated as approximately stable.
    """

    delay_days: int = 0
    use_trend: bool = False
    trend_lookback_days: int = DEFAULT_TREND_LOOKBACK_DAYS
    trend_stability_threshold: float = DEFAULT_TREND_STABILITY_THRESHOLD

    def __post_init__(self) -> None:
        if isinstance(self.delay_days, bool) or not isinstance(self.delay_days, int) or self.delay_days < 0:
            raise ValueError(f"delay_days must be an integer greater than or equal to 0, got {self.delay_days!r}.")
        if not isinstance(self.use_trend, bool):
            raise ValueError(f"use_trend must be true or false, got {self.use_trend!r}.")
        if (
            isinstance(self.trend_lookback_days, bool)
            or not isinstance(self.trend_lookback_days, int)
            or self.trend_lookback_days < 1
        ):
            raise ValueError(
                "trend_lookback_days must be an integer greater than or equal to 1, "
                f"got {self.trend_lookback_days!r}."
            )
        threshold = self.trend_stability_threshold
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError(f"trend_stability_threshold must be a finite number, got {threshold!r}.")
        if threshold != threshold or threshold in (float("inf"), float("-inf")) or threshold <= 0:
            raise ValueError(
                f"trend_stability_threshold must be a finite number greater than 0, got {threshold!r}."
            )

    @property
    def state_representation(self) -> str:
        """Names of the discrete state components, in order."""
        if self.use_trend:
            return "infected_bin,susceptible_bin,trend_bin"
        return "infected_bin,susceptible_bin"

    def to_metadata(self) -> dict[str, object]:
        """JSON-ready description stored beside a trained model."""
        return {
            "delay_days": self.delay_days,
            "trend_enabled": self.use_trend,
            "trend_lookback_days": self.trend_lookback_days,
            "trend_stability_threshold": self.trend_stability_threshold,
            "state_representation": self.state_representation,
            "reward_timing": "immediate",
            "insufficient_history": INSUFFICIENT_HISTORY_NOTE,
        }


def observation_config_from_metadata(metadata: dict[str, object]) -> ObservationConfig:
    """Read an observation block. Older metadata without one means no delay and no trend."""
    block = metadata.get("observation")
    if block is None:
        return ObservationConfig()
    if not isinstance(block, dict):
        raise ValueError("observation metadata must be an object.")
    try:
        return ObservationConfig(
            delay_days=block["delay_days"],  # type: ignore[arg-type]
            use_trend=block["trend_enabled"],  # type: ignore[arg-type]
            trend_lookback_days=block["trend_lookback_days"],  # type: ignore[arg-type]
            trend_stability_threshold=block["trend_stability_threshold"],  # type: ignore[arg-type]
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Observation metadata is missing a compatible setting.") from error


def trend_bin(change: float, stability_threshold: float) -> int:
    """Map a change in infection fraction to decreasing, stable, or increasing.

    A change of exactly the threshold in either direction is approximately stable.
    """
    if change < -stability_threshold:
        return TREND_DECREASING
    if change > stability_threshold:
        return TREND_INCREASING
    return TREND_STABLE
