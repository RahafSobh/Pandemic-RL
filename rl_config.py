"""Configuration for the tabular epidemic environment.

The reward weights and bin boundaries are provisional research design choices.
They are not empirically validated thresholds and must not be read as policy advice.
"""

import math
from dataclasses import dataclass


# Interior cut points for the infected fraction I / N. Five cuts create six bins.
DEFAULT_INFECTION_BOUNDARIES: tuple[float, ...] = (0.01, 0.05, 0.10, 0.15, 0.25)

# Interior cut points for the susceptible fraction S / N. Four cuts create five bins.
DEFAULT_SUSCEPTIBLE_BOUNDARIES: tuple[float, ...] = (0.20, 0.40, 0.60, 0.80)


@dataclass(frozen=True)
class RLConfig:
    """Reward weights and provisional state-discretization boundaries.

    A state is the pair ``(infected_bin, susceptible_bin)``. The boundaries are
    interior cuts of the continuous population fractions. They do not include
    the remaining number of days, so the same discrete state can occur at
    different times in an episode.

    Attributes:
        hospital_overflow_penalty_weight: Non-negative weight on beds above capacity.
        economic_cost_penalty_weight: Non-negative weight on the day's lockdown cost.
        infection_boundaries: Strictly increasing infected fractions in (0, 1).
        susceptible_boundaries: Strictly increasing susceptible fractions in (0, 1).
    """

    hospital_overflow_penalty_weight: float = 1.0
    economic_cost_penalty_weight: float = 1.0
    infection_boundaries: tuple[float, ...] = DEFAULT_INFECTION_BOUNDARIES
    susceptible_boundaries: tuple[float, ...] = DEFAULT_SUSCEPTIBLE_BOUNDARIES

    def __post_init__(self) -> None:
        """Reject weights and boundaries that would make the discrete task ill-defined."""
        _require_non_negative_finite(
            "hospital_overflow_penalty_weight",
            self.hospital_overflow_penalty_weight,
        )
        _require_non_negative_finite(
            "economic_cost_penalty_weight",
            self.economic_cost_penalty_weight,
        )
        _validate_boundaries("infection_boundaries", self.infection_boundaries)
        _validate_boundaries("susceptible_boundaries", self.susceptible_boundaries)

    @property
    def infection_bin_count(self) -> int:
        """Number of infection bins. The default boundaries produce six bins."""
        return len(self.infection_boundaries) + 1

    @property
    def susceptible_bin_count(self) -> int:
        """Number of susceptible bins. The default boundaries produce five bins."""
        return len(self.susceptible_boundaries) + 1

    @property
    def number_of_states(self) -> int:
        """Number of ``(infected_bin, susceptible_bin)`` pairs."""
        return self.infection_bin_count * self.susceptible_bin_count


def _require_finite_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    return float(value)


def _require_non_negative_finite(name: str, value: object) -> None:
    number = _require_finite_number(name, value)
    if number < 0:
        raise ValueError(
            f"{name} must be a finite number greater than or equal to 0, got {value!r}."
        )


def _validate_boundaries(name: str, boundaries: object) -> None:
    if not isinstance(boundaries, tuple) or len(boundaries) == 0:
        raise ValueError(f"{name} must be a non-empty tuple of boundaries.")

    previous: float | None = None
    for boundary in boundaries:
        number = _require_finite_number(name, boundary)
        if not 0 < number < 1:
            raise ValueError(
                f"{name} values must be finite and strictly between 0 and 1, got {boundary!r}."
            )
        if previous is not None and number <= previous:
            raise ValueError(f"{name} must be strictly increasing, got {boundaries!r}.")
        previous = number


DEFAULT_RL_CONFIG = RLConfig()
