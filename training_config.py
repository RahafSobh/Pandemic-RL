"""Provisional hyperparameters for tabular Q-learning.

These values are a starting point for the course project. They are not the
result of a hyperparameter search, and training with them does not show that
the learned lockdown policy is optimal.
"""

import math
from dataclasses import dataclass


def _require_finite_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    return float(value)


def _require_unit_interval(name: str, value: object) -> float:
    number = _require_finite_number(name, value)
    if not 0 <= number <= 1:
        raise ValueError(f"{name} must be a finite number from 0 to 1, got {value!r}.")
    return number


def _require_positive_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")


def _require_non_negative_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an integer greater than or equal to 0, got {value!r}.")


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters for one Q-learning run.

    ``discount_factor`` is the reinforcement-learning discount. It is not the
    epidemiological recovery fraction gamma.

    Attributes:
        episodes: Number of complete environment episodes.
        learning_rate: Step size alpha in the Q-learning update, from 0 to 1.
        discount_factor: Weight on the next state's best Q-value, from 0 to 1.
        initial_epsilon: Exploration probability at episode 1, from 0 to 1.
        minimum_epsilon: Lowest exploration probability, from 0 to 1.
        epsilon_decay: Multiplier applied once after each completed episode.
        seed: Seed for the agent's random number generator.
    """

    episodes: int = 3000
    learning_rate: float = 0.10
    discount_factor: float = 0.99
    initial_epsilon: float = 1.0
    minimum_epsilon: float = 0.05
    epsilon_decay: float = 0.998
    seed: int = 42

    def __post_init__(self) -> None:
        """Reject hyperparameters outside the ranges the update assumes."""
        _require_positive_int("episodes", self.episodes)
        _require_unit_interval("learning_rate", self.learning_rate)
        _require_unit_interval("discount_factor", self.discount_factor)
        initial_epsilon = _require_unit_interval("initial_epsilon", self.initial_epsilon)
        minimum_epsilon = _require_unit_interval("minimum_epsilon", self.minimum_epsilon)
        if minimum_epsilon > initial_epsilon:
            raise ValueError(
                "minimum_epsilon cannot be greater than initial_epsilon, "
                f"got {self.minimum_epsilon!r} and {self.initial_epsilon!r}."
            )
        decay = _require_finite_number("epsilon_decay", self.epsilon_decay)
        if not 0 < decay <= 1:
            raise ValueError(
                f"epsilon_decay must be a finite number from above 0 through 1, got {self.epsilon_decay!r}."
            )
        _require_non_negative_int("seed", self.seed)


DEFAULT_TRAINING_CONFIG = TrainingConfig()
