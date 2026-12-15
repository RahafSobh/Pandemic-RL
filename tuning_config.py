"""Fixed grids and scenarios for the Q-learning hyperparameter search.

The search is staged. It does not try every combination of the grids, and it
does not guarantee a globally optimal configuration. Development scenarios are
defined here, before any run. Held-out scenarios are reserved for a later
final evaluation and are not used to choose hyperparameters.

Repeating a deterministic greedy evaluation with the same trained policy and
the same initial conditions does not produce independent evidence. Seed-to-seed
differences come from exploration during training.
"""

from dataclasses import dataclass

from config import (
    NO_LOCKDOWN,
    PARTIAL_LOCKDOWN,
    STRICT_LOCKDOWN,
    LockdownAction,
    SimulationConfig,
)
from training_config import TrainingConfig


LEARNING_RATES: tuple[float, ...] = (0.01, 0.05, 0.10, 0.30)
DISCOUNT_FACTORS: tuple[float, ...] = (0.90, 0.95, 0.99)
EPSILON_DECAYS: tuple[float, ...] = (0.995, 0.998, 0.999)
EPISODE_COUNTS: tuple[int, ...] = (500, 1500, 3000)
TUNING_SEEDS: tuple[int, ...] = (42, 123, 456, 789, 2026)

REFERENCE_LEARNING_RATE = 0.10
REFERENCE_DISCOUNT_FACTOR = 0.99
REFERENCE_EPSILON_DECAY = 0.998
REFERENCE_EPISODES = 3000

# Defined before experiments. Initial infections and transmission rates vary.
# Reward weights, bin boundaries, population, gamma, and costs stay at the defaults.
DEVELOPMENT_SCENARIOS: tuple[str, ...] = (
    "default",
    "more_initial_infections",
    "faster_transmission",
)
HELD_OUT_SCENARIOS: tuple[str, ...] = (
    "heldout_many_initial_infections",
    "heldout_slower_transmission",
)

SEARCH_PROCEDURE = (
    "Stage 1 is a one-factor-at-a-time search around the reference "
    "configuration (learning rate 0.10, discount factor 0.99, epsilon decay "
    "0.998, 3000 episodes). Stage 2 evaluates a few combinations of the "
    "stronger factor levels. The search does not cover the full Cartesian "
    "product and does not guarantee a globally optimal configuration."
)
SELECTION_CRITERION = (
    "Configurations are ranked by the mean undiscounted greedy reward across "
    "every development scenario and every training seed. No seed is dropped. "
    "Hospital overflow days and economic cost are reported separately and are "
    "not the selection score."
)
DETERMINISTIC_EVALUATION_NOTE = (
    "Repeating a deterministic greedy evaluation with the same trained policy "
    "and the same initial conditions does not produce independent evidence."
)


@dataclass(frozen=True)
class ExperimentSpec:
    """One hyperparameter configuration, independent of seed and scenario."""

    stage: str
    factor: str
    learning_rate: float
    discount_factor: float
    epsilon_decay: float
    episodes: int

    @property
    def config_id(self) -> str:
        """Stable identity used to group seeds and scenarios."""
        return (
            f"lr={self.learning_rate:.2f}|discount={self.discount_factor:.2f}|"
            f"decay={self.epsilon_decay:.3f}|episodes={self.episodes}"
        )

    def to_training_config(self, seed: int) -> TrainingConfig:
        """Build a validated training configuration for one seed."""
        return TrainingConfig(
            episodes=self.episodes,
            learning_rate=self.learning_rate,
            discount_factor=self.discount_factor,
            initial_epsilon=1.0,
            minimum_epsilon=0.05,
            epsilon_decay=self.epsilon_decay,
            seed=seed,
        )


def reference_spec() -> ExperimentSpec:
    """The existing project defaults, used as the search reference."""
    return ExperimentSpec(
        stage="ofat",
        factor="reference",
        learning_rate=REFERENCE_LEARNING_RATE,
        discount_factor=REFERENCE_DISCOUNT_FACTOR,
        epsilon_decay=REFERENCE_EPSILON_DECAY,
        episodes=REFERENCE_EPISODES,
    )


def ofat_specs() -> list[ExperimentSpec]:
    """Reference configuration plus each one-factor change."""
    reference = reference_spec()
    specs = [reference]
    for learning_rate in LEARNING_RATES:
        if learning_rate != REFERENCE_LEARNING_RATE:
            specs.append(_varied(reference, "learning_rate", learning_rate=learning_rate))
    for discount_factor in DISCOUNT_FACTORS:
        if discount_factor != REFERENCE_DISCOUNT_FACTOR:
            specs.append(_varied(reference, "discount_factor", discount_factor=discount_factor))
    for epsilon_decay in EPSILON_DECAYS:
        if epsilon_decay != REFERENCE_EPSILON_DECAY:
            specs.append(_varied(reference, "epsilon_decay", epsilon_decay=epsilon_decay))
    for episodes in EPISODE_COUNTS:
        if episodes != REFERENCE_EPISODES:
            specs.append(_varied(reference, "episodes", episodes=episodes))
    return specs


def smoke_specs() -> list[ExperimentSpec]:
    """Two tiny configurations for checking the pipeline."""
    reference = ExperimentSpec(
        stage="ofat",
        factor="reference",
        learning_rate=REFERENCE_LEARNING_RATE,
        discount_factor=REFERENCE_DISCOUNT_FACTOR,
        epsilon_decay=REFERENCE_EPSILON_DECAY,
        episodes=2,
    )
    alternate = ExperimentSpec(
        stage="ofat",
        factor="learning_rate",
        learning_rate=0.30,
        discount_factor=REFERENCE_DISCOUNT_FACTOR,
        epsilon_decay=REFERENCE_EPSILON_DECAY,
        episodes=2,
    )
    return [reference, alternate]


def build_scenario(name: str) -> SimulationConfig:
    """Return one named scenario. Reward weights and bin boundaries stay default."""
    if name == "default":
        return SimulationConfig()
    if name == "more_initial_infections":
        return SimulationConfig(initial_infected=40.0)
    if name == "faster_transmission":
        return SimulationConfig(actions=_actions(0.36, 0.22, 0.10))
    if name == "heldout_many_initial_infections":
        return SimulationConfig(initial_infected=100.0)
    if name == "heldout_slower_transmission":
        return SimulationConfig(actions=_actions(0.24, 0.14, 0.06))
    raise ValueError(f"Unknown scenario {name!r}.")


def _actions(no_lockdown_beta: float, partial_beta: float, strict_beta: float) -> tuple[LockdownAction, ...]:
    return (
        LockdownAction(NO_LOCKDOWN, "no_lockdown", no_lockdown_beta, 0.0),
        LockdownAction(PARTIAL_LOCKDOWN, "partial_lockdown", partial_beta, 1.0),
        LockdownAction(STRICT_LOCKDOWN, "strict_lockdown", strict_beta, 3.0),
    )


def _varied(reference: ExperimentSpec, factor: str, **changes: float | int) -> ExperimentSpec:
    values = {
        "learning_rate": reference.learning_rate,
        "discount_factor": reference.discount_factor,
        "epsilon_decay": reference.epsilon_decay,
        "episodes": reference.episodes,
    }
    values.update(changes)
    return ExperimentSpec(
        stage="ofat",
        factor=factor,
        learning_rate=float(values["learning_rate"]),
        discount_factor=float(values["discount_factor"]),
        epsilon_decay=float(values["epsilon_decay"]),
        episodes=int(values["episodes"]),
    )
