"""Scenarios, seeds, and threshold candidates for the policy comparison.

Development scenarios and training seeds are the same objects used by the
hyperparameter search. Held-out scenarios stay reserved for a later protocol
and are not a selection set. Threshold candidates were listed before the
comparison runs. The selected pair is the one with the highest mean
undiscounted reward on the development scenarios. That search does not cover
every possible pair.
"""

import json

from config import RESULTS_DIR
from training_config import TrainingConfig
from tuning_config import (
    DEVELOPMENT_SCENARIOS,
    HELD_OUT_SCENARIOS,
    TUNING_SEEDS,
    build_scenario,
)


COMPARISON_DIR = RESULTS_DIR / "comparison"
SELECTED_TUNING_PATH = RESULTS_DIR / "tuning" / "selected_configuration.json"

# Listed before any comparison run. The reference pair is 5% and 10%.
THRESHOLD_CANDIDATES: tuple[tuple[float, float], ...] = (
    (0.025, 0.05),
    (0.03, 0.07),
    (0.05, 0.08),
    (0.05, 0.10),
    (0.075, 0.10),
)
REFERENCE_THRESHOLD: tuple[float, float] = (0.05, 0.10)

SELECTION_CRITERION = (
    "Threshold pairs are ranked by the mean undiscounted reward across every "
    "development scenario. Each scenario is evaluated once. No scenario is "
    "dropped. Hospital overflow and economic cost are reported separately and "
    "are not the selection score. A tie keeps the 5% / 10% reference pair when "
    "it is one of the tied pairs; otherwise the smaller thresholds win."
)
DETERMINISTIC_EVALUATION_NOTE = (
    "Fixed and threshold policies are deterministic. Each development scenario "
    "is evaluated once. Repeating that evaluation is not an independent observation. "
    "Q-learning seed differences come from exploration during training. Greedy "
    "evaluation of one trained policy is deterministic, so repeating it with the "
    "same initial conditions does not add independent evidence."
)
OBSERVATION_NOTE = (
    "Action choice uses the current discrete state and, for the threshold rule, "
    "the current infection fraction I/N. Policies do not read hospital overflow, "
    "the reward, recovered counts, or a future state. The threshold rule therefore "
    "sees a finer infection measurement than the Q-learning bins, while Q-learning "
    "also sees the susceptible bin."
)

ORIGINAL_Q_POLICY_ID = "q_learning_original"
TUNED_Q_POLICY_ID = "q_learning_tuned"
ORIGINAL_Q_NAME = "Original Q-learning"
TUNED_Q_NAME = "Tuned Q-learning"


def original_training_config(seed: int) -> TrainingConfig:
    """Project default Q-learning hyperparameters with one comparison seed."""
    return TrainingConfig(seed=seed)


def tuned_training_config(seed: int) -> TrainingConfig:
    """Hyperparameters from the committed tuning result, with one comparison seed.

    Reading this file does not replace ``TrainingConfig`` defaults.
    """
    payload = json.loads(SELECTED_TUNING_PATH.read_text(encoding="utf-8"))
    hyperparameters = payload["hyperparameters"]
    return TrainingConfig(
        episodes=int(hyperparameters["episodes"]),
        learning_rate=float(hyperparameters["learning_rate"]),
        discount_factor=float(hyperparameters["discount_factor"]),
        initial_epsilon=float(hyperparameters["initial_epsilon"]),
        minimum_epsilon=float(hyperparameters["minimum_epsilon"]),
        epsilon_decay=float(hyperparameters["epsilon_decay"]),
        seed=seed,
    )


def assert_development_scenarios(scenarios: tuple[str, ...]) -> None:
    """Reject held-out scenarios and unknown names before any evaluation."""
    if not scenarios:
        raise ValueError("At least one development scenario is required.")
    held_out = set(HELD_OUT_SCENARIOS)
    for name in scenarios:
        if name in held_out:
            raise ValueError(f"{name} is held out and cannot be used to select or compare policies.")
        build_scenario(name)
