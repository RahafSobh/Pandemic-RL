"""Tests for the tabular Q-learning update, exploration, and saved tables."""

import copy
import json
import math

import pytest

from q_learning import QLearningAgent
from training_config import TrainingConfig


def _config(**overrides: object) -> TrainingConfig:
    values: dict[str, object] = {
        "episodes": 1,
        "learning_rate": 0.10,
        "discount_factor": 0.99,
        "initial_epsilon": 0.0,
        "minimum_epsilon": 0.0,
        "epsilon_decay": 1.0,
        "seed": 42,
    }
    values.update(overrides)
    return TrainingConfig(**values)  # type: ignore[arg-type]


def test_unvisited_q_values_are_zero() -> None:
    agent = QLearningAgent((0, 2, 5), _config())
    assert agent.q_table == {}
    assert agent.q_value((0, 4), 0) == 0.0
    assert agent.q_value((0, 4), 2) == 0.0
    assert agent.q_value((0, 4), 5) == 0.0
    assert agent.q_table == {}


def test_epsilon_greedy_uses_every_action_when_epsilon_is_one() -> None:
    agent = QLearningAgent((0, 2, 5), _config(initial_epsilon=1.0, minimum_epsilon=0.0))
    chosen = {agent.select_action((0, 0)) for _ in range(300)}
    assert chosen == {0, 2, 5}
    assert agent.q_table == {}


def test_seeded_action_sequences_match() -> None:
    def sequence(seed: int) -> list[int]:
        agent = QLearningAgent((0, 1, 2), _config(initial_epsilon=0.0, seed=seed))
        return [agent.select_action((0, 0)) for _ in range(30)]

    assert sequence(42) == sequence(42)
    assert len(set(sequence(42))) > 1


def test_greedy_selection_is_deterministic_and_does_not_change_the_table() -> None:
    config = _config(initial_epsilon=0.0, seed=42)
    agent = QLearningAgent((2, 0, 1), config)
    reference = QLearningAgent((2, 0, 1), config)
    agent.q_table[(0, 4)] = {2: 0.0, 0: 5.0, 1: 5.0}
    before = copy.deepcopy(agent.q_table)

    assert agent.select_greedy_action((0, 4)) == 0
    assert [agent.select_greedy_action((0, 4)) for _ in range(5)] == [0, 0, 0, 0, 0]
    assert agent.q_table == before
    training_actions = [agent.select_action((1, 1)) for _ in range(8)]
    untouched_actions = [reference.select_action((1, 1)) for _ in range(8)]
    assert training_actions == untouched_actions


def test_q_update_matches_a_manual_calculation() -> None:
    agent = QLearningAgent((0, 1), _config())
    updated = agent.update((0, 0), 0, -2.0, (1, 0), False)
    assert updated == pytest.approx(-0.2)

    agent.q_table[(1, 0)] = {0: -0.2, 1: -1.0}
    updated = agent.update((0, 0), 0, -2.0, (1, 0), False)
    assert updated == pytest.approx(-0.3998)


def test_terminal_update_does_not_bootstrap() -> None:
    agent = QLearningAgent((0, 1), _config())
    agent.q_table[(1, 0)] = {0: 100.0, 1: 100.0}
    updated = agent.update((0, 0), 0, -5.0, (1, 0), True)
    assert updated == pytest.approx(-0.5)
    assert agent.q_value((1, 0), 0) == pytest.approx(100.0)


def test_epsilon_decay_respects_the_lower_bound() -> None:
    agent = QLearningAgent((0, 1), _config(initial_epsilon=1.0, minimum_epsilon=0.05, epsilon_decay=0.5))
    assert agent.decay_epsilon() == pytest.approx(0.5)
    assert agent.decay_epsilon() == pytest.approx(0.25)
    assert agent.decay_epsilon() == pytest.approx(0.125)
    assert agent.decay_epsilon() == pytest.approx(0.0625)
    assert agent.decay_epsilon() == pytest.approx(0.05)
    assert agent.decay_epsilon() == pytest.approx(0.05)


@pytest.mark.parametrize(
    "overrides",
    [
        {"episodes": 0},
        {"episodes": -3},
        {"episodes": True},
        {"learning_rate": -0.1},
        {"learning_rate": 1.1},
        {"learning_rate": float("nan")},
        {"learning_rate": float("inf")},
        {"discount_factor": -0.01},
        {"discount_factor": 1.2},
        {"initial_epsilon": 1.5},
        {"minimum_epsilon": -0.1},
        {"initial_epsilon": 0.2, "minimum_epsilon": 0.3},
        {"epsilon_decay": 0.0},
        {"epsilon_decay": 1.1},
        {"epsilon_decay": float("nan")},
        {"seed": -1},
        {"seed": True},
    ],
)
def test_invalid_hyperparameters_are_rejected(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _config(**overrides)


@pytest.mark.parametrize("invalid_action", [-1, 3, True, 1.5])
def test_invalid_actions_are_rejected(invalid_action: object) -> None:
    agent = QLearningAgent((0, 1, 2), _config())
    with pytest.raises(ValueError):
        agent.update((0, 0), invalid_action, -1.0, (0, 1), False)  # type: ignore[arg-type]
    assert agent.q_table == {}


def test_non_consecutive_action_ids_are_supported() -> None:
    agent = QLearningAgent((0, 2, 7), _config())
    agent.update((1, 1), 7, -1.0, (1, 1), True)
    assert set(agent.q_table[(1, 1)]) == {0, 2, 7}
    agent.q_table[(1, 1)][7] = 3.0
    assert agent.select_greedy_action((1, 1)) == 7
    with pytest.raises(ValueError):
        agent.q_value((1, 1), 1)


def test_extended_tuple_states_have_separate_q_values() -> None:
    agent = QLearningAgent((0, 1), _config())
    agent.update((0, 4, 1), 0, -1.0, (0, 4, 1), True)
    agent.update((0, 4, -1), 1, -4.0, (0, 4, -1), True)
    assert agent.q_value((0, 4, 1), 0) == pytest.approx(-0.1)
    assert agent.q_value((0, 4, -1), 1) == pytest.approx(-0.4)
    assert agent.q_value((0, 4), 0) == 0.0


def test_q_table_round_trip_preserves_values(tmp_path) -> None:
    agent = QLearningAgent((0, 2, 7), _config())
    agent.update((0, 4, 1), 2, -3.0, (1, 4, 1), False)
    path = tmp_path / "q_table.json"
    agent.save(path)

    restored = QLearningAgent((0, 2, 7), _config())
    restored.load(path)
    assert restored.q_value((0, 4, 1), 2) == pytest.approx(agent.q_value((0, 4, 1), 2))
    assert restored.q_table[(0, 4, 1)][0] == pytest.approx(0.0)
    assert restored.q_table[(0, 4, 1)][7] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "payload",
    [
        {"actions": [0, 1], "q_table": [{"state": [0, 0], "q_values": {"0": float("nan"), "1": 0.0}}]},
        {"actions": [0, 1], "q_table": [{"state": [0, 0], "q_values": {"0": float("inf"), "1": 0.0}}]},
        {"actions": [0, 1], "q_table": [{"state": [0, 0], "q_values": {"0": 0.0, "9": 1.0}}]},
        {"actions": [1, 0], "q_table": []},
        {"actions": [0, 1], "q_table": [{"state": [0, 0.5], "q_values": {"0": 0.0, "1": 0.0}}]},
        {"actions": [0, 1], "q_table": [{"state": [True, 0], "q_values": {"0": 0.0, "1": 0.0}}]},
        {
            "actions": [0, 1],
            "q_table": [
                {"state": [0, 0], "q_values": {"0": 0.0, "1": 0.0}},
                {"state": [0, 0], "q_values": {"0": 1.0, "1": 1.0}},
            ],
        },
    ],
)
def test_invalid_saved_q_tables_are_rejected(tmp_path, payload: dict[str, object]) -> None:
    agent = QLearningAgent((0, 1), _config())
    agent.update((0, 0), 0, -1.0, (0, 0), True)
    saved = agent.q_value((0, 0), 0)
    path = tmp_path / "bad_q_table.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        agent.load(path)
    assert agent.q_value((0, 0), 0) == pytest.approx(saved)


def test_invalid_saved_q_table_leaves_the_current_table_unchanged(tmp_path) -> None:
    agent = QLearningAgent((0, 1), _config())
    agent.update((0, 0), 0, -1.0, (0, 0), True)
    saved = agent.q_value((0, 0), 0)
    path = tmp_path / "bad_q_table.json"
    path.write_text(
        json.dumps({"actions": [0, 1], "q_table": [{"state": [0, 0], "q_values": {"0": math.nan, "1": 0.0}}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        agent.load(path)
    assert agent.q_value((0, 0), 0) == pytest.approx(saved)
