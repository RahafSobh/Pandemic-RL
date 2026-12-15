"""Tabular Q-learning for discrete lockdown states.

The Q-table is a dictionary keyed by a tuple state. The default state is
``(infected_bin, susceptible_bin)``. A longer tuple, such as one that later
adds an infection-trend bin, uses the same table and update. Action ids are
stored explicitly, so they do not need to be consecutive.
"""

import json
import math
import random
from pathlib import Path

from training_config import DEFAULT_TRAINING_CONFIG, TrainingConfig


State = tuple[int, ...]


class QLearningAgent:
    """Epsilon-greedy Q-learning agent with a dictionary Q-table.

    Missing state-action pairs are treated as zero. Selecting an action does
    not insert those zeros, so a greedy evaluation pass leaves the learned
    table unchanged.
    """

    def __init__(
        self,
        actions: tuple[int, ...] | list[int],
        config: TrainingConfig | None = None,
    ) -> None:
        """Create an agent with every Q-value implicitly zero.

        Args:
            actions: Legal action ids from the environment, in a stable order.
            config: Learning hyperparameters. Defaults to the provisional
                project configuration.

        Raises:
            TypeError: If ``config`` is not a ``TrainingConfig``.
            ValueError: If ``actions`` is empty or contains duplicates or non-integers.
        """
        if config is None:
            config = DEFAULT_TRAINING_CONFIG
        if not isinstance(config, TrainingConfig):
            raise TypeError("config must be a TrainingConfig or None.")

        self.config = config
        self.actions = _validate_actions(actions)
        self.q_table: dict[State, dict[int, float]] = {}
        self.visited_states: set[State] = set()
        self.visited_state_actions: set[tuple[State, int]] = set()
        self.rng = random.Random(self.config.seed)
        self.epsilon = float(self.config.initial_epsilon)

    def q_value(self, state: State, action: int) -> float:
        """Return the stored Q-value, or zero when the pair has not been updated."""
        _validate_state(state)
        _validate_known_action(action, self.actions)
        return self.q_table.get(state, {}).get(action, 0.0)

    def select_action(self, state: State) -> int:
        """Choose an action with epsilon-greedy exploration.

        Ties among equally valued actions are broken with the seeded random
        generator. This is the training policy. It does not write to the
        Q-table.
        """
        _validate_state(state)
        if self.rng.random() < self.epsilon:
            return self.rng.choice(self.actions)
        return self._greedy_action(state, random_ties=True)

    def select_greedy_action(self, state: State) -> int:
        """Choose the best action without exploration or Q-table changes.

        Ties use the configured action order, so evaluation is deterministic
        and does not consume training random numbers.
        """
        _validate_state(state)
        return self._greedy_action(state, random_ties=False)

    def update(
        self,
        state: State,
        action: int,
        reward: float,
        next_state: State,
        done: bool,
    ) -> float:
        """Apply one Q-learning update and return the new Q-value.

        The target is ``reward`` on a terminal step. Otherwise it is
        ``reward + discount_factor * max Q(next_state, a')``. The next state
        is not used when ``done`` is true.

        Raises:
            ValueError: If the state, action, or reward is not usable.
            TypeError: If ``done`` is not a boolean.
        """
        _validate_state(state)
        _validate_state(next_state)
        _validate_known_action(action, self.actions)
        if isinstance(reward, bool) or not isinstance(reward, (int, float)) or not math.isfinite(reward):
            raise ValueError(f"reward must be a finite number, got {reward!r}.")
        if not isinstance(done, bool):
            raise TypeError(f"done must be a boolean, got {done!r}.")

        current = self.q_value(state, action)
        if done:
            target = float(reward)
        else:
            next_best = max(self.q_value(next_state, candidate) for candidate in self.actions)
            target = float(reward) + float(self.config.discount_factor) * next_best
        updated = current + float(self.config.learning_rate) * (target - current)

        row = self.q_table.get(state)
        if row is None:
            row = {candidate: 0.0 for candidate in self.actions}
            self.q_table[state] = row
        row[action] = updated
        return updated

    def decay_epsilon(self) -> float:
        """Multiply epsilon by the decay factor, then keep it at or above the minimum."""
        decayed = self.epsilon * float(self.config.epsilon_decay)
        self.epsilon = max(float(self.config.minimum_epsilon), decayed)
        return self.epsilon

    def save(self, path: Path | str) -> Path:
        """Write the learned Q-table and its action ids as JSON."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "actions": list(self.actions),
            "q_table": [
                {
                    "state": list(state),
                    "q_values": {str(action): row[action] for action in self.actions},
                }
                for state, row in sorted(self.q_table.items())
            ],
        }
        destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return destination

    def load(self, path: Path | str) -> None:
        """Replace the Q-table with values from JSON.

        The file's action ids must match this agent. Values must be finite,
        and every saved state must provide exactly the agent's actions. A
        failed load leaves the current table in place.

        Raises:
            ValueError: If the file is incompatible or contains invalid values.
        """
        destination = Path(path)
        try:
            payload = json.loads(destination.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError(f"Could not read a Q-table from {destination}.") from error
        self.q_table = _parse_q_table(payload, self.actions)

    def _greedy_action(self, state: State, random_ties: bool) -> int:
        best = max(self.q_value(state, action) for action in self.actions)
        candidates = [action for action in self.actions if self.q_value(state, action) == best]
        if random_ties:
            return self.rng.choice(candidates)
        return candidates[0]


def _validate_actions(actions: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    if isinstance(actions, (str, bytes)) or not isinstance(actions, (tuple, list)) or len(actions) == 0:
        raise ValueError("actions must be a non-empty tuple or list of integer action ids.")
    validated: list[int] = []
    for action in actions:
        if isinstance(action, bool) or not isinstance(action, int):
            raise ValueError(f"action ids must be integers, got {action!r}.")
        if action in validated:
            raise ValueError(f"duplicate action id {action}.")
        validated.append(action)
    return tuple(validated)


def _validate_state(state: object) -> None:
    if not isinstance(state, tuple) or len(state) == 0:
        raise ValueError(f"state must be a non-empty tuple of integers, got {state!r}.")
    for component in state:
        if isinstance(component, bool) or not isinstance(component, int):
            raise ValueError(f"state components must be integers, got {state!r}.")


def _validate_known_action(action: object, actions: tuple[int, ...]) -> None:
    if isinstance(action, bool) or not isinstance(action, int) or action not in actions:
        valid = ", ".join(str(item) for item in actions)
        raise ValueError(f"Unknown action {action!r}. Valid ids: {valid}.")


def _parse_q_table(payload: object, actions: tuple[int, ...]) -> dict[State, dict[int, float]]:
    if not isinstance(payload, dict):
        raise ValueError("Q-table file must contain a JSON object.")
    file_actions = payload.get("actions")
    rows = payload.get("q_table")
    if file_actions != list(actions):
        raise ValueError(
            f"Saved action ids {file_actions!r} are incompatible with this agent {list(actions)!r}."
        )
    if not isinstance(rows, list):
        raise ValueError("Q-table file must contain a list under 'q_table'.")

    table: dict[State, dict[int, float]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each Q-table row must be a JSON object.")
        state = _parse_state(row.get("state"))
        if state in table:
            raise ValueError(f"Duplicate state in Q-table file: {list(state)}.")
        table[state] = _parse_q_values(row.get("q_values"), actions)
    return table


def _parse_state(value: object) -> State:
    if not isinstance(value, list) or len(value) == 0:
        raise ValueError(f"Saved state must be a non-empty list of integers, got {value!r}.")
    components: list[int] = []
    for component in value:
        if isinstance(component, bool) or not isinstance(component, int):
            raise ValueError(f"Saved state components must be integers, got {value!r}.")
        components.append(component)
    return tuple(components)


def _parse_q_values(value: object, actions: tuple[int, ...]) -> dict[int, float]:
    if not isinstance(value, dict):
        raise ValueError("Saved q_values must be a JSON object.")
    parsed: dict[int, float] = {}
    for key, raw_value in value.items():
        action = _parse_action_key(key)
        if action not in actions:
            raise ValueError(f"Saved Q-table contains unknown action id {action}.")
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)) or not math.isfinite(raw_value):
            raise ValueError(f"Saved Q-value for action {action} must be finite, got {raw_value!r}.")
        parsed[action] = float(raw_value)
    if set(parsed) != set(actions):
        raise ValueError("Each saved state must contain exactly the agent's action ids.")
    return {action: parsed[action] for action in actions}


def _parse_action_key(key: object) -> int:
    if not isinstance(key, str) or key == "" or key == "-":
        raise ValueError(f"Saved action id must be a decimal string, got {key!r}.")
    digits = key[1:] if key[0] == "-" else key
    if not digits.isdigit():
        raise ValueError(f"Saved action id must be a decimal string, got {key!r}.")
    return int(key)
