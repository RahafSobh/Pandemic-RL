"""Tests for short Q-learning runs and greedy evaluation."""

import copy
import json

import pytest

from config import STRICT_LOCKDOWN, SimulationConfig
from environment import EpidemicEnvironment
from evaluate_agent import evaluate_policy
from q_learning import QLearningAgent
from train import build_metadata, configs_from_metadata, save_training_outputs, train_agent
from training_config import TrainingConfig


def _training(**overrides: object) -> TrainingConfig:
    values: dict[str, object] = {
        "episodes": 2,
        "learning_rate": 0.10,
        "discount_factor": 0.99,
        "initial_epsilon": 1.0,
        "minimum_epsilon": 0.0,
        "epsilon_decay": 0.5,
        "seed": 42,
    }
    values.update(overrides)
    return TrainingConfig(**values)  # type: ignore[arg-type]


def test_training_loop_stops_at_the_configured_episode_count() -> None:
    environment = EpidemicEnvironment(SimulationConfig(duration_days=2))
    agent = QLearningAgent(environment.available_actions, _training(episodes=3, epsilon_decay=0.5))
    history = train_agent(environment, agent)

    assert list(history["episode"]) == [1, 2, 3]
    assert len(history) == 3
    with pytest.raises(RuntimeError):
        environment.step(0)


def test_episode_metrics_match_a_forced_one_step_rollout() -> None:
    simulation = SimulationConfig(duration_days=1)
    environment = EpidemicEnvironment(simulation)
    agent = QLearningAgent(
        environment.available_actions,
        _training(episodes=1, initial_epsilon=0.0, minimum_epsilon=0.0, epsilon_decay=1.0),
    )
    agent.q_table[(0, 4)] = {0: 0.0, 1: 0.0, 2: 1.0}
    history = train_agent(environment, agent)

    reference = EpidemicEnvironment(simulation)
    reference.reset()
    _, reward, done, info = reference.step(STRICT_LOCKDOWN)
    assert done is True
    row = history.iloc[0]
    assert row["total_reward"] == pytest.approx(reward)
    assert row["total_economic_cost"] == pytest.approx(info["daily_economic_cost"])
    assert row["days_exceeding_capacity"] == int(float(info["hospital_overflow"]) > 0.0)
    assert row["peak_active_infections"] == pytest.approx(info["infected"])
    assert row["peak_hospital_demand"] == pytest.approx(info["hospital_demand"])
    assert row["total_hospital_overflow"] == pytest.approx(info["hospital_overflow"])
    assert row["epsilon"] == pytest.approx(0.0)


def test_short_training_runs_are_reproducible() -> None:
    def rewards(seed: int) -> list[float]:
        environment = EpidemicEnvironment(SimulationConfig(duration_days=3))
        agent = QLearningAgent(
            environment.available_actions,
            _training(episodes=4, seed=seed, initial_epsilon=1.0, epsilon_decay=0.9),
        )
        history = train_agent(environment, agent)
        return [float(value) for value in history["total_reward"]]

    assert rewards(7) == rewards(7)
    assert rewards(7) != rewards(8)


def test_epsilon_recorded_for_an_episode_is_the_value_used_before_decay() -> None:
    environment = EpidemicEnvironment(SimulationConfig(duration_days=1))
    agent = QLearningAgent(
        environment.available_actions,
        _training(episodes=2, initial_epsilon=1.0, minimum_epsilon=0.0, epsilon_decay=0.5),
    )
    history = train_agent(environment, agent)
    assert list(history["epsilon"]) == pytest.approx([1.0, 0.5])
    assert agent.epsilon == pytest.approx(0.25)


def test_saved_metadata_reloads_the_same_configuration(tmp_path) -> None:
    environment = EpidemicEnvironment(SimulationConfig(duration_days=2))
    config = _training(episodes=2, seed=5)
    agent = QLearningAgent(environment.available_actions, config)
    history = train_agent(environment, agent)
    paths = save_training_outputs(environment, agent, history, tmp_path)

    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    simulation, rl_config, training = configs_from_metadata(metadata)
    assert simulation.population == environment.simulation_config.population
    assert simulation.duration_days == 2
    assert simulation.actions == environment.simulation_config.actions
    assert rl_config.infection_boundaries == environment.rl_config.infection_boundaries
    assert training.seed == 5
    assert "discount_factor" in metadata["hyperparameters"]
    assert "gamma" in metadata["simulation"]
    assert (tmp_path / "training_reward.png").exists()
    assert (tmp_path / "training_overflow_days.png").exists()
    assert (tmp_path / "training_economic_cost.png").exists()
    assert (tmp_path / "training_epsilon.png").exists()


def test_greedy_evaluation_does_not_modify_the_q_table() -> None:
    environment = EpidemicEnvironment(SimulationConfig(duration_days=4))
    agent = QLearningAgent(
        environment.available_actions,
        _training(episodes=2, initial_epsilon=0.0, minimum_epsilon=0.0, epsilon_decay=1.0, seed=3),
    )
    train_agent(environment, agent)
    before = copy.deepcopy(agent.q_table)
    epsilon_before = agent.epsilon

    trajectory, summary = evaluate_policy(environment, agent)

    assert agent.q_table == before
    assert agent.epsilon == pytest.approx(epsilon_before)
    assert len(trajectory) == 4
    assert summary["total_reward"] == pytest.approx(float(trajectory["reward"].sum()))
    assert summary["total_economic_cost"] == pytest.approx(float(trajectory["daily_economic_cost"].sum()))
    assert summary["total_hospital_overflow"] == pytest.approx(float(trajectory["hospital_overflow"].sum()))

    replay = EpidemicEnvironment(SimulationConfig(duration_days=4))
    replay.reset()
    for _, row in trajectory.iterrows():
        state = replay.current_state()
        assert json.loads(str(row["discrete_state"])) == list(state)
        assert int(row["action"]) == agent.select_greedy_action(state)
        replay.step(int(row["action"]))


def test_metadata_builder_separates_discount_factor_from_gamma() -> None:
    environment = EpidemicEnvironment()
    metadata = build_metadata(environment, _training())
    assert metadata["hyperparameters"]["discount_factor"] == pytest.approx(0.99)  # type: ignore[index]
    assert metadata["simulation"]["gamma"] == pytest.approx(0.10)  # type: ignore[index]
    assert metadata["random_seed"] == 42
