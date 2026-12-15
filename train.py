"""Train a tabular Q-learning agent on the epidemic environment.

The training loop keeps one row per episode. It does not store the daily
transitions. Hyperparameters are provisional and are recorded with the
simulation settings so a later evaluation can reload the same task.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from config import RESULTS_DIR, LockdownAction, SimulationConfig
from environment import EpidemicEnvironment
from q_learning import QLearningAgent
from rl_config import RLConfig
from training_config import DEFAULT_TRAINING_CONFIG, TrainingConfig
from visualization import plot_training_history


HISTORY_COLUMNS = [
    "episode",
    "total_reward",
    "total_economic_cost",
    "days_exceeding_capacity",
    "peak_active_infections",
    "peak_hospital_demand",
    "total_hospital_overflow",
    "epsilon",
]


def train_agent(
    environment: EpidemicEnvironment,
    agent: QLearningAgent,
    progress: bool = True,
) -> pd.DataFrame:
    """Run every configured episode and return one summary row per episode.

    The environment is reset at the start of each episode. Actions come from
    epsilon-greedy selection on the agent-facing state. Epsilon decays once
    after the episode terminates. The recorded epsilon is the value used
    during that episode, before the decay. Visited states are counted for this
    training run only.
    """
    rows: list[dict[str, float | int]] = []
    agent.visited_states.clear()
    agent.visited_state_actions.clear()
    episodes = agent.config.episodes
    for episode in range(1, episodes + 1):
        epsilon_used = agent.epsilon
        state = environment.reset()
        total_reward = 0.0
        total_economic_cost = 0.0
        days_exceeding_capacity = 0
        peak_active_infections = 0.0
        peak_hospital_demand = 0.0
        total_hospital_overflow = 0.0
        done = False
        while not done:
            action = agent.select_action(state)
            agent.visited_states.add(state)
            agent.visited_state_actions.add((state, action))
            next_state, reward, done, info = environment.step(action)
            agent.update(state, action, float(reward), next_state, done)
            total_reward += float(reward)
            total_economic_cost += float(info["daily_economic_cost"])
            overflow = float(info["hospital_overflow"])
            if overflow > 0.0:
                days_exceeding_capacity += 1
            infected = float(info["infected"])
            demand = float(info["hospital_demand"])
            if infected > peak_active_infections:
                peak_active_infections = infected
            if demand > peak_hospital_demand:
                peak_hospital_demand = demand
            total_hospital_overflow += overflow
            state = next_state
        agent.decay_epsilon()
        rows.append(
            {
                "episode": episode,
                "total_reward": total_reward,
                "total_economic_cost": total_economic_cost,
                "days_exceeding_capacity": days_exceeding_capacity,
                "peak_active_infections": peak_active_infections,
                "peak_hospital_demand": peak_hospital_demand,
                "total_hospital_overflow": total_hospital_overflow,
                "epsilon": epsilon_used,
            }
        )
        if progress and (episode % 250 == 0 or episode == episodes):
            print(
                f"Episode {episode}/{episodes} | "
                f"reward={total_reward:.2f} | "
                f"overflow_days={days_exceeding_capacity} | "
                f"economic_cost={total_economic_cost:.2f} | "
                f"epsilon={epsilon_used:.4f}"
            )
    return pd.DataFrame(rows, columns=HISTORY_COLUMNS)


def build_metadata(environment: EpidemicEnvironment, config: TrainingConfig) -> dict[str, object]:
    """Collect the settings required to interpret and reload a training run."""
    simulation = environment.simulation_config
    rewards = environment.rl_config
    return {
        "simulation": {
            "population": simulation.population,
            "initial_infected": simulation.initial_infected,
            "initial_recovered": simulation.initial_recovered,
            "hospital_capacity": simulation.hospital_capacity,
            "hospitalization_rate": simulation.hospitalization_rate,
            "gamma": simulation.gamma,
            "duration_days": simulation.duration_days,
        },
        "actions": [
            {
                "action_id": action.action_id,
                "name": action.name,
                "beta": action.beta,
                "daily_economic_cost": action.daily_economic_cost,
            }
            for action in simulation.actions
        ],
        "reward_weights": {
            "hospital_overflow_penalty_weight": rewards.hospital_overflow_penalty_weight,
            "economic_cost_penalty_weight": rewards.economic_cost_penalty_weight,
        },
        "state_boundaries": {
            "infection_boundaries": list(rewards.infection_boundaries),
            "susceptible_boundaries": list(rewards.susceptible_boundaries),
        },
        "hyperparameters": {
            "episodes": config.episodes,
            "learning_rate": config.learning_rate,
            "discount_factor": config.discount_factor,
            "initial_epsilon": config.initial_epsilon,
            "minimum_epsilon": config.minimum_epsilon,
            "epsilon_decay": config.epsilon_decay,
            "seed": config.seed,
        },
        "random_seed": config.seed,
        "provisional_hyperparameters": True,
    }


def save_training_outputs(
    environment: EpidemicEnvironment,
    agent: QLearningAgent,
    history: pd.DataFrame,
    output_dir: Path | str = RESULTS_DIR,
) -> dict[str, Path]:
    """Save the episode history, Q-table, metadata, and training charts."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    history_path = destination / "training_history.csv"
    q_table_path = destination / "q_table.json"
    metadata_path = destination / "training_metadata.json"
    history.to_csv(history_path, index=False)
    agent.save(q_table_path)
    metadata_path.write_text(
        json.dumps(build_metadata(environment, agent.config), indent=2),
        encoding="utf-8",
    )
    plot_paths = plot_training_history(history, destination)
    return {
        "history": history_path,
        "q_table": q_table_path,
        "metadata": metadata_path,
        **plot_paths,
    }


def load_metadata(path: Path | str) -> dict[str, object]:
    """Read training metadata JSON."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read training metadata from {source}.") from error
    if not isinstance(payload, dict):
        raise ValueError("Training metadata must be a JSON object.")
    return payload


def configs_from_metadata(
    metadata: dict[str, object],
) -> tuple[SimulationConfig, RLConfig, TrainingConfig]:
    """Rebuild the simulation, reward, and training settings stored in metadata."""
    try:
        simulation_raw = metadata["simulation"]
        action_raw = metadata["actions"]
        reward_raw = metadata["reward_weights"]
        boundary_raw = metadata["state_boundaries"]
        hyper_raw = metadata["hyperparameters"]
        if not isinstance(simulation_raw, dict) or not isinstance(action_raw, list):
            raise TypeError
        if not isinstance(reward_raw, dict) or not isinstance(boundary_raw, dict):
            raise TypeError
        if not isinstance(hyper_raw, dict):
            raise TypeError
        actions = tuple(_action_from_metadata(item) for item in action_raw)
        simulation = SimulationConfig(
            population=simulation_raw["population"],  # type: ignore[arg-type]
            initial_infected=simulation_raw["initial_infected"],  # type: ignore[arg-type]
            initial_recovered=simulation_raw["initial_recovered"],  # type: ignore[arg-type]
            hospital_capacity=simulation_raw["hospital_capacity"],  # type: ignore[arg-type]
            hospitalization_rate=simulation_raw["hospitalization_rate"],  # type: ignore[arg-type]
            gamma=simulation_raw["gamma"],  # type: ignore[arg-type]
            duration_days=simulation_raw["duration_days"],  # type: ignore[arg-type]
            actions=actions,
        )
        rl_config = RLConfig(
            hospital_overflow_penalty_weight=reward_raw["hospital_overflow_penalty_weight"],  # type: ignore[arg-type]
            economic_cost_penalty_weight=reward_raw["economic_cost_penalty_weight"],  # type: ignore[arg-type]
            infection_boundaries=tuple(boundary_raw["infection_boundaries"]),  # type: ignore[arg-type]
            susceptible_boundaries=tuple(boundary_raw["susceptible_boundaries"]),  # type: ignore[arg-type]
        )
        training = TrainingConfig(
            episodes=hyper_raw["episodes"],  # type: ignore[arg-type]
            learning_rate=hyper_raw["learning_rate"],  # type: ignore[arg-type]
            discount_factor=hyper_raw["discount_factor"],  # type: ignore[arg-type]
            initial_epsilon=hyper_raw["initial_epsilon"],  # type: ignore[arg-type]
            minimum_epsilon=hyper_raw["minimum_epsilon"],  # type: ignore[arg-type]
            epsilon_decay=hyper_raw["epsilon_decay"],  # type: ignore[arg-type]
            seed=hyper_raw["seed"],  # type: ignore[arg-type]
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Training metadata is missing a compatible configuration.") from error
    return simulation, rl_config, training


def build_training_config(episodes: int | None, seed: int | None) -> TrainingConfig:
    """Return the default training configuration with optional CLI overrides."""
    if episodes is None and seed is None:
        return DEFAULT_TRAINING_CONFIG
    values: dict[str, int] = {}
    if episodes is not None:
        values["episodes"] = episodes
    if seed is not None:
        values["seed"] = seed
    return TrainingConfig(
        episodes=values.get("episodes", DEFAULT_TRAINING_CONFIG.episodes),
        learning_rate=DEFAULT_TRAINING_CONFIG.learning_rate,
        discount_factor=DEFAULT_TRAINING_CONFIG.discount_factor,
        initial_epsilon=DEFAULT_TRAINING_CONFIG.initial_epsilon,
        minimum_epsilon=DEFAULT_TRAINING_CONFIG.minimum_epsilon,
        epsilon_decay=DEFAULT_TRAINING_CONFIG.epsilon_decay,
        seed=values.get("seed", DEFAULT_TRAINING_CONFIG.seed),
    )


def main() -> None:
    """Train on the default epidemic task and save the results."""
    arguments = _parse_args()
    config = build_training_config(arguments.episodes, arguments.seed)
    environment = EpidemicEnvironment()
    agent = QLearningAgent(environment.available_actions, config)
    started = time.perf_counter()
    history = train_agent(environment, agent)
    elapsed = time.perf_counter() - started
    paths = save_training_outputs(environment, agent, history)
    recent = history.tail(min(100, len(history)))
    print(f"Training time: {elapsed:.2f} seconds")
    print(f"Episodes: {len(history)}")
    print(f"Last episode reward: {float(history.iloc[-1]['total_reward']):.4f}")
    print(f"Mean reward over the last {len(recent)} episodes: {float(recent['total_reward'].mean()):.4f}")
    print(f"Final epsilon: {agent.epsilon:.4f}")
    for name, path in paths.items():
        print(f"{name}: {path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a tabular Q-learning lockdown agent.")
    parser.add_argument("--episodes", type=int, default=None, help="Override the number of episodes.")
    parser.add_argument("--seed", type=int, default=None, help="Override the random seed.")
    return parser.parse_args()


def _action_from_metadata(value: object) -> LockdownAction:
    if not isinstance(value, dict):
        raise TypeError("Each action definition must be an object.")
    return LockdownAction(
        action_id=value["action_id"],  # type: ignore[arg-type]
        name=value["name"],  # type: ignore[arg-type]
        beta=value["beta"],  # type: ignore[arg-type]
        daily_economic_cost=value["daily_economic_cost"],  # type: ignore[arg-type]
    )


if __name__ == "__main__":
    main()
