"""Evaluate a trained Q-learning agent with exploration turned off.

Action choices use only the discrete state returned by the environment.
Diagnostic fields such as hospital overflow are recorded after the action;
they are not an input to the policy.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from config import RESULTS_DIR
from environment import EpidemicEnvironment
from q_learning import QLearningAgent
from train import configs_from_metadata, load_metadata
from visualization import plot_hospital_demand, plot_lockdown_actions


def evaluate_policy(
    environment: EpidemicEnvironment,
    agent: QLearningAgent,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Run one greedy episode and return its daily trajectory and summary.

    The summary uses the same post-action quantities as training. Day zero is
    not included because no action has been selected yet.
    """
    state = environment.reset()
    rows: list[dict[str, float | int | str]] = []
    total_reward = 0.0
    total_economic_cost = 0.0
    days_exceeding_capacity = 0
    peak_active_infections = 0.0
    peak_hospital_demand = 0.0
    total_hospital_overflow = 0.0
    unseen_state_encounters = 0
    done = False
    while not done:
        if state not in agent.visited_states:
            unseen_state_encounters += 1
        action = agent.select_greedy_action(state)
        next_state, reward, done, info = environment.step(action)
        overflow = float(info["hospital_overflow"])
        infected = float(info["infected"])
        demand = float(info["hospital_demand"])
        cost = float(info["daily_economic_cost"])
        total_reward += float(reward)
        total_economic_cost += cost
        total_hospital_overflow += overflow
        if overflow > 0.0:
            days_exceeding_capacity += 1
        if infected > peak_active_infections:
            peak_active_infections = infected
        if demand > peak_hospital_demand:
            peak_hospital_demand = demand
        rows.append(
            {
                "day": info["day"],
                "discrete_state": json.dumps(list(state)),
                "state_before": json.dumps(list(state)),
                "state_after": json.dumps(list(next_state)),
                "action": action,
                "lockdown_action": info["lockdown_action"],
                "susceptible": info["susceptible"],
                "infected": info["infected"],
                "recovered": info["recovered"],
                "hospital_demand": info["hospital_demand"],
                "hospital_overflow": overflow,
                "daily_economic_cost": cost,
                "reward": float(reward),
            }
        )
        state = next_state
    summary: dict[str, float | int] = {
        "peak_active_infections": peak_active_infections,
        "peak_hospital_demand": peak_hospital_demand,
        "days_exceeding_capacity": days_exceeding_capacity,
        "total_hospital_overflow": total_hospital_overflow,
        "total_economic_cost": total_economic_cost,
        "total_reward": total_reward,
        "unseen_state_encounters": unseen_state_encounters,
    }
    return pd.DataFrame(rows), summary


def load_trained_agent(
    metadata_path: Path | str,
    q_table_path: Path | str,
) -> tuple[EpidemicEnvironment, QLearningAgent]:
    """Rebuild the saved task and load a compatible Q-table."""
    metadata = load_metadata(metadata_path)
    simulation, rl_config, training = configs_from_metadata(metadata)
    environment = EpidemicEnvironment(simulation, rl_config)
    agent = QLearningAgent(environment.available_actions, training)
    agent.load(q_table_path)
    validate_q_table_for_environment(agent, environment)
    return environment, agent


def validate_q_table_for_environment(
    agent: QLearningAgent,
    environment: EpidemicEnvironment,
) -> None:
    """Reject a Q-table whose states do not match this environment's bins.

    The current environment state is ``(infected_bin, susceptible_bin)``, or
    that pair plus a trend bin when the environment reports one. Every saved
    state must have that length. Each bin must lie inside the configured range.

    Raises:
        ValueError: If a saved state has a different dimension or an impossible bin.
    """
    dimension = len(environment.current_state())
    infection_bins = environment.rl_config.infection_bin_count
    susceptible_bins = environment.rl_config.susceptible_bin_count
    for state in agent.q_table:
        if len(state) != dimension:
            raise ValueError(
                f"Saved state {list(state)} has dimension {len(state)}; "
                f"this environment uses dimension {dimension}."
            )
        if not 0 <= state[0] < infection_bins:
            raise ValueError(
                f"Infected bin {state[0]} is outside the configured boundaries "
                f"(0 through {infection_bins - 1})."
            )
        if dimension >= 2 and not 0 <= state[1] < susceptible_bins:
            raise ValueError(
                f"Susceptible bin {state[1]} is outside the configured boundaries "
                f"(0 through {susceptible_bins - 1})."
            )
        trend_bins = getattr(environment, "trend_bin_count", None)
        if trend_bins is not None and dimension >= 3 and not 0 <= state[2] < trend_bins:
            raise ValueError(
                f"Trend bin {state[2]} is outside the configured categories "
                f"(0 through {trend_bins - 1})."
            )


def save_evaluation_outputs(
    trajectory: pd.DataFrame,
    summary: dict[str, float | int],
    hospital_capacity: float,
    output_dir: Path | str = RESULTS_DIR,
) -> dict[str, Path]:
    """Save the greedy trajectory, summary, and evaluation charts."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    trajectory_path = destination / "evaluation_trajectory.csv"
    summary_path = destination / "evaluation_summary.json"
    hospital_path = destination / "evaluation_hospital_demand.png"
    actions_path = destination / "evaluation_actions.png"
    trajectory.to_csv(trajectory_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_hospital_demand(trajectory, hospital_capacity, hospital_path)
    plot_lockdown_actions(trajectory, actions_path)
    return {
        "trajectory": trajectory_path,
        "summary": summary_path,
        "hospital_demand": hospital_path,
        "actions": actions_path,
    }


def main() -> None:
    """Load the trained agent, run one greedy episode, and save the outputs."""
    arguments = _parse_args()
    started = time.perf_counter()
    environment, agent = load_trained_agent(arguments.metadata, arguments.q_table)
    trajectory, summary = evaluate_policy(environment, agent)
    elapsed = time.perf_counter() - started
    paths = save_evaluation_outputs(
        trajectory,
        summary,
        environment.simulation_config.hospital_capacity,
        arguments.output_dir,
    )
    print(f"Evaluation time: {elapsed:.2f} seconds")
    print(f"Peak active infections: {summary['peak_active_infections']:.4f}")
    print(f"Peak hospital demand: {summary['peak_hospital_demand']:.4f}")
    print(f"Days exceeding hospital capacity: {summary['days_exceeding_capacity']}")
    print(f"Total hospital overflow in bed-days: {summary['total_hospital_overflow']:.4f}")
    print(f"Total economic cost: {summary['total_economic_cost']:.4f}")
    print(f"Total undiscounted reward: {summary['total_reward']:.4f}")
    for name, path in paths.items():
        print(f"{name}: {path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained Q-learning lockdown agent.")
    parser.add_argument("--metadata", type=Path, default=RESULTS_DIR / "training_metadata.json")
    parser.add_argument("--q-table", type=Path, default=RESULTS_DIR / "q_table.json")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    main()
