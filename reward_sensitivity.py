"""Development-only sensitivity analysis for the Pandemic-RL project.

Run with --smoke first. Each run writes to a new subdirectory; existing
research outputs are never replaced. Hospital weights change, economic
weight stays 1.0. Compare health/cost separately and use a common reference
score (weights 1,1) when comparing across different objectives.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import json
import math
from pathlib import Path
import time

import pandas as pd

from comparison_config import assert_development_scenarios, tuned_training_config
from config import RESULTS_DIR
from delayed_config import DEVELOPMENT_SCENARIOS, TUNING_SEEDS, ObservationConfig
from delayed_environment import DelayedObservationEnvironment
from delayed_experiments import evaluate_delayed_policy
from policies import QLearningPolicy, ThresholdPolicy
from q_learning import QLearningAgent
from rl_config import DEFAULT_RL_CONFIG
from train import train_agent
from tuning_config import build_scenario


METRICS = (
    "total_reward", "reference_reward", "peak_active_infections",
    "peak_hospital_demand", "days_exceeding_capacity", "total_hospital_overflow",
    "total_economic_cost", "lockdown_level_changes",
)


def run(weights, delays, scenarios, seeds, episodes, destination):
    weights, delays, scenarios, seeds = map(tuple, (weights, delays, scenarios, seeds))
    assert_development_scenarios(scenarios)
    if not weights or any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("Hospital weights must be finite and positive.")
    if not delays or any(d < 0 for d in delays):
        raise ValueError("Delays must be nonnegative integers.")
    if not scenarios or not seeds or episodes <= 0:
        raise ValueError("Scenarios, seeds and positive episodes are required.")
    if any(len(set(v)) != len(v) for v in (weights, delays, scenarios, seeds)):
        raise ValueError("Duplicate experiment settings are not permitted.")
    root = (RESULTS_DIR / "reward_sensitivity").resolve()
    destination = Path(destination).resolve()
    if destination.parent != root:
        raise ValueError("Use a new direct subdirectory of results/reward_sensitivity.")
    destination.mkdir(parents=True, exist_ok=False)
    threshold_settings = json.loads((RESULTS_DIR / "comparison" / "selected_threshold.json").read_text(encoding="utf-8"))
    threshold = ThresholdPolicy(float(threshold_settings["lower"]), float(threshold_settings["upper"]))
    metadata = {
        "hospital_weights": weights, "economic_weight": 1.0, "delays": delays,
        "development_scenarios": scenarios, "seeds": seeds, "episodes": episodes,
        "training_config_reference": asdict(tuned_training_config(seeds[0])),
        "threshold": threshold_settings,
        "trend_settings": ObservationConfig(delay_days=0, use_trend=True).to_metadata(),
        "scope": "Development only; independently retrain per weight, scenario, seed and observation condition. No held-out evaluation.",
        "reference_reward": "-(overflow bed-days + economic cost); common weights 1,1",
        "threshold_note": "Threshold settings stay fixed across weights; deterministic, one run per scenario and delay and weight. Not reoptimized for each objective.",
        "reward_timing": "Immediate true post-action overflow and economic cost; observations may be delayed.",
    }
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    rows = []
    start = time.perf_counter()
    n_q = len(weights) * len(delays) * len(scenarios) * len(seeds) * 2
    n_threshold = len(weights) * len(delays) * len(scenarios)
    print(f"Planned: {n_q} training runs + {n_threshold} threshold evaluations.", flush=True)

    def add_row(weight, delay, scenario, seed, policy_id, env, policy):
        summary = evaluate_delayed_policy(env, policy)
        overflow = float(summary["total_hospital_overflow"])
        cost = float(summary["total_economic_cost"])
        expected = -(weight * overflow + cost)
        if not math.isclose(float(summary["total_reward"]), expected, rel_tol=1e-9, abs_tol=1e-7):
            raise RuntimeError("Reward does not match the weighted objective.")
        rows.append({"hospital_weight": weight, "economic_weight": 1.0,
                     "delay": delay, "scenario": scenario, "seed": seed,
                     "policy_id": policy_id, **summary,
                     "reference_reward": -(overflow + cost)})
        pd.DataFrame(rows).to_csv(destination / "individual_results.csv", index=False)
        print(f"{len(rows)}/{n_q+n_threshold} | w={weight:g} | delay={delay} | {scenario} | {policy_id} | seed={seed} | reward={expected:.2f}", flush=True)

    for weight in weights:
        rl = replace(DEFAULT_RL_CONFIG, hospital_overflow_penalty_weight=weight,
                     economic_cost_penalty_weight=1.0)
        for delay in delays:
            for scenario in scenarios:
                for use_trend, policy_id in ((False, "q_no_trend"), (True, "q_trend")):
                    for seed in seeds:
                        env = DelayedObservationEnvironment(build_scenario(scenario), rl,
                                    ObservationConfig(delay_days=delay, use_trend=use_trend))
                        training = replace(tuned_training_config(seed), episodes=episodes)
                        agent = QLearningAgent(env.available_actions, training)
                        train_agent(env, agent, progress=False)
                        policy = QLearningPolicy(agent, policy_id, policy_id)
                        add_row(weight, delay, scenario, seed, policy_id, env, policy)
                env = DelayedObservationEnvironment(build_scenario(scenario), rl,
                            ObservationConfig(delay_days=delay, use_trend=False))
                add_row(weight, delay, scenario, None, "threshold_fixed", env, threshold)

    frame = pd.DataFrame(rows)
    if len(frame) != n_q + n_threshold:
        raise RuntimeError("Unexpected experiment count.")
    aggregated = []
    for (weight, delay, policy_id), group in frame.groupby(["hospital_weight", "delay", "policy_id"]):
        record = {"hospital_weight": weight, "delay": delay, "policy_id": policy_id,
                  "n_runs": len(group), "n_scenarios": group["scenario"].nunique(),
                  "n_training_seeds": group["seed"].nunique()}
        for metric in METRICS:
            record[f"mean_{metric}"] = group[metric].mean()
            record[f"std_{metric}_across_scenarios"] = group.groupby("scenario")[metric].mean().std(ddof=1)
            record[f"std_{metric}_across_seeds"] = group.groupby("seed")[metric].mean().std(ddof=1) if policy_id != "threshold_fixed" else None
        aggregated.append(record)
    pd.DataFrame(aggregated).to_csv(destination / "aggregated_results.csv", index=False)
    # Paired differences within each weight: both agents share seed and scenario.
    pairs = frame[frame["policy_id"] == "q_trend"].merge(
        frame[frame["policy_id"] == "q_no_trend"],
        on=["hospital_weight", "delay", "scenario", "seed"], suffixes=("_trend", "_no_trend"), validate="one_to_one")
    pair_keys = ["hospital_weight", "delay", "scenario", "seed"]
    differences = pairs[pair_keys].copy()
    for metric in METRICS:
        differences[f"delta_{metric}"] = pairs[f"{metric}_trend"] - pairs[f"{metric}_no_trend"]
    differences.to_csv(destination / "paired_trend_differences.csv", index=False)
    metadata.update({"completed_runs": len(frame), "elapsed_seconds": time.perf_counter()-start})
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Completed {len(frame)} evaluations in {metadata['elapsed_seconds']:.2f} seconds.")
    print(f"Outputs: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--weights", nargs="+", type=float, default=[0.5, 1.0, 2.0, 5.0])
    parser.add_argument("--delays", nargs="+", type=int, default=[0, 5, 7])
    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root = RESULTS_DIR / "reward_sensitivity"
    if args.smoke:
        run((1.0, 2.0), (0, 5), ("default",), (42,), 2, root / f"smoke_{stamp}")
    else:
        episodes = tuned_training_config(TUNING_SEEDS[0]).episodes
        run(args.weights, args.delays, DEVELOPMENT_SCENARIOS, TUNING_SEEDS, episodes, root / f"development_{stamp}")


if __name__ == "__main__":
    main()
