"""Frozen-policy robustness and reserved held-out evaluation for Pandemic-RL.

Training uses only the default development scenario. Evaluation can change the
reporting delay, outbreak scenario, or both, but never updates the learned
policy. The final protocol is fixed before the development results are run.
This module does not change SIR, reward definitions, or ordinary model loading.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import time

import pandas as pd

from comparison_config import tuned_training_config
from config import RESULTS_DIR, NO_LOCKDOWN, PARTIAL_LOCKDOWN, STRICT_LOCKDOWN
from delayed_config import ObservationConfig, REPORTING_DELAYS
from delayed_environment import DelayedObservationEnvironment
from delayed_experiments import evaluate_delayed_policy
from evaluate_agent import validate_q_table_for_environment
from policies import FixedPolicy, QLearningPolicy, ThresholdPolicy
from q_learning import QLearningAgent
from rl_config import DEFAULT_RL_CONFIG
from train import train_agent
from tuning_config import DEVELOPMENT_SCENARIOS, HELD_OUT_SCENARIOS, TUNING_SEEDS, build_scenario


METRICS = (
    "total_reward", "peak_active_infections", "peak_hospital_demand",
    "days_exceeding_capacity", "total_hospital_overflow", "total_economic_cost",
    "lockdown_level_changes",
)
TRAIN_SCENARIO = "default"
BASELINE_ACTIONS = (NO_LOCKDOWN, PARTIAL_LOCKDOWN, STRICT_LOCKDOWN)


@dataclass(frozen=True)
class ExperimentPlan:
    training_delays: tuple[int, ...] = (0, 3, 7)
    evaluation_delays: tuple[int, ...] = REPORTING_DELAYS
    seeds: tuple[int, ...] = TUNING_SEEDS
    development_scenarios: tuple[str, ...] = DEVELOPMENT_SCENARIOS
    episodes: int = 1500
    smoke: bool = False

    def __post_init__(self):
        for values, name in ((self.training_delays, "training delays"),
                             (self.evaluation_delays, "evaluation delays"),
                             (self.seeds, "seeds"),
                             (self.development_scenarios, "scenarios")):
            if not values or len(values) != len(set(values)):
                raise ValueError(f"{name} must be nonempty and unique")
        if any(type(d) is not int or d not in REPORTING_DELAYS
               for d in self.training_delays + self.evaluation_delays):
            raise ValueError("Use defined reporting delays only.")
        if not set(self.training_delays) <= set(self.evaluation_delays):
            raise ValueError("Every training delay needs its matched evaluation.")
        if any(type(s) is not int or s < 0 for s in self.seeds):
            raise ValueError("Seeds must be nonnegative integers.")
        if TRAIN_SCENARIO not in self.development_scenarios or not set(self.development_scenarios) <= set(DEVELOPMENT_SCENARIOS):
            raise ValueError("Development plan must include default and no held-out scenarios.")
        if type(self.episodes) is not int or self.episodes < 1:
            raise ValueError("Episodes must be a positive integer.")

    @property
    def training_count(self):
        return len(self.training_delays) * 2 * len(self.seeds)

    def evaluation_count(self, scenarios):
        return len(scenarios) * (self.training_count * len(self.evaluation_delays)
                                + len(self.evaluation_delays) + len(BASELINE_ACTIONS))


def full_plan():
    return ExperimentPlan(episodes=tuned_training_config(TUNING_SEEDS[0]).episodes)


def smoke_plan():
    return ExperimentPlan(training_delays=(0,), evaluation_delays=(0, 5),
                          seeds=(42,), development_scenarios=("default", "faster_transmission"),
                          episodes=2, smoke=True)


def make_environment(scenario, delay, use_trend):
    return DelayedObservationEnvironment(build_scenario(scenario), DEFAULT_RL_CONFIG,
                                         ObservationConfig(delay_days=delay, use_trend=use_trend))


def json_ready(value):
    """Canonical JSON-compatible version of dataclass dictionaries and tuples."""
    return json.loads(json.dumps(value, allow_nan=False))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def threshold_settings():
    payload = read_json(RESULTS_DIR / "comparison" / "selected_threshold.json")
    policy = ThresholdPolicy(float(payload["lower"]), float(payload["upper"]))
    return {"lower": policy.lower, "upper": policy.upper}


def protocol(plan):
    # Held-out scenario names/settings were fixed earlier in tuning_config.py.
    # A smoke run is never eligible for final evaluation.
    return json_ready({
        "protocol_version": 1,
        "plan": asdict(plan),
        "training_scenario": TRAIN_SCENARIO,
        "simulation_configs": {name: asdict(build_scenario(name)) for name in
                               (*plan.development_scenarios, *HELD_OUT_SCENARIOS)},
        "reward_and_bins": asdict(DEFAULT_RL_CONFIG),
        "training_configs": {str(seed): asdict(replace(tuned_training_config(seed), episodes=plan.episodes))
                             for seed in plan.seeds},
        "observation_configs": {f"{delay}_{int(trend)}": ObservationConfig(delay_days=delay, use_trend=trend).to_metadata()
                                for delay in plan.evaluation_delays for trend in (False, True)},
        "threshold": threshold_settings(),
        "held_out_scenarios": list(HELD_OUT_SCENARIOS),
        "notes": ["Train only in default; change delay/scenario only during greedy evaluation.",
                  "The same trained model is reused across evaluation conditions; rows are paired, not independent.",
                  "The original strict observation-metadata check is unchanged. Delay mismatch is intentional here.",
                  "Fixed policies ignore delay and are evaluated once per scenario.",
                  "Unseen states use the existing agent's zero-value/tie-breaking behavior.",
                  "Reward is immediate during training and uses the true post-action state.",
                  "All parameters are synthetic; no real-world forecasting or policy claims."],
    })


def prepare_run(directory, plan, resume=False):
    directory = Path(directory)
    expected = protocol(plan)
    if resume:
        if read_json(directory / "protocol.json") != expected:
            raise ValueError("Saved protocol differs; use a new run rather than mixing results.")
    else:
        directory.mkdir(parents=True, exist_ok=False)
        write_json(directory / "protocol.json", expected)
    (directory / "models").mkdir(exist_ok=True)
    return directory, expected


def model_id(delay, use_trend, seed):
    return f"delay{delay}_trend{int(use_trend)}_seed{seed}"


def model_settings(plan, delay, use_trend, seed):
    return json_ready({
        "training_scenario": TRAIN_SCENARIO,
        "simulation": asdict(build_scenario(TRAIN_SCENARIO)),
        "rl": asdict(DEFAULT_RL_CONFIG),
        "observation": ObservationConfig(delay_days=delay, use_trend=use_trend).to_metadata(),
        "training": asdict(replace(tuned_training_config(seed), episodes=plan.episodes)),
    })


def save_model(agent, path, settings):
    q_path = path / "q_table.json"
    agent.save(q_path)
    write_json(path / "metadata.json", {
        "settings": settings, "q_table_sha256": digest(q_path),
        "visited_states": [list(state) for state in sorted(agent.visited_states)],
        "visited_state_actions": [[list(state), action] for state, action in sorted(agent.visited_state_actions)],
        "final_epsilon": agent.epsilon,
    })


def load_model(plan, path, delay, use_trend, seed):
    meta = read_json(path / "metadata.json")
    settings = model_settings(plan, delay, use_trend, seed)
    if meta["settings"] != settings or digest(path / "q_table.json") != meta["q_table_sha256"]:
        raise ValueError(f"Model settings or Q-table hash do not match: {path}")
    env = make_environment(TRAIN_SCENARIO, delay, use_trend)
    agent = QLearningAgent(env.available_actions, replace(tuned_training_config(seed), episodes=plan.episodes))
    agent.load(path / "q_table.json")
    agent.visited_states = {tuple(s) for s in meta["visited_states"]}
    agent.visited_state_actions = {(tuple(s), a) for s, a in meta["visited_state_actions"]}
    agent.epsilon = float(meta["final_epsilon"])
    if not set(agent.q_table) <= set(agent.visited_states):
        raise ValueError("Visited-state metadata must cover all trained Q-table states.")
    if any(state not in agent.visited_states or action not in agent.actions
           for state, action in agent.visited_state_actions):
        raise ValueError("Invalid visited state-action metadata.")
    env.reset()
    validate_q_table_for_environment(agent, env)
    return agent


def train_models(directory, plan):
    """Train each policy once; only complete, validated model folders are reused."""
    models = directory / "models"
    count = 0
    for delay in plan.training_delays:
        for trend in (False, True):
            for seed in plan.seeds:
                name = model_id(delay, trend, seed)
                path = models / name
                count += 1
                if path.exists():
                    load_model(plan, path, delay, trend, seed)
                    print(f"{count}/{plan.training_count} | {name} | resumed", flush=True)
                    continue
                start = time.perf_counter()
                env = make_environment(TRAIN_SCENARIO, delay, trend)
                training = replace(tuned_training_config(seed), episodes=plan.episodes)
                agent = QLearningAgent(env.available_actions, training)
                train_agent(env, agent, progress=False)
                staging = models / (name + ".partial")
                staging.mkdir(exist_ok=True)
                save_model(agent, staging, model_settings(plan, delay, trend, seed))
                load_model(plan, staging, delay, trend, seed)
                staging.rename(path)
                print(f"{count}/{plan.training_count} | {name} | {time.perf_counter()-start:.2f}s", flush=True)


def evaluate_frozen(agent, environment, use_trend):
    """Allow intentional delay variation, but never allow incompatible state bins."""
    if environment.observation_config != ObservationConfig(delay_days=environment.observation_config.delay_days, use_trend=use_trend):
        raise ValueError("Observation representation or trend definition changed.")
    if environment.rl_config != DEFAULT_RL_CONFIG or tuple(environment.available_actions) != tuple(agent.actions):
        raise ValueError("Reward/bin/action definitions are incompatible.")
    environment.reset()
    validate_q_table_for_environment(agent, environment)
    before = (deepcopy(agent.q_table), set(agent.visited_states), set(agent.visited_state_actions),
              agent.epsilon, agent.rng.getstate())
    policy = QLearningPolicy(agent, "q_trend" if use_trend else "q_no_trend", "Frozen Q-learning")
    summary = evaluate_delayed_policy(environment, policy)
    after = (agent.q_table, agent.visited_states, agent.visited_state_actions, agent.epsilon, agent.rng.getstate())
    if before != after:
        raise RuntimeError("Frozen evaluation changed the agent.")
    return summary


def check_metrics(summary):
    for metric in METRICS:
        if not math.isfinite(float(summary[metric])):
            raise ValueError(f"Non-finite metric: {metric}")
    expected = -(summary["total_hospital_overflow"] + summary["total_economic_cost"])
    if not math.isclose(summary["total_reward"], expected, rel_tol=1e-9, abs_tol=1e-7):
        raise ValueError("Reward differs from the fixed reference objective.")


def evaluate_models(directory, plan, phase, scenarios):
    """Evaluate saved policies without calling training, in one named phase."""
    if phase == "development":
        if tuple(scenarios) != plan.development_scenarios:
            raise ValueError("Development scenarios differ from protocol.")
    elif phase == "held_out":
        if plan.smoke or plan != full_plan() or tuple(scenarios) != HELD_OUT_SCENARIOS:
            raise ValueError("Held-out evaluation requires the complete frozen protocol.")
    else:
        raise ValueError("Unknown evaluation phase.")
    saved = read_json(directory / "protocol.json")
    if saved != protocol(plan):
        raise ValueError("Protocol mismatch; no evaluation performed.")
    destination = directory / phase
    if destination.exists():
        raise FileExistsError(f"Evaluation already exists: {destination}")
    # Publish the complete result directory only after every evaluation succeeds.
    staging = directory / f"{phase}.partial_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    staging.mkdir(exist_ok=False)
    rows = []
    for delay in plan.training_delays:
        for trend in (False, True):
            for seed in plan.seeds:
                name = model_id(delay, trend, seed)
                agent = load_model(plan, directory / "models" / name, delay, trend, seed)
                matched = evaluate_frozen(agent, make_environment(TRAIN_SCENARIO, delay, trend), trend)
                check_metrics(matched)
                for scenario in scenarios:
                    for evaluation_delay in plan.evaluation_delays:
                        env = make_environment(scenario, evaluation_delay, trend)
                        summary = (matched if scenario == TRAIN_SCENARIO and evaluation_delay == delay
                                   else evaluate_frozen(agent, env, trend))
                        check_metrics(summary)
                        rows.append({"phase": phase, "model_id": name, "seed": seed,
                                     "policy_id": "q_trend" if trend else "q_no_trend",
                                     "training_scenario": TRAIN_SCENARIO, "training_delay": delay,
                                     "evaluation_scenario": scenario, "evaluation_delay": evaluation_delay,
                                     "delay_invariant": False,
                                     **summary,
                                     **{f"matched_{metric}": matched[metric] for metric in METRICS},
                                     **{f"delta_{metric}": summary[metric]-matched[metric] for metric in METRICS}})
                print(f"{phase} | evaluated {name}", flush=True)
    threshold = ThresholdPolicy(**saved["threshold"])
    for scenario in scenarios:
        for delay in plan.evaluation_delays:
            summary = evaluate_delayed_policy(make_environment(scenario, delay, False), threshold)
            check_metrics(summary)
            rows.append({"phase": phase, "policy_id": "threshold", "evaluation_scenario": scenario,
                         "evaluation_delay": delay, "delay_invariant": False, **summary})
        for action in BASELINE_ACTIONS:
            policy = FixedPolicy(action)
            summary = evaluate_delayed_policy(make_environment(scenario, 0, False), policy)
            check_metrics(summary)
            rows.append({"phase": phase, "policy_id": policy.policy_id, "evaluation_scenario": scenario,
                         "evaluation_delay": None, "delay_invariant": True, **summary})
    frame = pd.DataFrame(rows)
    if len(frame) != plan.evaluation_count(scenarios):
        raise RuntimeError("Evaluation count does not match protocol.")
    frame.to_csv(staging / "individual_results.csv", index=False)
    aggregate_results(frame).to_csv(staging / "aggregated_results.csv", index=False)
    paired_trend_differences(frame).to_csv(staging / "paired_trend_differences.csv", index=False)
    write_json(staging / "summary.json", {"phase": phase, "evaluations": len(frame),
                "q_evaluations": int(frame.model_id.notna().sum()),
                "notes": "Delta = shifted evaluation minus same agent's matched default evaluation; negative reward delta means worse reward. Fixed policies are delay-invariant, recorded once per scenario."})
    staging.rename(destination)
    return frame


def aggregate_results(frame):
    records = []
    keys = ["phase", "policy_id", "training_delay", "evaluation_scenario", "evaluation_delay"]
    for labels, group in frame.groupby(keys, dropna=False, sort=False):
        row = dict(zip(keys, labels))
        row.update(n_runs=len(group), n_training_seeds=group.seed.nunique())
        for metric in (*METRICS, "unseen_state_encounters", "delta_total_reward", "delta_total_hospital_overflow", "delta_total_economic_cost"):
            values = group[metric].dropna() if metric in group else pd.Series(dtype=float)
            row[f"mean_{metric}"] = values.mean() if len(values) else None
            row[f"std_{metric}_across_seeds"] = values.std(ddof=1) if group.seed.nunique() > 1 else None
        records.append(row)
    return pd.DataFrame(records)


def paired_trend_differences(frame):
    keys = ["phase", "training_delay", "evaluation_scenario", "evaluation_delay", "seed"]
    paired = frame[frame.policy_id == "q_trend"].merge(frame[frame.policy_id == "q_no_trend"],
                    on=keys, suffixes=("_trend", "_no_trend"), validate="one_to_one")
    out = paired[keys].copy()
    for metric in (*METRICS, "delta_total_reward"):
        out[f"trend_minus_no_trend_{metric}"] = paired[f"{metric}_trend"] - paired[f"{metric}_no_trend"]
    return out


def run_development(directory, plan, resume=False):
    directory, _ = prepare_run(directory, plan, resume)
    start = time.perf_counter()
    print(f"Planned: {plan.training_count} trainings, {plan.evaluation_count(plan.development_scenarios)} development evaluations.", flush=True)
    if (directory / "development" / "summary.json").exists():
        raise FileExistsError("Completed development results already exist.")
    train_models(directory, plan)
    frame = evaluate_models(directory, plan, "development", plan.development_scenarios)
    print(f"Completed {len(frame)} development evaluations in {time.perf_counter()-start:.2f}s. Outputs: {directory}")
    return frame


def run_held_out(directory):
    directory = Path(directory)
    plan = full_plan()
    if not (directory / "development" / "summary.json").is_file():
        raise ValueError("First complete and review the development run.")
    # No calls to train_models or train_agent in this path.
    frame = evaluate_models(directory, plan, "held_out", HELD_OUT_SCENARIOS)
    print(f"Completed {len(frame)} held-out evaluations. Outputs: {directory / 'held_out'}")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--development", action="store_true")
    mode.add_argument("--resume", type=Path, metavar="RUN_DIRECTORY", help="Resume an interrupted full training run.")
    mode.add_argument("--held-out", type=Path, metavar="RUN_DIRECTORY", help="Evaluate frozen models on reserved scenarios, without training.")
    args = parser.parse_args()
    if args.held_out:
        run_held_out(args.held_out)
        return
    if args.resume:
        run_development(args.resume, full_plan(), resume=True)
        return
    plan = smoke_plan() if args.smoke else full_plan()
    prefix = "smoke" if args.smoke else "development"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_development(RESULTS_DIR / "robustness" / f"{prefix}_{stamp}", plan)


if __name__ == "__main__":
    main()
