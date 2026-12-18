"""Fast regression tests for frozen-policy experiments; no actual held-out run."""
import json
from dataclasses import replace
from pathlib import Path
import math

import pandas as pd
import pytest

import robustness_experiments as robustness
from training_config import TrainingConfig


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    root = tmp_path / "results"
    comparison = root / "comparison"
    comparison.mkdir(parents=True)
    (comparison / "selected_threshold.json").write_text(
        json.dumps({"lower": .075, "upper": .10}), encoding="utf-8")
    (root / "q_table.json").write_bytes(b"previous result")
    monkeypatch.setattr(robustness, "RESULTS_DIR", root)
    monkeypatch.setattr(robustness, "tuned_training_config",
                        lambda seed: TrainingConfig(seed=seed, episodes=1500,
                            learning_rate=.05, discount_factor=.9, epsilon_decay=.998))
    return root


@pytest.fixture
def completed(isolated):
    run = isolated / "robustness" / "test_run"
    plan = robustness.smoke_plan()
    frame = robustness.run_development(run, plan)
    return run, plan, frame


def test_plan_counts_and_heldout_guard():
    plan = robustness.ExperimentPlan()
    assert plan.training_count == 30
    assert plan.evaluation_count(plan.development_scenarios) == 474
    assert plan.evaluation_count(robustness.HELD_OUT_SCENARIOS) == 316
    with pytest.raises(ValueError):
        replace(plan, development_scenarios=("default", robustness.HELD_OUT_SCENARIOS[0]))
    with pytest.raises(ValueError):
        replace(plan, evaluation_delays=(0, 1))


def test_complete_smoke_and_output_isolation(completed, isolated):
    run, plan, frame = completed
    assert len(frame) == 18
    assert frame.model_id.notna().sum() == 8
    assert len(list((run / "models").glob("*/metadata.json"))) == 2
    assert set(frame.evaluation_scenario) == set(plan.development_scenarios)
    assert set(frame.phase) == {"development"}
    assert not (run / "held_out").exists()
    assert (isolated / "q_table.json").read_bytes() == b"previous result"
    assert frame[frame.delay_invariant].evaluation_delay.isna().all()
    assert len(frame[frame.delay_invariant]) == 6
    assert (frame.total_reward + frame.total_hospital_overflow + frame.total_economic_cost).abs().max() < 1e-7
    with pytest.raises(FileExistsError):
        robustness.run_development(run, plan)


def test_matched_deltas_and_paired_comparison(completed):
    run, _, frame = completed
    q = frame[frame.model_id.notna()]
    matched = q[(q.evaluation_scenario == "default") & (q.training_delay == q.evaluation_delay)]
    assert len(matched) == 2
    assert matched.delta_total_reward.abs().max() < 1e-9
    assert (q.total_reward - q.matched_total_reward - q.delta_total_reward).abs().max() < 1e-9
    pairs = pd.read_csv(run / "development" / "paired_trend_differences.csv")
    assert len(pairs) == 4
    keys = ["phase", "training_delay", "evaluation_scenario", "evaluation_delay", "seed"]
    assert not pairs.duplicated(keys).any()
    a = q[q.policy_id == "q_trend"].merge(q[q.policy_id == "q_no_trend"], on=keys, suffixes=("_t", "_n"))
    comparison = pairs.merge(a, on=keys)
    assert comparison.trend_minus_no_trend_total_reward.tolist() == pytest.approx(
        (comparison.total_reward_t - comparison.total_reward_n).tolist())


def test_model_reload_and_frozen_shift(completed):
    run, plan, _ = completed
    model = run / "models" / robustness.model_id(0, True, 42)
    agent = robustness.load_model(plan, model, 0, True, 42)
    before = model.joinpath("q_table.json").read_bytes()
    assert agent.visited_states
    result = robustness.evaluate_frozen(agent, robustness.make_environment("faster_transmission", 5, True), True)
    assert math.isfinite(result["total_reward"])
    assert model.joinpath("q_table.json").read_bytes() == before
    with pytest.raises(ValueError):
        robustness.evaluate_frozen(agent, robustness.make_environment("default", 5, False), True)


def test_full_protocol_rejects_smoke_for_held_out(completed, monkeypatch):
    run, _, _ = completed
    def forbidden(*args, **kwargs):
        pytest.fail("Held-out evaluation attempted to train")
    monkeypatch.setattr(robustness, "train_agent", forbidden)
    with pytest.raises(ValueError):
        robustness.run_held_out(run)
    assert not (run / "held_out").exists()


def test_resume_loads_completed_models_and_rejects_tampering(completed, monkeypatch):
    run, plan, _ = completed
    def forbidden(*args, **kwargs):
        pytest.fail("Completed model should not be retrained")
    monkeypatch.setattr(robustness, "train_agent", forbidden)
    robustness.prepare_run(run, plan, resume=True)
    robustness.train_models(run, plan)
    path = run / "models" / robustness.model_id(0, False, 42) / "q_table.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="hash"):
        robustness.train_models(run, plan)
