"""Small, isolated regression tests for the reward sensitivity experiment."""
import json

import pandas as pd
import pytest

import reward_sensitivity as sensitivity
from training_config import TrainingConfig


@pytest.fixture
def experiment_root(tmp_path, monkeypatch):
    root = tmp_path / "results"
    comparison = root / "comparison"
    comparison.mkdir(parents=True)
    (comparison / "selected_threshold.json").write_text(
        json.dumps({"lower": 0.075, "upper": 0.10}), encoding="utf-8"
    )
    (root / "q_table.json").write_bytes(b"original phase 3 artifact")
    monkeypatch.setattr(sensitivity, "RESULTS_DIR", root)
    monkeypatch.setattr(
        sensitivity, "tuned_training_config",
        lambda seed: TrainingConfig(seed=seed),
    )
    return root


@pytest.fixture
def small_run(experiment_root):
    output = experiment_root / "reward_sensitivity" / "test_run"
    sensitivity.run((1.0, 2.0), (0, 5), ("default",), (42, 123), 2, output)
    return output


def test_experiment_counts_and_metadata(small_run):
    rows = pd.read_csv(small_run / "individual_results.csv")
    groups = pd.read_csv(small_run / "aggregated_results.csv")
    metadata = json.loads((small_run / "metadata.json").read_text(encoding="utf-8"))
    assert len(rows) == metadata["completed_runs"] == 20
    assert len(groups) == 12
    assert groups["n_runs"].sum() == len(rows)
    assert metadata["episodes"] == 2
    assert metadata["development_scenarios"] == ["default"]
    assert not rows.duplicated(["hospital_weight", "delay", "scenario", "seed", "policy_id"]).any()
    assert (groups.loc[groups.policy_id == "threshold_fixed", "n_training_seeds"] == 0).all()
    assert (groups.loc[groups.policy_id != "threshold_fixed", "n_training_seeds"] == 2).all()


def test_weighted_and_reference_rewards(small_run):
    rows = pd.read_csv(small_run / "individual_results.csv")
    groups = pd.read_csv(small_run / "aggregated_results.csv")
    for frame, prefix in ((rows, ""), (groups, "mean_")):
        overflow = frame[prefix + "total_hospital_overflow"]
        cost = frame[prefix + "total_economic_cost"]
        assert frame[prefix + "total_reward"].tolist() == pytest.approx(
            (-(frame.hospital_weight * overflow + cost)).tolist()
        )
        assert frame[prefix + "reference_reward"].tolist() == pytest.approx(
            (-(overflow + cost)).tolist()
        )


def test_paired_differences_and_fixed_threshold(small_run):
    rows = pd.read_csv(small_run / "individual_results.csv")
    pairs = pd.read_csv(small_run / "paired_trend_differences.csv")
    keys = ["hospital_weight", "delay", "scenario", "seed"]
    expected = rows[rows.policy_id == "q_trend"].merge(
        rows[rows.policy_id == "q_no_trend"], on=keys,
        suffixes=("_trend", "_no_trend"), validate="one_to_one"
    )
    assert len(pairs) == 8
    joined = pairs.merge(expected, on=keys, validate="one_to_one")
    assert len(joined) == len(expected)
    for metric in sensitivity.METRICS:
        assert joined["delta_" + metric].tolist() == pytest.approx(
            (joined[metric + "_trend"] - joined[metric + "_no_trend"]).tolist()
        )
    fixed = rows[rows.policy_id == "threshold_fixed"]
    for _, group in fixed.groupby(["delay", "scenario"]):
        for metric in ("total_hospital_overflow", "total_economic_cost", "reference_reward"):
            assert group[metric].tolist() == pytest.approx([group[metric].iloc[0]] * len(group))


def test_output_isolation(experiment_root, small_run):
    assert (experiment_root / "q_table.json").read_bytes() == b"original phase 3 artifact"
    previous = (small_run / "individual_results.csv").read_bytes()
    with pytest.raises(FileExistsError):
        sensitivity.run((1.0,), (0,), ("default",), (42,), 2, small_run)
    assert (small_run / "individual_results.csv").read_bytes() == previous
    with pytest.raises(ValueError):
        sensitivity.run((1.0,), (0,), ("default",), (42,), 2, experiment_root / "comparison")


def test_reject_heldout_scenario(experiment_root):
    output = experiment_root / "reward_sensitivity" / "heldout"
    with pytest.raises(ValueError):
        sensitivity.run((1.0,), (0,), ("heldout_many_initial_infections",), (42,), 2, output)
    assert not output.exists()
