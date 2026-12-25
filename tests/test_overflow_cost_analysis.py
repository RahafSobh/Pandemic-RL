"""Small checks for the held-out overflow and cost comparison."""
from pathlib import Path

import pandas as pd
import pytest

import overflow_cost_analysis as analysis


RUN_DIR = Path("results/robustness/development_20261218_231629_440872")


def test_dominates_requires_both_objectives():
    assert analysis.dominates(10, 20, 12, 25)
    assert not analysis.dominates(10, 30, 12, 25)
    assert not analysis.dominates(10, 20, 10, 20)


def test_pareto_marks_a_dominated_policy():
    means = pd.DataFrame(
        {
            "policy_id": ["q_no_trend", "fixed_partial_lockdown", "threshold"],
            "mean_days_exceeding_capacity": [4.0, 14.0, 10.0],
            "mean_total_hospital_overflow": [38.0, 122.0, 123.0],
            "mean_total_economic_cost": [93.0, 180.0, 63.0],
            "mean_total_reward": [-131.0, -302.0, -186.0],
        }
    )
    # Keep the helper's policy order by filling the remaining labels used in plots.
    extra = []
    for policy, overflow, cost in (
        ("q_trend", 96.0, 85.0),
        ("fixed_strict_lockdown", 0.0, 540.0),
        ("fixed_no_lockdown", 1743.0, 0.0),
    ):
        extra.append(
            {
                "policy_id": policy,
                "mean_days_exceeding_capacity": 0.0,
                "mean_total_hospital_overflow": overflow,
                "mean_total_economic_cost": cost,
                "mean_total_reward": -(overflow + cost),
            }
        )
    table = analysis.pareto_comparison(pd.concat([means, pd.DataFrame(extra)], ignore_index=True))
    partial = table.set_index("policy_id").loc["fixed_partial_lockdown"]
    assert bool(partial.dominated)
    assert "q_no_trend" in partial.dominated_by
    assert "q_trend" in partial.dominated_by
    assert bool(table.set_index("policy_id").loc["threshold"].nondominated)


@pytest.mark.skipif(not (RUN_DIR / "held_out" / "individual_results.csv").exists(),
                    reason="Recorded held-out results are required.")
def test_saved_held_out_analysis_writes_tables_and_plots(tmp_path):
    out = analysis.run_analysis(RUN_DIR, tmp_path / "overflow_cost_analysis")
    means = pd.read_csv(out / "policy_means.csv")
    pareto = pd.read_csv(out / "pareto_comparison.csv")
    delays = pd.read_csv(out / "delay_means.csv")
    held = pd.read_csv(RUN_DIR / "held_out" / "individual_results.csv")

    assert len(held) == 316
    assert (held.total_reward + held.total_hospital_overflow + held.total_economic_cost).abs().max() < 1e-7
    q_plain = means.set_index("policy_id").loc["q_no_trend"]
    assert q_plain.mean_total_hospital_overflow == pytest.approx(38.431032562995306)
    assert q_plain.mean_total_economic_cost == pytest.approx(92.78)
    partial = pareto.set_index("policy_id").loc["fixed_partial_lockdown"]
    assert bool(partial.dominated)
    assert set(pareto.loc[pareto.nondominated, "policy_id"]) == {
        "q_no_trend", "q_trend", "threshold", "fixed_strict_lockdown", "fixed_no_lockdown"
    }
    delay7 = delays[(delays.policy_id == "threshold") & (delays.evaluation_delay == 7)]
    delay0 = delays[(delays.policy_id == "threshold") & (delays.evaluation_delay == 0)]
    assert float(delay7.mean_total_hospital_overflow.iloc[0]) > float(delay0.mean_total_hospital_overflow.iloc[0])
    assert (out / "heldout_overflow_cost_scatter.png").is_file()
    assert (out / "heldout_overflow_cost_by_delay.png").is_file()
    with pytest.raises(ValueError, match="already exists"):
        analysis.run_analysis(RUN_DIR, out)
