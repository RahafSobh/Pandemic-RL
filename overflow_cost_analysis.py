"""Compare held-out hospital overflow and economic cost across policies.

Usage:
    python overflow_cost_analysis.py
    python overflow_cost_analysis.py results/robustness/development_YYYYMMDD_HHMMSS_xxxxxx

Reads the saved held-out evaluation table from the frozen-policy robustness
run. No model is trained or re-evaluated. Outputs go to a new directory and
do not replace existing analysis files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_RUN = Path("results/robustness/development_20261218_231629_440872")
HELD_OUT_ROWS = 316
Q_ROWS = 150
THRESHOLD_ROWS = 10
FIXED_ROWS = 2
ADAPTIVE_POLICIES = ("q_no_trend", "q_trend", "threshold")
FIXED_POLICIES = ("fixed_no_lockdown", "fixed_partial_lockdown", "fixed_strict_lockdown")
POLICY_ORDER = (
    "q_no_trend",
    "q_trend",
    "threshold",
    "fixed_partial_lockdown",
    "fixed_strict_lockdown",
    "fixed_no_lockdown",
)
LABELS = {
    "q_no_trend": "Q-learning",
    "q_trend": "Q-learning + trend",
    "threshold": "Threshold",
    "fixed_no_lockdown": "No lockdown",
    "fixed_partial_lockdown": "Fixed partial",
    "fixed_strict_lockdown": "Fixed strict",
}
COLORS = {
    "q_no_trend": "#11776D",
    "q_trend": "#3264A8",
    "threshold": "#B05B2E",
    "fixed_no_lockdown": "#7A7A7A",
    "fixed_partial_lockdown": "#8A6A2F",
    "fixed_strict_lockdown": "#6B3A6B",
}
METRICS = (
    "days_exceeding_capacity",
    "total_hospital_overflow",
    "total_economic_cost",
    "total_reward",
)
EVAL_DELAYS = (0, 1, 3, 5, 7)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(left, right, label):
    require(np.allclose(left, right, rtol=1e-9, atol=1e-7, equal_nan=True), label)


def load_held_out(run_dir: Path) -> pd.DataFrame:
    """Load and check the recorded held-out evaluation rows."""
    path = Path(run_dir) / "held_out" / "individual_results.csv"
    require(path.is_file(), f"Missing held-out results: {path}")
    frame = pd.read_csv(path)
    require(len(frame) == HELD_OUT_ROWS, f"Expected {HELD_OUT_ROWS} held-out rows, found {len(frame)}")
    require(set(frame.phase) == {"held_out"}, "Held-out table contains another phase")
    require(set(frame.policy_id) == set(POLICY_ORDER), "Unexpected policy ids in held-out table")
    require(np.isfinite(frame[list(METRICS)]).all().all(), "Non-finite overflow, cost, or reward")
    close(frame.total_reward, -(frame.total_economic_cost + frame.total_hospital_overflow),
          "Reward is not -(overflow bed-days + economic cost)")
    close(frame.total_economic_cost, frame.days_partial_lockdown + 3 * frame.days_strict_lockdown,
          "Economic cost does not match the recorded lockdown days")
    close(frame[["days_no_lockdown", "days_partial_lockdown", "days_strict_lockdown"]].sum(axis=1),
          180, "Incomplete 180-day episode")
    for policy in ("q_no_trend", "q_trend"):
        require(len(frame[frame.policy_id == policy]) == Q_ROWS, f"Wrong row count for {policy}")
    require(len(frame[frame.policy_id == "threshold"]) == THRESHOLD_ROWS, "Wrong threshold row count")
    for policy in FIXED_POLICIES:
        fixed = frame[frame.policy_id == policy]
        require(len(fixed) == FIXED_ROWS and fixed.evaluation_delay.isna().all(),
                f"Wrong delay-invariant grid for {policy}")
    return frame


def policy_means(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby("policy_id", sort=False)
    means = grouped[list(METRICS)].mean().add_prefix("mean_")
    means["n_rows"] = grouped.size()
    means = means.reindex(POLICY_ORDER).reset_index()
    means.insert(1, "policy_name", means.policy_id.map(LABELS))
    return means


def scenario_means(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby(["evaluation_scenario", "policy_id"], sort=False)
    means = grouped[list(METRICS)].mean().add_prefix("mean_")
    means["n_rows"] = grouped.size()
    table = means.reset_index()
    table.insert(2, "policy_name", table.policy_id.map(LABELS))
    table["policy_id"] = pd.Categorical(table.policy_id, POLICY_ORDER, ordered=True)
    return table.sort_values(["evaluation_scenario", "policy_id"]).reset_index(drop=True)


def delay_means(frame: pd.DataFrame) -> pd.DataFrame:
    adaptive = frame[frame.policy_id.isin(ADAPTIVE_POLICIES)]
    grouped = adaptive.groupby(["policy_id", "evaluation_delay"], sort=False)
    means = grouped[list(METRICS)].mean().add_prefix("mean_")
    means["n_rows"] = grouped.size()
    table = means.reset_index()
    table.insert(1, "policy_name", table.policy_id.map(LABELS))
    table["policy_id"] = pd.Categorical(table.policy_id, ADAPTIVE_POLICIES, ordered=True)
    return table.sort_values(["policy_id", "evaluation_delay"]).reset_index(drop=True)


def dominates(left_overflow, left_cost, right_overflow, right_cost) -> bool:
    """Return True when the left point is at least as good on both objectives and better on one."""
    no_worse = left_overflow <= right_overflow and left_cost <= right_cost
    strictly_better = left_overflow < right_overflow or left_cost < right_cost
    return bool(no_worse and strictly_better)


def pareto_comparison(means: pd.DataFrame) -> pd.DataFrame:
    """Mark policies whose mean overflow and mean cost are both beaten by another policy."""
    rows = []
    indexed = means.set_index("policy_id")
    for policy in POLICY_ORDER:
        overflow = float(indexed.loc[policy, "mean_total_hospital_overflow"])
        cost = float(indexed.loc[policy, "mean_total_economic_cost"])
        dominated_by = []
        for other in POLICY_ORDER:
            if other == policy:
                continue
            if dominates(
                float(indexed.loc[other, "mean_total_hospital_overflow"]),
                float(indexed.loc[other, "mean_total_economic_cost"]),
                overflow,
                cost,
            ):
                dominated_by.append(other)
        rows.append(
            {
                "policy_id": policy,
                "policy_name": LABELS[policy],
                "mean_days_exceeding_capacity": float(indexed.loc[policy, "mean_days_exceeding_capacity"]),
                "mean_total_hospital_overflow": overflow,
                "mean_total_economic_cost": cost,
                "mean_total_reward": float(indexed.loc[policy, "mean_total_reward"]),
                "dominated": bool(dominated_by),
                "dominated_by": ";".join(dominated_by),
                "nondominated": not dominated_by,
            }
        )
    return pd.DataFrame(rows)


LABEL_OFFSETS = {
    "q_no_trend": (8, -12),
    "q_trend": (8, 8),
    "threshold": (8, 8),
    "fixed_partial_lockdown": (8, 6),
    "fixed_strict_lockdown": (-78, 8),
    "fixed_no_lockdown": (8, -4),
}


def _draw_scatter(ax, means: pd.DataFrame, delays: pd.DataFrame, annotate=True) -> None:
    for policy in ADAPTIVE_POLICIES:
        subset = delays[delays.policy_id == policy]
        ax.scatter(
            subset.mean_total_economic_cost,
            subset.mean_total_hospital_overflow,
            s=36,
            color=COLORS[policy],
            alpha=0.45,
            marker="o",
            label=f"{LABELS[policy]} by delay",
            zorder=2,
        )
    for _, row in means.iterrows():
        policy = row.policy_id
        ax.scatter(
            row.mean_total_economic_cost,
            row.mean_total_hospital_overflow,
            s=90,
            color=COLORS[policy],
            edgecolor="#202020",
            linewidth=0.6,
            marker="D",
            zorder=3,
        )
        if annotate:
            ax.annotate(
                LABELS[policy],
                (row.mean_total_economic_cost, row.mean_total_hospital_overflow),
                textcoords="offset points",
                xytext=LABEL_OFFSETS[policy],
                fontsize=8,
            )
    ax.set_xlabel("Mean synthetic economic cost")
    ax.set_ylabel("Mean hospital overflow (bed-days)")
    ax.grid(alpha=0.25)


def plot_scatter(means: pd.DataFrame, delays: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.6))
    _draw_scatter(axes[0], means, delays, annotate=True)
    axes[0].set_title("All policies", fontsize=11)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    _draw_scatter(axes[1], means, delays, annotate=True)
    axes[1].set_xlim(40, 200)
    axes[1].set_ylim(-10, 420)
    axes[1].set_title("Zoom: adaptive policies and fixed partial", fontsize=11)
    fig.suptitle("Held-out overflow and economic cost by policy", fontweight="bold")
    fig.text(
        0.5,
        0.01,
        "Diamonds are policy means on the held-out grid. Faint circles are adaptive-policy means at each reporting delay. Lower-left is better.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(out / "heldout_overflow_cost_scatter.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_delay_curves(delays: pd.DataFrame, means: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), sharex=True)
    specs = (
        ("mean_total_hospital_overflow", "Mean overflow (bed-days)"),
        ("mean_total_economic_cost", "Mean synthetic economic cost"),
    )
    for ax, (metric, ylabel) in zip(axes, specs):
        for policy in ADAPTIVE_POLICIES:
            subset = delays[delays.policy_id == policy].sort_values("evaluation_delay")
            ax.plot(
                subset.evaluation_delay,
                subset[metric],
                marker="o",
                color=COLORS[policy],
                label=LABELS[policy],
            )
        for policy in FIXED_POLICIES:
            if metric == "mean_total_hospital_overflow" and policy == "fixed_no_lockdown":
                continue
            value = float(means.loc[means.policy_id == policy, metric].iloc[0])
            ax.axhline(value, color=COLORS[policy], ls="--", lw=1.1, label=LABELS[policy])
        ax.set_xticks(EVAL_DELAYS)
        ax.set_xlabel("Evaluation reporting delay (days)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    axes[0].set_ylim(-10, 420)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Held-out overflow and cost as reporting delay increases", fontweight="bold")
    fig.text(
        0.5,
        0.01,
        "Adaptive policies are averaged over held-out scenarios, training delays and seeds. Dashed lines are delay-invariant fixed policies. No-lockdown overflow (1742.90) is omitted from the left panel for scale.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(out / "heldout_overflow_cost_by_delay.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_outputs(frame: pd.DataFrame, out: Path) -> dict[str, pd.DataFrame]:
    means = policy_means(frame)
    scenarios = scenario_means(frame)
    delays = delay_means(frame)
    pareto = pareto_comparison(means)
    means.to_csv(out / "policy_means.csv", index=False)
    scenarios.to_csv(out / "scenario_means.csv", index=False)
    delays.to_csv(out / "delay_means.csv", index=False)
    pareto.to_csv(out / "pareto_comparison.csv", index=False)
    plot_scatter(means, delays, out)
    plot_delay_curves(delays, means, out)
    payload = {
        "held_out_rows": int(len(frame)),
        "policies": list(POLICY_ORDER),
        "pareto_objectives": ["mean_total_hospital_overflow", "mean_total_economic_cost"],
        "dominated_policies": pareto.loc[pareto.dominated, "policy_id"].tolist(),
        "nondominated_policies": pareto.loc[pareto.nondominated, "policy_id"].tolist(),
        "limitations": (
            "Descriptive held-out averages only. Evaluation rows reuse frozen agents "
            "and a deterministic simulator, so they are not independent replicates. "
            "The synthetic costs are not real-world policy advice."
        ),
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"policy_means": means, "scenario_means": scenarios, "delay_means": delays, "pareto": pareto}


def run_analysis(run_dir: Path, output_dir: Path | None = None) -> Path:
    run = Path(run_dir)
    out = Path(output_dir) if output_dir is not None else run / "overflow_cost_analysis"
    require(not out.exists(), f"Output directory already exists: {out}")
    frame = load_held_out(run)
    out.mkdir(parents=True, exist_ok=False)
    write_outputs(frame, out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    out = run_analysis(args.run_dir, args.output_dir)
    print(f"Wrote held-out overflow/cost analysis to {out}")


if __name__ == "__main__":
    main()
