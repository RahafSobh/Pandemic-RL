"""Reproduce the frozen-policy robustness analysis without training any model.

Usage: python final_analysis.py results/robustness/development_YYYYMMDD_HHMMSS_xxxxxx
Reads individual results from development and held_out, checks saved data,
and writes descriptive tables/figures into a new final_analysis directory.
No held-out data are used for training or parameter selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

METRICS = ["total_reward", "days_exceeding_capacity", "total_hospital_overflow",
           "total_economic_cost", "peak_active_infections", "peak_hospital_demand",
           "lockdown_level_changes"]
KEYS = ["training_delay", "evaluation_scenario", "evaluation_delay", "seed"]
PHASES = ("development", "held_out")
Q_POLICIES = ("q_no_trend", "q_trend")
FIXED_POLICIES = ("fixed_no_lockdown", "fixed_partial_lockdown", "fixed_strict_lockdown")
LABELS = {"q_no_trend": "Q-learning", "q_trend": "Q-learning + trend",
          "threshold": "Threshold", "fixed_no_lockdown": "No lockdown",
          "fixed_partial_lockdown": "Fixed partial", "fixed_strict_lockdown": "Fixed strict"}
COLORS = {"q_no_trend": "#11776D", "q_trend": "#3264A8", "threshold": "#B05B2E"}
TRAIN_DELAYS = [0, 3, 7]
EVAL_DELAYS = [0, 1, 3, 5, 7]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(left, right, label):
    require(np.allclose(left, right, rtol=1e-9, atol=1e-7, equal_nan=True), label)


def read_run(run):
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    plan = protocol["plan"]
    require(not plan["smoke"], "Use the full development run, not the smoke run.")
    require(plan["training_delays"] == TRAIN_DELAYS and plan["evaluation_delays"] == EVAL_DELAYS,
            "Unexpected reporting-delay grid.")
    require(len(plan["seeds"]) == 5 and plan["episodes"] == 1500, "Unexpected training protocol.")
    require(protocol["training_scenario"] == "default", "Training must be on default only.")
    require(protocol["reward_and_bins"]["hospital_overflow_penalty_weight"] == 1.0
            and protocol["reward_and_bins"]["economic_cost_penalty_weight"] == 1.0,
            "This analysis expects the fixed (1,1) reward.")
    expected_ids = {f"delay{delay}_trend{trend}_seed{seed}" for delay in TRAIN_DELAYS
                    for trend in (0, 1) for seed in plan["seeds"]}
    require({p.name for p in (run / "models").iterdir() if p.is_dir()} == expected_ids,
            "Missing or extra saved models.")
    for name in expected_ids:
        path = run / "models" / name
        data = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        require(hashlib.sha256((path / "q_table.json").read_bytes()).hexdigest()
                == data["q_table_sha256"], f"Q-table hash mismatch: {name}")
        require(data["settings"]["training_scenario"] == "default", "Non-default training found.")
    frames, pairs = {}, {}
    for phase in PHASES:
        path = run / phase
        frame = pd.read_csv(path / "individual_results.csv")
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        scenarios = plan["development_scenarios"] if phase == "development" else protocol["held_out_scenarios"]
        q = frame[frame.policy_id.isin(Q_POLICIES)]
        require(len(frame) == summary["evaluations"] == (474 if phase == "development" else 316),
                f"{phase}: wrong count")
        require(len(q) == summary["q_evaluations"] == len(expected_ids)*len(scenarios)*len(EVAL_DELAYS),
                f"{phase}: wrong Q-learning count")
        require(set(q.model_id) == expected_ids and set(frame.evaluation_scenario) == set(scenarios),
                f"{phase}: missing model or scenario")
        require(set(frame.phase) == {phase}, f"{phase}: mixed phases")
        require(set(q.training_scenario) == {"default"}, "Held-out training not allowed")
        require(not q.duplicated(["model_id", "evaluation_scenario", "evaluation_delay"]).any(),
                "Duplicate Q-learning evaluation")
        for name, group in q.groupby("model_id"):
            require(set(group.evaluation_delay) == set(EVAL_DELAYS), f"Incomplete evaluations: {name}")
            model_delay, model_trend, model_seed = name.split("_")
            require((group.training_delay == int(model_delay[5:])).all()
                    and (group.seed == int(model_seed[4:])).all()
                    and (group.policy_id == ("q_trend" if model_trend == "trend1" else "q_no_trend")).all(),
                    f"Incorrect model labels: {name}")
        threshold = frame[frame.policy_id == "threshold"]
        require(len(threshold) == len(scenarios)*len(EVAL_DELAYS)
                and not threshold.duplicated(["evaluation_scenario","evaluation_delay"]).any(),
                "Incorrect threshold grid")
        for policy in FIXED_POLICIES:
            fixed = frame[frame.policy_id == policy]
            require(len(fixed) == len(scenarios) and fixed.evaluation_delay.isna().all()
                    and not fixed.evaluation_scenario.duplicated().any(), "Incorrect fixed policy grid")
        require(np.isfinite(frame[METRICS]).all().all(), "Non-finite metrics")
        close(frame.total_reward, -(frame.total_economic_cost + frame.total_hospital_overflow), "Reward mismatch")
        close(frame[["days_no_lockdown", "days_partial_lockdown", "days_strict_lockdown"]].sum(axis=1),
              180, "Incomplete episode")
        close(frame.total_economic_cost, frame.days_partial_lockdown + 3*frame.days_strict_lockdown, "Cost mismatch")
        close(frame.peak_hospital_demand, .05*frame.peak_active_infections, "Hospital demand mismatch")
        for metric in METRICS:
            close(q[f"delta_{metric}"], q[metric] - q[f"matched_{metric}"], f"Delta mismatch: {metric}")
        # Rebuild the paired comparisons from individual rows (not from aggregated CSV).
        compare = q[q.policy_id == "q_trend"].merge(q[q.policy_id == "q_no_trend"],
                  on=KEYS, suffixes=("_trend","_plain"), validate="one_to_one")
        require(len(compare) == len(q)//2, "Incomplete matching")
        pair = compare[KEYS].copy()
        pair.insert(0, "phase", phase)
        for metric in METRICS + ["delta_total_reward"]:
            pair[f"trend_minus_no_trend_{metric}"] = compare[f"{metric}_trend"] - compare[f"{metric}_plain"]
        saved_pairs = pd.read_csv(path / "paired_trend_differences.csv")
        pair_check = pair.merge(saved_pairs, on=["phase", *KEYS], suffixes=("_new","_saved"), validate="one_to_one")
        require(len(pair_check) == len(saved_pairs) == len(pair), "Pair count mismatch")
        for metric in METRICS + ["delta_total_reward"]:
            field = f"trend_minus_no_trend_{metric}"
            close(pair_check[field+"_new"], pair_check[field+"_saved"], f"Pair mismatch: {metric}")
        # Verify the saved scenario/delay aggregate means against individual data.
        grouping = ["phase","policy_id","training_delay","evaluation_scenario","evaluation_delay"]
        means = frame.groupby(grouping, dropna=False)[METRICS].mean().reset_index()
        stored = pd.read_csv(path / "aggregated_results.csv")
        joined = means.merge(stored, on=grouping, validate="one_to_one")
        require(len(joined) == len(means) == len(stored), "Aggregate grid mismatch")
        for metric in METRICS:
            close(joined[metric], joined["mean_"+metric], f"Aggregate mismatch: {metric}")
        frames[phase], pairs[phase] = frame, pair
    # Every shifted evaluation uses its own saved model's matched development reference.
    dev = frames["development"]
    matched = dev[(dev.evaluation_scenario == "default") & (dev.training_delay == dev.evaluation_delay)]
    require(len(matched) == len(expected_ids), "Missing matched references")
    for phase, frame in frames.items():
        q = frame[frame.policy_id.isin(Q_POLICIES)]
        refs = q.merge(matched[["model_id", *METRICS]], on="model_id", suffixes=("", "_reference"),
                       validate="many_to_one")
        for metric in METRICS:
            close(refs[f"matched_{metric}"], refs[f"{metric}_reference"], "Incorrect matched reference")
    return protocol, frames, pairs


def summarize(frames, pairs, out):
    all_results = pd.concat(frames.values(), ignore_index=True)
    all_pairs = pd.concat(pairs.values(), ignore_index=True)
    grouped = all_results.groupby(["phase","policy_id"], sort=False)
    policy_means = grouped[METRICS].mean().add_prefix("mean_").join(grouped.size().rename("n_rows")).reset_index()
    # The average is descriptive: Q policies are balanced over seeds, training delays,
    # scenarios and evaluation delays. Deterministic fixed policies appear once per scenario.
    policy_means.to_csv(out / "policy_means.csv", index=False)
    q = all_results[all_results.policy_id.isin(Q_POLICIES)]
    q.groupby(["phase","policy_id","training_delay","evaluation_delay"])[METRICS + ["delta_total_reward"]].mean().reset_index().to_csv(
        out / "reward_by_training_and_evaluation_delay.csv", index=False)
    q.groupby(["phase","evaluation_scenario","policy_id"])[METRICS].mean().reset_index().to_csv(
        out / "scenario_policy_means.csv", index=False)
    reward = "trend_minus_no_trend_total_reward"
    all_pairs.to_csv(out / "verified_paired_differences.csv", index=False)
    # Descriptive variability of the mean per seed, not a standard error over correlated rows.
    seed_means = all_pairs.groupby(["phase","seed"])[reward].mean().reset_index()
    seed_means.to_csv(out / "paired_reward_seed_means.csv", index=False)
    detail = []
    for phase, pair in pairs.items():
        delta = pair[reward]
        seed = pair.groupby("seed")[reward].mean()
        cells = pair.groupby(KEYS[:-1])[reward].mean()
        detail.append({"phase": phase, "n_paired_rows": len(pair), "trend_wins": int((delta>1e-8).sum()),
                       "trend_losses": int((delta< -1e-8).sum()), "ties": int((delta.abs()<=1e-8).sum()),
                       "mean_paired_reward_difference": delta.mean(),
                       "std_seed_mean_difference": seed.std(ddof=1),
                       "n_scenario_delay_cells":len(cells), "cells_trend_better":int((cells>1e-8).sum())})
    pd.DataFrame(detail).to_csv(out / "paired_trend_summary.csv", index=False)
    return policy_means


def plot_reward_curves(frames, out):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    for row, phase in enumerate(PHASES):
        data = frames[phase]
        threshold = data[data.policy_id == "threshold"].groupby("evaluation_delay").total_reward.mean()
        for col, train in enumerate(TRAIN_DELAYS):
            ax = axes[row,col]
            for policy in Q_POLICIES:
                d = data[(data.policy_id == policy) & (data.training_delay == train)]
                means = d.groupby("evaluation_delay").total_reward.mean()
                ax.plot(means.index, means.values, marker="o", color=COLORS[policy], label=LABELS[policy])
            ax.plot(threshold.index, threshold.values, color=COLORS["threshold"], ls="--", marker="s", label="Threshold")
            ax.axvline(train, color="#A5A5A5", ls=":", linewidth=1)
            ax.set_title(f"{'Development' if phase=='development' else 'Held-out'} | trained at {train}d", fontsize=10)
            ax.set_xticks(EVAL_DELAYS)
            ax.grid(alpha=.22)
            if row==1: ax.set_xlabel("Evaluation reporting delay (days)")
            if col==0: ax.set_ylabel("Mean total reward")
    fig.suptitle("Frozen-policy reward under reporting-delay shifts", fontweight="bold", fontsize=15)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5,.025))
    fig.text(.5,.008,"Means across each phase's scenarios and five training seeds (threshold: once per scenario/delay). Dotted line: matched delay. Higher is better.",ha="center",fontsize=8)
    fig.tight_layout(rect=[0,.085,1,.94])
    fig.savefig(out / "reward_delay_curves.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_paired_heatmaps(pairs, out):
    matrices = [pairs[p].groupby(["training_delay","evaluation_delay"]).trend_minus_no_trend_total_reward.mean().unstack().reindex(index=TRAIN_DELAYS,columns=EVAL_DELAYS) for p in PHASES]
    bound = max(abs(m.to_numpy()).max() for m in matrices)
    norm = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)
    fig, axes = plt.subplots(1,2,figsize=(11.5,4.1),layout="constrained")
    for ax, matrix, phase in zip(axes,matrices,PHASES):
        image = ax.imshow(matrix, cmap="RdBu", norm=norm, aspect="auto")
        for i, j in np.ndindex(matrix.shape):
            val = matrix.iloc[i,j]
            ax.text(j,i,f"{val:+.1f}",ha="center",va="center",fontsize=9,
                    color="white" if abs(val)>.62*bound else "#202020")
        ax.set_xticks(range(len(EVAL_DELAYS)), EVAL_DELAYS)
        ax.set_yticks(range(len(TRAIN_DELAYS)), TRAIN_DELAYS)
        ax.set_xlabel("Evaluation delay (days)")
        ax.set_ylabel("Training delay (days)")
        ax.set_title("Development" if phase=="development" else "Held-out")
    fig.colorbar(image, ax=list(axes), label="Reward difference")
    fig.suptitle("Effect of adding trend to frozen policies\nMean paired difference: trend minus no trend (positive = better)",fontweight="bold",fontsize=13)
    fig.savefig(out / "paired_trend_heatmaps.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_heldout_metrics(policy_means, out):
    data = policy_means[policy_means.phase=="held_out"].set_index("policy_id").loc[["q_no_trend","q_trend","threshold"]]
    y = np.arange(len(data))
    fig, axes = plt.subplots(1,3,figsize=(11,3.6))
    specs = [("mean_days_exceeding_capacity","Overflow days"),("mean_total_hospital_overflow","Overflow (bed-days)"),("mean_total_economic_cost","Synthetic economic cost")]
    for i,(ax,(metric,title)) in enumerate(zip(axes,specs)):
        vals = data[metric]
        ax.barh(y, vals, color=[COLORS[key] for key in data.index], height=.55)
        ax.set_xlim(0,max(vals)*1.27)
        for j,value in enumerate(vals): ax.text(value+max(vals)*.025,j,f"{value:.2f}",va="center",fontsize=9)
        ax.set_yticks(y, [LABELS[key] for key in data.index] if i==0 else [""]*len(data))
        ax.invert_yaxis()
        ax.set_title(title,fontsize=10)
        ax.grid(axis="x",alpha=.18)
        ax.spines[["top","right","left"]].set_visible(False)
    fig.suptitle("Held-out health–economy trade-off: adaptive policies",fontweight="bold",fontsize=14)
    fig.text(.5,.02,"Descriptive means across the specified evaluation grid. Fixed-policy results are reported in policy_means.csv.",ha="center",fontsize=8)
    fig.tight_layout(rect=[0,.07,1,.88])
    fig.savefig(out / "heldout_adaptive_tradeoff.png",dpi=220,bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    run = args.run_dir
    protocol, frames, pairs = read_run(run)
    out = args.output_dir or run/"final_analysis"
    out.mkdir(parents=True, exist_ok=False)
    means = summarize(frames,pairs,out)
    plot_reward_curves(frames,out)
    plot_paired_heatmaps(pairs,out)
    plot_heldout_metrics(means,out)
    (out/"validation.json").write_text(json.dumps({"trained_models_verified":30,
        "development_rows":len(frames["development"]),"held_out_rows":len(frames["held_out"]),
        "paired_rows":{p:len(v) for p,v in pairs.items()},
        "validation":"Model hashes, protocol, counts, metrics, aggregate means, paired differences and matched references checked.",
        "limitations":"Descriptive comparisons only; scenarios and repeated evaluations of the same trained agents are not independent. Synthetic model, no real-world inference."},indent=2),encoding="utf-8")
    print(f"Validated 30 model hashes and {sum(len(f) for f in frames.values())} evaluation rows.\nOutputs: {out}")


if __name__ == "__main__":
    main()
