"""Save charts for SIR trajectories and Q-learning runs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import (
    DEFAULT_CONFIG,
    NO_LOCKDOWN,
    PARTIAL_LOCKDOWN,
    RESULTS_DIR,
    STRICT_LOCKDOWN,
)


def plot_compartments(
    frame: pd.DataFrame,
    output_path: Path | str | None = None,
) -> Path:
    """Save a line chart of susceptible, infected, and recovered populations.

    Args:
        frame: Daily simulation table.
        output_path: PNG destination. Defaults to ``results/sir_compartments.png``.

    Returns:
        Path of the saved figure.
    """
    destination = Path(output_path) if output_path is not None else RESULTS_DIR / "sir_compartments.png"
    destination.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(frame["day"], frame["susceptible"], label="Susceptible", color="#1f77b4")
    axis.plot(frame["day"], frame["infected"], label="Infected", color="#d62728")
    axis.plot(frame["day"], frame["recovered"], label="Recovered", color="#2ca02c")
    axis.set_title("SIR compartments over time")
    axis.set_xlabel("Day")
    axis.set_ylabel("People")
    axis.legend()
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def plot_hospital_demand(
    frame: pd.DataFrame,
    hospital_capacity: float | None = None,
    output_path: Path | str | None = None,
) -> Path:
    """Save hospital demand over time with a dashed capacity line.

    Args:
        frame: Daily simulation table.
        hospital_capacity: Bed count drawn as a horizontal line. Defaults to the
            project capacity of 50.
        output_path: PNG destination. Defaults to ``results/hospital_demand.png``.

    Returns:
        Path of the saved figure.
    """
    capacity = float(DEFAULT_CONFIG.hospital_capacity if hospital_capacity is None else hospital_capacity)
    destination = Path(output_path) if output_path is not None else RESULTS_DIR / "hospital_demand.png"
    destination.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(frame["day"], frame["hospital_demand"], label="Hospital demand", color="#d62728")
    axis.axhline(
        capacity,
        linestyle="--",
        color="#333333",
        label=f"Hospital capacity ({capacity:g} beds)",
    )
    axis.set_title("Hospital demand over time")
    axis.set_xlabel("Day")
    axis.set_ylabel("Beds demanded")
    axis.legend()
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


MOVING_AVERAGE_WINDOW = 100


def plot_training_history(
    frame: pd.DataFrame,
    output_dir: Path | str | None = None,
) -> dict[str, Path]:
    """Save the four training charts and return their paths.

    The reward chart includes a trailing 100-episode moving average. Early
    episodes use however many rewards are available. The curves are descriptive:
    nothing in this function expects reward to rise on every episode.
    """
    destination = Path(output_dir) if output_dir is not None else RESULTS_DIR
    destination.mkdir(parents=True, exist_ok=True)
    averaged = frame["total_reward"].rolling(MOVING_AVERAGE_WINDOW, min_periods=1).mean()
    return {
        "reward_plot": _save_training_line(
            frame["episode"],
            frame["total_reward"],
            destination / "training_reward.png",
            "Episode reward",
            "Episode",
            "Total undiscounted reward",
            averaged,
        ),
        "overflow_plot": _save_training_line(
            frame["episode"],
            frame["days_exceeding_capacity"],
            destination / "training_overflow_days.png",
            "Hospital overflow days during training",
            "Episode",
            "Days above capacity",
        ),
        "cost_plot": _save_training_line(
            frame["episode"],
            frame["total_economic_cost"],
            destination / "training_economic_cost.png",
            "Economic cost during training",
            "Episode",
            "Total daily economic cost",
        ),
        "epsilon_plot": _save_training_line(
            frame["episode"],
            frame["epsilon"],
            destination / "training_epsilon.png",
            "Epsilon decay",
            "Episode",
            "Epsilon used during the episode",
        ),
    }


def plot_lockdown_actions(
    frame: pd.DataFrame,
    output_path: Path | str | None = None,
) -> Path:
    """Save the discrete lockdown action selected on each evaluation day."""
    destination = Path(output_path) if output_path is not None else RESULTS_DIR / "evaluation_actions.png"
    destination.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.step(frame["day"], frame["action"], where="mid", color="#1f77b4", label="Selected action")
    axis.set_title("Lockdown action over time")
    axis.set_xlabel("Day")
    axis.set_ylabel("Action id")
    axis.grid(True, alpha=0.3)
    known_actions = sorted(int(action) for action in frame["action"].drop_duplicates())
    axis.set_yticks(known_actions)
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def _save_training_line(
    episodes: pd.Series,
    values: pd.Series,
    destination: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    moving_average: pd.Series | None = None,
) -> Path:
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(episodes, values, color="#1f77b4", alpha=0.45, label=ylabel)
    if moving_average is not None:
        axis.plot(
            episodes,
            moving_average,
            color="#d62728",
            label=f"{MOVING_AVERAGE_WINDOW}-episode moving average",
        )
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def plot_factor_comparison(
    levels: list[float] | list[int],
    means: list[float],
    stds: list[float],
    output_path: Path | str,
    xlabel: str,
    title: str,
) -> Path:
    """Save a one-factor comparison with error bars for seed-to-seed spread."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.errorbar(levels, means, yerr=stds, marker="o", color="#1f77b4", capsize=4)
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Mean greedy reward")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def plot_metric_scatter(
    x_values: list[float],
    y_values: list[float],
    output_path: Path | str,
    xlabel: str,
    ylabel: str,
    title: str,
) -> Path:
    """Save one point per configuration for a pair of mean evaluation metrics."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.scatter(x_values, y_values, color="#d62728")
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


_SERIES_COLORS = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
)


def plot_grouped_curves(
    frame: pd.DataFrame,
    y_column: str,
    output_path: Path | str,
    ylabel: str,
    title: str,
    hline: float | None = None,
    hline_label: str | None = None,
) -> Path:
    """Save one line per ``series`` column against day."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 6))
    for index, (series, group) in enumerate(frame.groupby("series", sort=False)):
        axis.plot(
            group["day"],
            group[y_column],
            label=str(series),
            color=_SERIES_COLORS[index % len(_SERIES_COLORS)],
        )
    if hline is not None:
        axis.axhline(hline, linestyle="--", color="#333333", label=hline_label or f"{hline:g}")
    axis.set_title(title)
    axis.set_xlabel("Day")
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def plot_named_bars(
    labels: list[str],
    values: list[float],
    output_path: Path | str,
    ylabel: str,
    title: str,
    errors: list[float | None] | None = None,
) -> Path:
    """Save one bar per policy. Error bars are drawn only where a spread is supplied."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 6))
    positions = list(range(len(labels)))
    colors = [_SERIES_COLORS[index % len(_SERIES_COLORS)] for index in positions]
    axis.bar(positions, values, color=colors)
    if errors is not None:
        for position, value, error in zip(positions, values, errors):
            if error is None:
                continue
            axis.errorbar(position, value, yerr=error, fmt="none", ecolor="#333333", capsize=4)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, rotation=20, ha="right")
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def plot_action_timelines(
    frame: pd.DataFrame,
    output_path: Path | str,
    title: str,
) -> Path:
    """Save lockdown action ids over time, one step line per series."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 6))
    for index, (series, group) in enumerate(frame.groupby("series", sort=False)):
        axis.step(
            group["day"],
            group["action"],
            where="mid",
            label=str(series),
            color=_SERIES_COLORS[index % len(_SERIES_COLORS)],
        )
    axis.set_yticks([NO_LOCKDOWN, PARTIAL_LOCKDOWN, STRICT_LOCKDOWN])
    axis.set_yticklabels(["no lockdown", "partial", "strict"])
    axis.set_title(title)
    axis.set_xlabel("Day")
    axis.set_ylabel("Lockdown level")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def plot_labeled_scatter(
    x_values: list[float],
    y_values: list[float],
    labels: list[str],
    output_path: Path | str,
    xlabel: str,
    ylabel: str,
    title: str,
) -> Path:
    """Save one labeled point per policy."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.scatter(x_values, y_values, color="#d62728")
    for label, x_value, y_value in zip(labels, x_values, y_values):
        axis.annotate(label, (x_value, y_value), textcoords="offset points", xytext=(6, 4))
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


_SERIES_COLORS = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
)


def plot_grouped_curves(
    frame: pd.DataFrame,
    y_column: str,
    output_path: Path | str,
    ylabel: str,
    title: str,
    hline: float | None = None,
    hline_label: str | None = None,
) -> Path:
    """Save one line per ``series`` column against day."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 6))
    for index, (series, group) in enumerate(frame.groupby("series", sort=False)):
        axis.plot(
            group["day"],
            group[y_column],
            label=str(series),
            color=_SERIES_COLORS[index % len(_SERIES_COLORS)],
        )
    if hline is not None:
        axis.axhline(hline, linestyle="--", color="#333333", label=hline_label or f"{hline:g}")
    axis.set_title(title)
    axis.set_xlabel("Day")
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def plot_named_bars(
    labels: list[str],
    values: list[float],
    output_path: Path | str,
    ylabel: str,
    title: str,
    errors: list[float | None] | None = None,
) -> Path:
    """Save one bar per policy. Error bars are drawn only where a spread is supplied."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 6))
    positions = list(range(len(labels)))
    colors = [_SERIES_COLORS[index % len(_SERIES_COLORS)] for index in positions]
    axis.bar(positions, values, color=colors)
    if errors is not None:
        for position, value, error in zip(positions, values, errors):
            if error is None:
                continue
            axis.errorbar(position, value, yerr=error, fmt="none", ecolor="#333333", capsize=4)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, rotation=20, ha="right")
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def plot_action_timelines(
    frame: pd.DataFrame,
    output_path: Path | str,
    title: str,
) -> Path:
    """Save lockdown action ids over time, one step line per series."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 6))
    for index, (series, group) in enumerate(frame.groupby("series", sort=False)):
        axis.step(
            group["day"],
            group["action"],
            where="mid",
            label=str(series),
            color=_SERIES_COLORS[index % len(_SERIES_COLORS)],
        )
    axis.set_yticks([NO_LOCKDOWN, PARTIAL_LOCKDOWN, STRICT_LOCKDOWN])
    axis.set_yticklabels(["no lockdown", "partial", "strict"])
    axis.set_title(title)
    axis.set_xlabel("Day")
    axis.set_ylabel("Lockdown level")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def plot_labeled_scatter(
    x_values: list[float],
    y_values: list[float],
    labels: list[str],
    output_path: Path | str,
    xlabel: str,
    ylabel: str,
    title: str,
) -> Path:
    """Save one labeled point per policy."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.scatter(x_values, y_values, color="#d62728")
    for label, x_value, y_value in zip(labels, x_values, y_values):
        axis.annotate(label, (x_value, y_value), textcoords="offset points", xytext=(6, 4))
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination
