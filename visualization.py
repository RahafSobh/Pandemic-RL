"""Save line charts for an SIR trajectory."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import DEFAULT_CONFIG, RESULTS_DIR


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
