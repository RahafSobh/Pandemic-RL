"""Run the SIR model under one constant lockdown action and save the trajectory."""

from pathlib import Path

import pandas as pd

from config import DEFAULT_CONFIG, RESULTS_DIR, SimulationConfig, get_lockdown_action
from sir_model import SIRModel


RESULT_COLUMNS = [
    "day",
    "susceptible",
    "infected",
    "recovered",
    "hospital_demand",
    "hospital_overflow",
    "lockdown_action",
    "daily_economic_cost",
]


def run_constant_policy(
    action: int,
    config: SimulationConfig | None = None,
    output_csv: Path | str | None = None,
) -> pd.DataFrame:
    """Simulate one fixed lockdown action and write the daily trajectory to CSV.

    The returned table includes day zero, the initial population before any
    action is applied. Day zero has no lockdown cost. Each later row is the
    state at the end of that day.

    Args:
        action: Integer lockdown id from ``config.py``.
        config: Optional parameter override. Defaults to the project configuration.
        output_csv: Destination CSV. Defaults to ``results/<action>_simulation.csv``.

    Returns:
        Daily records indexed in time order, including day zero.
    """
    selected = config if config is not None else DEFAULT_CONFIG
    chosen = get_lockdown_action(action, selected)
    model = SIRModel(selected)

    records = [model.reset()]
    for _ in range(selected.duration_days):
        records.append(model.step(chosen.action_id))

    frame = pd.DataFrame(records, columns=RESULT_COLUMNS)
    destination = Path(output_csv) if output_csv is not None else (
        RESULTS_DIR / f"{chosen.name}_simulation.csv"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return frame


def summarize_run(frame: pd.DataFrame) -> dict[str, float | int]:
    """Summarize a trajectory, excluding day zero from every metric.

    Args:
        frame: Table produced by ``run_constant_policy``.

    Returns:
        Peak active infections, peak hospital demand, the number of days with
        hospital overflow, and the total economic cost.
    """
    if "day" not in frame.columns:
        raise ValueError("The results table must contain a day column.")

    evaluated = frame.loc[frame["day"] > 0]
    if evaluated.empty:
        raise ValueError("The results table has no days after day zero.")

    return {
        "peak_active_infections": float(evaluated["infected"].max()),
        "peak_hospital_demand": float(evaluated["hospital_demand"].max()),
        "days_exceeding_capacity": int((evaluated["hospital_overflow"] > 0).sum()),
        "total_economic_cost": float(evaluated["daily_economic_cost"].sum()),
    }
