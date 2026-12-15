"""Run the initial no-lockdown SIR simulation and print summary metrics.

Day zero is saved in the CSV and charts, but it is excluded from the printed
evaluation metrics.
"""

from config import NO_LOCKDOWN, RESULTS_DIR
from simulation import run_constant_policy, summarize_run
from visualization import plot_compartments, plot_hospital_demand


def main() -> None:
    """Simulate 180 days with no lockdown, then save the CSV and both charts."""
    results_dir = RESULTS_DIR
    csv_path = results_dir / "no_lockdown_simulation.csv"
    compartments_path = results_dir / "sir_compartments.png"
    hospital_path = results_dir / "hospital_demand.png"

    frame = run_constant_policy(NO_LOCKDOWN, output_csv=csv_path)
    summary = summarize_run(frame)
    plot_compartments(frame, compartments_path)
    plot_hospital_demand(frame, output_path=hospital_path)

    print("No-lockdown SIR simulation")
    print(f"Peak active infections: {summary['peak_active_infections']:.4f}")
    print(f"Peak hospital demand: {summary['peak_hospital_demand']:.4f}")
    print(f"Days exceeding hospital capacity: {summary['days_exceeding_capacity']}")
    print(f"Total economic cost: {summary['total_economic_cost']:.4f}")
    print(f"CSV: {csv_path}")
    print(f"Compartment chart: {compartments_path}")
    print(f"Hospital chart: {hospital_path}")


if __name__ == "__main__":
    main()
