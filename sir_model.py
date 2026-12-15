"""Discrete-time SIR epidemic model with a daily lockdown action.

The update is the elementary forward-Euler form of the classic SIR model.
Compartment sizes stay as floating-point numbers. Flows that would push a
compartment below zero are capped, and the same capped flows are used for
every compartment so the population stays conserved:

    new_infections = min(beta * S * I / N, S)
    new_recoveries = min(gamma * I, I)
    S <- S - new_infections
    I <- I + new_infections - new_recoveries
    R <- R + new_recoveries

``beta`` depends on the lockdown action. ``gamma`` is the synthetic fraction
of the current infected compartment that recovers during the day.
"""

from config import DEFAULT_CONFIG, LockdownAction, SimulationConfig, get_lockdown_action


class SIRModel:
    """Reusable one-population SIR simulation advanced one day at a time.

    The public ``reset`` and ``step`` methods are intentionally small so a
    later reinforcement-learning environment can wrap this class without
    changing the epidemic update.
    """

    def __init__(self, config: SimulationConfig | None = None) -> None:
        """Create a model and place it in its day-zero state.

        Args:
            config: Simulation parameters. When omitted, the project defaults
                in ``config.py`` are used.

        Raises:
            TypeError: If ``config`` is not a ``SimulationConfig``.
        """
        if config is None:
            config = DEFAULT_CONFIG
        if not isinstance(config, SimulationConfig):
            raise TypeError("config must be a SimulationConfig or None.")

        self.config = config
        self.day = 0
        self.susceptible = 0.0
        self.infected = 0.0
        self.recovered = 0.0
        self.reset()

    def reset(self) -> dict[str, float | int | str]:
        """Return the model to day zero and return that initial observation.

        Day zero is the starting population. No lockdown action has been
        applied, so the economic cost on this observation is zero.
        """
        self.day = 0
        self.susceptible = self.config.initial_susceptible
        self.infected = float(self.config.initial_infected)
        self.recovered = float(self.config.initial_recovered)
        return self.snapshot(lockdown_action="none", daily_economic_cost=0.0)

    def step(self, action: int) -> dict[str, float | int | str]:
        """Advance the epidemic by one day under the given lockdown action.

        Args:
            action: Integer id defined in ``config.py``.

        Returns:
            Statistics at the end of the new day, including hospital demand,
            hospital overflow, the action name, its daily economic cost, the
            beta that was used, and the infection and recovery flows.

        Raises:
            ValueError: If ``action`` is not a configured integer action id.
        """
        chosen = get_lockdown_action(action, self.config)
        new_infections, new_recoveries = self._flows(chosen)

        self.susceptible -= new_infections
        self.infected += new_infections - new_recoveries
        self.recovered += new_recoveries
        self.day += 1

        observation = self.snapshot(
            lockdown_action=chosen.name,
            daily_economic_cost=float(chosen.daily_economic_cost),
        )
        observation["beta"] = float(chosen.beta)
        observation["new_infections"] = new_infections
        observation["new_recoveries"] = new_recoveries
        return observation

    def snapshot(
        self,
        lockdown_action: str = "none",
        daily_economic_cost: float = 0.0,
    ) -> dict[str, float | int | str]:
        """Describe the current day without advancing the epidemic.

        Hospital demand is ``hospitalization_rate * I``. Overflow is the part
        of that demand above hospital capacity, or zero when demand fits.
        """
        hospital_demand = float(self.config.hospitalization_rate) * self.infected
        hospital_overflow = max(0.0, hospital_demand - float(self.config.hospital_capacity))
        return {
            "day": self.day,
            "susceptible": self.susceptible,
            "infected": self.infected,
            "recovered": self.recovered,
            "hospital_demand": hospital_demand,
            "hospital_overflow": hospital_overflow,
            "lockdown_action": lockdown_action,
            "daily_economic_cost": float(daily_economic_cost),
        }

    def _flows(self, action: LockdownAction) -> tuple[float, float]:
        """Calculate non-negative infection and recovery flows for the current day."""
        population = float(self.config.population)
        if population <= 0:
            raise ValueError("Population must be positive.")

        susceptible = self.susceptible
        infected = self.infected
        if susceptible <= 0.0 or infected <= 0.0:
            new_infections = 0.0
        else:
            raw_infections = action.beta * susceptible * infected / population
            new_infections = min(raw_infections, susceptible)

        raw_recoveries = float(self.config.gamma) * infected
        new_recoveries = min(max(raw_recoveries, 0.0), max(infected, 0.0))
        return new_infections, new_recoveries
