"""Show the epidemic environment on a short action sequence and a full episode.

This demonstration does not train a policy. It checks that every lockdown
level can be selected and that a default episode lasts exactly 180 steps.
"""

from config import NO_LOCKDOWN, PARTIAL_LOCKDOWN, STRICT_LOCKDOWN
from environment import EpidemicEnvironment


def run_short_demo() -> None:
    """Step through all three lockdown levels and print each transition."""
    environment = EpidemicEnvironment()
    state = environment.reset()
    actions = (
        NO_LOCKDOWN,
        PARTIAL_LOCKDOWN,
        STRICT_LOCKDOWN,
        NO_LOCKDOWN,
        PARTIAL_LOCKDOWN,
        STRICT_LOCKDOWN,
    )

    print("Short environment demonstration")
    print(f"Initial discrete state: {state}")
    for action in actions:
        state, reward, done, info = environment.step(action)
        print(
            f"state={state} action={action} ({info['lockdown_action']}) "
            f"reward={reward:.4f} hospital_demand={float(info['hospital_demand']):.4f} "
            f"economic_cost={float(info['daily_economic_cost']):.4f} done={done}"
        )


def run_full_episode() -> None:
    """Show that the default configuration ends on step 180."""
    environment = EpidemicEnvironment()
    environment.reset()
    done = False
    steps = 0
    info: dict[str, float | int | str] = {}
    while not done:
        _, _, done, info = environment.step(NO_LOCKDOWN)
        steps += 1

    print("Full episode demonstration")
    print(f"Steps: {steps}")
    print(f"Final day: {info['day']}")
    print(f"Final discrete state: {environment.current_state()}")
    print(f"done={done}")
    try:
        environment.step(NO_LOCKDOWN)
    except RuntimeError as error:
        print(f"Further step rejected: {error}")


def main() -> None:
    """Run both demonstrations."""
    run_short_demo()
    print()
    run_full_episode()


if __name__ == "__main__":
    main()
