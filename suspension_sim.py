"""Simulate a 1-DOF quarter-car crossing a half-sine speed bump."""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


# Quarter-car properties
MASS = 300.0       # kg
STIFFNESS = 20_000.0  # N/m
C_CRIT = 2.0 * np.sqrt(MASS * STIFFNESS)  # N s/m

# Road bump and vehicle speed
SPEED = 10.0       # m/s
BUMP_HEIGHT = 0.1  # m
BUMP_WIDTH = 1.0   # m
DURATION = 4.0     # s


def road_displacement(time):
    """Return the half-sine road height at the vehicle contact point."""
    bump_duration = BUMP_WIDTH / SPEED
    road = np.zeros_like(np.asarray(time, dtype=float))
    on_bump = (time >= 0.0) & (time <= bump_duration)
    road[on_bump] = BUMP_HEIGHT * np.sin(np.pi * SPEED * np.asarray(time)[on_bump] / BUMP_WIDTH)
    return road


def suspension_ode(time, state, damping):
    """State derivative for sprung-mass displacement relative to ground datum."""
    displacement, velocity = state
    road = road_displacement(time)
    acceleration = (-damping * velocity - STIFFNESS * (displacement - road)) / MASS
    return [velocity, acceleration]


def main():
    time = np.linspace(0.0, DURATION, 4001)
    damping_cases = {
        "Underdamped (0.2 $c_{crit}$)": 0.2 * C_CRIT,
        "Critically damped (1.0 $c_{crit}$)": C_CRIT,
        "Overdamped (2.0 $c_{crit}$)": 2.0 * C_CRIT,
    }

    plt.figure(figsize=(9, 5))
    for label, damping in damping_cases.items():
        solution = solve_ivp(
            suspension_ode,
            (0.0, DURATION),
            y0=[0.0, 0.0],
            args=(damping,),
            t_eval=time,
            rtol=1e-8,
            atol=1e-10,
        )
        plt.plot(solution.t, solution.y[0], label=label, linewidth=2)

    plt.axhline(0.0, color="black", linewidth=0.7)
    plt.xlabel("Time (s)")
    plt.ylabel("Vertical displacement (m)")
    plt.title("Quarter-Car Response for Different Damping Levels")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("damping_comparison.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
