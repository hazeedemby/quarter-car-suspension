"""Simulate a 1-DOF quarter-car crossing a half-sine speed bump."""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


# Quarter-car properties
MASS = 300.0       # kg
STIFFNESS = 20_000.0  # N/m
DAMPING = 1_500.0  # N s/m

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


def suspension_ode(time, state):
    """State derivative for sprung-mass displacement relative to ground datum."""
    displacement, velocity = state
    road = road_displacement(time)
    acceleration = (-DAMPING * (velocity - 0.0) - STIFFNESS * (displacement - road)) / MASS
    return [velocity, acceleration]


def main():
    time = np.linspace(0.0, DURATION, 4001)
    solution = solve_ivp(
        suspension_ode,
        (0.0, DURATION),
        y0=[0.0, 0.0],
        t_eval=time,
        rtol=1e-8,
        atol=1e-10,
    )

    plt.figure(figsize=(9, 5))
    plt.plot(solution.t, solution.y[0], label="Sprung-mass displacement", linewidth=2)
    plt.plot(time, road_displacement(time), "--", label="Road displacement", linewidth=1.5)
    plt.axhline(0.0, color="black", linewidth=0.7)
    plt.xlabel("Time (s)")
    plt.ylabel("Vertical displacement (m)")
    plt.title("Quarter-Car Response to a Half-Sine Speed Bump")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("basic_response.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
