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
SWEEP_DURATION = 10.0  # s; long enough to evaluate settling at low damping
GRAVITY = 9.80665  # m/s^2


def road_displacement(time):
    """Return the half-sine road height at the vehicle contact point."""
    bump_duration = BUMP_WIDTH / SPEED
    time_array = np.asarray(time, dtype=float)
    on_bump = (time_array >= 0.0) & (time_array <= bump_duration)
    return np.where(
        on_bump,
        BUMP_HEIGHT * np.sin(np.pi * SPEED * time_array / BUMP_WIDTH),
        0.0,
    )


def suspension_ode(time, state, damping):
    """State derivative for sprung-mass displacement relative to ground datum."""
    displacement, velocity = state
    road = road_displacement(time)
    acceleration = (-damping * velocity - STIFFNESS * (displacement - road)) / MASS
    return [velocity, acceleration]


def solve_response(damping, duration, time_points=4001):
    """Solve the sprung-mass response for a selected damping coefficient."""
    time = np.linspace(0.0, duration, time_points)
    return solve_ivp(
        suspension_ode,
        (0.0, duration),
        y0=[0.0, 0.0],
        args=(damping,),
        t_eval=time,
        rtol=1e-8,
        atol=1e-10,
    )


def settling_time(time, displacement):
    """Return when displacement remains within 2% of its peak about equilibrium."""
    peak_displacement = np.max(np.abs(displacement))
    tolerance = 0.02 * peak_displacement
    outside_band = np.flatnonzero(np.abs(displacement) > tolerance)
    if outside_band.size == 0:
        return 0.0
    last_outside = outside_band[-1]
    return time[min(last_outside + 1, len(time) - 1)]


def main():
    time = np.linspace(0.0, DURATION, 4001)
    damping_cases = {
        "Underdamped (0.2 $c_{crit}$)": 0.2 * C_CRIT,
        "Critically damped (1.0 $c_{crit}$)": C_CRIT,
        "Overdamped (2.0 $c_{crit}$)": 2.0 * C_CRIT,
    }

    plt.figure(figsize=(9, 5))
    for label, damping in damping_cases.items():
        solution = solve_response(damping, DURATION)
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

    damping_ratios = np.linspace(0.1, 2.0, 30)
    peak_accelerations_g = []
    settling_times = []

    for zeta in damping_ratios:
        solution = solve_response(zeta * C_CRIT, SWEEP_DURATION, time_points=10001)
        displacement = solution.y[0]
        velocity = solution.y[1]
        acceleration = (
            -zeta * C_CRIT * velocity
            - STIFFNESS * (displacement - road_displacement(solution.t))
        ) / MASS
        peak_accelerations_g.append(np.max(np.abs(acceleration)) / GRAVITY)
        settling_times.append(settling_time(solution.t, displacement))

    peak_accelerations_g = np.asarray(peak_accelerations_g)
    settling_times = np.asarray(settling_times)

    # Equal-weight, min-max normalized score: lower acceleration and shorter settling are preferred.
    comfort_score = (peak_accelerations_g - peak_accelerations_g.min()) / np.ptp(peak_accelerations_g)
    settling_score = (settling_times - settling_times.min()) / np.ptp(settling_times)
    optimal_index = np.argmin(comfort_score + settling_score)
    optimal_zeta = damping_ratios[optimal_index]
    print(
        f"Optimal damping ratio (equal-weight normalized comfort/settling score): "
        f"zeta = {optimal_zeta:.3f}"
    )

    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(damping_ratios, peak_accelerations_g, marker="o", color="tab:blue")
    axes[0].plot(optimal_zeta, peak_accelerations_g[optimal_index], "r*", markersize=12,
                 label=f"Balanced optimum: zeta = {optimal_zeta:.2f}")
    axes[0].set_ylabel("Peak acceleration (g)")
    axes[0].set_title("Suspension Engineering Tradeoff")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(damping_ratios, settling_times, marker="o", color="tab:orange")
    axes[1].plot(optimal_zeta, settling_times[optimal_index], "r*", markersize=12)
    axes[1].set_xlabel("Damping ratio, zeta")
    axes[1].set_ylabel("2% settling time (s)")
    axes[1].grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig("engineering_tradeoff.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
