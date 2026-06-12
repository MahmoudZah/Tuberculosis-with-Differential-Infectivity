"""
TB model using Explicit Euler only.

The LSODA solver is used only as the book/reference solution for error comparison.
The script saves only these five figures:
    1) Case 1 Euler solution
    2) Case 1 absolute error in I
    3) Case 2 Euler solution
    4) Case 2 absolute error in I
    5) Case 2 Euler vs reference panels for I(t)
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


# Model parameters, all rates per year
PARAMS = {
    "lambda": 2.0,
    "beta": 0.025,
    "delta": 1.0,
    "p": 0.3,
    "mu": 0.0101,
    "k": 0.005,
    "r1": 0.0,
    "r2": 0.8182,
    "phi": 0.02,
    "gamma": 0.01,
    "d1": 0.022722,
    "d2": 0.20,
}

T_START = 0.0
T_END = 20.0
BASE_DT = 0.01
STEP_SIZES = [0.001, 0.01, 0.05, 0.1, 0.5]
OUTPUT_DIR = Path(__file__).resolve().parent / "tb_euler_selected_outputs"

COMP_TITLES = ["S (Susceptible)", "E (Exposed)", "I (Infectious)", "L (Latent)"]
COMP_COLORS = ["#4EA3D8", "#F2B84B", "#E65C62", "#70B77E"]


def tb_system(t, y, p):
    """TB ODE system: returns [dS/dt, dE/dt, dI/dt, dL/dt]."""
    S, E, I, L = y

    infection = p["beta"] * S * (I + p["delta"] * L)

    dS = p["lambda"] - infection - p["mu"] * S
    dE = (1 - p["p"]) * infection + p["r2"] * I - (p["mu"] + p["k"] * (1 - p["r1"])) * E
    dI = (
        p["p"] * infection
        + p["k"] * (1 - p["r1"]) * E
        + p["gamma"] * L
        - (p["mu"] + p["d1"] + p["phi"] * (1 - p["r2"]) + p["r2"]) * I
    )
    dL = p["phi"] * (1 - p["r2"]) * I - (p["mu"] + p["d2"] + p["gamma"]) * L

    return np.array([dS, dE, dI, dL], dtype=float)


def initial_conditions(case_number):
    """Case 1 is disease-free. Case 2 starts with E0 = 1."""
    S0 = PARAMS["lambda"] / PARAMS["mu"]

    if case_number == 1:
        return np.array([S0, 0.0, 0.0, 0.0], dtype=float)
    if case_number == 2:
        return np.array([S0, 1.0, 0.0, 0.0], dtype=float)

    raise ValueError("case_number must be 1 or 2")


def explicit_euler(y0, dt):
    """Forward Euler method: y_next = y_current + dt * f(t, y)."""
    steps = int(round((T_END - T_START) / dt))
    t = T_START + dt * np.arange(steps + 1)
    t[-1] = T_END

    y = np.zeros((steps + 1, 4), dtype=float)
    y[0] = y0

    for n in range(steps):
        y[n + 1] = y[n] + dt * tb_system(t[n], y[n], PARAMS)

    return t, y


def reference_solution(y0, t_eval):
    """Book/reference solution using LSODA."""
    sol = solve_ivp(
        fun=tb_system,
        t_span=(T_START, T_END),
        y0=y0,
        t_eval=t_eval,
        args=(PARAMS,),
        rtol=1e-8,
        atol=1e-8,
        method="LSODA",
    )

    if not sol.success:
        raise RuntimeError(sol.message)

    return sol.t, sol.y.T


def reference_on_grid(t_grid, t_ref, y_ref):
    """Interpolate the reference solution onto the Euler time grid."""
    return np.column_stack([np.interp(t_grid, t_ref, y_ref[:, i]) for i in range(4)])


def set_plot_style():
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 300,
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def plot_euler_compartments(case_number, t, y):
    """Save the 2x2 Euler solution plot for S, E, I, and L."""
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.2), sharex=True)
    fig.suptitle(f"Case {case_number}: Explicit Euler Solution (dt = {BASE_DT} yr)",
                 fontsize=13, fontweight="bold", y=0.98)

    for i, ax in enumerate(axes.flat):
        ax.plot(t, y[:, i], color=COMP_COLORS[i], linewidth=2)
        ax.fill_between(t, y[:, i], color=COMP_COLORS[i], alpha=0.12)
        ax.set_title(COMP_TITLES[i])
        ax.set_ylabel(COMP_TITLES[i])
        ax.set_xlim(T_START, T_END)

    for ax in axes[1, :]:
        ax.set_xlabel("Time (years)")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUTPUT_DIR / f"case_{case_number}_euler_solution_dt_0p01.png")
    plt.close(fig)


def plot_absolute_error(case_number, error_data):
    """Save |I_Euler - I_Reference| for all tested step sizes."""
    fig, ax = plt.subplots(figsize=(8.8, 5.4))

    max_error = max(float(np.max(error)) for _, _, error in error_data)

    for dt, t, error in error_data:
        ax.plot(t, error, linewidth=1.8, label=f"dt = {dt}")

    ax.set_title(f"Case {case_number}: Absolute Error |I_Euler - I_Reference|",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("|I_Euler(t) - I_LSODA(t)|")
    ax.legend(title="Step size")

    if max_error > 0:
        ax.set_yscale("log")
    else:
        ax.set_ylim(-0.01, 0.01)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"case_{case_number}_absolute_error_I_euler_vs_reference.png")
    plt.close(fig)


def plot_case_2_panels(t_ref, y_ref, euler_results):
    """Save the Case 2 panel comparison for I(t)."""
    fig, axes = plt.subplots(1, len(STEP_SIZES), figsize=(15, 3.4), sharey=True)
    fig.suptitle("Case 2: Euler vs Reference -- I(t)", fontsize=12, fontweight="bold", y=1.03)

    for ax, dt in zip(axes, STEP_SIZES):
        t_e, y_e = euler_results[dt]
        ax.plot(t_ref, y_ref[:, 2], color="black", linewidth=2.0, label="LSODA ref")
        ax.plot(t_e, y_e[:, 2], color="#E65C62", linestyle="--", linewidth=1.7, label="Euler")
        ax.set_title(f"dt = {dt} yr", fontsize=9, fontweight="bold")
        ax.set_xlabel("Time (years)")
        ax.set_xlim(T_START, T_END)
        ax.legend(fontsize=7)

    axes[0].set_ylabel("I(t) - Infectious")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "case_2_euler_vs_reference_I_panels.png")
    plt.close(fig)


def run_case(case_number):
    y0 = initial_conditions(case_number)

    t_ref_grid = np.linspace(T_START, T_END, int((T_END - T_START) / min(STEP_SIZES)) + 1)
    t_ref, y_ref = reference_solution(y0, t_ref_grid)

    euler_results = {}
    error_data = []

    for dt in STEP_SIZES:
        t_e, y_e = explicit_euler(y0, dt)
        y_ref_same_grid = reference_on_grid(t_e, t_ref, y_ref)
        error_I = np.abs(y_e[:, 2] - y_ref_same_grid[:, 2])

        euler_results[dt] = (t_e, y_e)
        error_data.append((dt, t_e, error_I))

    plot_euler_compartments(case_number, *euler_results[BASE_DT])
    plot_absolute_error(case_number, error_data)

    if case_number == 2:
        plot_case_2_panels(t_ref, y_ref, euler_results)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    set_plot_style()

    run_case(1)
    run_case(2)

    print(f"Saved the 5 requested figures in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
