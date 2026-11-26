
# ============================================================
# Imports and system setup
# ============================================================

import inspect
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend: figures are only saved, never shown
import matplotlib.pyplot as plt

# Output folder for all generated figures and numbers.
# Submission layout: <group>/code/main.py and <group>/results/, so results/
# sits next to code/. The folder is created automatically on each run.
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# System matrices
I2 = np.eye(2)
O2 = np.zeros((2, 2))

M = np.block([
    [I2, I2],
    [O2, I2]
])

B = np.vstack([O2, I2])

# Simulation parameters
N = 200
T = 10
sigma = 0.01
umax = 0.01

z0 = np.array([1., 0., 0., 0.25])


# ============================================================
# Question 1: Construct prediction matrices
# ============================================================

def construct_prediction_matrices(T):
    """
    Construct A and C such that Z = A @ u + C @ z_t.
    """

    if not isinstance(T, (int, np.integer)) or T < 1:
        raise ValueError("T must be an integer >= 1")

    A = np.zeros((4*T, 2*T))
    C = np.zeros((4*T, 4))

    for k in range(1, T + 1):

        C[4*(k-1):4*k, :] = np.linalg.matrix_power(M, k)

        for i in range(k):
            A[4*(k-1):4*k, 2*i:2*(i+1)] = (
                np.linalg.matrix_power(M, k-1-i) @ B
            )

    return A, C


# ============================================================
# Questions 2 and 3: Unconstrained MPC
# ============================================================

def mpcfree(zt, A, C):
    """
    Compute the first optimal control input for unconstrained MPC.
    """

    H = A.T @ A
    b = -A.T @ C @ zt

    u_opt = np.linalg.solve(H, b)

    return u_opt[:2]


# ============================================================
# Question 7: Constrained MPC using Projected Gradient Descent
# ============================================================

def mpc_pgd(zt, A, C, umax=0.01, tol=1e-8, max_iter=10000):
    """
    Compute the first optimal control input using PGD.
    """

    H = A.T @ A
    b = A.T @ C @ zt

    # Lipschitz constant and step size
    L = np.linalg.eigvalsh(H)[-1]
    gamma = 1.0 / L

    # Initial feasible point
    u = np.zeros(A.shape[1])

    for _ in range(max_iter):

        # Gradient descent step
        u_new = u - gamma * (H @ u + b)

        # Projection onto the feasible set
        u_new = np.clip(u_new, -umax, umax)

        # Projected gradient stopping criterion
        pg_norm = np.linalg.norm(u_new - u) / gamma

        u = u_new

        if pg_norm < tol:
            break
    else:
        # Tolerance not reached within max_iter iterations. Only counted
        # (for the report); the returned control is unchanged.
        mpc_pgd.max_iter_hits += 1

    return u[:2]


# Number of PGD solves that stopped at max_iter (written to results/values.tex)
mpc_pgd.max_iter_hits = 0


# ============================================================
# Questions 4, 8 and 9: Closed-loop simulation
# ============================================================

def simulate_mpc(controller, N, T, sigma, seed=42, **kwargs):
    """
    Simulate the stochastic system using a given MPC controller.

    Parameters
    ----------
    controller : function
        MPC controller (mpcfree or mpc_pgd).
    N : int
        Number of simulation steps.
    T : int
        Prediction horizon.
    sigma : float
        Standard deviation of Gaussian noise.
    seed : int
        Random seed.
    kwargs :
        Additional arguments passed to the controller.

    Returns
    -------
    states : ndarray, shape (N+1, 4)
    controls : ndarray, shape (N, 2)
    """

    # Construct prediction matrices once
    A, C = construct_prediction_matrices(T)

    # Initialize storage
    states = np.zeros((N + 1, 4))
    controls = np.zeros((N, 2))

    states[0] = z0

    rng = np.random.default_rng(seed)

    for t in range(N):

        # Compute control input
        ut = controller(states[t], A, C, **kwargs)

        # Generate Gaussian noise
        e_t = rng.standard_normal(4)

        # Update state
        states[t+1] = M @ states[t] + B @ ut + sigma * e_t

        controls[t] = ut

    return states, controls


# ============================================================
# Run simulations
# ============================================================

# Unconstrained MPC
states_free, controls_free = simulate_mpc(
    mpcfree, N, T, sigma
)

# Constrained MPC using PGD
states_pgd, controls_pgd = simulate_mpc(
    mpc_pgd, N, T, sigma,
    umax=umax
)


# ============================================================
# Figure generation
# ============================================================
#
# Every figure is saved under a fixed name so the LaTeX report can include it
# with \includegraphics{<prefix>_<kind>.pdf} (graphicspath = results/):
#   <prefix>_states.pdf      position and velocity components over time
#   <prefix>_controls.pdf    control inputs (with +/- umax bounds if given)
#   <prefix>_norms.pdf       ||x_t|| and ||v_t|| over time
#   <prefix>_trajectory.pdf  path of the robot in the plane
# with <prefix> = "free" (unconstrained MPC) or "pgd" (constrained MPC).

# All figures share one size so they line up in a 2x2 grid in the report.
FIGSIZE = (6, 4.5)


def save_figure(fig, name):
    """Save a figure as results/<name>.pdf and close it."""
    path = RESULTS_DIR / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("Saved", path)


def save_results_figures(states, controls, title, prefix, umax=None):
    """
    Save position/velocity, control input, norm and trajectory figures.
    """

    time = np.arange(len(states))
    control_time = np.arange(len(controls))

    # Position and velocity
    fig, axes = plt.subplots(2, 1, figsize=FIGSIZE)

    axes[0].plot(time, states[:, 0], label=r'$x_1$')
    axes[0].plot(time, states[:, 1], label=r'$x_2$')
    axes[0].set_ylabel('Position')
    axes[0].set_title(f'{title}: Position')
    axes[0].legend()
    axes[0].grid()

    axes[1].plot(time, states[:, 2], label=r'$v_1$')
    axes[1].plot(time, states[:, 3], label=r'$v_2$')
    axes[1].set_xlabel('Time step')
    axes[1].set_ylabel('Velocity')
    axes[1].set_title(f'{title}: Velocity')
    axes[1].legend()
    axes[1].grid()

    fig.tight_layout()
    save_figure(fig, f"{prefix}_states")

    # Control inputs
    fig, ax = plt.subplots(figsize=FIGSIZE)

    ax.plot(control_time, controls[:, 0], label=r'$u_1$')
    ax.plot(control_time, controls[:, 1], label=r'$u_2$')

    if umax is not None:
        ax.axhline(umax, linestyle='--', linewidth=1, color='gray')
        ax.axhline(-umax, linestyle='--', linewidth=1, color='gray')

    ax.set_xlabel('Time step')
    ax.set_ylabel('Control input')
    ax.set_title(f'{title}: Control inputs')
    ax.legend()
    ax.grid()
    fig.tight_layout()
    save_figure(fig, f"{prefix}_controls")

    # Position and velocity norms
    position_norm = np.linalg.norm(states[:, :2], axis=1)
    velocity_norm = np.linalg.norm(states[:, 2:], axis=1)

    fig, ax = plt.subplots(figsize=FIGSIZE)

    ax.plot(time, position_norm, label=r'$\|x_t\|_2$')
    ax.plot(time, velocity_norm, label=r'$\|v_t\|_2$')

    ax.set_xlabel('Time step')
    ax.set_ylabel('Euclidean norm')
    ax.set_title(f'{title}: Position and velocity norms')
    ax.legend()
    ax.grid()
    fig.tight_layout()
    save_figure(fig, f"{prefix}_norms")

    # Trajectory in the plane
    fig, ax = plt.subplots(figsize=FIGSIZE)

    ax.plot(states[:, 0], states[:, 1], linewidth=1, label='trajectory')
    ax.plot(states[0, 0], states[0, 1], 'o', label='start $x_0$')
    ax.plot(states[-1, 0], states[-1, 1], 's', label=f'end $x_{{{len(states) - 1}}}$')
    ax.plot(0, 0, 'k+', markersize=12, label='origin')

    ax.set_xlabel(r'$x_1$')
    ax.set_ylabel(r'$x_2$')
    ax.set_title(f'{title}: Trajectory in the plane')
    ax.set_aspect('equal', adjustable='datalim')
    ax.legend()
    ax.grid()
    fig.tight_layout()
    save_figure(fig, f"{prefix}_trajectory")


# ============================================================
# Save figures and numerical results
# ============================================================

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

save_results_figures(
    states_free,
    controls_free,
    title="Unconstrained MPC",
    prefix="free"
)

save_results_figures(
    states_pgd,
    controls_pgd,
    title="Constrained MPC (PGD)",
    prefix="pgd",
    umax=umax
)

summary = "\n".join([
    "Unconstrained MPC",
    f"Final state: {states_free[-1]}",
    f"Maximum control magnitude: {np.max(np.abs(controls_free))}",
    "",
    "Constrained MPC (PGD)",
    f"Final state: {states_pgd[-1]}",
    f"Maximum control magnitude: {np.max(np.abs(controls_pgd))}",
])

print(summary)
(RESULTS_DIR / "summary.txt").write_text(summary + "\n")


# ============================================================
# Numerical values for the LaTeX report
# ============================================================
#
# Writes results/values.tex, which the report loads with \input so every
# number quoted in the text is updated automatically on each run.

def tex_number(x, fmt):
    """Format a number for LaTeX (thousands separator written as {,})."""
    return format(x, fmt).replace(",", "{,}")


A_report, _ = construct_prediction_matrices(T)
eigs = np.linalg.eigvalsh(A_report.T @ A_report)
L_report, mu_report = eigs[-1], eigs[0]

pgd_max_iter = inspect.signature(mpc_pgd).parameters["max_iter"].default

values = {
    # Simulation parameters
    "valN": tex_number(N, "d"),
    "valT": tex_number(T, "d"),
    "valSigma": tex_number(sigma, "g"),
    "valUmax": tex_number(umax, "g"),
    "valZzero": ",".join(format(v, "g") for v in z0),
    "valVzeroTwo": tex_number(z0[3], "g"),
    # Conditioning of A^T A
    "valL": tex_number(L_report, ".2f"),
    "valMu": tex_number(mu_report, ".4f"),
    "valKappa": tex_number(L_report / mu_report, ".1f"),
    # PGD iterations
    "valMaxIter": tex_number(pgd_max_iter, ",d"),
    "valMaxIterHits": tex_number(mpc_pgd.max_iter_hits, "d"),
    # Simulation outcomes
    "valFreeMaxU": tex_number(np.max(np.abs(controls_free)), ".2f"),
    "valPgdMaxU": tex_number(np.max(np.abs(controls_pgd)), "g"),
    "valPgdPeakX": tex_number(np.max(np.linalg.norm(states_pgd[:, :2], axis=1)), ".1f"),
    # Minimum number of steps to brake v_2(0) at rate umax
    "valBrakeSteps": tex_number(int(np.ceil(z0[3] / umax - 1e-9)), "d"),
}

values_tex = "% Generated by code/main.py -- do not edit by hand.\n" + "".join(
    f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in values.items()
)
(RESULTS_DIR / "values.tex").write_text(values_tex)
print("Saved", RESULTS_DIR / "values.tex")
