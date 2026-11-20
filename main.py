
# ============================================================
# Imports and system setup
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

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

    return u[:2]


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
# Plotting function
# ============================================================

def plot_results(states, controls, title, umax=None):
    """
    Plot position, velocity, control inputs and norms of position and velocity.
    """

    time = np.arange(len(states))
    control_time = np.arange(len(controls))

    # Position and velocity
    fig, axes = plt.subplots(2, 1, figsize=(10, 7))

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

    plt.tight_layout()
    plt.show()

    # Control inputs
    plt.figure(figsize=(10, 4))

    plt.plot(control_time, controls[:, 0], label=r'$u_1$')
    plt.plot(control_time, controls[:, 1], label=r'$u_2$')

    if umax is not None:
        plt.axhline(umax, linestyle='--', linewidth=1)
        plt.axhline(-umax, linestyle='--', linewidth=1)

    plt.xlabel('Time step')
    plt.ylabel('Control input')
    plt.title(f'{title}: Control inputs')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

    # Position and velocity norms
    position_norm = np.linalg.norm(states[:, :2], axis=1)
    velocity_norm = np.linalg.norm(states[:, 2:], axis=1)

    plt.figure(figsize=(10, 4))

    plt.plot(time, position_norm, label=r'$\|x_t\|_2$')
    plt.plot(time, velocity_norm, label=r'$\|v_t\|_2$')

    plt.xlabel('Time step')
    plt.ylabel('Euclidean norm')
    plt.title(f'{title}: Position and velocity norms')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


# ============================================================
# Plot simulation results
# ============================================================

plot_results(
    states_free,
    controls_free,
    title="Unconstrained MPC"
)

plot_results(
    states_pgd,
    controls_pgd,
    title="Constrained MPC (PGD)",
    umax=umax
)


# ============================================================
# Numerical results
# ============================================================

print("Unconstrained MPC")
print("Final state:", states_free[-1])
print("Maximum control magnitude:", np.max(np.abs(controls_free)))

print("\nConstrained MPC (PGD)")
print("Final state:", states_pgd[-1])
print("Maximum control magnitude:", np.max(np.abs(controls_pgd)))
