# Model Predictive Control (MPC) — Stochastic Dynamical System

## Overview

This project implements and compares two Model Predictive Control (MPC) strategies for a stochastic discrete-time dynamical system:

1. **Unconstrained MPC:** Computes the optimal control sequence analytically by solving an unconstrained quadratic optimization problem.
2. **Constrained MPC:** Solves the corresponding optimization problem subject to box constraints on the control inputs, using Projected Gradient Descent (PGD).

Both controllers are evaluated through closed-loop simulations under Gaussian process noise. The project also generates figures and numerical results for analysis and inclusion in the accompanying LaTeX report.

## Mathematical Model

The system describes a two-dimensional double integrator:

\[
z_{t+1}=Mz_t+Bu_t+\sigma e_t,
\]

where the state is

\[
z_t =
\begin{bmatrix}
x_{1,t}\\
x_{2,t}\\
v_{1,t}\\
v_{2,t}
\end{bmatrix}
\in\mathbb{R}^4,
\]

and the control input is

\[
u_t =
\begin{bmatrix}
u_{1,t}\\
u_{2,t}
\end{bmatrix}
\in\mathbb{R}^2.
\]

The system matrices are

\[
M =
\begin{bmatrix}
I_2 & I_2\\
0_2 & I_2
\end{bmatrix},
\qquad
B =
\begin{bmatrix}
0_2\\
I_2
\end{bmatrix}.
\]

The stochastic disturbance is modeled as

\[
e_t\sim\mathcal{N}(0,I_4).
\]

The objective is to drive the system toward the origin while minimizing the accumulated squared state norm over a finite prediction horizon.

## Model Predictive Control Formulation

For a prediction horizon \(T\), the future states can be expressed as

\[
Z=Au+Cz_t,
\]

where:

- \(Z\in\mathbb{R}^{4T}\) is the stacked vector of predicted states.
- \(u\in\mathbb{R}^{2T}\) is the stacked vector of future control inputs.
- \(A\in\mathbb{R}^{4T\times 2T}\) and \(C\in\mathbb{R}^{4T\times4}\) are prediction matrices.

The matrices are constructed using powers of the system matrix \(M\).

The optimization objective is

\[
\min_u \frac{1}{2}\|Au+Cz_t\|_2^2.
\]

### 1. Unconstrained MPC

The unconstrained problem has the quadratic formulation

\[
\min_u \frac{1}{2}u^\top Hu+b^\top u,
\]

where

\[
H=A^\top A,
\qquad
b=A^\top Cz_t.
\]

The optimal control sequence satisfies

\[
Hu^*=-b.
\]

The implementation solves this linear system using `numpy.linalg.solve` and applies only the first control input:

\[
u_t=u^*_{1:2}.
\]

### 2. Constrained MPC — Projected Gradient Descent

The constrained controller imposes box constraints on every control component:

\[
-u_{\max}\leq u_{i,k}\leq u_{\max}.
\]

The optimization problem is solved using Projected Gradient Descent.

At each iteration, the algorithm performs a gradient step:

\[
\tilde u^{(k+1)}
=
u^{(k)}-\gamma(Hu^{(k)}+b),
\]

followed by projection onto the feasible set:

\[
u^{(k+1)}
=
\operatorname{clip}
\left(
\tilde u^{(k+1)},-u_{\max},u_{\max}
\right).
\]

The step size is selected using the largest eigenvalue of \(H\):

\[
\gamma=\frac{1}{\lambda_{\max}(H)}.
\]

The algorithm terminates when the projected gradient stopping criterion satisfies the specified tolerance or when the maximum number of iterations is reached.

As in the unconstrained case, only the first optimized control input is applied.

## Simulation Configuration

The default simulation parameters are:

| Parameter | Symbol | Value |
|---|---|---:|
| Simulation steps | \(N\) | 200 |
| Prediction horizon | \(T\) | 10 |
| Noise standard deviation | \(\sigma\) | 0.01 |
| Maximum control magnitude | \(u_{\max}\) | 0.01 |
| Initial state | \(z_0\) | \([1,0,0,0.25]^\top\) |
| Random seed | — | 42 |
| PGD tolerance | — | \(10^{-8}\) |
| Maximum PGD iterations | — | 10,000 |

Both controllers use the same initial state, simulation parameters, and random seed to ensure a consistent comparison under stochastic disturbances.

## Project Structure

The project follows the submission layout:

```text
project/
│
├── code/
│   └── main.py
│
├── results/
│   ├── free_states.pdf
│   ├── free_controls.pdf
│   ├── free_norms.pdf
│   ├── free_trajectory.pdf
│   │
│   ├── pgd_states.pdf
│   ├── pgd_controls.pdf
│   ├── pgd_norms.pdf
│   ├── pgd_trajectory.pdf
│   │
│   ├── summary.txt
│   └── values.tex
│
└── README.md
```

The `results/` directory is created automatically when the script runs.

## Generated Results

For each controller, the script generates four figures:

| Figure | Description |
|---|---|
| `*_states.pdf` | Position and velocity components over time |
| `*_controls.pdf` | Control inputs over time, including constraint boundaries for PGD |
| `*_norms.pdf` | Euclidean norms of position and velocity |
| `*_trajectory.pdf` | Two-dimensional trajectory of the system |

The prefixes identify the corresponding controller:

- `free_`: Unconstrained MPC.
- `pgd_`: Constrained MPC using Projected Gradient Descent.

Additionally:

- `summary.txt` contains the final states and maximum control magnitudes.
- `values.tex` contains automatically generated numerical values for the LaTeX report, including optimization conditioning, PGD iteration statistics, and simulation outcomes.

The numerical values are regenerated on every execution, ensuring consistency between the Python simulations and the LaTeX report.

## Requirements

The project requires Python 3 and the following libraries:

- NumPy
- Matplotlib

Install the dependencies using:

```bash
pip install numpy matplotlib
```

## Execution

From the project root directory, run:

```bash
python code/main.py
```

The script automatically:

1. Constructs the MPC prediction matrices.
2. Runs the unconstrained MPC simulation.
3. Runs the constrained MPC simulation using PGD.
4. Generates and saves all figures as PDF files.
5. Writes the numerical simulation summary.
6. Exports the numerical values required by the LaTeX report.

No manual creation of the results directory is necessary.

## Implementation Details

The implementation is organized into the following main functions:

| Function | Purpose |
|---|---|
| `construct_prediction_matrices(T)` | Constructs the prediction matrices \(A\) and \(C\). |
| `mpcfree(zt, A, C)` | Computes the first optimal control input for unconstrained MPC. |
| `mpc_pgd(zt, A, C, ...)` | Computes the first optimal control input using constrained PGD. |
| `simulate_mpc(controller, N, T, sigma, ...)` | Performs the stochastic closed-loop simulation. |
| `save_results_figures(...)` | Generates and saves the simulation figures. |
| `tex_number(x, fmt)` | Formats numerical values for LaTeX output. |

## Reproducibility

The random number generator is initialized using a fixed seed (`42`) through NumPy's `default_rng`. Consequently, both simulations use reproducible stochastic disturbances.

All generated figures and numerical outputs are saved automatically, making the project straightforward to execute and integrate with the accompanying report.

---

**Note:** The optimization is performed over the full prediction horizon, but only the first control input is applied at each time step. The optimization is then repeated using the updated system state, following the receding-horizon principle of Model Predictive Control.
