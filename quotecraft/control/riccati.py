"""Matrix Lyapunov / Riccati ODE and its stationary closed form.

The curvature matrix A of θ(q) = -qᵀ A q obeys

    dA/dt = Q - B A - A Bᵀ

which converges to the unique solution of the continuous Lyapunov equation

    B A + A Bᵀ = Q

when B is positive definite. ``scipy.linalg.solve_continuous_lyapunov`` is that
closed form.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_lyapunov


def stationary_A(B: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Closed form: B A + A B.T = Q."""
    A = solve_continuous_lyapunov(np.asarray(B, float), np.asarray(Q, float))
    return 0.5 * (A + A.T)


def integrate_A(B: np.ndarray, Q: np.ndarray, horizon: float, A0: np.ndarray | None = None) -> np.ndarray:
    """Integrate the Riccati/Lyapunov ODE from A0 (default 0) out to ``horizon``."""
    B = np.asarray(B, float)
    Q = np.asarray(Q, float)
    n = B.shape[0]
    if A0 is None:
        A0 = np.zeros((n, n))
    A0 = np.asarray(A0, float)

    def ode(_t, y):
        A = y.reshape(n, n)
        dA = Q - B @ A - A @ B.T
        return dA.ravel()

    sol = solve_ivp(ode, (0.0, horizon), A0.ravel(), rtol=1e-8, atol=1e-10)
    A = sol.y[:, -1].reshape(n, n)
    return 0.5 * (A + A.T)


def factor_curvature(vega: np.ndarray, gamma: np.ndarray, phi_v: float, phi_g: float, c: np.ndarray) -> np.ndarray:
    """Diagonal of A = c_i * (φ_v v vᵀ + φ_g g gᵀ), the own-variance piece of θ."""
    return c * (phi_v * vega * vega + phi_g * gamma * gamma)
