"""Exact one-dimensional quoting HJB and its Riccati (quadratic) approximation.

Inventory q is an integer. The fill intensity at distance δ from fair value is
λ(δ) = A exp(-k δ). The value θ solves, going forward in time-to-go τ,

    dθ/dτ = -½ γ σ² q² + Σ_sides (A/k) e^{-1} exp(-k (θ(q) - θ(q_next)))

with θ(0, q) = 0. The optimal distance is δ = (θ(q) - θ(q_next)) + 1/k.

The Riccati approximation is θ(q) = -α(τ) q². Matching the q² terms gives

    α' = ½ γ σ² - 4 A k e^{-1} α² exp(-k α),    α(0) = 0.

The stationary α sets α' = 0. Quotes are

    δ_bid(q) = 1/k + α (1 + 2 q)
    δ_ask(q) = 1/k + α (1 - 2 q).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar


def solve_hjb(
    intensity_a: float,
    intensity_k: float,
    gamma: float,
    variance: float,
    horizon: float,
    q_max: int = 12,
    n_steps: int = 20000,
) -> np.ndarray:
    """Return θ on q = -q_max..q_max at the horizon."""
    m = 2 * q_max + 1
    theta = np.zeros(m)
    dt = horizon / n_steps
    scale = (intensity_a / intensity_k) * math.exp(-1.0)
    center = q_max
    for _ in range(n_steps):
        new = np.empty(m)
        for i in range(m):
            q = i - q_max
            pen = 0.5 * gamma * variance * q * q
            ben = 0.0
            if i - 1 >= 0:
                ben += scale * math.exp(-intensity_k * (theta[i] - theta[i - 1]))
            if i + 1 < m:
                ben += scale * math.exp(-intensity_k * (theta[i] - theta[i + 1]))
            new[i] = theta[i] + dt * (-pen + ben)
        theta = new - new[center]
    return theta


def hjb_quotes(theta: np.ndarray, intensity_k: float, q_max: int) -> list[tuple[int, float, float]]:
    rows = []
    n = 2 * q_max
    for i, q in enumerate(range(-q_max, q_max + 1)):
        bid = theta[i] - theta[i + 1] + 1.0 / intensity_k if i < n else float("nan")
        ask = theta[i] - theta[i - 1] + 1.0 / intensity_k if i > 0 else float("nan")
        rows.append((q, bid, ask))
    return rows


def stationary_alpha(intensity_a: float, intensity_k: float, gamma: float, variance: float) -> float:
    """Closed form of the scalar Riccati equilibrium. Zero when there is no variance."""
    if variance <= 0 or gamma <= 0 or intensity_a <= 0 or intensity_k <= 0:
        return 0.0
    coef = 4.0 * intensity_a * intensity_k * math.exp(-1.0)
    target = 0.5 * gamma * variance

    def f(alpha: float) -> float:
        return target - coef * alpha * alpha * math.exp(-intensity_k * alpha)

    hi = 1.0
    while f(hi) > 0 and hi < 1e6:
        hi *= 2.0
    if f(hi) > 0:
        return hi
    return float(root_scalar(f, bracket=[1e-14, hi]).root)


def integrate_alpha(
    intensity_a: float,
    intensity_k: float,
    gamma: float,
    variance: float,
    horizon: float,
) -> float:
    """Integrate the scalar Riccati ODE out to ``horizon``."""
    coef = 4.0 * intensity_a * intensity_k * math.exp(-1.0)
    target = 0.5 * gamma * variance

    def ode(_t, y):
        a = y[0]
        return [target - coef * a * a * math.exp(-intensity_k * a)]

    sol = solve_ivp(ode, (0.0, horizon), [0.0], rtol=1e-8, atol=1e-10, dense_output=False)
    return float(sol.y[0, -1])


def riccati_quotes(alpha: float, intensity_k: float, q: int) -> tuple[float, float]:
    bid = 1.0 / intensity_k + alpha * (1.0 + 2.0 * q)
    ask = 1.0 / intensity_k + alpha * (1.0 - 2.0 * q)
    return bid, ask


def alphas_for_variance(variance: np.ndarray, intensity_a: float, intensity_k: float, gamma: float) -> np.ndarray:
    """Vector Newton solve of the stationary scalar Riccati, one α per variance."""
    var = np.asarray(variance, dtype=float)
    coef = 4.0 * intensity_a * intensity_k * math.exp(-1.0)
    target = 0.5 * gamma * var
    alpha = np.sqrt(np.maximum(target, 0.0) / coef)
    for _ in range(10):
        ea = np.exp(-intensity_k * alpha)
        f = target - coef * alpha * alpha * ea
        fp = -coef * (2.0 * alpha * ea - intensity_k * alpha * alpha * ea)
        fp = np.where(np.abs(fp) < 1e-18, -1e-18, fp)
        alpha = np.maximum(alpha - f / fp, 0.0)
    alpha = np.where(var > 0, alpha, 0.0)
    return alpha
