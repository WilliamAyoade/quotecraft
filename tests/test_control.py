import numpy as np

from quotecraft.control.hjb1d import hjb_quotes, integrate_alpha, riccati_quotes, solve_hjb, stationary_alpha
from quotecraft.control.riccati import integrate_A, stationary_A


def test_riccati_quotes_near_exact_hjb():
    A, k, gamma, var = 40.0, 1.5, 0.05, 1.0
    theta = solve_hjb(A, k, gamma, var, horizon=8.0, q_max=12, n_steps=16000)
    rows = hjb_quotes(theta, k, 12)
    alpha = stationary_alpha(A, k, gamma, var)
    gaps = []
    for q, bid, ask in rows:
        if abs(q) > 5 or not np.isfinite(bid) or not np.isfinite(ask):
            continue
        b2, a2 = riccati_quotes(alpha, k, q)
        spread = bid + ask
        gaps.append(max(abs(bid - b2), abs(ask - a2)) / spread)
    gap = max(gaps)
    print(f"max quote gap Riccati vs exact HJB {100 * gap:.3f}% of spread")
    assert gap < 0.05


def test_riccati_ode_matches_closed_form():
    B = np.array([[2.0, 0.2], [0.2, 1.5]])
    Q = np.array([[0.4, 0.05], [0.05, 0.3]])
    got = integrate_A(B, Q, horizon=20.0)
    closed = stationary_A(B, Q)
    err = np.max(np.abs(got - closed))
    print(f"Riccati ODE vs closed form {err:.3e}")
    assert err < 1e-6
    # scalar ODE also settles on its closed form
    a_inf = stationary_alpha(40.0, 1.5, 0.05, 1.0)
    a_T = integrate_alpha(40.0, 1.5, 0.05, 1.0, horizon=30.0)
    assert abs(a_T - a_inf) < 1e-5
