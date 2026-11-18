import numpy as np

from quotecraft.models.forward import fit_forward


def test_recovers_forward():
    F, D = 50_000.0, 1.8e-5
    k = np.array([40000, 45000, 50000, 55000, 60000], float)
    noise = np.array([1e-7, -1e-7, 5e-8, -5e-8, 0.0])
    y = D * (F - k) + noise
    # split the synthetic parity gap across call and put mids
    call = y / 2
    put = -y / 2
    fit = fit_forward(k, call, put, np.full(5, 1e-4), np.full(5, 1e-4))
    assert fit is not None
    assert abs(fit["F"] - F) / F < 1e-3
    assert abs(fit["D"] - D) / D < 1e-3
    assert fit["r2"] > 0.99


def test_rejects_a_discount_that_is_not_a_btc_premium():
    k = np.array([40000, 45000, 50000, 55000, 60000], float)
    D = 0.01
    F = 50_000.0
    y = D * (F - k)
    fit = fit_forward(k, y / 2, -y / 2, np.full(5, 1e-4), np.full(5, 1e-4))
    assert fit is None
