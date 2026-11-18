import math

import numpy as np

from quotecraft.models.black76 import delta, gamma, implied_vol, parity_gap, price, theta, vega


def test_put_call_parity():
    F, K, T, sig, D = 100.0, 110.0, 0.4, 0.55, 0.98
    gap = parity_gap(price(F, K, T, sig, D, True), price(F, K, T, sig, D, False), F, K, D)
    assert abs(gap) < 1e-10


def test_greeks_match_finite_differences():
    F, K, T, sig, D = 100.0, 100.0, 0.3, 0.5, 1.0
    for is_call in (True, False):
        base = price(F, K, T, sig, D, is_call)
        dF = 1e-4 * F
        fd = (price(F + dF, K, T, sig, D, is_call) - price(F - dF, K, T, sig, D, is_call)) / (2 * dF)
        assert abs(fd - delta(F, K, T, sig, D, is_call)) / abs(fd) < 1e-6
        fd_g = (
            price(F + dF, K, T, sig, D, is_call) - 2 * base + price(F - dF, K, T, sig, D, is_call)
        ) / dF ** 2
        assert abs(fd_g - gamma(F, K, T, sig, D)) / abs(fd_g) < 1e-6
        ds = 1e-5
        fd_v = (price(F, K, T, sig + ds, D, is_call) - price(F, K, T, sig - ds, D, is_call)) / (2 * ds)
        assert abs(fd_v - vega(F, K, T, sig, D)) / abs(fd_v) < 1e-6
        dT = 1e-6
        # calendar theta is minus dPrice/dT
        fd_th = -(price(F, K, T + dT, sig, D, is_call) - price(F, K, T - dT, sig, D, is_call)) / (2 * dT)
        assert abs(fd_th - theta(F, K, T, sig, D)) / abs(fd_th) < 1e-6


def test_iv_round_trip():
    F, K, T, sig, D = 80_000.0, 90_000.0, 20 / 365, 0.62, 1.2e-5
    for is_call in (True, False):
        px = price(F, K, T, sig, D, is_call)
        got = implied_vol(px, F, K, T, D, is_call)
        assert abs(got - sig) < 1e-8


def test_real_forward_r2_printed():
    from pathlib import Path

    day = Path(__file__).resolve().parents[1] / "data" / "2025-03-01" / "quotes.parquet"
    if not day.exists():
        print("real forward R2: no cache yet")
        return
    from quotecraft.data.events import median_forward_r2

    r2 = median_forward_r2("2025-03-01")
    print(f"real median parity R^2 {r2:.6f}")
    assert r2 == r2
