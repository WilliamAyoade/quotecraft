"""Black-76 prices, implied vol, and greeks.

Premiums are in the same units as ``D * (F - K)``. With the forward fit
``C - P = D * (F - K)``, ``D`` carries the discount and the conversion from
the forward's currency into the premium currency.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _ncdf(x: float) -> float:
    return float(norm.cdf(x))


def _npdf(x: float) -> float:
    return math.exp(-0.5 * x * x) * _INV_SQRT_2PI


def _d1_d2(F: float, K: float, T: float, sigma: float) -> tuple[float, float]:
    s = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * T) / s
    return d1, d1 - s


def price(F: float, K: float, T: float, sigma: float, D: float, is_call: bool) -> float:
    """Black-76 premium. ``is_call`` True for a call."""
    F = float(F)
    K = float(K)
    T = float(T)
    sigma = float(sigma)
    D = float(D)
    if F <= 0 or K <= 0 or D < 0:
        return float("nan")
    intrinsic = D * (max(F - K, 0.0) if is_call else max(K - F, 0.0))
    if T <= 1e-12 or sigma <= 1e-12:
        return intrinsic
    d1, d2 = _d1_d2(F, K, T, sigma)
    if is_call:
        return D * (F * _ncdf(d1) - K * _ncdf(d2))
    return D * (K * _ncdf(-d2) - F * _ncdf(-d1))


def delta(F: float, K: float, T: float, sigma: float, D: float, is_call: bool) -> float:
    """d(premium)/dF."""
    if T <= 1e-12 or sigma <= 1e-12 or F <= 0 or K <= 0:
        if is_call:
            return D if F > K else 0.0
        return -D if F < K else 0.0
    d1, _ = _d1_d2(F, K, T, sigma)
    if is_call:
        return D * _ncdf(d1)
    return D * (_ncdf(d1) - 1.0)


def gamma(F: float, K: float, T: float, sigma: float, D: float) -> float:
    """d²(premium)/dF². Same for calls and puts."""
    if T <= 1e-12 or sigma <= 1e-12 or F <= 0 or K <= 0:
        return 0.0
    d1, _ = _d1_d2(F, K, T, sigma)
    return D * _npdf(d1) / (F * sigma * math.sqrt(T))


def vega(F: float, K: float, T: float, sigma: float, D: float) -> float:
    """d(premium)/d(sigma). Sigma is in absolute vol, not vol points."""
    if T <= 1e-12 or sigma <= 1e-12 or F <= 0 or K <= 0:
        return 0.0
    d1, _ = _d1_d2(F, K, T, sigma)
    return D * F * _npdf(d1) * math.sqrt(T)


def theta(F: float, K: float, T: float, sigma: float, D: float) -> float:
    """Calendar decay d(premium)/dt, holding F, D, and sigma fixed. Negative for long options."""
    if T <= 1e-12 or sigma <= 1e-12 or F <= 0 or K <= 0:
        return 0.0
    d1, _ = _d1_d2(F, K, T, sigma)
    dprice_dT = D * F * _npdf(d1) * sigma / (2.0 * math.sqrt(T))
    return -dprice_dT


def greeks(F: float, K: float, T: float, sigma: float, D: float, is_call: bool) -> dict[str, float]:
    return {
        "price": price(F, K, T, sigma, D, is_call),
        "delta": delta(F, K, T, sigma, D, is_call),
        "gamma": gamma(F, K, T, sigma, D),
        "vega": vega(F, K, T, sigma, D),
        "theta": theta(F, K, T, sigma, D),
    }


def implied_vol(
    target: float,
    F: float,
    K: float,
    T: float,
    D: float,
    is_call: bool,
    lo: float = 1e-4,
    hi: float = 5.0,
) -> float:
    """Newton implied vol, Brent if Newton leaves the bracket or stalls."""
    if not math.isfinite(target) or T <= 1e-12 or F <= 0 or K <= 0 or D <= 0:
        return float("nan")
    intrinsic = D * (max(F - K, 0.0) if is_call else max(K - F, 0.0))
    upper = D * (F if is_call else K)
    if target < intrinsic - 1e-12 or target > upper + 1e-8:
        return float("nan")
    if abs(target - intrinsic) <= 1e-14:
        return 0.0

    def f(sig: float) -> float:
        return price(F, K, T, sig, D, is_call) - target

    sigma = 0.6
    for _ in range(25):
        v = vega(F, K, T, sigma, D)
        diff = price(F, K, T, sigma, D, is_call) - target
        if abs(diff) < 1e-12 * max(1.0, abs(target)):
            return sigma
        if v < 1e-14 or not math.isfinite(v):
            break
        nxt = sigma - diff / v
        if not math.isfinite(nxt) or nxt <= lo or nxt >= hi:
            break
        if abs(nxt - sigma) < 1e-12:
            return nxt
        sigma = nxt
    else:
        return sigma

    # Brent on a bracket that contains a root.
    flo, fhi = f(lo), f(hi)
    if not math.isfinite(flo) or not math.isfinite(fhi) or flo * fhi > 0:
        return float("nan")
    a, b = lo, hi
    fa, fb = flo, fhi
    for _ in range(80):
        c = 0.5 * (a + b)
        fc = f(c)
        if abs(fc) < 1e-12 * max(1.0, abs(target)) or (b - a) < 1e-12:
            return c
        if fa * fc <= 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return 0.5 * (a + b)


def parity_gap(call: float, put: float, F: float, K: float, D: float) -> float:
    """C - P - D*(F - K). Zero when put-call parity holds."""
    return call - put - D * (F - K)


def _d1_vec(F, K, T, sigma):
    s = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / s
    return d1, d1 - s, s


def price_array(F, K, T, sigma, D, is_call):
    F, K, T, sigma, D = (np.asarray(a, dtype=float) for a in (F, K, T, sigma, D))
    is_call = np.asarray(is_call, dtype=bool)
    out = np.empty(F.shape, dtype=float)
    live = (T > 1e-12) & (sigma > 1e-12) & (F > 0) & (K > 0)
    d1, d2, _ = _d1_vec(np.where(live, F, 1.0), np.where(live, K, 1.0), np.where(live, T, 1.0), np.where(live, sigma, 1.0))
    call = D * (F * norm.cdf(d1) - K * norm.cdf(d2))
    put = D * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
    intrinsic = np.where(is_call, np.maximum(F - K, 0.0), np.maximum(K - F, 0.0)) * D
    out = np.where(live, np.where(is_call, call, put), intrinsic)
    return out


def greeks_array(F, K, T, sigma, D, is_call):
    F, K, T, sigma, D = (np.asarray(a, dtype=float) for a in (F, K, T, sigma, D))
    is_call = np.asarray(is_call, dtype=bool)
    live = (T > 1e-12) & (sigma > 1e-12) & (F > 0) & (K > 0)
    d1, d2, s = _d1_vec(np.where(live, F, 1.0), np.where(live, K, 1.0), np.where(live, T, 1.0), np.where(live, sigma, 0.5))
    pdf = norm.pdf(d1)
    delta_c = D * norm.cdf(d1)
    delta_p = D * (norm.cdf(d1) - 1.0)
    delta = np.where(is_call, delta_c, delta_p)
    gam = D * pdf / (F * sigma * np.sqrt(np.maximum(T, 1e-12)))
    veg = D * F * pdf * np.sqrt(np.maximum(T, 1e-12))
    th = -D * F * pdf * sigma / (2.0 * np.sqrt(np.maximum(T, 1e-12)))
    delta = np.where(live, delta, np.where(is_call, np.where(F > K, D, 0.0), np.where(F < K, -D, 0.0)))
    gam = np.where(live, gam, 0.0)
    veg = np.where(live, veg, 0.0)
    th = np.where(live, th, 0.0)
    return delta, gam, veg, th


def implied_vol_array(target, F, K, T, D, is_call):
    target = np.asarray(target, dtype=float)
    sigma = np.full(target.shape, 0.6)
    for _ in range(15):
        px = price_array(F, K, T, sigma, D, is_call)
        _, _, veg, _ = greeks_array(F, K, T, sigma, D, is_call)
        diff = px - target
        step = np.zeros_like(diff)
        live = veg > 1e-12
        step[live] = diff[live] / veg[live]
        sigma = np.clip(sigma - step, 1e-4, 5.0)
        if np.nanmax(np.abs(diff)) < 1e-8:
            break
    px = price_array(F, K, T, sigma, D, is_call)
    bad = ~np.isfinite(target) | (np.abs(px - target) > 1e-4 * np.maximum(1.0, np.abs(target)))
    sigma = sigma.astype(float)
    sigma[bad] = np.nan
    return sigma
