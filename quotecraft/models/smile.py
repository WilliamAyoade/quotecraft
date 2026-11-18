"""Total-variance smile: w(k) = a + b k + c k², c >= 0, weighted least squares."""

from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear


def fit_smile(k: np.ndarray, w: np.ndarray, weight: np.ndarray) -> dict | None:
    k = np.asarray(k, dtype=float)
    w = np.asarray(w, dtype=float)
    weight = np.asarray(weight, dtype=float)
    ok = np.isfinite(k) & np.isfinite(w) & np.isfinite(weight) & (weight > 0) & (w > 0)
    if int(ok.sum()) < 4:
        return None
    k, w, weight = k[ok], w[ok], weight[ok]
    X = np.column_stack([np.ones(k.size), k, k * k])
    sw = np.sqrt(weight)
    res = lsq_linear(X * sw[:, None], w * sw, bounds=([-np.inf, -np.inf, 0.0], [np.inf, np.inf, np.inf]))
    if not res.success:
        return None
    a, b, c = (float(v) for v in res.x)
    if c < 0:
        c = 0.0
    yhat = a + b * k + c * k * k
    ss_res = float(np.sum(weight * (w - yhat) ** 2))
    ybar = float(np.sum(weight * w) / np.sum(weight))
    ss_tot = float(np.sum(weight * (w - ybar) ** 2))
    r2 = 1.0 if ss_tot <= 0 else 1.0 - ss_res / ss_tot
    return {"a": a, "b": b, "c": c, "r2": r2, "n": int(k.size)}


def total_variance(k: np.ndarray, coef: dict) -> np.ndarray:
    k = np.asarray(k, dtype=float)
    w = coef["a"] + coef["b"] * k + coef["c"] * k * k
    return np.maximum(w, 1e-8)


def vol_from_total(w: np.ndarray, t_years: float) -> np.ndarray:
    if t_years <= 0:
        return np.full_like(np.asarray(w, dtype=float), np.nan, dtype=float)
    return np.sqrt(np.maximum(w, 0.0) / t_years)
