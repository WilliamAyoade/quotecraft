"""One-dimensional Kalman filter for the log BTC price.

State is a random walk with variance ``q`` per second. Three observation
sources (swap trades, swap mids, parity forwards) have noise variances
``r0, r1, r2``. Irregular gaps add process variance ``q * dt``.

``(q, r)`` are fit by maximising the prediction-error Gaussian log-likelihood
with L-BFGS-B on the log-variances.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

try:
    from numba import njit
except ImportError:  # pragma: no cover

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]

        def wrap(fn):
            return fn

        return wrap


@njit(cache=True)
def filter_path(t: np.ndarray, z: np.ndarray, obs: np.ndarray, q: float, r: np.ndarray):
    """Return filtered state, predicted observation, innovation variance, log-likelihood.

    Likelihood skips the first observation. ``t`` is in seconds.
    """
    n = z.shape[0]
    xhat = np.empty(n)
    pred = np.empty(n)
    svar = np.empty(n)
    x = z[0]
    p = r[obs[0]]
    ll = 0.0
    for i in range(n):
        dt = 0.0 if i == 0 else t[i] - t[i - 1]
        if dt < 0.0:
            dt = 0.0
        p = p + q * dt
        ri = r[obs[i]]
        s = p + ri
        innov = z[i] - x
        pred[i] = x
        svar[i] = s
        if i > 0 and s > 0.0:
            ll -= 0.5 * (math.log(2.0 * math.pi) + math.log(s) + innov * innov / s)
        k = p / s
        x = x + k * innov
        p = (1.0 - k) * p
        xhat[i] = x
    return xhat, pred, svar, ll


def fit_variances(t: np.ndarray, z: np.ndarray, obs: np.ndarray, n_sources: int = 3) -> np.ndarray:
    """Return ``[q, r0, r1, r2]`` fit on this sample only."""
    t = np.ascontiguousarray(t, dtype=np.float64)
    z = np.ascontiguousarray(z, dtype=np.float64)
    obs = np.ascontiguousarray(obs, dtype=np.int64)

    def objective(theta: np.ndarray) -> float:
        var = np.exp(theta)
        q = float(var[0])
        r = np.empty(n_sources, dtype=np.float64)
        for i in range(n_sources):
            r[i] = float(var[1 + i])
        _, _, _, ll = filter_path(t, z, obs, q, r)
        if not np.isfinite(ll):
            return 1e12
        return -ll

    theta0 = np.array([-12.0, -10.0, -9.0, -8.0], dtype=float)
    bounds = [(-30.0, 2.0)] * (1 + n_sources)
    res = minimize(objective, theta0, method="L-BFGS-B", bounds=bounds)
    return np.exp(res.x)


def rmse_next_mid(
    t: np.ndarray,
    z: np.ndarray,
    obs: np.ndarray,
    q: float,
    r: np.ndarray,
    oos: np.ndarray,
) -> tuple[float, float]:
    """RMSE of the next swap mid, filter versus the last trade. ``oos`` selects rows."""
    _, pred, _, _ = filter_path(
        np.ascontiguousarray(t, np.float64),
        np.ascontiguousarray(z, np.float64),
        np.ascontiguousarray(obs, np.int64),
        float(q),
        np.ascontiguousarray(r, np.float64),
    )
    mid = obs == 1
    use = mid & oos
    if int(use.sum()) < 5:
        return float("nan"), float("nan")
    last_trade = np.empty(len(z))
    last = np.nan
    for i in range(len(z)):
        if obs[i] == 0:
            last = z[i]
        last_trade[i] = last
    ok = use & np.isfinite(last_trade)
    truth = np.exp(z[ok])
    filt = np.exp(pred[ok])
    trade = np.exp(last_trade[ok])
    rmse_f = float(np.sqrt(np.mean((filt - truth) ** 2)))
    rmse_t = float(np.sqrt(np.mean((trade - truth) ** 2)))
    return rmse_f, rmse_t


def simulate(q: float, r: np.ndarray, n: int, dt: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    x[0] = 11.0
    step = math.sqrt(q * dt)
    for i in range(1, n):
        x[i] = x[i - 1] + rng.normal(0.0, step)
    # all three sources at each time, dt = 0 within a timestamp
    t_list, z_list, o_list = [], [], []
    for i in range(n):
        for k, rk in enumerate(r):
            t_list.append(i * dt if k == 0 else i * dt)
            z_list.append(x[i] + rng.normal(0.0, math.sqrt(rk)))
            o_list.append(k)
    # same timestamp: process noise must be zero between sources.
    # filter_path uses t[i]-t[i-1], so set the two extra obs equal to the first.
    t = np.asarray(t_list, dtype=np.float64)
    return t, np.asarray(z_list, dtype=np.float64), np.asarray(o_list, dtype=np.int64)


def _main():
    import argparse
    from pathlib import Path

    import pyarrow.parquet as pq

    from quotecraft.config import DAYS

    p = argparse.ArgumentParser()
    p.add_argument("--day", default="2025-03-01")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    from quotecraft.data.events import load_observations

    params_path = root / "results" / "kalman_params.npy"
    if params_path.exists():
        var = np.load(params_path)
    else:
        t, z, obs, _us = load_observations(DAYS[0])
        mid = t[len(t) // 2]
        first = t <= mid
        var = fit_variances(t[first], z[first], obs[first])
        params_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(params_path, var)
    t, z, obs, _us = load_observations(args.day)
    if args.day == DAYS[0]:
        mid = t[len(t) // 2]
        oos = t > mid
    else:
        oos = np.ones(len(t), dtype=bool)
    rf, rt = rmse_next_mid(t, z, obs, float(var[0]), var[1:], oos)
    better = 100.0 * (rt - rf) / rt if rt else float("nan")
    print(
        f"next-mid RMSE filter {rf:.4f} vs last trade {rt:.4f} ({better:.2f}% lower), out of sample",
        flush=True,
    )
    print(f"variances q={var[0]:.3e} r={var[1:]}", flush=True)


if __name__ == "__main__":
    _main()
