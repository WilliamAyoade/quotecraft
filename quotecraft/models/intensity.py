"""Fill intensity λ(δ) = A e^{-k δ} by Poisson profile likelihood.

Buckets are 3 expiry bands × 3 moneyness bands × side. Exposure is the time a
quoted distance was available. Trades are the events. The profile likelihood
interval is the set of k where the profile log-likelihood drops by 1.9207
(χ² 95% on one degree of freedom).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar

EXPIRY_EDGES = (1, 7, 14, 31)  # [1,7), [7,14), [14,30]
MONEY_EDGES = (0.0, 0.05, 0.15, 0.31)
SIDES = ("bid", "ask")


def bucket_index(dte: float, abs_log_m: float, side: int) -> int | None:
    """side +1 ask, -1 bid. Returns 0..17 or None."""
    ei = None
    for i in range(3):
        if EXPIRY_EDGES[i] <= dte < EXPIRY_EDGES[i + 1]:
            ei = i
            break
    mi = None
    for i in range(3):
        if MONEY_EDGES[i] <= abs_log_m < MONEY_EDGES[i + 1]:
            mi = i
            break
    if ei is None or mi is None or side not in (-1, 1):
        return None
    si = 0 if side < 0 else 1
    return ei * 6 + mi * 2 + si


def bucket_name(index: int) -> str:
    ei, rem = divmod(index, 6)
    mi, si = divmod(rem, 2)
    exp = ("1-7d", "7-14d", "14-30d")[ei]
    mon = ("atm", "near", "wing")[mi]
    side = SIDES[si]
    return f"{exp}/{mon}/{side}"


def profile_fit(delta: np.ndarray, exposure: np.ndarray, event_delta: np.ndarray) -> dict | None:
    """MLE of (A, k) from exposure segments and event distances. δ and exposure > 0."""
    delta = np.asarray(delta, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    event_delta = np.asarray(event_delta, dtype=float)
    ok = np.isfinite(delta) & np.isfinite(exposure) & (delta > 0) & (exposure > 0)
    delta, exposure = delta[ok], exposure[ok]
    event_delta = event_delta[np.isfinite(event_delta) & (event_delta > 0)]
    n_evt = int(event_delta.size)
    if delta.size == 0 or n_evt < 5:
        return None

    def neg_profile(log_k: float) -> float:
        k = math.exp(log_k)
        integ = float(np.sum(np.exp(-k * delta) * exposure))
        if integ <= 0:
            return 1e12
        # A = n / integ, loglik = n log A - k sum(δ) - A * integ
        loglik = n_evt * math.log(n_evt / integ) - k * float(np.sum(event_delta)) - n_evt
        return -loglik

    res = minimize_scalar(neg_profile, bounds=(-2.0, 12.0), method="bounded", options={"xatol": 1e-6})
    if not res.success:
        return None
    k = math.exp(float(res.x))
    integ = float(np.sum(np.exp(-k * delta) * exposure))
    A = n_evt / integ
    max_ll = -float(res.fun)

    def ll_of(log_k: float) -> float:
        return -neg_profile(log_k)

    level = max_ll - 1.920729
    center = float(res.x)

    def edge(left: bool) -> float:
        outer = -2.0 if left else 12.0
        if ll_of(outer) >= level:
            return outer
        lo, hi = (outer, center) if left else (center, outer)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            inside = ll_of(mid) >= level
            if left:
                if inside:
                    hi = mid
                else:
                    lo = mid
            elif inside:
                lo = mid
            else:
                hi = mid
        return hi if left else lo

    lo, hi = edge(True), edge(False)
    return {
        "A": A,
        "k": k,
        "k_lo": math.exp(lo),
        "k_hi": math.exp(hi),
        "n": n_evt,
        "loglik": max_ll,
    }


def fit_buckets(
    delta: np.ndarray,
    exposure: np.ndarray,
    event_delta: np.ndarray,
    bucket: np.ndarray,
    event_bucket: np.ndarray,
) -> list[dict]:
    rows = []
    for b in range(18):
        fit = profile_fit(delta[bucket == b], exposure[bucket == b], event_delta[event_bucket == b])
        if fit is None:
            rows.append({"bucket": bucket_name(b), "A": float("nan"), "k": float("nan"), "k_lo": float("nan"), "k_hi": float("nan"), "n": 0})
        else:
            fit["bucket"] = bucket_name(b)
            rows.append(fit)
    return rows


def _main() -> None:
    from pathlib import Path

    import pandas as pd

    path = Path(__file__).resolve().parents[2] / "results" / "intensity.csv"
    if not path.exists():
        raise SystemExit("no intensity table yet; run the backtest first")
    print(pd.read_csv(path).to_string(index=False))


if __name__ == "__main__":
    _main()
