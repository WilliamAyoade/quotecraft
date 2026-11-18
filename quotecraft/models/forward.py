"""Put-call parity forward and discount, one fit per expiry and minute.

For strikes that have both a call and a put, the model is

    C - P = D * (F - K) = (D F) + (-D) K

Weights are 1 / (call spread² + put spread²). A minute is dropped when R² < 0.99.
Quotes older than ``stale_s`` seconds at the minute's end are ignored.
"""

from __future__ import annotations

import numpy as np


def fit_forward(
    strikes: np.ndarray,
    call_mid: np.ndarray,
    put_mid: np.ndarray,
    call_spread: np.ndarray,
    put_spread: np.ndarray,
    min_r2: float = 0.99,
) -> dict | None:
    """Weighted least squares. Returns F, D, r2, n or None if the fit is refused."""
    k = np.asarray(strikes, dtype=float)
    y = np.asarray(call_mid, dtype=float) - np.asarray(put_mid, dtype=float)
    w_den = np.asarray(call_spread, dtype=float) ** 2 + np.asarray(put_spread, dtype=float) ** 2
    ok = np.isfinite(k) & np.isfinite(y) & np.isfinite(w_den) & (w_den > 0) & (k > 0)
    if int(ok.sum()) < 3:
        return None
    k, y, w = k[ok], y[ok], 1.0 / w_den[ok]
    # y = a + b K, a = D*F, b = -D
    X = np.column_stack([np.ones(k.size), k])
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    a, b = float(beta[0]), float(beta[1])
    if not np.isfinite(a) or not np.isfinite(b) or b == 0:
        return None
    D = -b
    F = a / D
    # Premiums are BTC and strikes are USD, so D is about 1/F and D*F is about 1.
    if D <= 0 or F <= 0 or not (0.5 <= D * F <= 1.5):
        return None
    yhat = a + b * k
    ss_res = float(np.sum(w * (y - yhat) ** 2))
    ybar = float(np.sum(w * y) / np.sum(w))
    ss_tot = float(np.sum(w * (y - ybar) ** 2))
    r2 = 1.0 if ss_tot <= 0 else 1.0 - ss_res / ss_tot
    if r2 < min_r2:
        return None
    return {"F": F, "D": D, "r2": r2, "n": int(k.size)}


def fit_minutes(
    minute: np.ndarray,
    expiry: np.ndarray,
    strike: np.ndarray,
    is_call: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
    stale_s: float = 30.0,
    minute_s: int = 60,
) -> dict[tuple[int, int], dict]:
    """Last fresh quote of each symbol is not required: the caller passes one row per symbol-minute.

    ``minute`` is the minute index (timestamp // 60e6). ``expiry`` is an int code.
    Rows must already be the last quote in that minute for that contract, and the
    quote age at the end of the minute must be <= stale_s. Returns
    ``{(expiry, minute): {F, D, r2, n}}``.
    """
    out: dict[tuple[int, int], dict] = {}
    if len(minute) == 0:
        return out
    order = np.lexsort((strike, is_call, expiry, minute))
    minute, expiry, strike = minute[order], expiry[order], strike[order]
    is_call, bid, ask = is_call[order], bid[order], ask[order]
    mid = 0.5 * (bid + ask)
    spread = np.maximum(ask - bid, 0.0)
    n = len(minute)
    i = 0
    while i < n:
        j = i + 1
        while j < n and minute[j] == minute[i] and expiry[j] == expiry[i]:
            j += 1
        sl = slice(i, j)
        calls: dict[float, tuple[float, float]] = {}
        puts: dict[float, tuple[float, float]] = {}
        for k, c, m, sp in zip(strike[sl], is_call[sl], mid[sl], spread[sl]):
            key = float(k)
            if c:
                calls[key] = (float(m), float(sp))
            else:
                puts[key] = (float(m), float(sp))
        both = sorted(set(calls) & set(puts))
        if len(both) >= 3:
            ks = np.array(both)
            fit = fit_forward(
                ks,
                np.array([calls[k][0] for k in both]),
                np.array([puts[k][0] for k in both]),
                np.array([calls[k][1] for k in both]),
                np.array([puts[k][1] for k in both]),
            )
            if fit is not None:
                out[(int(expiry[i]), int(minute[i]))] = fit
        i = j
    return out
