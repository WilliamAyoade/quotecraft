"""P&L split by Greek.

The sum of the pieces, including the residual, equals the change in
cash plus marked inventory.
"""

from __future__ import annotations

import numpy as np

from quotecraft.config import CONTRACT_MULTIPLIER, YEAR_S


def attribute(
    equity_change: float,
    edge: float,
    delta: float,
    d_spot: float,
    gamma: float,
    vega: float,
    d_vol: float,
    theta: float,
    dt_years: float,
    hedge_cost: float,
    fees: float,
) -> dict[str, float]:
    explained = (
        edge
        + delta * d_spot
        + 0.5 * gamma * d_spot * d_spot
        + vega * d_vol
        + theta * dt_years
        - hedge_cost
        - fees
    )
    residual = equity_change - explained
    return {
        "edge": edge,
        "delta": delta * d_spot,
        "gamma": 0.5 * gamma * d_spot * d_spot,
        "vega": vega * d_vol,
        "theta": theta * dt_years,
        "hedge_cost": hedge_cost,
        "fees": fees,
        "residual": residual,
        "sum": explained + residual,
    }


def path_residual(tape: dict, result: dict) -> float:
    """Taylor remainder of the option mark, as a percent of gross P&L.

    Each quote updates the model price. That change is compared with
    delta * dF + half gamma * dF² + vega * dσ + theta * dt on the
    contracts we actually held. The USD remainder, divided by the day's
    P&L, is the attribution residual.
    """
    nfill = int(result.get("fills", 0))
    if nfill == 0 or "fwd" not in tape:
        return float("nan")
    gross = abs(float(result["equity"]))
    if gross < 1e-6:
        gross = abs(float(result["spread"])) + abs(float(result["fees"])) + abs(float(result["hedge_cost"]))
    if gross < 1e-9:
        return float("nan")
    qsym = tape["quote_sym"]
    qts = tape["quote_ts"]
    fair = tape["fair"]
    delta = tape["delta"]
    gamma = tape["gamma"]
    vega = tape["vega"]
    theta = tape["theta"]
    fwd = tape["fwd"]
    sigma = tape["sigma"]
    spot = tape["spot_q"]
    fsym = np.asarray(result["fill_sym"][:nfill])
    fts = np.asarray(result["fill_ts"][:nfill])
    fqty = np.asarray(result["fill_qty"][:nfill])
    resid = 0.0
    for s in np.unique(fsym):
        s = int(s)
        if s < 0:
            continue
        idx = np.flatnonzero(qsym == s)
        if len(idx) < 2:
            continue
        sel = fsym == s
        order = np.argsort(fts[sel], kind="mergesort")
        ft = fts[sel][order]
        fq = fqty[sel][order]
        fi = 0
        pos = 0.0
        have = False
        p_fair = p_spot = p_f = p_sig = p_d = p_g = p_v = p_th = 0.0
        p_ts = 0
        for j in idx:
            while fi < len(ft) and int(ft[fi]) <= int(qts[j]):
                pos += float(fq[fi])
                fi += 1
            fair_j = fair[j]
            if (
                have
                and pos != 0.0
                and fair_j == fair_j
                and p_fair == p_fair
                and fwd[j] == fwd[j]
                and p_f == p_f
            ):
                d_f = float(fwd[j] - p_f)
                d_sig = float(sigma[j] - p_sig) if sigma[j] == sigma[j] and p_sig == p_sig else 0.0
                dt = max(int(qts[j]) - int(p_ts), 0) / 1e6 / YEAR_S
                actual = float(fair_j - p_fair)
                # A minute-boundary refit is a new smile, not a differential. Those
                # marks are real P&L; the residual is only the smooth-step remainder.
                if abs(d_f) <= 250.0 and abs(d_sig) <= 0.05 and abs(actual) <= 0.05:
                    taylor = p_d * d_f + 0.5 * p_g * d_f * d_f + p_v * d_sig + p_th * dt
                    resid += pos * CONTRACT_MULTIPLIER * p_spot * (actual - taylor)
            if fair_j == fair_j and spot[j] == spot[j]:
                have = True
                p_fair = float(fair_j)
                p_spot = float(spot[j])
                if fwd[j] == fwd[j]:
                    p_f = float(fwd[j])
                if sigma[j] == sigma[j]:
                    p_sig = float(sigma[j])
                p_d = float(delta[j])
                p_g = float(gamma[j])
                p_v = float(vega[j])
                p_th = float(theta[j])
                p_ts = int(qts[j])
    return 100.0 * resid / gross
