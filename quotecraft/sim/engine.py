"""Replay quotes and trades. Our quotes go live after a latency."""

from __future__ import annotations

import math

import numpy as np

from quotecraft.config import (
    CONTRACT_MULTIPLIER,
    MAX_POSITION,
    OPTION_FEE_CAP,
    OPTION_MAKER_FEE,
    QUOTE_STALE_S,
    SWAP_TAKER_FEE,
    TICK_BTC,
)
from quotecraft.control.hjb1d import alphas_for_variance
from quotecraft.models.intensity import bucket_index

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
def _same(a, b):
    scale = 1.0 if abs(a) < 1.0 else abs(a)
    return abs(a - b) <= 1e-8 * scale


@njit(cache=True)
def run_loop(
    kind, sym, ts, px, qty, side, bid, ask, bsz, asz,
    fair, delta, gamma, vega, alpha, spot, c_coef,
    k_bid, k_ask, policy, half_spread, v_max, latency_us, hedge_band, phi,
    mult, maker, fee_cap, taker, tick, max_pos, stale_us,
):
    n = kind.shape[0]
    n_sym = k_bid.shape[0]
    pos = np.zeros(n_sym)
    m_bid = np.empty(n_sym)
    m_ask = np.empty(n_sym)
    m_bsz = np.zeros(n_sym)
    m_asz = np.zeros(n_sym)
    m_ts = np.zeros(n_sym, dtype=np.int64)
    fair_n = np.empty(n_sym)
    dlt_n = np.zeros(n_sym)
    gam_n = np.zeros(n_sym)
    veg_n = np.zeros(n_sym)
    alp_n = np.zeros(n_sym)
    c_n = np.zeros(n_sym)
    our_b = np.empty(n_sym)
    our_a = np.empty(n_sym)
    our_bs = np.zeros(n_sym)
    our_as = np.zeros(n_sym)
    pen_b = np.empty(n_sym)
    pen_a = np.empty(n_sym)
    pen_bs = np.zeros(n_sym)
    pen_as = np.zeros(n_sym)
    pen_ts = np.zeros(n_sym, dtype=np.int64)
    applied = np.zeros(n_sym, dtype=np.int64)
    for s in range(n_sym):
        m_bid[s] = np.nan
        m_ask[s] = np.nan
        fair_n[s] = np.nan
        our_b[s] = np.nan
        our_a[s] = np.nan
        pen_b[s] = np.nan
        pen_a[s] = np.nan
    cash = 0.0
    hedge = 0.0
    book_v = 0.0
    book_g = 0.0
    net_d = 0.0
    spread = 0.0
    fees = 0.0
    hedge_cost = 0.0
    n_fill = 0
    max_abs_v = 0.0
    peak = 0.0
    max_dd = 0.0
    vega_sum = 0.0
    vega_sq = 0.0
    vega_n = 0
    hb = np.nan
    ha = np.nan
    hbs = 0.0
    has = 0.0
    cap_fills = n if n < 2_000_000 else 2_000_000
    f_ts = np.empty(cap_fills, dtype=np.int64)
    f_sym = np.empty(cap_fills, dtype=np.int32)
    f_qty = np.empty(cap_fills)
    f_px = np.empty(cap_fills)
    f_fair = np.empty(cap_fills)
    f_spot = np.empty(cap_fills)
    last_spot = np.nan
    step = 400
    cap_eq = n // step + 3
    eq_path = np.empty(cap_eq)
    eq_ts = np.empty(cap_eq, dtype=np.int64)
    n_eq = 0

    for i in range(n):
        s = sym[i]
        now = ts[i]
        if spot[i] == spot[i] and spot[i] > 0.0:
            last_spot = spot[i]
        if kind[i] == 2:
            hb = bid[i]
            ha = ask[i]
            hbs = bsz[i]
            has = asz[i]
        elif kind[i] == 0 and s >= 0:
            if fair[i] == fair[i]:
                old_v = veg_n[s]
                old_g = gam_n[s]
                old_h = 0.0
                if fair_n[s] == fair_n[s] and last_spot == last_spot:
                    old_h = mult * (fair_n[s] + last_spot * dlt_n[s])
                fair_n[s] = fair[i]
                dlt_n[s] = delta[i]
                gam_n[s] = gamma[i]
                veg_n[s] = vega[i]
                alp_n[s] = alpha[i]
                c_n[s] = c_coef[i]
                book_v += pos[s] * (veg_n[s] - old_v)
                book_g += pos[s] * (gam_n[s] - old_g)
                new_h = mult * (fair_n[s] + last_spot * dlt_n[s]) if last_spot == last_spot else 0.0
                net_d += pos[s] * (new_h - old_h)
            m_bid[s] = bid[i]
            m_ask[s] = ask[i]
            m_bsz[s] = bsz[i]
            m_asz[s] = asz[i]
            m_ts[s] = now
            if fair_n[s] == fair_n[s] and m_ask[s] > m_bid[s]:
                a = alp_n[s]
                if policy == 0:
                    d_bid = half_spread
                    d_ask = half_spread
                elif policy == 1:
                    qpos = pos[s]
                    d_bid = 1.0 / k_bid[s] + a * (1.0 + 2.0 * qpos)
                    d_ask = 1.0 / k_ask[s] + a * (1.0 - 2.0 * qpos)
                else:
                    skew = 2.0 * c_n[s] * phi * (vega[i] * book_v + gamma[i] * book_g)
                    d_bid = 1.0 / k_bid[s] + a + skew
                    d_ask = 1.0 / k_ask[s] + a - skew
                bpx = fair_n[s] - d_bid
                apx = fair_n[s] + d_ask
                if bpx >= m_ask[s]:
                    bpx = m_ask[s] - tick
                if apx <= m_bid[s]:
                    apx = m_bid[s] + tick
                room_b = max_pos - pos[s]
                room_a = max_pos + pos[s]
                sb = room_b if room_b < max_pos else max_pos
                sa = room_a if room_a < max_pos else max_pos
                if sb < 0.0:
                    sb = 0.0
                if sa < 0.0:
                    sa = 0.0
                if book_v >= v_max:
                    sb = 0.0
                if book_v <= -v_max:
                    sa = 0.0
                if sb <= 0.0 or bpx <= 0.0:
                    bpx = np.nan
                    sb = 0.0
                if sa <= 0.0 or apx <= 0.0:
                    apx = np.nan
                    sa = 0.0
                if bpx == bpx and apx == apx and bpx >= apx:
                    bpx = np.nan
                    apx = np.nan
                    sb = 0.0
                    sa = 0.0
                pen_b[s] = bpx
                pen_a[s] = apx
                pen_bs[s] = sb
                pen_as[s] = sa
                pen_ts[s] = now + latency_us
        elif kind[i] == 1 and s >= 0:
            if pen_ts[s] > 0 and pen_ts[s] <= now and pen_ts[s] != applied[s]:
                our_b[s] = pen_b[s]
                our_a[s] = pen_a[s]
                our_bs[s] = pen_bs[s]
                our_as[s] = pen_as[s]
                applied[s] = pen_ts[s]
            fresh = m_ts[s] > 0 and now - m_ts[s] <= stale_us
            if fresh and last_spot == last_spot:
                signed = 0.0
                aggressor = side[i]
                tp = px[i]
                ta = qty[i]
                if aggressor > 0:
                    if our_as[s] > 0.0 and our_a[s] == our_a[s] and tp >= our_a[s]:
                        if our_a[s] < m_ask[s] and not _same(our_a[s], m_ask[s]):
                            signed = -(our_as[s] if our_as[s] < ta else ta)
                        else:
                            residual = ta - (m_asz[s] if m_asz[s] > 0.0 else 0.0)
                            if residual > 0.0:
                                signed = -(our_as[s] if our_as[s] < residual else residual)
                elif aggressor < 0:
                    if our_bs[s] > 0.0 and our_b[s] == our_b[s] and tp <= our_b[s]:
                        if our_b[s] > m_bid[s] and not _same(our_b[s], m_bid[s]):
                            signed = our_bs[s] if our_bs[s] < ta else ta
                        else:
                            residual = ta - (m_bsz[s] if m_bsz[s] > 0.0 else 0.0)
                            if residual > 0.0:
                                signed = our_bs[s] if our_bs[s] < residual else residual
                if signed != 0.0:
                    room = max_pos - pos[s] if signed > 0.0 else max_pos + pos[s]
                    if room < abs(signed):
                        signed = room if signed > 0.0 else -room
                    if abs(signed) > 0.0 and fair_n[s] == fair_n[s]:
                        premium = our_a[s] if signed < 0.0 else our_b[s]
                        if premium != premium:
                            premium = tp
                        fee = maker * abs(signed) * mult * last_spot
                        cap = fee_cap * premium * abs(signed) * mult * last_spot
                        if fee > cap:
                            fee = cap
                        cash -= signed * premium * mult * last_spot
                        cash -= fee
                        fees += fee
                        edge = (fair_n[s] - premium) * signed * mult * last_spot
                        spread += edge
                        h_one = mult * (fair_n[s] + last_spot * dlt_n[s])
                        pos[s] += signed
                        book_v += signed * veg_n[s]
                        book_g += signed * gam_n[s]
                        net_d += signed * h_one
                        our_bs[s] = max_pos - pos[s]
                        our_as[s] = max_pos + pos[s]
                        if our_bs[s] < 0.0:
                            our_bs[s] = 0.0
                        if our_as[s] < 0.0:
                            our_as[s] = 0.0
                        if our_bs[s] > max_pos:
                            our_bs[s] = max_pos
                        if our_as[s] > max_pos:
                            our_as[s] = max_pos
                        if n_fill < cap_fills:
                            f_ts[n_fill] = now
                            f_sym[n_fill] = s
                            f_qty[n_fill] = signed
                            f_px[n_fill] = premium
                            f_fair[n_fill] = fair_n[s]
                            f_spot[n_fill] = last_spot
                            n_fill += 1
                        if hb == hb and ha == ha and abs(net_d) > hedge_band:
                            trade = -net_d
                            hpx = ha if trade > 0.0 else hb
                            hmid = 0.5 * (hb + ha)
                            hfee = taker * abs(trade) * hpx
                            cash -= trade * hpx
                            cash -= hfee
                            fees += hfee
                            hedge_cost += abs(trade) * abs(hpx - hmid) + hfee
                            hedge += trade
                            net_d += trade
        if i % 400 == 0 and last_spot == last_spot:
            eq = cash + hedge * last_spot
            for j in range(n_sym):
                if pos[j] != 0.0 and fair_n[j] == fair_n[j]:
                    eq += pos[j] * mult * fair_n[j] * last_spot
            if eq > peak:
                peak = eq
            dd = peak - eq
            if dd > max_dd:
                max_dd = dd
            av = book_v if book_v >= 0.0 else -book_v
            if av > max_abs_v:
                max_abs_v = av
            vega_sum += book_v
            vega_sq += book_v * book_v
            vega_n += 1
            if n_eq < cap_eq:
                eq_path[n_eq] = eq
                eq_ts[n_eq] = now
                n_eq += 1
        if i > 0 and i % 250000 == 0:
            print("  sim events", i, "fills", n_fill)

    # final mark
    final_eq = cash
    if last_spot == last_spot:
        final_eq = cash + hedge * last_spot
        for j in range(n_sym):
            if pos[j] != 0.0 and fair_n[j] == fair_n[j]:
                final_eq += pos[j] * mult * fair_n[j] * last_spot
    if n_eq < cap_eq:
        eq_path[n_eq] = final_eq
        eq_ts[n_eq] = ts[n - 1] if n else 0
        n_eq += 1
    return (
        final_eq, spread, fees, hedge_cost, n_fill, max_abs_v, max_dd,
        vega_sum, vega_sq, vega_n,
        f_ts[:n_fill], f_sym[:n_fill], f_qty[:n_fill], f_px[:n_fill], f_fair[:n_fill], f_spot[:n_fill],
        eq_ts[:n_eq], eq_path[:n_eq],
    )


def _symbol_buckets(tape: dict) -> tuple[np.ndarray, np.ndarray]:
    n_sym = len(tape["symbols"])
    dte = np.full(n_sym, -1.0)
    logm = np.full(n_sym, np.nan)
    sym = tape["quote_sym"]
    if len(sym):
        for i in range(len(sym)):
            s = int(sym[i])
            if s < 0:
                continue
            if dte[s] < 0:
                dte[s] = float(tape["quote_dte"][i])
            if not np.isfinite(logm[s]) and np.isfinite(tape["logm"][i]):
                logm[s] = abs(float(tape["logm"][i]))
    return dte, logm


def _rates(tape, intensity_rows):
    """Per-symbol bid/ask (A, k) from the bucket table. Missing buckets use the prior."""
    from quotecraft.config import PRIOR_A, PRIOR_K

    n_sym = len(tape["symbols"])
    k_bid = np.full(n_sym, PRIOR_K)
    k_ask = np.full(n_sym, PRIOR_K)
    a_bid = np.full(n_sym, PRIOR_A)
    a_ask = np.full(n_sym, PRIOR_A)
    table = {row["bucket"]: row for row in intensity_rows}
    dte, logm = _symbol_buckets(tape)
    for s in range(n_sym):
        if dte[s] < 0 or not np.isfinite(logm[s]):
            continue
        for side, k_arr, a_arr in ((-1, k_bid, a_bid), (1, k_ask, a_ask)):
            b = bucket_index(dte[s], logm[s], side)
            if b is None:
                continue
            from quotecraft.models.intensity import bucket_name

            row = table.get(bucket_name(b))
            if row is None or not np.isfinite(row["k"]) or row["k"] <= 0 or not np.isfinite(row["A"]):
                continue
            k_arr[s] = float(row["k"])
            a_arr[s] = float(row["A"])
    return k_bid, k_ask, a_bid, a_ask


def simulate(tape: dict, policy: int, half_spread: float, gamma: float, v_max: float, latency_ms: int, intensity_rows: list) -> dict:
    k_bid, k_ask, a_bid, a_ask = _rates(tape, intensity_rows)
    nq = len(tape["quote_ts"])
    nt = len(tape["trade_ts"])
    nb = len(tape["book_ts"])
    n = nq + nt + nb
    if n == 0:
        return _empty()
    kind = np.concatenate([np.zeros(nq, np.int8), np.ones(nt, np.int8), np.full(nb, 2, np.int8)])
    sym = np.concatenate([
        tape["quote_sym"].astype(np.int32),
        tape["trade_sym"].astype(np.int32),
        np.full(nb, -1, np.int32),
    ])
    ts = np.concatenate([tape["quote_ts"], tape["trade_ts"], tape["book_ts"]]).astype(np.int64)
    order = np.argsort(ts, kind="mergesort")
    kind, sym, ts = kind[order], sym[order], ts[order]

    def col(q, t, b):
        return np.concatenate([q, t, b])[order]

    px = col(np.zeros(nq), tape["trade_px"], np.zeros(nb))
    qty = col(np.zeros(nq), tape["trade_qty"], np.zeros(nb))
    side = col(np.zeros(nq), tape["trade_side"].astype(float), np.zeros(nb))
    bid = col(tape["quote_bid"], np.full(nt, np.nan), tape["book_bid"])
    ask = col(tape["quote_ask"], np.full(nt, np.nan), tape["book_ask"])
    bsz = col(tape["quote_bsz"], np.zeros(nt), tape["book_bsz"])
    asz = col(tape["quote_asz"], np.zeros(nt), tape["book_asz"])
    fair = col(tape["fair"], np.full(nt, np.nan), np.full(nb, np.nan))
    delta = col(tape["delta"], np.zeros(nt), np.zeros(nb))
    gamma_a = col(tape["gamma"], np.zeros(nt), np.zeros(nb))
    vega = col(tape["vega"], np.zeros(nt), np.zeros(nb))
    spot = col(tape["spot_q"], tape["spot_t"], tape["spot_b"])
    sig2 = col(tape["sig2"], np.zeros(nt), np.zeros(nb))
    # alpha and curvature on quote rows, grouped by the symbol's average k and A
    alpha = np.zeros(n)
    c_coef = np.zeros(n)
    quote_pos = np.flatnonzero(kind == 0)
    if len(quote_pos):
        s_idx = sym[quote_pos]
        a_use = 0.5 * (a_bid[s_idx] + a_ask[s_idx])
        k_use = 0.5 * (k_bid[s_idx] + k_ask[s_idx])
        # one (A, k) per unique pair is enough; bucket by rounded log
        key = np.round(np.log(np.maximum(a_use, 1e-8)), 3) * 1000 + np.round(np.log(np.maximum(k_use, 1e-8)), 3)
        for val in np.unique(key):
            m = key == val
            A = float(a_use[m][0])
            k = float(k_use[m][0])
            al = alphas_for_variance(sig2[quote_pos][m], A, k, gamma)
            alpha[quote_pos[m]] = al
            vv = sig2[quote_pos][m]
            coef = np.zeros_like(al)
            nz = vv > 1e-18
            # c such that 2 c (vega * book_v) matches 2 alpha q when book_v = q * vega
            # and sig2 = vega^2 * phi. The loop uses skew = 2 c (vega * book_v + gamma * book_g)
            # with c = alpha / sig2, but only the vega/gamma part of sig2. sig2 is that part.
            coef[nz] = al[nz] / vv[nz]
            c_coef[quote_pos[m]] = coef
    med_phi = 1.0
    vv = tape["vega"]
    ss = tape["sig2"]
    sel = (np.abs(vv) > 1e-8) & (ss > 0)
    if int(np.sum(sel)) > 20:
        med_phi = float(np.median(ss[sel] / np.maximum(vv[sel] ** 2, 1e-18)))

    out = run_loop(
        np.ascontiguousarray(kind),
        np.ascontiguousarray(sym),
        np.ascontiguousarray(ts),
        np.ascontiguousarray(px, np.float64),
        np.ascontiguousarray(qty, np.float64),
        np.ascontiguousarray(side, np.float64),
        np.ascontiguousarray(bid, np.float64),
        np.ascontiguousarray(ask, np.float64),
        np.ascontiguousarray(bsz, np.float64),
        np.ascontiguousarray(asz, np.float64),
        np.ascontiguousarray(fair, np.float64),
        np.ascontiguousarray(delta, np.float64),
        np.ascontiguousarray(gamma_a, np.float64),
        np.ascontiguousarray(vega, np.float64),
        np.ascontiguousarray(alpha, np.float64),
        np.ascontiguousarray(spot, np.float64),
        np.ascontiguousarray(c_coef, np.float64),
        np.ascontiguousarray(k_bid, np.float64),
        np.ascontiguousarray(k_ask, np.float64),
        int(policy),
        float(half_spread),
        float(v_max),
        int(latency_ms * 1000),
        0.0,
        float(med_phi),
        float(CONTRACT_MULTIPLIER),
        float(OPTION_MAKER_FEE),
        float(OPTION_FEE_CAP),
        float(SWAP_TAKER_FEE),
        float(TICK_BTC),
        float(MAX_POSITION),
        int(QUOTE_STALE_S * 1_000_000),
    )
    keys = (
        "equity", "spread", "fees", "hedge_cost", "fills", "max_vega", "max_dd",
        "vega_sum", "vega_sq", "vega_n",
        "fill_ts", "fill_sym", "fill_qty", "fill_px", "fill_fair", "fill_spot",
        "eq_ts", "eq_path",
    )
    result = dict(zip(keys, out))
    vn = result["vega_n"]
    if vn > 1:
        mean = result["vega_sum"] / vn
        var = result["vega_sq"] / vn - mean * mean
        result["vega_std"] = math.sqrt(var) if var > 0 else 0.0
    else:
        result["vega_std"] = 0.0
    result["adverse"] = _adverse(tape, result)
    result["events"] = int(n)
    return result


def _adverse(tape, result) -> float:
    """USD lost to the 60-second fair-value move, from our point of view."""
    if result["fills"] == 0:
        return 0.0
    cost = 0.0
    # per symbol fair timeline
    qts = tape["quote_ts"]
    qsym = tape["quote_sym"]
    fair = tape["fair"]
    for i in range(int(result["fills"])):
        s = int(result["fill_sym"][i])
        now = int(result["fill_ts"][i])
        later = now + 60_000_000
        mask = qsym == s
        if not np.any(mask):
            continue
        ts_s = qts[mask]
        fair_s = fair[mask]
        j = np.searchsorted(ts_s, later, side="right") - 1
        if j < 0 or not np.isfinite(fair_s[j]) or not np.isfinite(result["fill_fair"][i]):
            continue
        # buy (qty>0) loses when fair falls
        cost += float(result["fill_qty"][i]) * (result["fill_fair"][i] - fair_s[j]) * CONTRACT_MULTIPLIER * result["fill_spot"][i]
    return cost


def _empty() -> dict:
    return {
        "equity": 0.0, "spread": 0.0, "fees": 0.0, "hedge_cost": 0.0, "fills": 0,
        "max_vega": 0.0, "max_dd": 0.0, "vega_std": 0.0, "adverse": 0.0, "events": 0,
        "fill_ts": np.zeros(0, np.int64), "fill_sym": np.zeros(0, np.int32),
        "fill_qty": np.zeros(0), "fill_px": np.zeros(0), "fill_fair": np.zeros(0), "fill_spot": np.zeros(0),
        "eq_ts": np.zeros(0, np.int64), "eq_path": np.zeros(0),
    }
