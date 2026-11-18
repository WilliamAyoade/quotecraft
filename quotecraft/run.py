"""Walk-forward backtest. Parameters for a day come only from earlier days."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from quotecraft.config import (
    DAYS,
    GAMMA_GRID,
    LATENCIES_MS,
    PRIOR_GAMMA,
    PRIOR_SPOT_VOL,
    PRIOR_SPREAD_BTC,
    PRIOR_VMAX,
    PRIOR_VOL_OF_VOL,
    SPREAD_GRID,
    VMAX_GRID,
    YEAR_S,
)
from quotecraft.data.events import build_tape, load_frame, load_observations
from quotecraft.models.intensity import bucket_index, bucket_name, fit_buckets
from quotecraft.models.kalman import fit_variances, rmse_next_mid
from quotecraft.models.markout import signed_markouts, summarise
from quotecraft.risk.attribution import path_residual
from quotecraft.sim.engine import simulate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
POLICY_ID = {"FixedSpread": 0, "PerOptionAS": 1, "VegaSkew": 2}


def _log(msg: str) -> None:
    print(msg, flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "run.log").open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")
    work = Path.home() / "quotecraft" / "work.log"
    with work.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def _realized_vol(day: str) -> float:
    swap = load_frame(day, "swap")
    if len(swap) < 10:
        return PRIOR_SPOT_VOL
    px = swap["price"].to_numpy(float)
    ts = swap["ts"].to_numpy(float)
    ok = px > 0
    px, ts = px[ok], ts[ok]
    if len(px) < 10:
        return PRIOR_SPOT_VOL
    r = np.diff(np.log(px))
    dt = np.diff(ts) / 1e6
    dt = np.maximum(dt, 1e-3)
    var = np.sum(r ** 2) / np.sum(dt)  # per second
    annual = var * YEAR_S
    vol = float(np.sqrt(annual)) if annual > 0 else PRIOR_SPOT_VOL
    return float(np.clip(vol, 0.2, 2.0))


def _exposures(tape: dict):
    deltas, expos, buckets = [], [], []
    ev_d, ev_b = [], []
    n_sym = len(tape["symbols"])
    qsym = tape["quote_sym"]
    for s in range(n_sym):
        idx = np.flatnonzero(qsym == s)
        if len(idx) < 2:
            continue
        ts = tape["quote_ts"][idx]
        fair = tape["fair"][idx]
        bid = tape["quote_bid"][idx]
        ask = tape["quote_ask"][idx]
        dte = float(tape["quote_dte"][idx][0])
        logm = tape["logm"][idx]
        logm_v = np.nanmedian(logm) if np.isfinite(logm).any() else np.nan
        if not np.isfinite(logm_v):
            continue
        dt = np.diff(ts) / 1e6
        dt = np.minimum(np.maximum(dt, 0.0), 30.0)
        for side, dist in ((-1, fair[:-1] - bid[:-1]), (1, ask[:-1] - fair[:-1])):
            b = bucket_index(dte, abs(logm_v), side)
            if b is None:
                continue
            ok = np.isfinite(dist) & (dist > 0) & np.isfinite(fair[:-1])
            if not np.any(ok):
                continue
            deltas.append(dist[ok])
            expos.append(dt[ok])
            buckets.append(np.full(int(ok.sum()), b, dtype=np.int16))
        t_idx = np.flatnonzero(tape["trade_sym"] == s)
        if len(t_idx) == 0:
            continue
        tts = tape["trade_ts"][t_idx]
        pos = np.searchsorted(ts, tts, side="right") - 1
        for j, p in enumerate(pos):
            if p < 0 or not np.isfinite(fair[p]):
                continue
            sd = int(tape["trade_side"][t_idx[j]])
            if sd > 0:
                dist = ask[p] - fair[p]
                b = bucket_index(dte, abs(logm_v), 1)
            else:
                dist = fair[p] - bid[p]
                b = bucket_index(dte, abs(logm_v), -1)
            if b is None or not np.isfinite(dist) or dist <= 0:
                continue
            ev_d.append(dist)
            ev_b.append(b)
    if not deltas:
        empty = np.zeros(0)
        return empty, empty, np.zeros(0, np.int16), empty, np.zeros(0, np.int16)
    return (
        np.concatenate(deltas),
        np.concatenate(expos),
        np.concatenate(buckets),
        np.array(ev_d, float),
        np.array(ev_b, np.int16),
    )


def _fit_intensity(tapes: list[dict]) -> list[dict]:
    if not tapes:
        return [{"bucket": bucket_name(i), "A": np.nan, "k": np.nan, "k_lo": np.nan, "k_hi": np.nan, "n": 0} for i in range(18)]
    parts = [_exposures(t) for t in tapes]
    return fit_buckets(
        np.concatenate([p[0] for p in parts]),
        np.concatenate([p[1] for p in parts]),
        np.concatenate([p[3] for p in parts]) if any(len(p[3]) for p in parts) else np.zeros(0),
        np.concatenate([p[2] for p in parts]),
        np.concatenate([p[4] for p in parts]) if any(len(p[4]) for p in parts) else np.zeros(0, np.int16),
    )


_PNL_CACHE: dict[tuple, float] = {}


def _pnl(tape, policy, half, gamma, vmax, latency, rows) -> float:
    key = (id(tape), policy, float(half), float(gamma), float(vmax), int(latency))
    hit = _PNL_CACHE.get(key)
    if hit is not None:
        return hit
    pnl = float(simulate(tape, POLICY_ID[policy], half, gamma, vmax, latency, rows)["equity"])
    _PNL_CACHE[key] = pnl
    return pnl


def _tune(policy: str, tapes: list[dict], rows: list[dict]) -> dict:
    """Pick parameters from the most recent earlier days. Never the day being scored."""
    base = {"half_spread": PRIOR_SPREAD_BTC, "gamma": PRIOR_GAMMA, "v_max": PRIOR_VMAX}
    if not tapes:
        return base
    sample = tapes[-3:]
    if policy == "FixedSpread":
        best, best_s = -1e100, PRIOR_SPREAD_BTC
        for s in SPREAD_GRID:
            total = sum(_pnl(t, policy, s, PRIOR_GAMMA, PRIOR_VMAX, 50, rows) for t in sample)
            _log(f"  tune FixedSpread s={s} pnl={total:.2f}")
            if total > best:
                best, best_s = total, s
        return {"half_spread": best_s, "gamma": PRIOR_GAMMA, "v_max": PRIOR_VMAX}
    best, choice = -1e100, base
    vmaxes = VMAX_GRID if policy == "VegaSkew" else (PRIOR_VMAX,)
    for g in GAMMA_GRID:
        for v in vmaxes:
            total = sum(_pnl(t, policy, PRIOR_SPREAD_BTC, g, v, 50, rows) for t in sample)
            _log(f"  tune {policy} gamma={g} vmax={v} pnl={total:.2f}")
            if total > best:
                best = total
                choice = {"half_spread": PRIOR_SPREAD_BTC, "gamma": g, "v_max": v}
    return choice


def _markouts(tapes: list[dict]) -> pd.DataFrame:
    rows = []
    for h in (1, 10, 60, 300):
        samples = []
        for tape in tapes:
            if len(tape["trade_ts"]) == 0 or len(tape["quote_ts"]) == 0:
                continue
            # mark the underlying fair (filtered spot), signed by the option aggressor
            spot_ts = tape["quote_ts"]
            spot = tape["spot_q"]
            ok = np.isfinite(spot)
            if int(ok.sum()) < 10:
                continue
            vals = signed_markouts(tape["trade_ts"], tape["trade_side"].astype(float), spot_ts[ok], spot[ok], (h,))
            samples.append(vals[h])
        if not samples:
            rows.append({"horizon_s": h, "n": 0, "mean": np.nan, "lo": np.nan, "hi": np.nan})
            continue
        stat = summarise(np.concatenate(samples))
        stat["horizon_s"] = h
        rows.append(stat)
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "run.log").write_text("")
    _log("fitting the Kalman variances on the first half of the first day")
    t, z, obs, _us = load_observations(DAYS[0])
    mid = t[len(t) // 2]
    var = fit_variances(t[t <= mid], z[t <= mid], obs[t <= mid])
    np.save(RESULTS / "kalman_params.npy", var)
    oos = t > mid
    rf, rt = rmse_next_mid(t, z, obs, float(var[0]), var[1:], oos)
    # also the later days, after tapes exist
    _log(f"day1 second half next-mid RMSE filter {rf:.4f} last-trade {rt:.4f}")
    vols = [_realized_vol(d) for d in DAYS]
    tapes = {}
    for i, day in enumerate(DAYS):
        svol = vols[i - 1] if i else PRIOR_SPOT_VOL
        _log(f"building tape {day} spot vol {svol:.3f}")
        t0 = time.perf_counter()
        tapes[day] = build_tape(day, var, svol, PRIOR_VOL_OF_VOL)
        _log(f"  tape {day} in {time.perf_counter() - t0:.1f}s quotes {len(tapes[day]['quote_ts']):,}")
    # out of sample fair value on every later day plus day 1's second half
    num_f = rf ** 2 * max(int(np.sum(oos & (obs == 1))), 1)
    den_f = max(int(np.sum(oos & (obs == 1))), 1)
    num_t = rt ** 2 * den_f
    den = den_f
    for day in DAYS[1:]:
        tt, zz, oo, _u = load_observations(day)
        a, b = rmse_next_mid(tt, zz, oo, float(var[0]), var[1:], np.ones(len(tt), dtype=bool))
        n = max(int(np.sum(oo == 1)), 1)
        if np.isfinite(a) and np.isfinite(b):
            num_f += a ** 2 * n
            num_t += b ** 2 * n
            den += n
            _log(f"  {day} next-mid RMSE filter {a:.4f} last-trade {b:.4f}")
    rf = float(np.sqrt(num_f / den))
    rt = float(np.sqrt(num_t / den))
    (RESULTS / "fair_value.txt").write_text(f"{rf} {rt}\n")
    _log(f"OOS next-mid RMSE filter {rf:.4f} vs last trade {rt:.4f}")

    rows_out = []
    past = []
    past_exp = []
    for day in DAYS:
        rows_int = _fit_intensity(past)
        _log(f"scoring {day}")
        for name in ("FixedSpread", "PerOptionAS", "VegaSkew"):
            params = _tune(name, past, rows_int)
            _log(f"  {day} {name} uses {params}")
            for lat in LATENCIES_MS:
                t0 = time.perf_counter()
                res = simulate(tapes[day], POLICY_ID[name], params["half_spread"], params["gamma"], params["v_max"], lat, rows_int)
                sec = time.perf_counter() - t0
                ev = res["events"]
                resid = path_residual(tapes[day], res) if lat == 50 else float("nan")
                _log(
                    f"  {name} L={lat} pnl={res['equity']:.2f} fills={res['fills']} "
                    f"residual={resid:.3f}% {ev / sec if sec else 0:.0f} events/s {sec:.2f}s"
                )
                if lat == 50:
                    np.savez_compressed(
                        RESULTS / f"equity_{day}_{name}.npz",
                        ts=res["eq_ts"],
                        eq=res["eq_path"],
                    )
                rows_out.append({
                    "day": day,
                    "policy": name,
                    "latency_ms": lat,
                    "pnl": res["equity"],
                    "spread": res["spread"],
                    "adverse": res["adverse"],
                    "fees": res["fees"],
                    "hedge_cost": res["hedge_cost"],
                    "vega_std": res["vega_std"],
                    "max_vega": res["max_vega"],
                    "max_dd": res["max_dd"],
                    "fills": res["fills"],
                    "events": ev,
                    "seconds": sec,
                    "residual_pct": resid,
                    "half_spread": params["half_spread"],
                    "gamma": params["gamma"],
                    "v_max": params["v_max"],
                })
        past.append(tapes[day])
        past_exp.append(day)
        pd.DataFrame(rows_out).to_csv(RESULTS / "runs.csv", index=False)

    inten = _fit_intensity(list(tapes.values()))
    pd.DataFrame(inten).to_csv(RESULTS / "intensity.csv", index=False)
    _markouts(list(tapes.values())).to_csv(RESULTS / "markout.csv", index=False)
    r2 = [float(tapes[d]["forward_r2"][0]) for d in DAYS]
    (RESULTS / "forward_r2.txt").write_text(" ".join(str(x) for x in r2) + f"\nmedian {np.nanmedian(r2)}\n")
    errs = [float(tapes[d]["smile_err"][0]) for d in DAYS if "smile_err" in tapes[d]]
    halves = [float(tapes[d]["smile_half"][0]) for d in DAYS if "smile_half" in tapes[d]]
    se = float(np.nanmedian(errs)) if errs else float("nan")
    sh = float(np.nanmedian(halves)) if halves else float("nan")
    (RESULTS / "smile.txt").write_text(f"{se} {sh}\n")
    _log(f"smile median error {se:.4f} vol pts vs half-spread {sh:.4f}")
    _log("backtest finished")


if __name__ == "__main__":
    main()
