"""One time-ordered tape per day.

Fair value at time t uses the previous minute's parity forward and smile,
and the Kalman state from observations strictly before t.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from quotecraft.config import GAMMA_HORIZON_S, QUOTE_STALE_S, YEAR_S
from quotecraft.models.black76 import greeks_array, implied_vol_array, price_array
from quotecraft.models.forward import fit_forward
from quotecraft.models.kalman import filter_path
from quotecraft.models.smile import fit_smile

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CACHE = ROOT / "results" / "cache"


def load_frame(day: str, name: str) -> pd.DataFrame:
    path = DATA / day / f"{name}.parquet"
    df = pq.read_table(path).to_pandas()
    if len(df) == 0 or "ts" not in df.columns:
        return df
    return df.sort_values("ts").reset_index(drop=True)


def _fresh_last(quotes: pd.DataFrame) -> pd.DataFrame:
    if quotes.empty:
        return quotes
    minute = (quotes["ts"] // 60_000_000).astype(np.int64)
    end = (minute + 1) * 60_000_000
    fresh = quotes.loc[end - quotes["ts"] <= int(QUOTE_STALE_S * 1_000_000)].copy()
    if fresh.empty:
        return fresh
    fresh["minute"] = (fresh["ts"] // 60_000_000).astype(np.int64)
    return fresh.sort_values("ts").groupby(["symbol", "minute"], sort=False).tail(1)


def fit_forward_map(quotes: pd.DataFrame) -> dict:
    last = _fresh_last(quotes)
    out = {}
    if last.empty:
        return out
    for (expiry, minute), g in last.groupby(["expiry", "minute"], sort=False):
        calls = g[g["is_call"]].drop_duplicates("strike").set_index("strike")
        puts = g[~g["is_call"]].drop_duplicates("strike").set_index("strike")
        both = calls.index.intersection(puts.index)
        if len(both) < 3:
            continue
        cb, ca = calls.loc[both, "bid"].to_numpy(), calls.loc[both, "ask"].to_numpy()
        pb, pa = puts.loc[both, "bid"].to_numpy(), puts.loc[both, "ask"].to_numpy()
        fit = fit_forward(both.to_numpy(float), 0.5 * (cb + ca), 0.5 * (pb + pa), ca - cb, pa - pb)
        if fit is not None:
            out[(int(expiry), int(minute))] = fit
    return out


def median_forward_r2(day: str) -> float:
    fits = fit_forward_map(load_frame(day, "quotes"))
    if not fits:
        return float("nan")
    return float(np.median([v["r2"] for v in fits.values()]))


def _expiry_us(expiry: int) -> int:
    y, md = divmod(int(expiry), 10000)
    m, d = divmod(md, 100)
    stamp = dt.datetime(y, m, d, 8, 0, tzinfo=dt.timezone.utc).timestamp()
    return int(stamp * 1_000_000)


def _expiry_us_vec(expiry: np.ndarray) -> np.ndarray:
    cache = {}
    out = np.empty(len(expiry), dtype=np.int64)
    for i, e in enumerate(expiry):
        e = int(e)
        if e not in cache:
            cache[e] = _expiry_us(e)
        out[i] = cache[e]
    return out


def load_observations(day: str):
    """Log prices. Source 0 swap trade, 1 swap mid, 2 parity forward. Time in seconds."""
    swap = load_frame(day, "swap")
    book = load_frame(day, "book")
    forwards = fit_forward_map(load_frame(day, "quotes"))
    ts, zz, oo = [], [], []
    if len(swap):
        px = swap["price"].to_numpy(float)
        ok = px > 0
        ts.append(swap["ts"].to_numpy()[ok])
        zz.append(np.log(px[ok]))
        oo.append(np.zeros(int(ok.sum()), dtype=np.int64))
    if len(book):
        mid = 0.5 * (book["bid"].to_numpy(float) + book["ask"].to_numpy(float))
        ok = mid > 0
        ts.append(book["ts"].to_numpy()[ok])
        zz.append(np.log(mid[ok]))
        oo.append(np.ones(int(ok.sum()), dtype=np.int64))
    if forwards:
        fts = np.array([(m + 1) * 60_000_000 for (_e, m) in forwards], dtype=np.int64)
        fz = np.log([v["F"] for v in forwards.values()])
        ts.append(fts)
        zz.append(fz)
        oo.append(np.full(len(fts), 2, dtype=np.int64))
    if not ts:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64)
    t = np.concatenate(ts)
    z = np.concatenate(zz)
    obs = np.concatenate(oo)
    order = np.argsort(t, kind="mergesort")
    t, z, obs = t[order], z[order], obs[order]
    t_s = (t - t[0]) / 1_000_000.0
    return t_s.astype(np.float64), z.astype(np.float64), obs, t.astype(np.int64)


def _smile_map(quotes: pd.DataFrame, forwards: dict) -> tuple[dict, list, list]:
    last = _fresh_last(quotes)
    out = {}
    err_chunks: list[np.ndarray] = []
    half_chunks: list[np.ndarray] = []
    if last.empty:
        return out, err_chunks, half_chunks
    for (expiry, minute), g in last.groupby(["expiry", "minute"], sort=False):
        key = (int(expiry), int(minute))
        if key not in forwards:
            continue
        F, D = forwards[key]["F"], forwards[key]["D"]
        T = np.maximum((_expiry_us_vec(g["expiry"].to_numpy()) - g["ts"].to_numpy()) / 1e6 / YEAR_S, 1.0 / YEAR_S)
        bid = g["bid"].to_numpy(float)
        ask = g["ask"].to_numpy(float)
        mid = 0.5 * (bid + ask)
        spread = np.maximum(ask - bid, 1e-8)
        strike = g["strike"].to_numpy(float)
        is_call = g["is_call"].to_numpy()
        iv = implied_vol_array(mid, np.full(len(g), F), strike, T, np.full(len(g), D), is_call)
        k = np.log(strike / F)
        mask = np.isfinite(k) & np.isfinite(iv) & (iv > 0) & np.isfinite(T)
        if int(mask.sum()) < 4:
            continue
        smile = fit_smile(k[mask], iv[mask] ** 2 * T[mask], 1.0 / spread[mask] ** 2)
        if smile is None:
            continue
        out[key] = smile
        kk = k[mask]
        tt = T[mask]
        w_hat = np.maximum(smile["a"] + smile["b"] * kk + smile["c"] * kk * kk, 1e-12)
        sig_hat = np.sqrt(w_hat / tt)
        err_chunks.append(np.abs(iv[mask] - sig_hat) * 100.0)
        _, _, veg, _ = greeks_array(
            np.full(kk.size, F), strike[mask], tt, iv[mask], np.full(kk.size, D), is_call[mask]
        )
        half_chunks.append((spread[mask] / 2.0) / np.maximum(np.abs(veg), 1e-8) * 100.0)
    return out, err_chunks, half_chunks


def build_tape(day: str, variances: np.ndarray, spot_vol: float, vol_of_vol: float) -> dict:
    cache = CACHE / f"{day}.npz"
    tag = CACHE / f"{day}.tag"
    stamp = f"v3:{float(variances[0]):.6e}:{float(variances[1]):.6e}:{spot_vol:.4f}:{vol_of_vol:.4f}"
    if cache.exists() and tag.exists() and tag.read_text() == stamp:
        loaded = np.load(cache, allow_pickle=True)
        return {k: loaded[k] for k in loaded.files}

    quotes = load_frame(day, "quotes")
    trades = load_frame(day, "trades")
    book = load_frame(day, "book")
    forwards = fit_forward_map(quotes)
    smiles, err_chunks, half_chunks = _smile_map(quotes, forwards)
    if err_chunks:
        smile_err = float(np.median(np.concatenate(err_chunks)))
        smile_half = float(np.median(np.concatenate(half_chunks)))
    else:
        smile_err = float("nan")
        smile_half = float("nan")
    t_s, z, obs, t_us = load_observations(day)
    if len(t_s):
        xhat, _, _, _ = filter_path(
            np.ascontiguousarray(t_s),
            np.ascontiguousarray(z),
            np.ascontiguousarray(obs),
            float(variances[0]),
            np.ascontiguousarray(variances[1:], dtype=np.float64),
        )
    else:
        xhat = np.zeros(0)

    def spot_at(when: np.ndarray) -> np.ndarray:
        out = np.full(len(when), np.nan)
        if len(t_us) == 0 or len(when) == 0:
            return out
        idx = np.searchsorted(t_us, when, side="right") - 1
        ok = idx >= 0
        out[ok] = np.exp(xhat[idx[ok]])
        return out

    n = len(quotes)
    fair = np.full(n, np.nan)
    delta = np.zeros(n)
    gam = np.zeros(n)
    veg = np.zeros(n)
    th = np.zeros(n)
    sig2 = np.zeros(n)
    logm = np.full(n, np.nan)
    sigma_q = np.full(n, np.nan)
    fwd_q = np.full(n, np.nan)
    spot_q = spot_at(quotes["ts"].to_numpy()) if n else np.zeros(0)
    if n:
        minute = (quotes["ts"].to_numpy() // 60_000_000).astype(np.int64)
        expiry = quotes["expiry"].to_numpy()
        strike = quotes["strike"].to_numpy(float)
        is_call = quotes["is_call"].to_numpy(bool)
        ts = quotes["ts"].to_numpy()
        F = np.full(n, np.nan)
        D = np.full(n, np.nan)
        aa = np.full(n, np.nan)
        bb = np.full(n, np.nan)
        cc = np.full(n, np.nan)
        fwd_items = forwards
        sm_items = smiles
        for i in range(n):
            key = (int(expiry[i]), int(minute[i] - 1))
            fwd = fwd_items.get(key)
            sm = sm_items.get(key)
            if fwd is None or sm is None:
                continue
            F[i] = fwd["F"]
            D[i] = fwd["D"]
            aa[i], bb[i], cc[i] = sm["a"], sm["b"], sm["c"]
        ok = np.isfinite(F) & np.isfinite(spot_q) & (spot_q > 0) & np.isfinite(aa)
        if int(ok.sum()):
            T = np.maximum((_expiry_us_vec(expiry) - ts) / 1e6 / YEAR_S, 1.0 / YEAR_S)
            k = np.log(np.maximum(strike, 1e-8) / F)
            logm = np.where(ok, k, np.nan)
            w = np.maximum(aa + bb * k + cc * k * k, 1e-8)
            sigma = np.sqrt(w / T)
            fair_v = price_array(F, strike, T, sigma, D, is_call)
            d, g, v, theta_v = greeks_array(F, strike, T, sigma, D, is_call)
            sensible = ok & (fair_v >= 0.0) & (fair_v <= 1.0)
            fair[sensible] = fair_v[sensible]
            delta[sensible] = d[sensible]
            gam[sensible] = g[sensible]
            veg[sensible] = v[sensible]
            th[sensible] = theta_v[sensible]
            sigma_q[sensible] = sigma[sensible]
            fwd_q[sensible] = F[sensible]
            phi_v = (vol_of_vol ** 2) / YEAR_S
            spot_var = (spot_q * spot_vol) ** 2 / YEAR_S
            gam_std = 0.5 * np.abs(gam) * np.sqrt(2.0) * spot_var * GAMMA_HORIZON_S
            sig2 = np.where(ok, veg ** 2 * phi_v + (gam_std ** 2) / GAMMA_HORIZON_S, 0.0)

    symbols = []
    if n:
        symbols.extend(quotes["symbol"].drop_duplicates().tolist())
    if len(trades):
        for s in trades["symbol"].drop_duplicates().tolist():
            if s not in symbols:
                symbols.append(s)
    index = {s: i for i, s in enumerate(symbols)}
    out = {
        "symbols": np.array(symbols, dtype=object),
        "quote_ts": quotes["ts"].to_numpy(np.int64) if n else np.zeros(0, np.int64),
        "quote_sym": np.array([index[s] for s in quotes["symbol"]], np.int32) if n else np.zeros(0, np.int32),
        "quote_bid": quotes["bid"].to_numpy(float) if n else np.zeros(0),
        "quote_ask": quotes["ask"].to_numpy(float) if n else np.zeros(0),
        "quote_bsz": quotes["bid_sz"].to_numpy(float) if n else np.zeros(0),
        "quote_asz": quotes["ask_sz"].to_numpy(float) if n else np.zeros(0),
        "quote_dte": quotes["dte"].to_numpy(np.int16) if n else np.zeros(0, np.int16),
        "fair": fair,
        "delta": delta,
        "gamma": gam,
        "vega": veg,
        "theta": th,
        "sigma": sigma_q,
        "fwd": fwd_q,
        "sig2": sig2,
        "logm": logm,
        "spot_q": spot_q,
        "trade_ts": trades["ts"].to_numpy(np.int64) if len(trades) else np.zeros(0, np.int64),
        "trade_sym": np.array([index.get(s, -1) for s in trades["symbol"]], np.int32) if len(trades) else np.zeros(0, np.int32),
        "trade_side": trades["side"].to_numpy(np.int8) if len(trades) else np.zeros(0, np.int8),
        "trade_px": trades["price"].to_numpy(float) if len(trades) else np.zeros(0),
        "trade_qty": trades["amount"].to_numpy(float) if len(trades) else np.zeros(0),
        "book_ts": book["ts"].to_numpy(np.int64) if len(book) else np.zeros(0, np.int64),
        "book_bid": book["bid"].to_numpy(float) if len(book) else np.zeros(0),
        "book_ask": book["ask"].to_numpy(float) if len(book) else np.zeros(0),
        "book_bsz": book["bid_sz"].to_numpy(float) if len(book) else np.zeros(0),
        "book_asz": book["ask_sz"].to_numpy(float) if len(book) else np.zeros(0),
        "spot_b": spot_at(book["ts"].to_numpy()) if len(book) else np.zeros(0),
        "spot_t": spot_at(trades["ts"].to_numpy()) if len(trades) else np.zeros(0),
        "forward_r2": np.array([float(np.median([v["r2"] for v in forwards.values()])) if forwards else np.nan]),
        "smile_err": np.array([smile_err]),
        "smile_half": np.array([smile_half]),
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{k: v for k, v in out.items()})
    tag.write_text(stamp)
    return out
