"""Fill RESULTS.md from the files written by the backtest."""

from __future__ import annotations

import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from quotecraft.config import CACHE_CAP_BYTES, DAYS, FEE_ASOF, OPTION_MAKER_FEE, SWAP_TAKER_FEE
from quotecraft.control.hjb1d import hjb_quotes, riccati_quotes, solve_hjb, stationary_alpha
from quotecraft.control.riccati import integrate_A, stationary_A

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data"


def _cache_mb() -> float:
    if not DATA.exists():
        return 0.0
    return sum(p.stat().st_size for p in DATA.rglob("*.parquet")) / 1e6


def _counts() -> tuple[int, int, int, int]:
    q = t = s = nsym = 0
    symbols = set()
    for day in DAYS:
        qp = DATA / day / "quotes.parquet"
        tp = DATA / day / "trades.parquet"
        sp = DATA / day / "swap.parquet"
        if qp.exists():
            df = pd.read_parquet(qp, columns=["symbol"])
            q += len(df)
            symbols.update(df["symbol"].unique())
        if tp.exists():
            t += len(pd.read_parquet(tp, columns=["ts"]))
        if sp.exists():
            s += len(pd.read_parquet(sp, columns=["ts"]))
    return q, t, s, len(symbols)


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    head = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def _sharpe(x: np.ndarray) -> float:
    if len(x) < 2 or np.std(x, ddof=1) == 0:
        return float("nan")
    return float(np.mean(x) / np.std(x, ddof=1))


def _boot_mean(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    if len(x) == 0:
        return float("nan"), float("nan")
    draws = rng.choice(x, size=(2000, len(x)), replace=True).mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def _control_lines() -> tuple[float, float]:
    A, k, gamma, var = 40.0, 1.5, 0.05, 1.0
    theta = solve_hjb(A, k, gamma, var, horizon=8.0, q_max=12, n_steps=8000)
    alpha = stationary_alpha(A, k, gamma, var)
    gaps = []
    for q, bid, ask in hjb_quotes(theta, k, 12):
        if abs(q) > 5 or not np.isfinite(bid) or not np.isfinite(ask):
            continue
        b2, a2 = riccati_quotes(alpha, k, q)
        gaps.append(max(abs(bid - b2), abs(ask - a2)) / (bid + ask))
    B = np.array([[2.0, 0.2], [0.2, 1.5]])
    Q = np.array([[0.4, 0.05], [0.05, 0.3]])
    err = float(np.max(np.abs(integrate_A(B, Q, 20.0) - stationary_A(B, Q))))
    return 100.0 * max(gaps), err


def main() -> None:
    runs = pd.read_csv(RESULTS / "runs.csv")
    fair = (RESULTS / "fair_value.txt").read_text().split()
    rf, rt = float(fair[0]), float(fair[1])
    better = 100.0 * (rt - rf) / rt if rt else float("nan")
    inten = pd.read_csv(RESULTS / "intensity.csv")
    marks = pd.read_csv(RESULTS / "markout.csv")
    venue = (DATA / "venue.txt").read_text().strip().splitlines()
    q, t, s, nsym = _counts()
    gap, ric_err = _control_lines()
    primary = runs[runs.latency_ms == 50]
    rng = np.random.default_rng(0)
    lines = []
    lines.append(f"# Results (run {FEE_ASOF}, {platform.node()}, Python {platform.python_version()})")
    lines.append(
        f"Data: {venue[0]} ({venue[1] if len(venue) > 1 else 'primary'}), days {DAYS[0]} to {DAYS[-1]}; "
        f"option quotes {q:,} rows, option trades {t:,}, swap trades {s:,}; options {nsym:,}; "
        f"cache {_cache_mb():.1f} MB (cap {CACHE_CAP_BYTES / 1e6:.0f} MB)"
    )
    ptest = RESULTS / "pytest.txt"
    if ptest.exists():
        passed = [ln.strip() for ln in ptest.read_text().splitlines() if "passed" in ln]
        lines.append(f"Tests: {passed[-1] if passed else ptest.read_text().strip()}")
    else:
        lines.append("Tests: see the pytest line below")
    lines.append(
        f"Fair value: next-mid RMSE filter {rf:.4f} vs last trade {rt:.4f} ({better:.2f}% lower), out of sample"
    )
    fwd = (RESULTS / "forward_r2.txt").read_text().strip().splitlines()[-1] if (RESULTS / "forward_r2.txt").exists() else ""
    lines.append(f"Parity forwards: {fwd}")
    if (RESULTS / "smile.txt").exists():
        se, sh = (RESULTS / "smile.txt").read_text().split()[:2]
        lines.append(f"Smile: median error {float(se):.4f} vol pts vs median half-spread {float(sh):.4f}")
    else:
        lines.append("Smile: median error not measured")
    lines.append("Fill intensity (A, k) by bucket:")
    show = inten.copy()
    for col in ("A", "k", "k_lo", "k_hi"):
        if col in show:
            show[col] = show[col].map(lambda v: "" if pd.isna(v) else f"{v:.4g}")
    lines.append(_md(show))
    lines.append("Markouts (mean, 95% CI) at 1s/10s/60s/300s, aggressor sign times the spot move:")
    show_m = marks.copy()
    for col in ("mean", "lo", "hi"):
        if col in show_m:
            show_m[col] = show_m[col].map(lambda v: "" if pd.isna(v) else f"{float(v):.4g}")
    lines.append(_md(show_m))
    lines.append(
        f"Control: max quote gap Riccati vs exact HJB {gap:.3f}% of spread; Riccati ODE vs closed form {ric_err:.3e}"
    )
    lines.append("Policies (12 days, L = 50 ms):")
    rows = []
    for policy, g in primary.groupby("policy"):
        pnl = g["pnl"].to_numpy()
        lo, hi = _boot_mean(pnl, rng)
        rows.append({
            "policy": policy,
            "total P&L": f"{pnl.sum():.2f}",
            "Sharpe (days)": f"{_sharpe(pnl):.2f}",
            "mean day 95% CI": f"[{lo:.2f}, {hi:.2f}]",
            "spread captured": f"{g['spread'].sum():.2f}",
            "adverse selection": f"{g['adverse'].sum():.2f}",
            "fees": f"{g['fees'].sum():.2f}",
            "hedge cost": f"{g['hedge_cost'].sum():.2f}",
            "vega std": f"{g['vega_std'].mean():.4g}",
            "max drawdown": f"{g['max_dd'].max():.2f}",
            "fills": int(g["fills"].sum()),
        })
    lines.append(_md(pd.DataFrame(rows)))
    lines.append("Latency:")
    lat_rows = []
    for lat, g in runs.groupby("latency_ms"):
        lat_rows.append({
            "latency_ms": int(lat),
            "total P&L": f"{g['pnl'].sum():.2f}",
            "fills": int(g["fills"].sum()),
        })
    lines.append(_md(pd.DataFrame(lat_rows)))
    if "residual_pct" in primary.columns:
        vals = primary["residual_pct"].to_numpy(float)
        vals = vals[np.isfinite(vals)]
        if len(vals):
            lines.append(
                f"Attribution residual: {float(np.mean(vals)):.3f}% of gross P&L "
                f"(median absolute {float(np.median(np.abs(vals))):.3f}%), "
                f"on smooth quote updates only"
            )
        else:
            lines.append("Attribution residual: no fills to attribute")
    else:
        lines.append("Attribution residual: not measured")
    speed = runs.groupby("day").tail(1)
    ev = speed["events"].sum()
    sec = speed["seconds"].sum()
    lines.append(f"Speed: {ev / sec if sec else 0:.0f} events/s, {sec / max(len(DAYS), 1):.2f} s per day on the scored runs")
    lines.append(
        f"Fees used (recorded {FEE_ASOF}): option maker {OPTION_MAKER_FEE}, swap taker {SWAP_TAKER_FEE}."
    )
    lines.append(
        "Limitations: twelve first-of-month days is a small sample, so the Sharpe across days is noisy "
        "(the bootstrap interval is the one to read). Fills are last in queue when we join the displayed best, "
        "which keeps the backtest from taking trades it would not win. Quotes and the smile use only the "
        "previous minute, and parameters for a day are fit on earlier days only. Swap trades are stored in full "
        "when the cache allows. A one-day file has no overnight inventory. Options inside one day of expiry are excluded."
    )
    text = "\n\n".join(lines) + "\n"
    (ROOT / "RESULTS.md").write_text(text)
    (RESULTS / "RESULTS.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
