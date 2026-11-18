"""Signed markouts: aggressor sign times the later fair-value move."""

from __future__ import annotations

import numpy as np

from quotecraft.config import MARKOUT_HORIZONS_S


def signed_markouts(
    trade_ts: np.ndarray,
    trade_sign: np.ndarray,
    fair_ts: np.ndarray,
    fair: np.ndarray,
    horizons_s: tuple[int, ...] = MARKOUT_HORIZONS_S,
) -> dict[int, np.ndarray]:
    """For each horizon, aggressor_sign * (fair(t+h) - fair(t)).

    Positive means the fair moved in the aggressor's favour.
    ``trade_ts`` and ``fair_ts`` are microseconds.
    """
    trade_ts = np.asarray(trade_ts, dtype=np.int64)
    trade_sign = np.asarray(trade_sign, dtype=float)
    fair_ts = np.asarray(fair_ts, dtype=np.int64)
    fair = np.asarray(fair, dtype=float)
    order = np.argsort(fair_ts)
    fair_ts, fair = fair_ts[order], fair[order]
    now = np.searchsorted(fair_ts, trade_ts, side="right") - 1
    out = {}
    for h in horizons_s:
        fut = np.searchsorted(fair_ts, trade_ts + int(h * 1_000_000), side="right") - 1
        ok = (now >= 0) & (fut >= 0)
        val = np.full(trade_ts.shape, np.nan)
        val[ok] = trade_sign[ok] * (fair[fut[ok]] - fair[now[ok]])
        out[h] = val
    return out


def summarise(samples: np.ndarray) -> dict:
    x = samples[np.isfinite(samples)]
    n = int(x.size)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    mean = float(np.mean(x))
    se = float(np.std(x, ddof=1) / math_sqrt(n)) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "lo": mean - 1.96 * se, "hi": mean + 1.96 * se}


def math_sqrt(x: float) -> float:
    return float(np.sqrt(x))


def _main() -> None:
    from pathlib import Path

    import pandas as pd

    path = Path(__file__).resolve().parents[2] / "results" / "markout.csv"
    if not path.exists():
        raise SystemExit("no markout table yet; run the backtest first")
    print(pd.read_csv(path).to_string(index=False))


if __name__ == "__main__":
    _main()
