"""Interactive replay of one scored day, plus a still image for the write-up."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def _series(day: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    cache = RESULTS / "cache" / f"{day}.npz"
    if not cache.exists():
        return None
    z = np.load(cache, allow_pickle=True)
    sym = z["quote_sym"]
    logm = z["logm"]
    fair = z["fair"]
    if len(sym) == 0:
        return None
    best_s, best_score = -1, 1e9
    for s in np.unique(sym):
        m = sym == s
        finite = m & np.isfinite(logm) & np.isfinite(fair)
        if int(finite.sum()) < 50:
            continue
        score = abs(float(np.nanmedian(logm[finite])))
        if score < best_score:
            best_s, best_score = int(s), score
    if best_s < 0:
        return None
    m = sym == best_s
    step = max(int(m.sum()) // 2500, 1)
    ts = z["quote_ts"][m][::step]
    return ts, z["quote_bid"][m][::step], z["quote_ask"][m][::step], fair[m][::step]


def main() -> None:
    runs = pd.read_csv(RESULTS / "runs.csv")
    day = "2025-03-01" if (runs.day == "2025-03-01").any() else str(runs.day.iloc[0])
    sub = runs[(runs.day == day) & (runs.latency_ms == 50)].copy()
    market = _series(day)
    equity = []
    for _, row in sub.iterrows():
        path = RESULTS / f"equity_{day}_{row['policy']}.npz"
        if path.exists():
            eq = np.load(path)
            if len(eq["ts"]):
                equity.append((str(row["policy"]), eq["ts"], eq["eq"]))
    titles = [
        f"P&L by policy on {day}, 50 ms latency",
        "Spread captured against adverse selection, fees and hedge cost",
    ]
    if equity:
        titles.append(f"Marked equity through {day}")
    if market is not None:
        titles.append(f"One near-the-money option on {day}: market quotes and model fair")
    fig = make_subplots(rows=len(titles), cols=1, shared_xaxes=False, subplot_titles=tuple(titles))
    fig.add_trace(go.Bar(x=sub["policy"], y=sub["pnl"], name="P&L"), row=1, col=1)
    fig.add_trace(go.Bar(x=sub["policy"], y=sub["spread"], name="spread"), row=2, col=1)
    fig.add_trace(go.Bar(x=sub["policy"], y=sub["adverse"], name="adverse selection"), row=2, col=1)
    fig.add_trace(go.Bar(x=sub["policy"], y=sub["fees"], name="fees"), row=2, col=1)
    fig.add_trace(go.Bar(x=sub["policy"], y=sub["hedge_cost"], name="hedge"), row=2, col=1)
    row_i = 3
    if equity:
        for name, ts, eqv in equity:
            hours = (ts - ts[0]) / 1e6 / 3600.0
            fig.add_trace(go.Scatter(x=hours, y=eqv, name=name, line=dict(width=1)), row=row_i, col=1)
        row_i += 1
    if market is not None:
        ts, bid, ask, fair = market
        hours = (ts - ts[0]) / 1e6 / 3600.0
        fig.add_trace(go.Scatter(x=hours, y=bid, name="bid", line=dict(width=1)), row=row_i, col=1)
        fig.add_trace(go.Scatter(x=hours, y=ask, name="ask", line=dict(width=1)), row=row_i, col=1)
        fig.add_trace(go.Scatter(x=hours, y=fair, name="fair", line=dict(width=1)), row=row_i, col=1)
    fig.update_layout(barmode="group", template="plotly_white", height=320 * len(titles), title="Replay")
    html = RESULTS / "replay.html"
    fig.write_html(str(html), include_plotlyjs=True)
    png = RESULTS / "replay.png"
    try:
        fig.write_image(str(png), scale=2)
    except Exception:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n_axes = 2 + (1 if equity else 0) + (1 if market is not None else 0)
        fig_m, axes = plt.subplots(n_axes, 1, figsize=(8, 3.2 * n_axes))
        if n_axes == 1:
            axes = [axes]
        axes[0].bar(sub["policy"], sub["pnl"])
        axes[0].set_title(f"P&L on {day}")
        axes[0].set_ylabel("USD")
        x = np.arange(len(sub))
        w = 0.2
        axes[1].bar(x - 1.5 * w, sub["spread"], width=w, label="spread")
        axes[1].bar(x - 0.5 * w, sub["adverse"], width=w, label="adverse")
        axes[1].bar(x + 0.5 * w, sub["fees"], width=w, label="fees")
        axes[1].bar(x + 1.5 * w, sub["hedge_cost"], width=w, label="hedge")
        axes[1].set_xticks(x, sub["policy"])
        axes[1].legend()
        ax_i = 2
        if equity:
            for name, ts, eqv in equity:
                hours = (ts - ts[0]) / 1e6 / 3600.0
                axes[ax_i].plot(hours, eqv, label=name)
            axes[ax_i].set_ylabel("USD")
            axes[ax_i].set_title("Marked equity")
            axes[ax_i].legend()
            ax_i += 1
        if market is not None:
            ts, bid, ask, fair = market
            hours = (ts - ts[0]) / 1e6 / 3600.0
            axes[ax_i].plot(hours, bid, label="bid")
            axes[ax_i].plot(hours, ask, label="ask")
            axes[ax_i].plot(hours, fair, label="fair")
            axes[ax_i].set_title("Near-the-money option")
            axes[ax_i].legend()
        fig_m.tight_layout()
        fig_m.savefig(png, dpi=120)
        plt.close(fig_m)
    print(f"wrote {html} and {png}")


if __name__ == "__main__":
    main()
