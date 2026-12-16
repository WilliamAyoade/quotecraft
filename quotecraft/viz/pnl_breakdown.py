"""Draw results/pnl_breakdown.png: where each policy's P&L went over the 12 scored days.

Reads results/runs.csv (written by `make backtest`) at 50 ms latency, the setting
reported in RESULTS.md.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).resolve().parents[2] / "results"
GAIN, COST, NET = "#257de0", "#f47230", "#4a4a4a"
INK, MUTED = "#1f1f1f", "#6b6b6b"


def main() -> None:
    runs = pd.read_csv(RESULTS / "runs.csv")
    runs = runs[runs["latency_ms"] == 50]
    total = runs.groupby("policy")[["pnl", "spread", "adverse", "fees", "hedge_cost", "fills"]].sum()
    policies = ["FixedSpread", "PerOptionAS", "VegaSkew"]
    titles = {
        "FixedSpread": "Fixed spread",
        "PerOptionAS": "Per-option inventory quoting",
        "VegaSkew": "Portfolio vega quoting",
    }

    labels = ["Spread captured", "Adverse selection", "Fees", "Hedge cost", "Greeks and residual", "Net P&L"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, policy in zip(axes, policies):
        t = total.loc[policy]
        other = t.pnl - (t.spread - t.adverse - t.fees - t.hedge_cost)
        values = [t.spread, -t.adverse, -t.fees, -t.hedge_cost, other, t.pnl]
        colors = [GAIN, COST, COST, COST, GAIN if other >= 0 else COST, NET]
        y = range(len(labels))[::-1]
        ax.barh(list(y), values, color=colors, height=0.62, edgecolor="white", linewidth=2)
        span = max(abs(v) for v in values)
        for yi, v in zip(y, values):
            ax.text(v + (0.03 * span if v >= 0 else -0.03 * span), yi, f"{v:+,.0f}",
                    va="center", ha="left" if v >= 0 else "right", fontsize=9, color=INK)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_xlim(-1.45 * span, 1.45 * span)
        ax.set_title(f"{titles[policy]} ({int(t.fills):,} fills)", fontsize=10.5, color=INK)
        ax.set_xlabel("USD, 12 days", color=MUTED, fontsize=9)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(list(range(len(labels))[::-1]), labels, color=INK)
    fig.suptitle("Every policy lost money: adverse selection and fees exceeded the spread captured",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    out = RESULTS / "pnl_breakdown.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
