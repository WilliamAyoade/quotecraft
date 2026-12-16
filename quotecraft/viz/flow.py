"""Draw results/informed_flow.png: markouts after option trades, and P&L by quote latency.

Reads results/markout.csv (written by `make backtest`) and results/runs.csv.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).resolve().parents[2] / "results"
BLUE, ORANGE, MUTED = "#257de0", "#f47230", "#6b6b6b"


def main() -> None:
    mk = pd.read_csv(RESULTS / "markout.csv").sort_values("horizon_s")
    runs = pd.read_csv(RESULTS / "runs.csv")
    lat = runs.groupby("latency_ms")["pnl"].sum()

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    x = range(len(mk))
    a.fill_between(x, mk["lo"], mk["hi"], color=BLUE, alpha=0.18, linewidth=0, label="95% interval")
    a.plot(x, mk["mean"], color=BLUE, marker="o", linewidth=2, label="Mean move")
    for xi, v in zip(x, mk["mean"]):
        a.annotate(f"${v:.2f}", (xi, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    a.axhline(0, color=MUTED, linewidth=0.8)
    a.set_xticks(list(x), [f"{int(h)} s" for h in mk["horizon_s"]])
    a.set_xlabel(f"Time after an option trade ({int(mk['n'].iloc[0]):,} trades)")
    a.set_ylabel("Bitcoin move in the\ntrader's favor (USD)")
    a.set_title("Option traders are informed", loc="left", fontsize=11)
    a.legend(frameon=False, fontsize=9, loc="upper left")

    b.bar([f"{int(m)} ms" for m in lat.index], lat.values, color=ORANGE, width=0.55, edgecolor="white", linewidth=2)
    for i, v in enumerate(lat.values):
        b.text(i, v - 150, f"−${abs(v):,.0f}", ha="center", va="top", fontsize=9.5)
    b.set_ylim(lat.min() * 1.25, 0)
    b.axhline(0, color=MUTED, linewidth=0.8)
    b.set_xlabel("Delay before a new quote takes effect")
    b.set_ylabel("Total P&L, all policies (USD)")
    b.set_title("Slower quotes lose more", loc="left", fontsize=11)

    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=3)
    fig.savefig(RESULTS / "informed_flow.png", dpi=150)
    print(RESULTS / "informed_flow.png")


if __name__ == "__main__":
    main()
