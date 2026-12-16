# quotecraft

A backtester for options market-making, replaying real Bitcoin option quotes and trades.

**Python · NumPy · SciPy · Numba · pandas**

- **16.9M real quotes and 80,503 trades** replayed over 12 days
- **Every quoting policy lost money:** informed traders and fees cost more than the spread earned
- **15% less vega risk** quoting the whole book vs each option alone, at similar P&L
- **25% lower fair-value error** with a Kalman filter vs the last trade

![Where each policy's P&L went](results/pnl_breakdown.png)

## Run it

```bash
pip install -r requirements.txt
make test     # 13 unit tests, no data needed
```

Full pipeline: `make data`, `make backtest`, `make results`, `make figure`. Data is public, downloaded by script, and not stored here.

---

## How it works

**Fair price**, using only past data:

1. **Put-call parity** gives the forward price and discount, from minutes where the fit has R² ≥ 0.99.
2. **A Kalman filter** combines three noisy readings of Bitcoin's price: swap trades, the swap's mid, and the parity forward.
3. **A volatility smile** per expiry turns that into an option price (Black-76).

**Three quoting policies:**

| Policy | Idea |
|---|---|
| FixedSpread | One spread for every option, chosen on earlier days |
| PerOptionAS | Optimal-quote formula per option: skew away from inventory you already hold |
| VegaSkew | Delta-hedge, then skew quotes by the whole book's vega and gamma (Riccati solution) |

**Fills are conservative:** a trade fills us only if it crosses our price, we are last in line at the displayed best price, and new quotes take 0, 50 or 250 ms to arrive. Hedges pay the taker fee.

## Results

12 days (Dec 2024 to Nov 2025), OKX BTC options, 50 ms latency, walk-forward:

| Policy | P&L | Fills | Vega risk (std) |
|---|---:|---:|---:|
| FixedSpread | −$633 | 113 | 0.15 |
| PerOptionAS | −$3,729 | 1,212 | 0.69 |
| VegaSkew | −$3,462 | 1,136 | 0.59 |

![Markouts after option trades, and P&L by quote latency](results/informed_flow.png)

- **Fast vs exact quotes:** the Riccati approximation stayed within 0.036% of the spread of the exact solution (HJB).
- **Informed flow:** 60 s after an option trade, Bitcoin had moved $1.67 on average in the trader's favor (95% CI $1.22 to $2.13).
- **Latency hurts:** total P&L fell from −$4,862 at 0 ms to −$9,411 at 250 ms.

Everything else: [RESULTS.md](RESULTS.md).

## Limitations

- **12 days is a small sample;** read the bootstrap intervals, not the Sharpe ratios.
- **Each day starts flat:** no overnight inventory.
- **Strict fills:** fill counts are a lower bound.
- **Filtered options:** 1–30 days to expiry, strikes within 30% of the forward.

## Data

`make data` downloads free first-of-month [Tardis.dev](https://tardis.dev) files with no API key: OKX option quotes and trades, and OKX BTC-USD perpetual swap trades and top-of-book.

## Layout

```
quotecraft/models/    Black-76, parity, Kalman filter, smile, fill intensity, markouts
quotecraft/control/   Riccati and exact HJB solvers
quotecraft/strategy/  the three policies
quotecraft/sim/       exchange, order book, fills, delta hedger
quotecraft/risk/      P&L attribution
quotecraft/viz/       replay page and README figure
tests/                unit tests
results/              backtest outputs behind RESULTS.md
```

MIT License.
