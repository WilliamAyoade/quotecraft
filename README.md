# quotecraft

Backtester for options market-making on recorded Bitcoin option quotes and trades.

**Python · NumPy · SciPy · Numba · pandas**

- **16.9M quotes and 80,503 trades** replayed over 12 days
- **All three quoting policies lost money:** informed traders and fees exceeded the spread earned
- **15% less volatility exposure** quoting all options jointly vs individually, at similar P&L
- **25% lower fair-price error** with a Kalman filter vs last trade price

![Where each policy's P&L went](results/pnl_breakdown.png)

## Run it

```bash
pip install -r requirements.txt
make test     # 13 unit tests, no data needed
```

Full pipeline: `make data`, `make backtest`, `make results`, `make figure`. Public data, downloaded by script, not stored in the repo.

---

## How it works

**Fair price**, from past data only:

1. **Put-call parity** gives the forward price and discount factor, from minutes where the fit has R² ≥ 0.99.
2. **A Kalman filter** combines three noisy measurements of Bitcoin's price: swap trades, swap mid, parity forward.
3. **A volatility smile** per expiry converts this to an option price (Black-76).

**Quoting policies:**

| Policy | Rule |
|---|---|
| FixedSpread | One spread for all options, set on earlier days |
| PerOptionAS | Avellaneda-Stoikov (AS) quote formula per option: skew away from held inventory |
| VegaSkew | Delta-hedge, then skew quotes by portfolio vega and gamma (exposure to volatility and to large moves), via a Riccati equation |

**Fill rules:** a trade fills a quote only if it crosses the quote's price; the quote is last in queue at the displayed best price; quote updates arrive after 0, 50 or 250 ms. Hedges pay the taker fee.

## Results

12 days (Dec 2024–Nov 2025), OKX BTC options, 50 ms latency, walk-forward:

| Policy | P&L | Fills | Vega risk (std) |
|---|---:|---:|---:|
| FixedSpread | −$633 | 113 | 0.15 |
| PerOptionAS | −$3,729 | 1,212 | 0.69 |
| VegaSkew | −$3,462 | 1,136 | 0.59 |

![Markouts after option trades, and P&L by quote latency](results/informed_flow.png)

- **Riccati vs exact:** Riccati quotes were within 0.036% of the spread of the exact Hamilton-Jacobi-Bellman (HJB) solution.
- **Informed flow:** 60 s after an option trade, Bitcoin had moved $1.67 on average in the trader's favor (markout; 95% CI $1.22–$2.13).
- **Latency:** total P&L fell from −$4,862 at 0 ms to −$9,411 at 250 ms.

Full results: [RESULTS.md](RESULTS.md).

## Limitations

- **12 days:** small sample; use the bootstrap intervals in RESULTS.md, not the Sharpe ratios.
- **Each day starts with zero inventory.**
- **Strict fill rules:** fill counts are a lower bound.
- **Option filter:** 1–30 days to expiry, strikes within 30% of the forward.

## Data

`make data` downloads free first-of-month [Tardis.dev](https://tardis.dev) files, without an API key: OKX option quotes and trades, OKX BTC-USD perpetual swap trades and top-of-book.

## Layout

```
quotecraft/models/    Black-76, parity, Kalman filter, smile, fill intensity, markouts
quotecraft/control/   Riccati and exact HJB solvers
quotecraft/strategy/  the three policies
quotecraft/sim/       exchange, order book, fills, delta hedger
quotecraft/risk/      P&L attribution
quotecraft/viz/       replay page and README figures
tests/                unit tests
results/              backtest outputs behind RESULTS.md
```

MIT License.
