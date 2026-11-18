# Results (run 2026-11-17, DESKTOP-D0I72GE, Python 3.11.9)

Data: okex (primary), days 2024-12-01 to 2025-11-01; option quotes 16,909,868 rows, option trades 80,503, swap trades 2,154,589; options 4,033; cache 211.0 MB (cap 419 MB)

Tests: 13 passed in 20.32s

Fair value: next-mid RMSE filter 4.1131 vs last trade 5.4546 (24.59% lower), out of sample

Parity forwards: median 0.9999066662899541

Smile: median error 0.3086 vol pts vs median half-spread 0.8450

Fill intensity (A, k) by bucket:

| A | k | k_lo | k_hi | n | loglik | bucket |
| --- | --- | --- | --- | --- | --- | --- |
| 0.00183 | 2190 | 2115 | 2267 | 10727 | -83807.05526156099 | 1-7d/atm/bid |
| 0.0009407 | 1543 | 1465 | 1621 | 6399 | -53868.34496640825 | 1-7d/atm/ask |
| 0.001421 | 2503 | 2271 | 2750 | 1715 | -13605.243946880724 | 1-7d/near/bid |
| 0.0005808 | 2758 | 2369 | 3189 | 667 | -5893.414976291137 | 1-7d/near/ask |
| 0.0004988 | 4725 | 2413 | 8026 | 46 | -420.19483171760317 | 1-7d/wing/bid |
| 0.0001907 | 1689 | 764.5 | 3237 | 27 | -267.3842902277688 | 1-7d/wing/ask |
| 0.0007343 | 1164 | 965.7 | 1370 | 790 | -6895.733549038821 | 7-14d/atm/bid |
| 0.000412 | 890.2 | 660.6 | 1129 | 517 | -4774.588060533214 | 7-14d/atm/ask |
| 0.001595 | 2259 | 2039 | 2491 | 874 | -6996.229771472259 | 7-14d/near/bid |
| 0.0004686 | 1946 | 1612 | 2310 | 276 | -2543.8447326218525 | 7-14d/near/ask |
| 0.0003172 | 3404 | 1694 | 5856 | 102 | -953.7752355557127 | 7-14d/wing/bid |
| 9.366e-05 | 1806 | 620.7 | 3957 | 38 | -399.3391228475929 | 7-14d/wing/ask |
| 0.0004509 | 1326 | 1129 | 1528 | 1085 | -10010.633830494478 | 14-30d/atm/bid |
| 0.0002612 | 533.6 | 372.7 | 699.6 | 950 | -9069.425867714353 | 14-30d/atm/ask |
| 0.0005078 | 1166 | 1015 | 1321 | 909 | -8282.759545482968 | 14-30d/near/bid |
| 0.000466 | 1233 | 1069 | 1404 | 814 | -7492.390472677694 | 14-30d/near/ask |
| 0.0002286 | 654.7 | 457.8 | 876.2 | 236 | -2278.2599876303702 | 14-30d/wing/bid |
| 0.0002112 | 1607 | 1180 | 2107 | 168 | -1650.2866727472071 | 14-30d/wing/ask |

Markouts (mean, 95% CI) at 1s/10s/60s/300s, aggressor sign times the spot move:

| n | mean | lo | hi | horizon_s |
| --- | --- | --- | --- | --- |
| 80503 | 0.1702 | 0.08503 | 0.2555 | 1 |
| 80503 | 0.7016 | 0.5009 | 0.9024 | 10 |
| 80503 | 1.675 | 1.216 | 2.134 | 60 |
| 80503 | 1.528 | 0.5816 | 2.474 | 300 |

Control: max quote gap Riccati vs exact HJB 0.036% of spread; Riccati ODE vs closed form 2.015e-10

Policies (12 days, L = 50 ms):

| policy | total P&L | Sharpe (days) | mean day 95% CI | spread captured | adverse selection | fees | hedge cost | vega std | max drawdown | fills |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FixedSpread | -632.87 | -0.55 | [-113.42, -12.66] | 108.33 | 319.34 | 166.76 | 97.44 | 0.1496 | 464.34 | 113 |
| PerOptionAS | -3728.58 | -1.74 | [-405.06, -213.12] | 1779.26 | 1967.10 | 2009.47 | 1130.17 | 0.694 | 815.46 | 1212 |
| VegaSkew | -3461.63 | -1.56 | [-387.43, -190.47] | 1745.30 | 1926.58 | 1916.66 | 1082.15 | 0.5905 | 603.72 | 1136 |

Latency:

| latency_ms | total P&L | fills |
| --- | --- | --- |
| 0 | -4861.96 | 2113 |
| 50 | -7823.08 | 2461 |
| 250 | -9411.41 | 2630 |

Attribution residual: -0.534% of gross P&L (median absolute 16.100%), on smooth quote updates only

Speed: 681811 events/s, 2.14 s per day on the scored runs

Fees used (recorded 2026-11-17): option maker 0.0002, swap taker 0.0005.

Limitations: twelve first-of-month days is a small sample, so the Sharpe across days is noisy (the bootstrap interval is the one to read). Fills are last in queue when we join the displayed best, which keeps the backtest from taking trades it would not win. Quotes and the smile use only the previous minute, and parameters for a day are fit on earlier days only. Swap trades are stored in full when the cache allows. A one-day file has no overnight inventory. Options inside one day of expiry are excluded.
