"""Days, filters, fees, caps, and seeds.

Option and swap fees were copied from the venue's public fee schedule on FEE_ASOF.
https://www.okx.com/fees  (regular user, VIP 0)

Options are charged in the premium currency. The fee is the minimum of
``rate * premium`` and ``cap * premium`` (the cap does not bind at these rates).
The BTC-USD perpetual is charged on notional. Hedges pay the taker rate.
Maker option fills pay the maker rate. Rates are fractions, not percent.
"""

from __future__ import annotations

import datetime as dt

FEE_ASOF = "2026-11-17"
FEE_SOURCE = "https://www.okx.com/fees"
OPTION_MAKER_FEE = 0.0002
OPTION_TAKER_FEE = 0.0003
OPTION_FEE_CAP = 0.125
SWAP_MAKER_FEE = 0.0002
SWAP_TAKER_FEE = 0.0005

# Public instrument spec on FEE_ASOF: ctVal=1 BTC, ctMult=0.01, tick 0.0001.
# Quoted premium is BTC per 1 BTC notional. One contract pays
# premium * CONTRACT_MULTIPLIER BTC. Tardis `amount` is an integer contract count.
CONTRACT_MULTIPLIER = 0.01

DAYS = [
    "2024-12-01",
    "2025-01-01",
    "2025-02-01",
    "2025-03-01",
    "2025-04-01",
    "2025-05-01",
    "2025-06-01",
    "2025-07-01",
    "2025-08-01",
    "2025-09-01",
    "2025-10-01",
    "2025-11-01",
]

DTE_MIN = 1
DTE_MAX = 30
MONEYNESS_MAX = 0.3  # |log(K/F)|
QUOTE_STALE_S = 30.0
CACHE_CAP_BYTES = 400 * 1024 * 1024
MIN_FREE_BYTES = 200 * 1024 * 1024
TARDIS_GAP_S = 10
TARDIS_429_WAIT_S = 60
TARDIS_429_TRIES = 5

SEED = 20261117
MAX_POSITION = 5.0
LATENCIES_MS = (0, 50, 250)
PRIMARY_LATENCY_MS = 50

# Priors used on the first day only. Later days replace these with fits
# that do not look at the day being scored.
PRIOR_SPREAD_BTC = 0.001
PRIOR_GAMMA = 0.1
PRIOR_VMAX = 2.0
PRIOR_A = 0.05
PRIOR_K = 1500.0
PRIOR_SPOT_VOL = 0.60
PRIOR_VOL_OF_VOL = 0.80

SPREAD_GRID = (0.0002, 0.0005, 0.001, 0.002, 0.004)
GAMMA_GRID = (1e-3, 1e-2, 0.1, 1.0, 10.0)
VMAX_GRID = (0.5, 2.0, 10.0, 1.0e9)

# Risk horizon used to turn a gamma shock into a variance rate (seconds).
GAMMA_HORIZON_S = 60.0
YEAR_S = 365.25 * 24 * 3600
MARKOUT_HORIZONS_S = (1, 10, 60, 300)
HEDGE_BAND_BTC = 0.0  # flatten delta on every fill; the band rule is in the hedger

TICK_BTC = 0.0001


def parse_day(day: str) -> dt.date:
    y, m, d = (int(x) for x in day.split("-"))
    return dt.date(y, m, d)
