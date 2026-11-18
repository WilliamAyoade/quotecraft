"""Delta hedge on the perpetual: cross the bid/ask and pay the taker fee.

The band rule trades only when |net delta| exceeds ``band`` BTC. A band of
zero flattens on every call.
"""

from __future__ import annotations

from quotecraft.config import SWAP_TAKER_FEE
from quotecraft.sim.book import Book


def hedge_to_flat(
    book: Book,
    net_delta_btc: float,
    bid: float,
    ask: float,
    band: float,
) -> float:
    """Trade the hedge. Returns the USD cost (spread crossing plus taker fee)."""
    if bid <= 0 or ask <= 0 or ask < bid:
        return 0.0
    if abs(net_delta_btc) <= band:
        return 0.0
    qty = -net_delta_btc  # buy BTC if we are short delta
    mid = 0.5 * (bid + ask)
    px = ask if qty > 0 else bid
    fee = SWAP_TAKER_FEE * abs(qty) * px
    book.trade_hedge(qty, px, fee)
    return abs(qty) * abs(px - mid) + fee
