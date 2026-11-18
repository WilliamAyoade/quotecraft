"""Queue-aware fill rule.

A buy-aggressor trade fills our ask only when the trade price is at or through
our ask. A sell aggressor is the mirror image and never fills the ask.

If our price equals the displayed best, we are last in the queue and we are
filled only by the trade amount above the displayed size. If we improve the
best, we are filled first. If we are behind the best, only the residual after
the displayed size can reach us, and only when the trade price reaches us.
"""

from __future__ import annotations


def _same(a: float, b: float) -> bool:
    scale = 1.0 if abs(a) < 1.0 else abs(a)
    return abs(a - b) <= 1e-8 * scale


def fill_amount(
    aggressor: int,
    trade_price: float,
    trade_amount: float,
    our_bid: float,
    our_ask: float,
    our_bid_sz: float,
    our_ask_sz: float,
    mkt_bid: float,
    mkt_ask: float,
    mkt_bid_sz: float,
    mkt_ask_sz: float,
) -> float:
    """Signed fill in contracts. Positive means we bought."""
    if trade_amount <= 0 or aggressor == 0:
        return 0.0
    if aggressor > 0:
        if our_ask_sz <= 0 or our_ask != our_ask or trade_price < our_ask:
            return 0.0
        if our_ask < mkt_ask and not _same(our_ask, mkt_ask):
            return -min(our_ask_sz, trade_amount)
        residual = trade_amount - max(mkt_ask_sz, 0.0)
        if residual <= 0:
            return 0.0
        return -min(our_ask_sz, residual)
    if our_bid_sz <= 0 or our_bid != our_bid or trade_price > our_bid:
        return 0.0
    if our_bid > mkt_bid and not _same(our_bid, mkt_bid):
        return min(our_bid_sz, trade_amount)
    residual = trade_amount - max(mkt_bid_sz, 0.0)
    if residual <= 0:
        return 0.0
    return min(our_bid_sz, residual)
