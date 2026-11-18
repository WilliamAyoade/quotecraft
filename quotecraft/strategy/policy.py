"""Quoting policies. ``quotes(state)`` returns ``{symbol: (bid, ask, size)}``.

Distances are BTC premium (the venue's quote unit). Quotes are clamped so they
do not cross the market, size is at most 5 contracts, and a side is pulled
when it would push book vega through ``v_max``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from quotecraft.config import MAX_POSITION, TICK_BTC


class MarketState:
    def __init__(self) -> None:
        self.fair: dict[str, float] = {}
        self.market: dict[str, tuple[float, float, float, float]] = {}
        self.position: dict[str, float] = {}
        self.variance: dict[str, float] = {}
        self.vega: dict[str, float] = {}
        self.gamma: dict[str, float] = {}
        self.k_bid: dict[str, float] = {}
        self.k_ask: dict[str, float] = {}
        self.intensity_a: dict[str, float] = {}
        self.book_vega = 0.0
        self.book_gamma = 0.0
        self.phi_v = 0.0
        self.phi_g = 0.0
        self.risk_aversion = 0.1
        self.half_spread = 0.001
        self.v_max = 1e9


def _clamp(bid: float, ask: float, mkt_bid: float, mkt_ask: float) -> tuple[float, float] | None:
    if not (np.isfinite(bid) and np.isfinite(ask) and np.isfinite(mkt_bid) and np.isfinite(mkt_ask)):
        return None
    if mkt_ask <= mkt_bid:
        return None
    if bid >= mkt_ask:
        bid = mkt_ask - TICK_BTC
    if ask <= mkt_bid:
        ask = mkt_bid + TICK_BTC
    if bid <= 0 or ask <= 0 or bid >= ask:
        return None
    return bid, ask


class QuotingPolicy(ABC):
    def __init__(self, half_spread: float = 0.001, risk_aversion: float = 0.1, v_max: float = 1e9) -> None:
        self.half_spread = half_spread
        self.risk_aversion = risk_aversion
        self.v_max = v_max

    @abstractmethod
    def distances(self, state: MarketState, symbol: str) -> tuple[float, float]:
        """Return (δ_bid, δ_ask) in BTC premium."""

    def quotes(self, state: MarketState) -> dict[str, tuple[float, float, float]]:
        out = {}
        for sym, fair in state.fair.items():
            if sym not in state.market or not np.isfinite(fair):
                continue
            mkt_bid, mkt_ask, _bs, _as = state.market[sym]
            d_bid, d_ask = self.distances(state, sym)
            bid = fair - d_bid
            ask = fair + d_ask
            clamped = _clamp(bid, ask, mkt_bid, mkt_ask)
            if clamped is None:
                continue
            bid, ask = clamped
            pos = state.position.get(sym, 0.0)
            size = min(MAX_POSITION, MAX_POSITION - abs(pos))
            if size <= 0:
                continue
            if state.book_vega >= self.v_max:
                bid = np.nan
            if state.book_vega <= -self.v_max:
                ask = np.nan
            if not np.isfinite(bid) and not np.isfinite(ask):
                continue
            out[sym] = (bid, ask, size)
        return out


class FixedSpread(QuotingPolicy):
    def distances(self, state: MarketState, symbol: str) -> tuple[float, float]:
        return self.half_spread, self.half_spread


class PerOptionAS(QuotingPolicy):
    def distances(self, state: MarketState, symbol: str) -> tuple[float, float]:
        from quotecraft.control.hjb1d import stationary_alpha

        var = state.variance.get(symbol, 0.0)
        a_int = state.intensity_a.get(symbol, 0.05)
        k_b = state.k_bid.get(symbol, 1500.0)
        k_a = state.k_ask.get(symbol, 1500.0)
        k = 0.5 * (k_b + k_a)
        alpha = stationary_alpha(a_int, k, self.risk_aversion, var)
        q = state.position.get(symbol, 0.0)
        d_bid = 1.0 / k_b + alpha * (1.0 + 2.0 * q)
        d_ask = 1.0 / k_a + alpha * (1.0 - 2.0 * q)
        return d_bid, d_ask


class VegaSkew(QuotingPolicy):
    def distances(self, state: MarketState, symbol: str) -> tuple[float, float]:
        from quotecraft.control.hjb1d import stationary_alpha

        var = state.variance.get(symbol, 0.0)
        a_int = state.intensity_a.get(symbol, 0.05)
        k_b = state.k_bid.get(symbol, 1500.0)
        k_a = state.k_ask.get(symbol, 1500.0)
        k = 0.5 * (k_b + k_a)
        alpha = stationary_alpha(a_int, k, self.risk_aversion, var)
        q_term = 0.0
        if var > 0:
            vega = state.vega.get(symbol, 0.0)
            gam = state.gamma.get(symbol, 0.0)
            cov = state.phi_v * vega * state.book_vega + state.phi_g * gam * state.book_gamma
            q_term = 2.0 * (alpha / var) * cov
        d_bid = 1.0 / k_b + alpha + q_term
        d_ask = 1.0 / k_a + alpha - q_term
        return d_bid, d_ask


POLICIES = {
    "FixedSpread": FixedSpread,
    "PerOptionAS": PerOptionAS,
    "VegaSkew": VegaSkew,
}
