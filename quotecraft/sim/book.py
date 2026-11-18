"""Cash, option inventory, and the hedge position. Marks are in USD."""

from __future__ import annotations

from quotecraft.config import CONTRACT_MULTIPLIER, OPTION_FEE_CAP


class Book:
    def __init__(self) -> None:
        self.cash = 0.0
        self.pos: dict[str, float] = {}
        self.hedge = 0.0

    def option_fee(self, premium: float, spot: float, contracts: float, rate: float) -> float:
        gross = abs(contracts) * CONTRACT_MULTIPLIER * spot
        return min(rate, OPTION_FEE_CAP * premium) * gross

    def trade_option(self, symbol: str, qty: float, premium: float, spot: float, fee: float) -> None:
        """qty > 0 buys contracts. Premium is BTC per 1 BTC notional."""
        self.cash -= qty * premium * CONTRACT_MULTIPLIER * spot
        self.cash -= fee
        self.pos[symbol] = self.pos.get(symbol, 0.0) + qty

    def trade_hedge(self, qty_btc: float, price: float, fee: float) -> None:
        """qty_btc > 0 buys BTC notional on the hedge."""
        self.cash -= qty_btc * price
        self.cash -= fee
        self.hedge += qty_btc

    def equity(self, fairs: dict[str, float], spot: float) -> float:
        marked = self.hedge * spot
        for sym, qty in self.pos.items():
            marked += qty * CONTRACT_MULTIPLIER * fairs[sym] * spot
        return self.cash + marked
