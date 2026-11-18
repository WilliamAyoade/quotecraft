from quotecraft.risk.attribution import attribute
from quotecraft.sim.book import Book
from quotecraft.sim.exchange import fill_amount
from quotecraft.sim.hedger import hedge_to_flat


def test_join_improve_through_and_wrong_side():
    # join the best: displayed ask 100 size 5, our ask 100 size 3
    assert fill_amount(1, 100, 4, 99, 100, 3, 3, 99, 100, 5, 5) == 0
    assert fill_amount(1, 100, 8, 99, 100, 3, 3, 99, 100, 5, 5) == -3
    # improve the best: our ask 99, market ask 100. A buy of 2 hits us first, so we sell 2.
    assert fill_amount(1, 99, 2, 98, 99, 3, 4, 97, 100, 5, 5) == -2
    # trade through a price behind the touch: our ask 101, market ask 100 size 2, trade 5 @ 101
    got = fill_amount(1, 101, 5, 99, 101, 4, 4, 98, 100, 6, 2)
    assert got == -3
    # wrong-side aggressor does not fill the ask
    assert fill_amount(-1, 100, 10, 99, 100, 3, 3, 99, 100, 5, 5) == 0
    # improve the bid: our bid 100, market bid 99. A sell of 2 hits us first, so we buy 2.
    assert fill_amount(-1, 100, 2, 100, 102, 4, 3, 99, 103, 5, 5) == 2
    # join the bid: displayed bid 99 size 5. A sell of 4 stops in front of us; a sell of 8 fills our 3.
    assert fill_amount(-1, 99, 4, 99, 101, 3, 3, 99, 101, 5, 5) == 0
    assert fill_amount(-1, 99, 8, 99, 101, 3, 3, 99, 101, 5, 5) == 3


def test_cash_plus_mark_matches_attribution():
    book = Book()
    spot0, spot1 = 100.0, 110.0
    fair = 0.5
    qty = 2.0
    eq0 = book.equity({"L": fair}, spot0)
    fee = book.option_fee(fair, spot0, qty, 0.0002)
    book.trade_option("L", qty, fair, spot0, fee)
    net = qty * 0.01 * fair
    hedge_cost = hedge_to_flat(book, net, bid=spot0 - 0.5, ask=spot0 + 0.5, band=0.0)
    eq1 = book.equity({"L": fair}, spot1)
    parts = attribute(
        equity_change=eq1 - eq0,
        edge=0.0,
        delta=0.0,
        d_spot=spot1 - spot0,
        gamma=0.0,
        vega=0.0,
        d_vol=0.0,
        theta=0.0,
        dt_years=0.0,
        hedge_cost=hedge_cost,
        fees=fee,
    )
    assert abs(parts["sum"] - (eq1 - eq0)) < 1e-9
    assert abs(parts["residual"]) < 1e-9
