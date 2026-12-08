import pandas as pd
import pytest

from pairs_breakdown.backtest import simulate

RULES = dict(entry=2.0, exit=0.5, stop=4.0, cost=0.001)


def run(z, a, b=None, max_hold=100):
    idx = pd.bdate_range("2020-01-01", periods=len(z))
    pair = pd.DataFrame({"A": a, "B": b or [50.0] * len(z)}, index=idx)
    return simulate(pair, z, beta=1.0, max_hold=max_hold, **RULES)


def test_hand_calculated_trade_filled_next_day():
    # signal day 0, fill day 1 at 110; exit signal day 2, fill day 3 at 102
    daily, trades = run([2.5, 2.4, 0.2, 0.1, 0.0], [112, 110, 104, 102, 100])
    t = trades[0]
    assert (t["side"], t["days"], t["reason"]) == (-1, 2, "reverted")
    expected = (110 - 102) / 160 - 0.001 - 0.001 * 152 / 160
    assert t["net_return"] == pytest.approx(expected)
    assert daily.sum() == pytest.approx(expected)


def test_stop_loss_then_blocked_until_normal():
    _, trades = run([2.5, 3.0, 4.5, 4.6, 3.0, 2.5, 2.5], [110] * 7)
    assert [t["reason"] for t in trades] == ["stop_loss"]


def test_time_stop():
    _, trades = run([2.5] * 8, [110] * 8, max_hold=3)
    assert [(t["reason"], t["days"]) for t in trades] == [("time_stop", 4)]


def test_open_trade_closed_at_window_end():
    _, trades = run([-2.5, -2.5, -2.5], [90, 90, 91])
    assert (trades[0]["side"], trades[0]["reason"]) == (1, "window_end")


def test_no_entry_on_last_day_or_beyond_stop():
    assert run([0, 2.5], [100, 110])[1] == []
    assert run([5.0, 5.0, 5.0], [100] * 3)[1] == []
