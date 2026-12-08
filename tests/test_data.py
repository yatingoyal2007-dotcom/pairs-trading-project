import numpy as np
import pandas as pd

from pairs_breakdown.data import clean, load_config, tickers


def frame():
    idx = pd.bdate_range("2020-01-01", periods=100)
    move = 100.0 + np.arange(100) * 0.01
    return pd.DataFrame({"OK": move, "GAPPY": move, "JUMP": move}, index=idx)


def test_drops_stock_with_too_many_gaps():
    raw = frame()
    raw.iloc[:10, 1] = np.nan
    prices, report = clean(raw, 0.02, 0.25)
    assert "GAPPY" not in prices and not report.loc["GAPPY", "kept"]


def test_flags_big_jump_without_removing_it():
    raw = frame()
    raw.iloc[50:, 2] *= 0.5
    prices, report = clean(raw, 0.02, 0.25)
    assert report.loc["JUMP", "big_jumps"] == 1
    assert prices["JUMP"].iloc[-1] == raw["JUMP"].iloc[-1]


def test_gaps_are_not_filled_and_order_is_fixed():
    raw = frame()
    raw.iloc[5, 0] = np.nan
    prices, _ = clean(raw.iloc[::-1], 0.02, 0.25)
    assert prices.index.is_monotonic_increasing
    assert np.isnan(prices["OK"].iloc[5])


def test_config_has_30_unique_stocks():
    names = tickers(load_config())
    assert len(names) == 30 == len(set(names))


def test_drops_copied_day():
    raw = frame()
    raw.iloc[20] = raw.iloc[19]
    prices, _ = clean(raw, 0.02, 0.25)
    assert raw.index[20] not in prices.index and len(prices) == 99
