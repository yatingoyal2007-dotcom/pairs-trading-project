import numpy as np
import pandas as pd

from pairs_breakdown.screening import screen, sector_pairs
from pairs_breakdown.windows import make_windows

CFG = {"sectors": {"x": ["B", "A", "C"]},
       "windows": {"formation_months": 24, "step_months": 6, "lock_from": "2021-01-01"},
       "screening": {"p_value": 0.05, "min_data_share": 0.95}}


def prices():
    """A and B are cointegrated by construction; C is an unrelated random walk."""
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2018-01-01", "2022-12-31")
    n = len(idx)
    b = 500 + np.cumsum(rng.normal(0, 3, n))
    return pd.DataFrame({"A": 50 + 1.4 * b + rng.normal(0, 4, n), "B": b,
                         "C": 500 + np.cumsum(rng.normal(0, 3, n))}, index=idx)


def test_pairs_are_alphabetical():
    assert [(a, b) for _, a, b in sector_pairs(CFG["sectors"])] == [
        ("A", "B"), ("A", "C"), ("B", "C")]


def test_windows_respect_lock():
    w = make_windows("2016-01-01", 24, 6, "2025-01-01")
    assert len(w) == 14
    assert w[-1]["obs_end"] == pd.Timestamp("2025-01-01")


def test_future_prices_do_not_change_past_results():
    p = prices()
    changed = p.copy()
    changed.loc["2020-01-01":] *= 3
    first = lambda t: t[t.obs_start == "2020-01-01"].reset_index(drop=True)
    pd.testing.assert_frame_equal(first(screen(p, CFG)), first(screen(changed, CFG)))


def test_finds_built_in_pair():
    t = screen(prices(), CFG)
    good = t[(t.A == "A") & (t.B == "B")]
    assert good.selected.all()
    assert np.allclose(good.beta, 1.4, atol=0.1)
