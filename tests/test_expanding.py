import pandas as pd

from pairs_breakdown.screening import screen
from pairs_breakdown.windows import expanding_windows
from tests.test_screening import CFG, prices


def test_windows_expand_and_test_one_year():
    w = expanding_windows("2016-01-01", 2018, 2026)
    assert len(w) == 9
    assert all(x["form_start"] == pd.Timestamp("2016-01-01") for x in w)
    assert w[0]["obs_start"] == pd.Timestamp("2018-01-01")
    assert w[-1]["obs_end"] == pd.Timestamp("2027-01-01")


def test_future_prices_do_not_change_earlier_years():
    p = prices()
    w = expanding_windows(p.index[0], 2020, 2022)
    changed = p.copy()
    changed.loc["2021-01-01":] *= 3
    first = lambda t: t[t.obs_start == "2020-01-01"].reset_index(drop=True)
    pd.testing.assert_frame_equal(first(screen(p, CFG, w)), first(screen(changed, CFG, w)))
