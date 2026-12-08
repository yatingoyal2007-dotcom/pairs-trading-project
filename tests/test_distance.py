import numpy as np
import pandas as pd

from pairs_breakdown.experiments.distance import distance_table


def test_closest_pair_has_smallest_distance():
    days = pd.bdate_range("2016-01-01", "2018-12-31")
    rng = np.random.default_rng(1)
    base = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
    prices = pd.DataFrame({"X": base, "Y": 3 * base * (1 + rng.normal(0, 0.001, len(days))),
                           "Z": 50 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))}, index=days)
    w = [{"form_start": pd.Timestamp("2016-01-01"), "obs_start": pd.Timestamp("2018-01-01"),
          "obs_end": pd.Timestamp("2018-07-01")}]
    t = distance_table(prices, {"s": ["X", "Y", "Z"]}, w)
    best = t.nsmallest(1, "ssd").iloc[0]
    assert (best.A, best.B) == ("X", "Y")      # scaling removes the 3x price level


def test_uses_formation_data_only():
    days = pd.bdate_range("2016-01-01", "2018-12-31")
    rng = np.random.default_rng(2)
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(days), 2)), axis=0)),
                          index=days, columns=["X", "Y"])
    w = [{"form_start": pd.Timestamp("2016-01-01"), "obs_start": pd.Timestamp("2018-01-01"),
          "obs_end": pd.Timestamp("2018-07-01")}]
    changed = prices.copy()
    changed.loc["2018-01-01":, "X"] *= 5
    pd.testing.assert_frame_equal(distance_table(prices, {"s": ["X", "Y"]}, w),
                                  distance_table(changed, {"s": ["X", "Y"]}, w))
