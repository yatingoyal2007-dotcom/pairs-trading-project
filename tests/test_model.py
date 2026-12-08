import numpy as np
import pandas as pd

from pairs_breakdown.model import walk_forward

NAMES = ["p_value", "half_life"]


def data():
    rng = np.random.default_rng(2)
    starts = pd.date_range("2018-01-01", periods=6, freq="6MS")
    rows = [{"obs_start": s, "obs_end": s + pd.DateOffset(months=6),
             "p_value": rng.random(), "half_life": 5 + 30 * rng.random(),
             "failed": float(i % 2)} for s in starts for i in range(10)]
    return pd.DataFrame(rows)


def test_later_outcomes_cannot_change_earlier_predictions():
    d = data()
    changed = d.copy()
    later = changed.obs_start >= "2020-01-01"
    changed.loc[later, "failed"] = 1 - changed.loc[later, "failed"]
    a, b = walk_forward(d, NAMES, 20), walk_forward(changed, NAMES, 20)
    first = lambda t: t[t.obs_start <= "2020-01-01"].risk.to_numpy()
    assert np.allclose(first(a), first(b))


def test_trains_only_on_finished_windows():
    out = walk_forward(data(), NAMES, 20)
    assert out.obs_start.min() == pd.Timestamp("2019-01-01")
    assert out.groupby("obs_start").n_train.first().tolist() == [20, 30, 40, 50]
