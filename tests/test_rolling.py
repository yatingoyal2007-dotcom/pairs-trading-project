import numpy as np
import pandas as pd
import pytest

from pairs_breakdown.backtest import simulate
from pairs_breakdown.experiments.rolling_beta import rolling_params


def pair():
    rng = np.random.default_rng(3)
    b = 500 + np.cumsum(rng.normal(0, 3, 300))
    return pd.DataFrame({"A": 20 + 1.3 * b + rng.normal(0, 4, 300), "B": b},
                        index=pd.bdate_range("2020-01-01", periods=300))


def test_matches_direct_regression():
    p = pair()
    got = rolling_params(p, 60).iloc[200]
    w = p.iloc[141:201]
    beta, alpha = np.polyfit(w.B, w.A, 1)
    resid = w.A - alpha - beta * w.B
    assert got.beta == pytest.approx(beta)
    assert got["std"] == pytest.approx(resid.std())
    assert got.z == pytest.approx(resid.iloc[-1] / resid.std())


def test_no_future_data():
    p = pair()
    changed = p.copy()
    changed.iloc[201:] *= 2
    pd.testing.assert_frame_equal(rolling_params(p, 60).iloc[:201],
                                  rolling_params(changed, 60).iloc[:201])


def test_trade_keeps_signal_day_beta():
    p = pd.DataFrame({"A": [100.0, 100, 100], "B": [50.0, 50, 60]},
                     index=pd.bdate_range("2020-01-01", periods=3))
    _, trades = simulate(p, [2.5, 2.5, 2.5], [1.0, 9.0, 9.0], 100,
                         entry=2.0, exit=0.5, stop=4.0, cost=0.0)
    assert trades[0]["beta"] == 1.0
    assert trades[0]["net_return"] == pytest.approx(10 / 150)
