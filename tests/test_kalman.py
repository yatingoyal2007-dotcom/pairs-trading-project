import numpy as np
import pandas as pd

from pairs_breakdown.experiments.kalman import kalman_filter


def pair(beta=1.3, n=600):
    rng = np.random.default_rng(5)
    b = 500 + np.cumsum(rng.normal(0, 3, n))
    a = 20 + beta * b + rng.normal(0, 4, n)
    return a, b


def test_finds_a_constant_beta():
    a, b = pair()
    k = kalman_filter(a, b, alpha0=20.0, beta0=1.0, ve=16.0, delta=1e-5)
    assert abs(k.beta.iloc[-100:].mean() - 1.3) < 0.03


def test_no_future_data():
    a, b = pair()
    changed = a.copy()
    changed[301:] *= 2
    first = kalman_filter(a, b, 20.0, 1.3, 16.0, 1e-4).iloc[:301]
    second = kalman_filter(changed, b, 20.0, 1.3, 16.0, 1e-4).iloc[:301]
    pd.testing.assert_frame_equal(first, second)


def test_day_t_state_ignores_day_t_price():
    a, b = pair()
    changed = a.copy()
    changed[300] += 1000
    k1 = kalman_filter(a, b, 20.0, 1.3, 16.0, 1e-4)
    k2 = kalman_filter(changed, b, 20.0, 1.3, 16.0, 1e-4)
    assert k1.beta[300] == k2.beta[300] and k1.error[300] != k2.error[300]
