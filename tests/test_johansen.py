import numpy as np
import pandas as pd

from pairs_breakdown.experiments.johansen import johansen_rank


def test_finds_a_cointegrated_pair():
    rng = np.random.default_rng(4)
    b = 500 + np.cumsum(rng.normal(0, 3, 500))
    noise = np.zeros(500)
    for t in range(1, 500):
        noise[t] = 0.8 * noise[t - 1] + rng.normal(0, 4)
    assert johansen_rank(pd.DataFrame({"A": 20 + 1.3 * b + noise, "B": b})) == 1


def test_rejects_two_independent_random_walks():
    rng = np.random.default_rng(6)
    walks = 100 + np.cumsum(rng.normal(0, 1, (500, 2)), axis=0)
    assert johansen_rank(pd.DataFrame(walks)) == 0
