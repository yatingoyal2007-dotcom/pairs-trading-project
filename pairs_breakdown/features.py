"""Clues about a pair, computed from formation-window data only."""
import numpy as np
import pandas as pd


def ols(y, x):
    """Return (intercept, slope) of y on x."""
    slope, intercept = np.polyfit(x, y, 1)
    return intercept, slope


def half_life(spread):
    _, k = ols(np.diff(spread), spread[:-1])
    return -np.log(2) / np.log(1 + k) if -1 < k < 0 else np.inf


def pair_features(pair: pd.DataFrame):
    """pair: two price columns (A, B) with no gaps."""
    a, b = pair.iloc[:, 0].to_numpy(), pair.iloc[:, 1].to_numpy()
    alpha, beta = ols(a, b)
    spread = a - alpha - beta * b
    mid = len(a) // 2
    first, second = ols(a[:mid], b[:mid])[1], ols(a[mid:], b[mid:])[1]
    returns = pair.pct_change(fill_method=None).dropna()
    return {
        "alpha": alpha,
        "beta": beta,
        "half_life": half_life(spread),
        "beta_change": abs(second - first) / abs(beta) if beta else np.inf,
        "spread_vol": spread.std(ddof=1) / a.mean(),
        "return_corr": returns.iloc[:, 0].corr(returns.iloc[:, 1]),
    }
