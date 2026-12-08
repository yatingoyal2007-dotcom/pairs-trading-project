"""Experiment 5: Kalman-filter hedge ratio instead of one fixed for six months.

Rules fixed before the first run:
- Same pair selections, thresholds, time stop and costs as the baseline.
- Model: A_t = alpha_t + beta_t * B_t + e_t, with alpha and beta following random walks.
  State noise W = delta / (1 - delta) * I (the usual textbook choice, e.g. Chan 2013);
  observation noise V = variance of the formation-window spread.
- The filter starts at the formation-window alpha and beta and runs through the formation
  window before trading starts, so it is warmed up on past data only.
- The signal on day t is the one-step forecast error divided by its standard deviation,
  using the state predicted from data up to t-1. No same-day information is used.
- A trade keeps the beta of its signal day, and exits are judged with that day's alpha,
  beta and forecast std ("frozen"), as in the primary rolling-beta variant.
- PRIMARY: delta = 1e-4. Also reported, all of them: delta = 1e-5 and 1e-3.
Both periods had already been seen, so this is exploratory, not a clean test.
"""
import math

import numpy as np
import pandas as pd

from pairs_breakdown.backtest import run, simulate
from pairs_breakdown.data import CLEAN, ROOT, load_config
from pairs_breakdown.experiments.rolling_beta import row
from pairs_breakdown.holdout import DIR

OUT = ROOT / "results" / "experiments" / "kalman.csv"
DELTAS = (1e-5, 1e-4, 1e-3)
PRIMARY = 1e-4


def kalman_filter(a, b, alpha0, beta0, ve, delta):
    """One-step-ahead alpha, beta, forecast error and forecast std for each day.

    Day t's outputs use only days before t to set the state, then compare with day t.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    state = np.array([alpha0, beta0], float)
    cov = np.eye(2) * 1e-6
    w = delta / (1 - delta) * np.eye(2)
    out = np.empty((n, 4))
    for t in range(n):
        cov = cov + w                                    # predict: random walk
        h = np.array([1.0, b[t]])
        forecast = h @ state
        q = h @ cov @ h + ve                             # forecast variance
        err = a[t] - forecast
        out[t] = state[0], state[1], err, math.sqrt(q)
        gain = cov @ h / q                               # update with day t
        state = state + gain * err
        cov = cov - np.outer(gain, h) @ cov
    return pd.DataFrame(out, columns=["alpha", "beta", "error", "std"])


def run_kalman(prices, screening, cfg, delta):
    bt = cfg["backtest"]
    daily, trades = [], []
    for obs_start, group in screening.groupby("obs_start"):
        days = prices.index[(prices.index >= obs_start) & (prices.index < group.obs_end.iloc[0])]
        columns = []
        for r in group[group.selected].itertuples():
            full = prices.loc[(prices.index >= r.form_start) & (prices.index < r.obs_end),
                              [r.A, r.B]].dropna()
            past = full[full.index < obs_start]
            ve = (past[r.A] - r.alpha - r.beta * past[r.B]).var()
            k = kalman_filter(full[r.A], full[r.B], r.alpha, r.beta, ve, delta)
            k.index = full.index
            pair = full.loc[full.index >= obs_start]
            q = k.loc[pair.index]
            max_hold = (math.ceil(bt["time_stop_half_lives"] * r.half_life)
                        if np.isfinite(r.half_life) else len(pair))

            def frozen(signal, today, pair=pair, q=q):
                s = q.iloc[signal]
                x, y = pair.iloc[today]
                return (x - s.alpha - s.beta * y) / s["std"]

            ret, done = simulate(pair, q.error / q["std"], q.beta, max_hold, hold_z=frozen, **bt)
            columns.append(ret.reindex(days).fillna(0))
            trades += done
        daily.append(pd.concat(columns, axis=1).mean(axis=1) if columns
                     else pd.Series(0.0, index=days))
    return pd.concat(daily).sort_index(), pd.DataFrame(trades)


def main():
    cfg = load_config()
    prices = pd.read_csv(CLEAN, index_col=0, parse_dates=True)
    screening = pd.read_csv(DIR / "screening.csv",
                            parse_dates=["form_start", "obs_start", "obs_end"])
    lock = pd.Timestamp(cfg["windows"]["lock_from"])
    periods = {"2018-2024": screening[screening.obs_start < lock],
               "2025-Nov2026": screening[screening.obs_start >= lock]}
    rows = []
    for period, part in periods.items():
        base_daily, base_trades, _ = run(prices, part, cfg)
        rows.append({"period": period, "variant": "baseline (fixed)", **row(base_daily, base_trades)})
        for delta in DELTAS:
            name = f"delta={delta:g}" + (" PRIMARY" if delta == PRIMARY else "")
            rows.append({"period": period, "variant": name,
                         **row(*run_kalman(prices, part, cfg, delta))})
    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
