"""Experiment 1: rolling beta instead of a beta fixed for six months.

Rules fixed before the first run:
- Same pair selections, thresholds, time stop and costs as the baseline.
- Each day, alpha, beta and spread std come from the trailing N days ending that day.
- A trade keeps the beta of its signal day.
- PRIMARY: N = 120, exits judged with the signal day's alpha, beta and std ("frozen").
- Also reported, all of them: N = 60, 120, 252, with "frozen" and "rolling" exits.
Both periods had already been seen, so this is exploratory, not a clean test.
"""
import math

import numpy as np
import pandas as pd

from pairs_breakdown.backtest import metrics, simulate
from pairs_breakdown.data import CLEAN, ROOT, load_config
from pairs_breakdown.holdout import DIR

OUT = ROOT / "results" / "experiments" / "rolling_beta.csv"
PRIMARY = (120, "frozen")


def rolling_params(pair, n):
    """Trailing-window alpha, beta, residual std and z, using data up to each day."""
    a, b = pair.iloc[:, 0], pair.iloc[:, 1]
    var_a, var_b = a.rolling(n).var(), b.rolling(n).var()
    cov = a.rolling(n).cov(b)
    beta = cov / var_b
    alpha = a.rolling(n).mean() - beta * b.rolling(n).mean()
    std = np.sqrt(((var_a - beta * cov)).clip(lower=0))
    return pd.DataFrame({"alpha": alpha, "beta": beta, "std": std,
                         "z": (a - alpha - beta * b) / std})


def run_rolling(prices, screening, cfg, n, exits):
    bt = cfg["backtest"]
    daily, trades = [], []
    for obs_start, group in screening.groupby("obs_start"):
        days = prices.index[(prices.index >= obs_start) & (prices.index < group.obs_end.iloc[0])]
        columns = []
        for r in group[group.selected].itertuples():
            full = prices[[r.A, r.B]].dropna()
            params = rolling_params(full, n)
            pair = full.loc[full.index.intersection(days)]
            q = params.loc[pair.index]
            max_hold = (math.ceil(bt["time_stop_half_lives"] * r.half_life)
                        if np.isfinite(r.half_life) else len(pair))

            def frozen(signal, today, pair=pair, q=q):
                s = q.iloc[signal]
                a, b = pair.iloc[today]
                return (a - s.alpha - s.beta * b) / s["std"]

            ret, done = simulate(pair, q.z, q.beta, max_hold,
                                 hold_z=frozen if exits == "frozen" else None, **bt)
            columns.append(ret.reindex(days).fillna(0))
            trades += done
        daily.append(pd.concat(columns, axis=1).mean(axis=1) if columns
                     else pd.Series(0.0, index=days))
    return pd.concat(daily).sort_index(), pd.DataFrame(trades)


def row(daily, trades):
    stops = int((trades.reason == "stop_loss").sum())
    return {**metrics(daily), "trades": len(trades), "stops": stops,
            "stop_share": stops / len(trades), "mean_trade": trades.net_return.mean()}


def main():
    cfg = load_config()
    prices = pd.read_csv(CLEAN, index_col=0, parse_dates=True)
    screening = pd.read_csv(DIR / "screening.csv",
                            parse_dates=["form_start", "obs_start", "obs_end"])
    lock = pd.Timestamp(cfg["windows"]["lock_from"])
    periods = {"2018-2024": screening[screening.obs_start < lock],
               "2025-Nov2026": screening[screening.obs_start >= lock]}
    from pairs_breakdown.backtest import run
    rows = []
    for period, part in periods.items():
        base_daily, base_trades, _ = run(prices, part, cfg)
        rows.append({"period": period, "variant": "baseline (fixed)", **row(base_daily, base_trades)})
        for exits in ("frozen", "rolling"):
            for n in (60, 120, 252):
                name = f"N={n} {exits}" + (" PRIMARY" if (n, exits) == PRIMARY else "")
                rows.append({"period": period, "variant": name,
                             **row(*run_rolling(prices, part, cfg, n, exits))})
    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
