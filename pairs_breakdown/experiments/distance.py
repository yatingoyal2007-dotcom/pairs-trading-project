"""Experiment 6: the distance method (Gatev, Goetzmann & Rouwenhorst 2006) as a baseline.

Does cointegration screening add anything over simply picking the pairs whose prices
moved together most closely?

Rules fixed before the first run:
- Same 63 same-sector pairs, same rolling windows (24 months formation, 6 months trading),
  same 0.1% cost per leg per side, signals filled at the next close.
- Formation: scale both prices to 1 on the first formation day; the distance is the sum of
  squared differences (SSD) of the two scaled series. sigma = std of their difference.
- Selection: the N pairs with the smallest SSD in each window. PRIMARY N = 6 (about the
  average number of cointegration selections, 90 / 14). Also reported: N = 3 and N = 10.
- Trading: prices are scaled to 1 again on the first trading day; z = difference / sigma.
  One unit of each scaled price long and short (beta = 1), so the two legs start at about
  equal rupee value.
- PRIMARY rules, as in the paper: open at |z| > 2, close when the prices cross (z = 0),
  no stop-loss, no time stop, close at window end.
  Also reported: this project's rules (exit 0.5, stop 4, no time stop).
Both periods had already been seen for the cointegration strategy, so this is a
comparison, not a clean test of either.
"""
from itertools import combinations

import numpy as np
import pandas as pd

from pairs_breakdown.backtest import run, simulate
from pairs_breakdown.data import CLEAN, ROOT, load_config
from pairs_breakdown.experiments.rolling_beta import row
from pairs_breakdown.holdout import DIR
from pairs_breakdown.windows import make_windows

OUT = ROOT / "results" / "experiments" / "distance.csv"
SIZES = (3, 6, 10)
PRIMARY = 6
RULES = {"paper": {"entry": 2.0, "exit": 0.0, "stop": np.inf},
         "project": {"entry": 2.0, "exit": 0.5, "stop": 4.0}}


def distance_table(prices, sectors, windows, min_share=0.95):
    """SSD and sigma of every same-sector pair in every formation window."""
    rows = []
    for w in windows:
        past = prices[(prices.index >= w["form_start"]) & (prices.index < w["obs_start"])]
        for sector, names in sectors.items():
            for a, b in combinations(sorted(names), 2):
                if a not in past or b not in past:
                    continue
                pair = past[[a, b]].dropna()
                if len(pair) < min_share * len(past):
                    continue
                gap = pair[a] / pair[a].iloc[0] - pair[b] / pair[b].iloc[0]
                rows.append({"sector": sector, "A": a, "B": b, **w,
                             "ssd": float((gap ** 2).sum()), "sigma": float(gap.std())})
    return pd.DataFrame(rows)


def run_distance(prices, table, n, rules, cost):
    daily, trades = [], []
    for obs_start, group in table.groupby("obs_start"):
        days = prices.index[(prices.index >= obs_start) & (prices.index < group.obs_end.iloc[0])]
        columns = []
        for r in group.nsmallest(n, "ssd").itertuples():
            pair = prices.loc[days, [r.A, r.B]].dropna()
            scaled = pair / pair.iloc[0]
            z = (scaled[r.A] - scaled[r.B]) / r.sigma
            ret, done = simulate(scaled, z, 1.0, len(pair), cost=cost, **rules)
            columns.append(ret.reindex(days).fillna(0))
            trades += done
        daily.append(pd.concat(columns, axis=1).mean(axis=1) if columns
                     else pd.Series(0.0, index=days))
    return pd.concat(daily).sort_index(), pd.DataFrame(trades)


def main():
    cfg = load_config()
    prices = pd.read_csv(CLEAN, index_col=0, parse_dates=True)
    # same 18 windows as the held-back screening; the last one stops where the data stops
    windows = make_windows(prices.index[0], cfg["windows"]["formation_months"],
                           cfg["windows"]["step_months"], "2027-01-01")
    table = distance_table(prices, cfg["sectors"], windows, cfg["screening"]["min_data_share"])
    screening = pd.read_csv(DIR / "screening.csv",
                            parse_dates=["form_start", "obs_start", "obs_end"])
    lock = pd.Timestamp(cfg["windows"]["lock_from"])
    rows = []
    for period, keep in (("2018-2024", lambda d: d.obs_start < lock),
                         ("2025-Nov2026", lambda d: d.obs_start >= lock)):
        base_daily, base_trades, _ = run(prices, screening[keep(screening)], cfg)
        rows.append({"period": period, "variant": "cointegration (baseline)",
                     **row(base_daily, base_trades)})
        part = table[keep(table)]
        for rule, params in RULES.items():
            for n in SIZES:
                name = f"distance top {n}, {rule} rules"
                name += " PRIMARY" if (n, rule) == (PRIMARY, "paper") else ""
                rows.append({"period": period, "variant": name,
                             **row(*run_distance(prices, part, n, params,
                                                 cfg["backtest"]["cost"]))})
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
