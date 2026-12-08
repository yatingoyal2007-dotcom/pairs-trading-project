"""Step 3: trade each selected pair over its observation window.

Signals use a day's close and are filled at the next close. Units are fixed while
a trade is open. Returns are on the gross value of both legs at entry. Anything
still open on the last day of the window is closed there.
"""
import math

import numpy as np
import pandas as pd

from pairs_breakdown.data import CLEAN, ROOT, load_config
from pairs_breakdown.screening import OUT as SCREENING

TRADES = ROOT / "results" / "trades.csv"
PAIRS = ROOT / "results" / "pair_windows.csv"
DAILY = ROOT / "results" / "daily_returns.csv"


def simulate(pair, z, beta, max_hold, entry, exit, stop, cost, hold_z=None, **_):
    """Return (daily net returns, list of trades) for one pair in one window.

    beta: one number, or one per day. A trade keeps the beta of its signal day.
    hold_z(signal_day, today): optional z used to manage an open trade.
    """
    a, b = pair.iloc[:, 0].to_numpy(), pair.iloc[:, 1].to_numpy()
    z = np.asarray(z)
    betas = np.broadcast_to(np.asarray(beta, dtype=float), z.shape)
    daily = np.zeros(len(pair))
    trades, trade, order, blocked = [], None, None, False

    for t in range(len(pair)):
        last = t == len(pair) - 1
        if trade:  # mark to market using the position held since yesterday
            pnl = trade["side"] * ((a[t] - a[t - 1]) - trade["beta"] * (b[t] - b[t - 1]))
            daily[t] += pnl / trade["gross"]
            trade["gross_return"] += pnl / trade["gross"]

        # fill yesterday's order at today's close
        if order and order[0] == "open" and not last:
            held_beta = betas[t - 1]
            gross = a[t] + held_beta * b[t]
            trade = {"side": order[1], "entry": t, "gross": gross, "gross_return": 0.0,
                     "beta": held_beta,
                     "signal_date": pair.index[t - 1], "entry_date": pair.index[t],
                     "cost": cost}
            daily[t] -= cost
        reason = order[1] if order and order[0] == "close" else None
        if trade and last and reason is None:
            reason = "window_end"
        order = None
        if trade and reason:
            exit_cost = cost * (a[t] + trade["beta"] * b[t]) / trade["gross"]
            daily[t] -= exit_cost
            trade["cost"] += exit_cost
            trade.update(exit_date=pair.index[t], reason=reason, days=t - trade["entry"],
                         net_return=trade["gross_return"] - trade["cost"])
            trades.append(trade)
            trade = None

        # decide tomorrow's order from today's close
        v = hold_z(trade["entry"] - 1, t) if trade and hold_z else z[t]
        if blocked and abs(v) < exit:
            blocked = False
        if trade:
            if abs(v) > stop:
                order, blocked = ("close", "stop_loss"), True
            elif trade["side"] * v > -exit:
                order = ("close", "reverted")
            elif t - trade["entry"] >= max_hold:
                order, blocked = ("close", "time_stop"), True
        elif not blocked and betas[t] > 0 and entry < abs(v) < stop:
            order = ("open", -1 if v > 0 else 1)   # +1 = long A, short B

    return pd.Series(daily, index=pair.index), trades


def run(prices, screening, cfg):
    bt = cfg["backtest"]
    trades, summary, daily = [], [], {}
    for obs_start, group in screening.groupby("obs_start"):
        obs_end = group.obs_end.iloc[0]
        days = prices.index[(prices.index >= obs_start) & (prices.index < obs_end)]
        columns = []
        for r in group[group.selected].itertuples():
            past = prices.loc[(prices.index >= r.form_start) & (prices.index < obs_start),
                              [r.A, r.B]].dropna()
            spread = past[r.A] - r.alpha - r.beta * past[r.B]
            pair = prices.loc[days, [r.A, r.B]].dropna()
            z = (pair[r.A] - r.alpha - r.beta * pair[r.B] - spread.mean()) / spread.std()
            max_hold = (math.ceil(bt["time_stop_half_lives"] * r.half_life)
                        if np.isfinite(r.half_life) else len(pair))
            ret, done = simulate(pair, z, r.beta, max_hold, **bt)
            columns.append(ret.reindex(days).fillna(0))
            key = {"obs_start": obs_start, "sector": r.sector, "A": r.A, "B": r.B}
            trades += [{**key, **t} for t in done]
            reasons = [t["reason"] for t in done]
            summary.append({**key, "n_trades": len(done),
                            **{x: reasons.count(x) for x in
                               ("reverted", "stop_loss", "time_stop", "window_end")},
                            "net_return": sum(t["net_return"] for t in done)})
        # equal capital per selected pair; a window with none stays in cash
        daily[obs_start] = (pd.concat(columns, axis=1).mean(axis=1) if columns
                            else pd.Series(0.0, index=days))
    portfolio = pd.concat(daily.values()).sort_index()
    trades = pd.DataFrame(trades).drop(columns=["entry", "gross", "beta"], errors="ignore")
    return portfolio, trades, pd.DataFrame(summary)


def metrics(daily):
    wealth = 1 + daily.cumsum()                      # fixed capital, no compounding
    peak = wealth.cummax().clip(lower=1)
    vol = daily.std() * math.sqrt(252)
    return {"annual_return": daily.mean() * 252, "annual_vol": vol,
            "sharpe": daily.mean() * 252 / vol if vol else 0.0,
            "max_drawdown": ((wealth - peak) / peak).min()}


def main():
    cfg = load_config()
    prices = pd.read_csv(CLEAN, index_col=0, parse_dates=True)
    screening = pd.read_csv(SCREENING, parse_dates=["form_start", "obs_start", "obs_end"])
    daily, trades, summary = run(prices, screening, cfg)
    daily.rename("return").to_csv(DAILY)
    trades.to_csv(TRADES, index=False)
    summary.to_csv(PAIRS, index=False)

    print(f"{len(summary)} selections, {(summary.n_trades > 0).sum()} traded, {len(trades)} trades")
    print(trades.groupby("reason").net_return.agg(["count", "mean", "sum"]))
    print(f"win rate {(trades.net_return > 0).mean():.1%}  mean {trades.net_return.mean():.4f}"
          f"  best {trades.net_return.max():.4f}  worst {trades.net_return.min():.4f}"
          f"  median days {trades.days.median()}")
    for c in (0.0, 0.001, 0.002):
        d, t, _ = run(prices, screening, {**cfg, "backtest": {**cfg["backtest"], "cost": c}})
        print("cost", c, {k: round(v, 4) for k, v in metrics(d).items()})
    print("by year", daily.groupby(daily.index.year).sum().round(4).to_dict())
    print(trades.iloc[0].to_string())
    t = trades.iloc[0]
    print(prices.loc[[t.entry_date, t.exit_date], [t.A, t.B]])


if __name__ == "__main__":
    main()
