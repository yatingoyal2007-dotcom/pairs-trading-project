"""Build an interactive results page (docs/index.html) from the saved results.

Everything is read from results/ and data/processed/; nothing is re-run.
The page is a single HTML file that GitHub Pages can serve as it is.
"""
import json
import math

import numpy as np
import pandas as pd

from pairs_breakdown.data import CLEAN, ROOT, load_config

RES = ROOT / "results"
OUT = ROOT / "docs" / "index.html"
REASONS = ["reverted", "stop_loss", "time_stop", "window_end"]


def cumulative(series):
    return [round(v * 100, 3) for v in series.cumsum()]


def equity():
    dev = pd.read_csv(RES / "daily_returns.csv", index_col=0, parse_dates=True)["return"]
    held = pd.read_csv(RES / "final" / "daily.csv", index_col=0, parse_dates=True)
    start = dev.sum()
    out = {"dev": {"x": dev.index.strftime("%Y-%m-%d").tolist(), "y": cumulative(dev)},
           "held": {}}
    for col in held.columns:
        out["held"][col] = {"x": held.index.strftime("%Y-%m-%d").tolist(),
                            "y": [round(start * 100 + v, 3) for v in cumulative(held[col])]}
    return out


def pairs(cfg):
    """z-score path, bands and trades for every selected pair-window."""
    prices = pd.read_csv(CLEAN, index_col=0, parse_dates=True)
    scr = pd.read_csv(RES / "final" / "screening.csv",
                      parse_dates=["form_start", "obs_start", "obs_end"])
    trades = pd.concat([pd.read_csv(RES / "trades.csv"), pd.read_csv(RES / "final" / "trades.csv")])
    bt = cfg["backtest"]
    out = []
    for r in scr[scr.selected].itertuples():
        past = prices.loc[(prices.index >= r.form_start) & (prices.index < r.obs_start),
                          [r.A, r.B]].dropna()
        spread = past[r.A] - r.alpha - r.beta * past[r.B]
        pair = prices.loc[(prices.index >= r.obs_start) & (prices.index < r.obs_end),
                          [r.A, r.B]].dropna()
        z = (pair[r.A] - r.alpha - r.beta * pair[r.B] - spread.mean()) / spread.std()
        start = r.obs_start.strftime("%Y-%m-%d")
        t = trades[(trades.obs_start == start) & (trades.A == r.A) & (trades.B == r.B)]
        hl = r.half_life if np.isfinite(r.half_life) else None
        out.append({
            "window": start, "sector": r.sector, "A": r.A, "B": r.B,
            "held": r.obs_start >= pd.Timestamp(cfg["windows"]["lock_from"]),
            "p": round(r.p_value, 4), "beta": round(r.beta, 3),
            "half_life": round(hl, 1) if hl else None,
            "time_stop": math.ceil(bt["time_stop_half_lives"] * hl) if hl else None,
            "x": z.index.strftime("%Y-%m-%d").tolist(),
            "z": [round(v, 3) for v in z],
            "trades": [{"entry": e, "exit": x, "side": int(s), "reason": why,
                        "ret": round(n * 100, 2), "days": int(d)}
                       for e, x, s, why, n, d in zip(t.entry_date, t.exit_date, t.side,
                                                     t.reason, t.net_return, t.days, strict=True)],
        })
    return out


def exits():
    out = {}
    for name, path in (("dev", RES / "trades.csv"), ("held", RES / "final" / "trades.csv")):
        t = pd.read_csv(path)
        g = t.groupby("reason").net_return
        out[name] = {why: {"count": int(g.count().get(why, 0)),
                           "mean": round(float(g.mean().get(why, 0)) * 100, 2)}
                     for why in REASONS}
    return out


def grids():
    g = pd.read_csv(RES / "experiments" / "robustness" / "grid_results.csv")
    out = {}
    for (grid, uni, period), d in g.groupby(["grid", "universe", "period"]):
        m = d.pivot(index="row", columns="col", values="annual_return") * 100
        s = d.pivot(index="row", columns="col", values="sharpe")
        n = d.pivot(index="row", columns="col", values="trades")
        out[f"{grid}|{uni}|{period}"] = {
            "rows": [f"{v:g}" for v in m.index],
            "cols": ["none" if np.isinf(c) else f"{c:g}" for c in m.columns],
            "ret": [[None if pd.isna(v) else round(v, 2) for v in row] for row in m.values],
            "sharpe": [[None if pd.isna(v) else round(v, 2) for v in row] for row in s.values],
            "trades": [[None if pd.isna(v) else int(v) for v in row] for row in n.values],
        }
    return out


def yearly():
    y = pd.read_csv(RES / "experiments" / "expanding" / "yearly.csv")
    return {uni: {design: {"year": d.year.tolist(),
                           "ret": [round(v * 100, 2) for v in d["return"]],
                           "sel": [int(v) for v in d.selections.fillna(0)]}
                  for design, d in u.groupby("design")}
            for uni, u in y.groupby("universe")}


def methods():
    """Annual return and Sharpe of each pair-selection / hedge-ratio method, both periods."""
    exp = RES / "experiments"
    picks = [("Cointegration, fixed β", exp / "kalman.csv", "baseline (fixed)"),
             ("Rolling β (120 days)", exp / "rolling_beta.csv", "N=120 frozen PRIMARY"),
             ("Kalman β (δ = 1e-4)", exp / "kalman.csv", "delta=0.0001 PRIMARY"),
             ("Distance method (top 6)", exp / "distance.csv", "distance top 6, paper rules PRIMARY"),
             ("EG + Johansen agree", exp / "johansen" / "backtest.csv", "EG and Johansen agree")]
    out = []
    for name, path, variant in picks:
        t = pd.read_csv(path).set_index(["period", "variant"])
        out.append({"name": name, **{
            period: {"ret": round(t.loc[(period, variant), "annual_return"] * 100, 2),
                     "sharpe": round(t.loc[(period, variant), "sharpe"], 2),
                     "trades": int(t.loc[(period, variant), "trades"])}
            for period in ("2018-2024", "2025-Nov2026")}})
    return out


def summary():
    dev = pd.read_csv(RES / "daily_returns.csv", index_col=0)["return"]
    held = pd.read_csv(RES / "final" / "daily.csv", index_col=0)["all pairs"]
    s = json.loads((RES / "final" / "summary.json").read_text())

    def stats(d):
        vol = d.std() * math.sqrt(252)
        return {"ret": round(d.mean() * 252 * 100, 2), "sharpe": round(d.mean() * 252 / vol, 2)}
    return {"dev": stats(dev), "held": stats(held), "auc_held": round(s["auc"], 2),
            "trades_dev": int(len(pd.read_csv(RES / "trades.csv"))),
            "tests": int(len(pd.read_csv(RES / "final" / "screening.csv")))}


def main():
    cfg = load_config()
    data = {"equity": equity(), "pairs": pairs(cfg), "exits": exits(), "grids": grids(),
            "yearly": yearly(), "methods": methods(), "summary": summary(), "bands": cfg["backtest"]}
    template = (ROOT / "pairs_breakdown" / "dashboard_template.html").read_text()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(template.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))))
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e3:.0f} kB, "
          f"{len(data['pairs'])} pair-windows)")


if __name__ == "__main__":
    main()
