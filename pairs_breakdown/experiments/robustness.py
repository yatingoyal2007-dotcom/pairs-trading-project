"""Experiment 3: parameter robustness heatmaps.

Rules fixed before the first run:
- Grid A: entry {1.5, 1.75, 2, 2.25, 2.5, 3} x exit {0, 0.25, 0.5, 0.75, 1}, stop 4.
- Grid B: entry (same) x stop {3, 3.5, 4, 5, 6, none}, exit 0.5.
- Grid C: formation months {12, 18, 24, 36} x p-value cut-off {0.01, 0.05, 0.10},
  base thresholds. Development windows limited to observation starts Jan 2019 - Jul 2024
  so every formation length covers the same months.
- Fixed beta, 0.1% cost. Universes: original 63 pairs and all 138. Periods:
  development (before 2025) and held-back (2025 - Nov 2026), shown separately.
- Robust = at least 75% of cells positive AND the base cell's neighbours share its sign.
- No cell is chosen as "best". Every cell is saved.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from pairs_breakdown.backtest import metrics, run
from pairs_breakdown.data import CLEAN, ROOT, clean, load_config
from pairs_breakdown.screening import screen

OUT = ROOT / "results" / "experiments" / "robustness"
ENTRY = [1.5, 1.75, 2.0, 2.25, 2.5, 3.0]
EXIT = [0.0, 0.25, 0.5, 0.75, 1.0]
STOP = [3.0, 3.5, 4.0, 5.0, 6.0, np.inf]
FORMATION = [12, 18, 24, 36]
PCUT = [0.01, 0.05, 0.10]
CMAP = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
INK = "#1a1a1a"


def load_prices(cfg):
    d = cfg["data"]
    new, _ = clean(pd.read_csv(ROOT / cfg["expansion"]["raw"], index_col=0, parse_dates=True),
                   d["max_missing"], d["jump_flag"])
    return pd.read_csv(CLEAN, index_col=0, parse_dates=True).join(new, how="inner")


def evaluate(prices, s, cfg, **bt):
    if not s.selected.any():
        return {"annual_return": np.nan, "sharpe": np.nan, "trades": 0}
    daily, trades, _ = run(prices, s, {**cfg, "backtest": {**cfg["backtest"], **bt}})
    if len(trades) == 0:
        return {"annual_return": np.nan, "sharpe": np.nan, "trades": 0}
    m = metrics(daily)
    return {"annual_return": m["annual_return"], "sharpe": m["sharpe"], "trades": len(trades)}


def main():
    cfg = load_config()
    prices = load_prices(cfg)
    lock = pd.Timestamp(cfg["windows"]["lock_from"])
    original = set(cfg["sectors"])
    sectors = {**cfg["sectors"], **cfg["expansion"]["sectors"]}
    cut0 = cfg["screening"]["p_value"]

    screens = {}
    for months in FORMATION:
        c = {**cfg, "sectors": sectors,
             "windows": {**cfg["windows"], "formation_months": months, "lock_from": "2027-01-01"}}
        screens[months] = screen(prices, c)
        print("screened formation", months, flush=True)

    def subsets(s):
        for uni in ("original 63", "all 138"):
            u = s[s.sector.isin(original)] if uni == "original 63" else s
            dev = u[(u.obs_start >= "2019-01-01") & (u.obs_start < lock)]
            yield uni, "2019-2024", dev
            yield uni, "2025-Nov2026", u[u.obs_start >= lock]

    rows = []
    base = screens[24]
    for uni, period, s in subsets(base):
        for e in ENTRY:
            for x in EXIT:
                rows.append({"grid": "A", "universe": uni, "period": period, "row": e, "col": x,
                             **evaluate(prices, s, cfg, entry=e, exit=x, stop=4.0)})
            for st in STOP:
                rows.append({"grid": "B", "universe": uni, "period": period, "row": e, "col": st,
                             **evaluate(prices, s, cfg, entry=e, exit=0.5, stop=st)})
        print("grids A, B", uni, period, flush=True)
    for months, sc in screens.items():
        for p in PCUT:
            s = sc.assign(selected=(sc.p_value < p) & (sc.beta > 0))
            for uni, period, part in subsets(s):
                rows.append({"grid": "C", "universe": uni, "period": period, "row": months,
                             "col": p, **evaluate(prices, part, cfg)})
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "grid_results.csv", index=False)

    specs = {"A": ("Entry z", "Exit z (stop 4)", (2.0, 0.5), "heatmap_entry_exit.png"),
             "B": ("Entry z", "Stop z (exit 0.5)", (2.0, 4.0), "heatmap_entry_stop.png"),
             "C": ("Formation months", "p-value cut-off", (24, cut0), "heatmap_screening.png")}
    verdicts = []
    for g, (ylab, xlab, base_cell, name) in specs.items():
        t = table[table.grid == g]
        vmax = np.nanmax(np.abs(t.annual_return)) * 100
        fig, axes = plt.subplots(2, 2, figsize=(10, 8.4))
        panels = t.groupby(["universe", "period"], sort=False)
        for ax, ((uni, period), part) in zip(axes.flat, panels, strict=True):
            m = part.pivot(index="row", columns="col", values="annual_return") * 100
            ax.imshow(m.to_numpy(), cmap=CMAP, vmin=-vmax, vmax=vmax, aspect="auto")
            for i, r in enumerate(m.index):
                for j, c in enumerate(m.columns):
                    v = m.iat[i, j]
                    txt = "no\ntrades" if np.isnan(v) else f"{v:+.1f}"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                            color="white" if not np.isnan(v) and abs(v) > 0.65 * vmax else INK)
                    if (r, c) == base_cell:
                        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False,
                                                   lw=2.2, ec=INK))
            ax.set_xticks(range(len(m.columns)),
                          ["none" if np.isinf(c) else f"{c:g}" for c in m.columns])
            ax.set_yticks(range(len(m.index)), [f"{r:g}" for r in m.index])
            ax.set_xlabel(xlab, color=INK)
            ax.set_ylabel(ylab, color=INK)
            ax.set_title(f"{uni}, {period}", fontsize=10, color=INK)
            for sp in ax.spines.values():
                sp.set_visible(False)
            vals = m.to_numpy()
            ok = ~np.isnan(vals)
            pos = (vals[ok] > 0).mean()
            bi, bj = list(m.index).index(base_cell[0]), list(m.columns).index(base_cell[1])
            nb = [vals[i, j] for i, j in [(bi - 1, bj), (bi + 1, bj), (bi, bj - 1), (bi, bj + 1)]
                  if 0 <= i < vals.shape[0] and 0 <= j < vals.shape[1] and not np.isnan(vals[i, j])]
            same = all(np.sign(v) == np.sign(vals[bi, bj]) for v in nb)
            verdicts.append({"grid": g, "universe": uni, "period": period,
                             "cells": int(ok.sum()), "share_positive": pos,
                             "median_return_pct": np.nanmedian(vals), "best_pct": np.nanmax(vals),
                             "worst_pct": np.nanmin(vals), "base_pct": vals[bi, bj],
                             "neighbours_same_sign": same,
                             "robust": bool(pos >= 0.75 and same and vals[bi, bj] > 0)})
        fig.suptitle("Annual return %, 0.1% cost. Box = base case. Red = loss, blue = profit",
                     fontsize=11, color=INK)
        plt.tight_layout()
        plt.savefig(ROOT / "results" / "figures" / name, dpi=150)
        plt.close()
    v = pd.DataFrame(verdicts)
    v.to_csv(OUT / "verdicts.csv", index=False)
    print(v.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
