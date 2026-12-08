"""Experiment 4: expanding training window, one test year at a time.

Learn on 2016-2017, trade 2018; learn on 2016-2018, trade 2019; ... up to 2026
(2026 ends in November, where the data ends).

Rules fixed before the first run:
- Same screening (p < 0.05, beta > 0), thresholds, time stop and 0.1% cost; fixed beta.
- Universes: original 63 pairs and all 138, reported separately.
- Compared with the rolling design (24 months learn, 6 months trade) on the same years.
- Same breakdown model and features, walk-forward over the yearly windows.
- 2018-2024 and 2025-2026 reported separately. All years were already seen, so this is
  exploratory.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pairs_breakdown.backtest import metrics, run
from pairs_breakdown.data import ROOT, load_config
from pairs_breakdown.experiments.robustness import load_prices
from pairs_breakdown.holdout import DIR as FINAL
from pairs_breakdown.model import dataset, walk_forward
from pairs_breakdown.screening import screen
from pairs_breakdown.windows import expanding_windows

OUT = ROOT / "results" / "experiments" / "expanding"
FIG = ROOT / "results" / "figures" / "expanding_vs_rolling.png"
DATES = ["form_start", "obs_start", "obs_end"]
INK, BLUE, ORANGE = "#1a1a1a", "#257de0", "#f47230"


def main():
    cfg = load_config()
    prices = load_prices(cfg)
    lock = pd.Timestamp(cfg["windows"]["lock_from"])
    original = set(cfg["sectors"])
    all_sectors = {**cfg["sectors"], **cfg["expansion"]["sectors"]}
    windows = expanding_windows(prices.index[0], 2018, 2026)
    exp_screen = screen(prices, {**cfg, "sectors": all_sectors}, windows)
    rolling = pd.concat([pd.read_csv(FINAL / "screening.csv", parse_dates=DATES),
                         pd.read_csv(ROOT / "results/experiments/expanded/screening.csv",
                                     parse_dates=DATES)], ignore_index=True)
    rolling = rolling[rolling.obs_start >= "2018-01-01"]
    OUT.mkdir(parents=True, exist_ok=True)
    exp_screen.to_csv(OUT / "screening.csv", index=False)

    rows, yearly, pred_rows = [], [], []
    for uni in ("original 63", "all 138"):
        for design, s in (("expanding", exp_screen), ("rolling", rolling)):
            s = s[s.sector.isin(original)] if uni == "original 63" else s
            daily, trades, outcomes = run(prices, s, cfg)
            for period, mask in (("2018-2024", daily.index < lock),
                                 ("2025-Nov2026", daily.index >= lock)):
                t = trades[(trades.entry_date < lock) == (period == "2018-2024")]
                rows.append({"universe": uni, "design": design, "period": period,
                             **metrics(daily[mask]),
                             "selections": int(s[(s.obs_start < lock) == (period == "2018-2024")]
                                               .selected.sum()),
                             "trades": len(t),
                             "stop_share": (t.reason == "stop_loss").mean() if len(t) else np.nan})
            for year, r in daily.groupby(daily.index.year):
                yearly.append({"universe": uni, "design": design, "year": year,
                               "return": r.sum(),
                               "selections": int(s[s.obs_start.dt.year == year].selected.sum())
                               if design == "expanding" else np.nan})
            if design == "expanding":
                pred = walk_forward(dataset(s, outcomes), cfg["model"]["features"],
                                    cfg["model"]["min_train"])
                lab = pred[pred.failed.notna()]
                pred_rows.append({"universe": uni, "first_test_year": pred.obs_start.min().year,
                                  "labelled": len(lab), "failure_rate": lab.failed.mean(),
                                  "auc": roc_auc_score(lab.failed, lab.risk)
                                  if lab.failed.nunique() == 2 else np.nan})
    table, yearly, pred = pd.DataFrame(rows), pd.DataFrame(yearly), pd.DataFrame(pred_rows)
    table.to_csv(OUT / "comparison.csv", index=False)
    yearly.to_csv(OUT / "yearly.csv", index=False)
    pred.to_csv(OUT / "prediction.csv", index=False)
    print(table.round(4).to_string(index=False))
    print(yearly.pivot_table(index="year", columns=["universe", "design"], values="return")
          .mul(100).round(2).to_string())
    print(yearly[yearly.design == "expanding"].pivot(index="year", columns="universe",
                                                     values="selections").to_string())
    print(pred.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, uni in zip(axes, ("original 63", "all 138"), strict=True):
        y = yearly[yearly.universe == uni].pivot(index="year", columns="design",
                                                 values="return") * 100
        x = np.arange(len(y))
        ax.bar(x - 0.2, y["expanding"], 0.38, color=BLUE, label="Expanding (this experiment)")
        ax.bar(x + 0.2, y["rolling"], 0.38, color=ORANGE, label="Rolling 24/6 months (main)")
        ax.axhline(0, color="#999999", lw=0.8)
        ax.axvline(x[list(y.index).index(2025)] - 0.5, color=INK, ls=":", lw=1)
        ax.set_xticks(x, [str(v) for v in y.index], rotation=45)
        ax.set_title(f"{uni} pairs", color=INK, fontsize=10)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Return in the year, % (0.1% cost)", color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="lower center", ncol=2)
    fig.suptitle("Expanding vs rolling training window, by test year (dotted: held-back period)",
                 color=INK, fontsize=11)
    plt.tight_layout(rect=(0, 0.07, 1, 1))
    plt.savefig(FIG, dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
