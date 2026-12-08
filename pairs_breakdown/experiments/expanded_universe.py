"""Experiment 2: the same pipeline on 75 new pairs in 5 new sectors.

Rules fixed before the download (see config.yaml `expansion`): same screening,
thresholds, costs and model features; fixed beta and 120-day rolling beta only;
new sectors reported separately from the original six. All years 2016-2026 were
already seen through the original pairs, so this is not a clean out-of-sample test.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pairs_breakdown.backtest import metrics, run
from pairs_breakdown.data import CLEAN, ROOT, clean, load_config
from pairs_breakdown.experiments.rolling_beta import run_rolling
from pairs_breakdown.holdout import DIR as FINAL
from pairs_breakdown.model import dataset, walk_forward
from pairs_breakdown.screening import screen

OUT = ROOT / "results" / "experiments" / "expanded"
DATES = ["form_start", "obs_start", "obs_end"]


def auc_with_interval(lab, rng):
    if lab.failed.nunique() < 2:
        return np.nan, (np.nan, np.nan)
    groups = [g for _, g in lab.groupby("obs_start")]
    boot = []
    for _ in range(2000):   # resample whole windows
        s = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if s.failed.nunique() == 2:
            boot.append(roc_auc_score(s.failed, s.risk))
    return roc_auc_score(lab.failed, lab.risk), tuple(np.percentile(boot, [2.5, 97.5]))


def main():
    cfg = load_config()
    d, e = cfg["data"], cfg["expansion"]
    new, _ = clean(pd.read_csv(ROOT / e["raw"], index_col=0, parse_dates=True),
                   d["max_missing"], d["jump_flag"])
    prices = pd.read_csv(CLEAN, index_col=0, parse_dates=True).join(new, how="inner")
    lock = pd.Timestamp(cfg["windows"]["lock_from"])
    cfg_new = {**cfg, "sectors": e["sectors"],
               "windows": {**cfg["windows"], "lock_from": "2027-01-01"}}
    new_screen = screen(prices, cfg_new)
    old_screen = pd.read_csv(FINAL / "screening.csv", parse_dates=DATES)
    OUT.mkdir(parents=True, exist_ok=True)
    new_screen.to_csv(OUT / "screening.csv", index=False)

    # screening summary
    n_tests = len(new_screen)
    print(f"new: {new_screen.groupby(['A','B']).ngroups} pairs, {n_tests} tests, "
          f"{new_screen.selected.sum()} selected ({new_screen.selected.mean():.1%}); "
          f"chance alone ~{0.05 * n_tests:.0f}")
    print(new_screen.groupby("sector").selected.agg(["sum", "mean"]).round(3).to_string())
    top = new_screen.groupby(["sector", "A", "B"]).selected.sum().sort_values(ascending=False)
    print(top.head(8).to_string())

    # trading: new sectors and all 11 sectors, both periods, both betas
    universes = {"new 5 sectors": new_screen,
                 "all 11 sectors": pd.concat([old_screen, new_screen], ignore_index=True)}
    rows = []
    for uni, s in universes.items():
        for period, part in {"2018-2024": s[s.obs_start < lock],
                             "2025-Nov2026": s[s.obs_start >= lock]}.items():
            for variant in ("fixed beta", "rolling 120"):
                if variant == "fixed beta":
                    daily, trades, _ = run(prices, part, cfg)
                else:
                    daily, trades = run_rolling(prices, part, cfg, 120, "frozen")
                stops = int((trades.reason == "stop_loss").sum())
                rows.append({"universe": uni, "period": period, "variant": variant,
                             **metrics(daily), "selections": int(part.selected.sum()),
                             "trades": len(trades), "stop_share": stops / len(trades)})
    trading = pd.DataFrame(rows)
    trading.to_csv(OUT / "trading.csv", index=False)
    print(trading.round(4).to_string(index=False))

    # prediction: same model, same features
    rng = np.random.default_rng(cfg["model"]["seed"])
    preds, prows = {}, []
    for uni, s in universes.items():
        _, _, outcomes = run(prices, s, cfg)
        pred = walk_forward(dataset(s, outcomes), cfg["model"]["features"],
                            cfg["model"]["min_train"])
        preds[uni] = pred
        lab = pred[pred.failed.notna()]
        auc, (lo, hi) = auc_with_interval(lab, rng)
        prows.append({"universe": uni, "first_window": pred.obs_start.min().date(),
                      "labelled": len(lab), "failure_rate": lab.failed.mean(),
                      "auc": auc, "auc_low": lo, "auc_high": hi,
                      "fail_kept": lab[lab.keep].failed.mean(), "n_kept": int(lab.keep.sum()),
                      "fail_skipped": lab[~lab.keep].failed.mean(),
                      "n_skipped": int((~lab.keep).sum())})
        pred.to_csv(OUT / f"predictions_{uni.split()[0]}.csv", index=False)
    prediction = pd.DataFrame(prows)
    prediction.to_csv(OUT / "prediction.csv", index=False)
    print(prediction.round(3).to_string(index=False))

    # does any single clue separate failures? (descriptive, all 11 sectors)
    lab = preds["all 11 sectors"].dropna(subset=["failed"])
    for f in cfg["model"]["features"]:
        print(f, "AUC alone", round(roc_auc_score(lab.failed, lab[f].replace(np.inf, 1e9)), 3))


if __name__ == "__main__":
    main()
