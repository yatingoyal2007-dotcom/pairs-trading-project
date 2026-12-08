"""One-time test on the held-back period (2025 onwards), with the frozen design.

All four 2025-2026 windows are used; the last one stops where the data stops
(30 Nov 2026). Refuses to run again once results exist.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from pairs_breakdown.backtest import metrics, run
from pairs_breakdown.data import CLEAN, ROOT, load_config
from pairs_breakdown.model import KEY, dataset, walk_forward
from pairs_breakdown.screening import OUT as SCREENING
from pairs_breakdown.screening import screen

DIR = ROOT / "results" / "final"


def main():
    if (DIR / "summary.json").exists():
        raise SystemExit("Final test already run. See results/final/.")
    cfg = load_config()
    m = cfg["model"]
    lock = pd.Timestamp(cfg["windows"]["lock_from"])
    prices = pd.read_csv(CLEAN, index_col=0, parse_dates=True)
    screening = screen(prices, {**cfg, "windows": {**cfg["windows"], "lock_from": "2027-01-01"}})

    # the earlier windows must match what was developed on
    old = pd.read_csv(SCREENING, parse_dates=["form_start", "obs_start", "obs_end"])
    before = screening[screening.obs_start < lock]
    assert np.allclose(before.p_value.to_numpy(), old.p_value.to_numpy())

    _, _, outcomes = run(prices, screening, cfg)
    pred = walk_forward(dataset(screening, outcomes), m["features"], m["min_train"])
    pred = pred[pred.obs_start >= lock]
    test = screening[screening.obs_start >= lock]

    def trade(kept):
        chosen = test[KEY].apply(tuple, axis=1).isin(set(kept[KEY].apply(tuple, axis=1)))
        return run(prices, test.assign(selected=chosen), cfg)

    def stats(result):
        daily, trades, _ = result
        return {**metrics(daily), "trades": len(trades),
                "stops": int((trades.reason == "stop_loss").sum()) if len(trades) else 0}

    counts = pred.groupby("obs_start").keep.sum()
    picks = lambda f: pd.concat(f(g, counts[w]) for w, g in pred.groupby("obs_start"))
    results = {"all pairs": trade(pred),
               "lowest p-value": trade(picks(lambda g, n: g.nsmallest(n, "p_value"))),
               "model filter": trade(pred[pred.keep])}
    table = pd.DataFrame({k: {**stats(v), "pairs": len(pred) if k == "all pairs" else int(counts.sum())}
                          for k, v in results.items()}).T
    rng = np.random.default_rng(m["seed"])
    random = pd.DataFrame([stats(trade(picks(lambda g, n: g.sample(n, random_state=rng))))
                           for _ in range(m["random_trials"])])
    lab = pred[pred.failed.notna()]
    zero = run(prices, test, {**cfg, "backtest": {**cfg["backtest"], "cost": 0.0}})
    summary = {
        "selections": len(pred), "labelled": len(lab), "failure_rate": lab.failed.mean(),
        "auc": roc_auc_score(lab.failed, lab.risk) if lab.failed.nunique() == 2 else None,
        "brier_model": brier_score_loss(lab.failed, lab.risk),
        "brier_base": brier_score_loss(lab.failed, lab.base_rate),
        "fail_kept": lab[lab.keep].failed.mean(), "n_kept": int(lab.keep.sum()),
        "fail_skipped": lab[~lab.keep].failed.mean(), "n_skipped": int((~lab.keep).sum()),
        "all_pairs_no_cost": metrics(zero[0]),
        "random_median_sharpe": random.sharpe.median(),
        "share_random_at_least_model": (random.sharpe >= table.loc["model filter", "sharpe"]).mean(),
        "selected_per_window": {str(k.date()): int(v) for k, v in
                                test.groupby("obs_start").selected.sum().items()},
    }
    DIR.mkdir(parents=True, exist_ok=True)
    screening.to_csv(DIR / "screening.csv", index=False)
    pred.to_csv(DIR / "predictions.csv", index=False)
    table.to_csv(DIR / "comparison.csv")
    results["all pairs"][1].to_csv(DIR / "trades.csv", index=False)
    pd.DataFrame({k: v[0] for k, v in results.items()}).to_csv(DIR / "daily.csv")
    (DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(table.to_string())
    print((DIR / "summary.json").read_text())
    print(results["all pairs"][1].reason.value_counts().to_string())


if __name__ == "__main__":
    main()
