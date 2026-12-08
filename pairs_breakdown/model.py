"""Step 4: predict which selected pairs will hit the stop-loss.

Failed = at least one stop-loss in the observation window. Selections that never
traded have no label. To predict a window, only windows that had already ended
are used. A pair is skipped if its predicted risk is above the training failure rate.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pairs_breakdown.backtest import PAIRS, metrics, run
from pairs_breakdown.data import CLEAN, ROOT, load_config
from pairs_breakdown.screening import OUT as SCREENING

PRED = ROOT / "results" / "predictions.csv"
COMPARE = ROOT / "results" / "filter_comparison.csv"
KEY = ["obs_start", "A", "B"]


def dataset(screening, outcomes):
    """Selected pair-windows with formation clues and (where traded) a label."""
    d = screening[screening.selected].merge(
        outcomes[KEY + ["n_trades", "stop_loss"]], on=KEY, validate="one_to_one")
    d["failed"] = np.where(d.n_trades > 0, (d.stop_loss > 0).astype(float), np.nan)
    return d


def clues(d, names):
    x = d[names].copy()
    if "half_life" in x:
        x["half_life"] = np.log(x.half_life.clip(upper=252))
    return x


def walk_forward(d, names, min_train):
    out = []
    for obs_start, test in d.groupby("obs_start"):
        train = d[(d.obs_end <= obs_start) & d.failed.notna()]
        if len(train) < min_train or train.failed.nunique() < 2:
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression())
        model.fit(clues(train, names), train.failed)
        risk = model.predict_proba(clues(test, names))[:, 1]
        out.append(test.assign(risk=risk, base_rate=train.failed.mean(),
                               keep=risk <= train.failed.mean(), n_train=len(train)))
    return pd.concat(out)


def main():
    cfg = load_config()
    m = cfg["model"]
    prices = pd.read_csv(CLEAN, index_col=0, parse_dates=True)
    dates = ["form_start", "obs_start", "obs_end"]
    screening = pd.read_csv(SCREENING, parse_dates=dates)
    outcomes = pd.read_csv(PAIRS, parse_dates=["obs_start"])
    pred = walk_forward(dataset(screening, outcomes), m["features"], m["min_train"])
    pred.to_csv(PRED, index=False)
    test_screen = screening[screening.obs_start >= pred.obs_start.min()]

    def trade(kept):
        """Backtest only the (obs_start, A, B) rows in `kept`."""
        chosen = test_screen[KEY].apply(tuple, axis=1).isin(set(kept[KEY].apply(tuple, axis=1)))
        daily, trades, _ = run(prices, test_screen.assign(selected=chosen), cfg)
        return {**metrics(daily), "pairs": len(kept), "trades": len(trades),
                "stops": int((trades.reason == "stop_loss").sum())}

    # same number of pairs per window as the model keeps
    counts = pred.groupby("obs_start").keep.sum()
    lowest_p = pd.concat(g.nsmallest(counts[w], "p_value") for w, g in pred.groupby("obs_start"))
    table = pd.DataFrame({"all pairs": trade(pred), "lowest p-value": trade(lowest_p),
                          "model filter": trade(pred[pred.keep])}).T
    table.to_csv(COMPARE)

    rng = np.random.default_rng(m["seed"])
    random = pd.DataFrame([trade(pd.concat(
        g.sample(counts[w], random_state=rng) for w, g in pred.groupby("obs_start")))
        for _ in range(m["random_trials"])])

    lab = pred[pred.failed.notna()]
    auc = roc_auc_score(lab.failed, lab.risk)
    groups = [g for _, g in lab.groupby("obs_start")]
    boot = []
    for _ in range(2000):   # resample whole windows: pairs within one are related
        s = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if s.failed.nunique() == 2:
            boot.append(roc_auc_score(s.failed, s.risk))
    print(f"test windows from {pred.obs_start.min().date()}: {len(pred)} selections, "
          f"{len(lab)} labelled, failure rate {lab.failed.mean():.1%}")
    print(f"AUC {auc:.3f}  95% interval {np.percentile(boot, [2.5, 97.5]).round(3)}")
    print(f"Brier model {brier_score_loss(lab.failed, lab.risk):.4f} "
          f"vs training base rate {brier_score_loss(lab.failed, lab.base_rate):.4f}")
    print("failure rate: kept", round(lab[lab.keep].failed.mean(), 3), f"(n={lab.keep.sum()})",
          "skipped", round(lab[~lab.keep].failed.mean(), 3), f"(n={(~lab.keep).sum()})")
    print(table.to_string())
    print("random filter median", random.median().round(4).to_dict())
    print("share of random filters with Sharpe >= model:",
          round((random.sharpe >= table.loc["model filter", "sharpe"]).mean(), 3))


if __name__ == "__main__":
    main()
