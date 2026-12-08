"""Experiment 7: cross-check the Engle-Granger selections with the Johansen test.

Engle-Granger regresses A on B, so the result can depend on which stock is called A
(this project fixes A as the alphabetically first). Johansen treats both stocks the same.

Rules fixed before the first run:
- Every pair in every window of the full screening (2018 to Nov 2026), formation data only.
- Johansen: constant term (det_order = 0), one lagged difference (k_ar_diff = 1),
  trace test at 5%; "cointegrated" means rank >= 1.
- Engle-Granger the other way round: the same test with B regressed on A, p < 0.05.
- Report: how often the three agree, and the backtest of the Engle-Granger selections
  that Johansen also accepts vs those it rejects (same trading rules as the baseline).
Both periods had already been seen, so this is exploratory.
"""
import pandas as pd
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from pairs_breakdown.backtest import run
from pairs_breakdown.data import CLEAN, ROOT, load_config
from pairs_breakdown.experiments.rolling_beta import row
from pairs_breakdown.holdout import DIR

OUT = ROOT / "results" / "experiments" / "johansen"


def johansen_rank(pair):
    """Number of cointegrating relations by the 5% trace test (0, 1 or 2)."""
    res = coint_johansen(pair.to_numpy(), det_order=0, k_ar_diff=1)
    rank = 0
    for stat, critical in zip(res.lr1, res.cvt[:, 1], strict=True):  # H0: rank <= r
        if stat <= critical:
            break
        rank += 1
    return rank


def checks(prices, screening, p_cut):
    rows = []
    for r in screening.itertuples():
        past = prices.loc[(prices.index >= r.form_start) & (prices.index < r.obs_start),
                          [r.A, r.B]].dropna()
        rows.append({"johansen": johansen_rank(past) >= 1,
                     "eg_reversed": coint(past[r.B], past[r.A])[1] < p_cut})
    return pd.concat([screening.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def main():
    cfg = load_config()
    prices = pd.read_csv(CLEAN, index_col=0, parse_dates=True)
    screening = pd.read_csv(DIR / "screening.csv",
                            parse_dates=["form_start", "obs_start", "obs_end"])
    p_cut = cfg["screening"]["p_value"]
    table = checks(prices, screening, p_cut)
    table["eg"] = table.p_value < p_cut
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "pairs.csv", index=False)

    agree = {
        "tests": len(table),
        "engle_granger_A_on_B": int(table.eg.sum()),
        "engle_granger_B_on_A": int(table.eg_reversed.sum()),
        "johansen": int(table.johansen.sum()),
        "EG both directions": int((table.eg & table.eg_reversed).sum()),
        "EG (A on B) and Johansen": int((table.eg & table.johansen).sum()),
        "all three": int((table.eg & table.eg_reversed & table.johansen).sum()),
    }
    pd.Series(agree).to_csv(OUT / "agreement.csv", header=["count"], index_label="check")
    print(pd.Series(agree).to_string())

    lock = pd.Timestamp(cfg["windows"]["lock_from"])
    rows = []
    for period, part in (("2018-2024", table[table.obs_start < lock]),
                         ("2025-Nov2026", table[table.obs_start >= lock])):
        for name, keep in (("all EG selections (baseline)", part.selected),
                           ("EG and Johansen agree", part.selected & part.johansen),
                           ("EG only, Johansen rejects", part.selected & ~part.johansen)):
            daily, trades, _ = run(prices, part.assign(selected=keep), cfg)
            rows.append({"period": period, "variant": name, "selections": int(keep.sum()),
                         **(row(daily, trades) if len(trades) else {"trades": 0})})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "backtest.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
