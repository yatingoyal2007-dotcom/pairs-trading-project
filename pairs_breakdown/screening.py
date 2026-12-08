"""Step 2: test every same-sector pair in every formation window."""
from itertools import combinations

import pandas as pd
from statsmodels.tsa.stattools import coint

from pairs_breakdown.data import CLEAN, ROOT, load_config
from pairs_breakdown.features import pair_features
from pairs_breakdown.windows import formation_slice, make_windows

OUT = ROOT / "results" / "screening.csv"


def sector_pairs(sectors):
    """Alphabetical order fixes which stock is A."""
    return [(s, a, b) for s, names in sectors.items()
            for a, b in combinations(sorted(names), 2)]


def screen(prices, cfg, windows=None):
    """windows: optional list of window dicts; default is the rolling windows in cfg."""
    w_cfg, s_cfg = cfg["windows"], cfg["screening"]
    rows = []
    for w in windows or make_windows(prices.index[0], **w_cfg):
        past = formation_slice(prices, w)
        for sector, a, b in sector_pairs(cfg["sectors"]):
            if a not in past or b not in past:
                continue
            pair = past[[a, b]].dropna()
            if len(pair) < s_cfg["min_data_share"] * len(past):
                continue
            p = coint(pair[a], pair[b])[1]
            f = pair_features(pair)
            rows.append({"sector": sector, "A": a, "B": b, **w, "p_value": p, **f,
                         "selected": bool(p < s_cfg["p_value"] and f["beta"] > 0)})
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    prices = pd.read_csv(CLEAN, index_col=0, parse_dates=True)
    table = screen(prices, cfg)
    table.to_csv(OUT, index=False)
    print(table.groupby("obs_start").selected.sum().to_string())
    print(f"{len(table)} tests, {table.selected.sum()} selected")


if __name__ == "__main__":
    main()
