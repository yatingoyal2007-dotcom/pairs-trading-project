"""Forward test: the rules written down in FORWARD_TEST.md, run only on data nobody has seen.

Every window goes through two steps, and each step runs once:

  picks    after the trading window starts (formation data is complete):
           save which pairs each rule will trade, before any trading data exists
  results  after the trading window ends: trade the saved picks and save the returns

    python3 -m pairs_breakdown.forward picks
    python3 -m pairs_breakdown.forward results

Nothing here may be changed after the first picks file is committed. A new idea
becomes a new rule with its own start date, never an edit to these ones.
"""
import sys
from datetime import date

import pandas as pd

from pairs_breakdown.backtest import metrics, run
from pairs_breakdown.data import ROOT, clean, load_config, tickers
from pairs_breakdown.experiments.distance import RULES, distance_table, run_distance
from pairs_breakdown.screening import screen

FIRST = pd.Timestamp("2027-01-01")      # first trading window; everything before it has been seen
TOP_K = 3                               # primary rule: the 3 lowest p-values among selected pairs
DISTANCE_N = 6                          # comparison: distance method, paper rules
RAW_DIR = ROOT / "data" / "raw" / "forward"
DIR = ROOT / "results" / "forward"


def window(obs_start, cfg):
    """The formation and trading dates of the window that starts trading on obs_start."""
    s = pd.Timestamp(obs_start)
    w = cfg["windows"]
    return {"form_start": s - pd.DateOffset(months=w["formation_months"]), "obs_start": s,
            "obs_end": s + pd.DateOffset(months=w["step_months"])}


def windows_until(today, cfg):
    """Forward windows that have started trading by `today`, oldest first."""
    out, s = [], FIRST
    while s <= pd.Timestamp(today):
        out.append(window(s, cfg))
        s += pd.DateOffset(months=cfg["windows"]["step_months"])
    return out


def top_k(table, k=TOP_K):
    """Keep only the k selected pairs with the lowest p-value in each window."""
    keep = table[table.selected].sort_values("p_value").groupby("obs_start").head(k)
    return table.assign(selected=table.index.isin(keep.index))


def choose(prices, w, cfg):
    """Pairs each rule trades in window w. Uses formation data only."""
    if w["obs_start"] < FIRST:
        raise ValueError(f"{w['obs_start'].date()} is before {FIRST.date()}: that period has been seen")
    table = screen(prices, cfg, [w])
    dist = distance_table(prices, cfg["sectors"], [w], cfg["screening"]["min_data_share"])
    rows = [("top 3 by p-value", r) for r in top_k(table)[lambda t: t.selected].itertuples()]
    rows += [("all selected", r) for r in table[table.selected].itertuples()]
    rows += [("distance top 6", r) for r in dist.nsmallest(DISTANCE_N, "ssd").itertuples()]
    return pd.DataFrame([{"rule": rule, "sector": r.sector, "A": r.A, "B": r.B,
                          "p_value": getattr(r, "p_value", None), "ssd": getattr(r, "ssd", None)}
                         for rule, r in rows])


def fetch(cfg, today):
    """Download fresh prices once per day into data/raw/forward/, then clean them."""
    path = RAW_DIR / f"close_{today}.csv"
    if path.exists():
        raw = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        import yfinance as yf

        d = cfg["data"]
        raw = yf.download([t + d["suffix"] for t in tickers(cfg)], start=d["start"],
                          auto_adjust=True, progress=False)["Close"]
        raw.columns = [c.removesuffix(d["suffix"]) for c in raw.columns]
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        raw.to_csv(path)
    return clean(raw, cfg["data"]["max_missing"], cfg["data"]["jump_flag"])[0]


def picks_path(w):
    return DIR / f"picks_{w['obs_start'].date()}.csv"


def results_path(w):
    return DIR / f"results_{w['obs_start'].date()}.csv"


def make_picks(prices, cfg, today):
    due = [w for w in windows_until(today, cfg) if not picks_path(w).exists()]
    if not due:
        raise SystemExit(f"No window needs picks yet. The first one is due on {FIRST.date()}.")
    for w in due:
        picks = choose(prices, w, cfg).assign(recorded=str(today))
        DIR.mkdir(parents=True, exist_ok=True)
        picks.to_csv(picks_path(w), index=False)
        print(f"window {w['obs_start'].date()}: saved {picks_path(w).name}. Commit and push it now.")
        print(picks.to_string(index=False))


def trade(prices, picks, w, cfg):
    """Trade the saved picks. Hedge ratios come from the formation data, as in the main study."""
    table = screen(prices, cfg, [w])
    pairs = lambda rule: set(picks[picks.rule == rule][["A", "B"]].itertuples(index=False, name=None))
    key = list(zip(table.A, table.B, strict=True))
    out = {}
    for rule in ("top 3 by p-value", "all selected"):
        chosen = table.assign(selected=[k in pairs(rule) for k in key])
        daily, trades, _ = run(prices, chosen, cfg)
        out[rule] = (daily, trades)
    dist = distance_table(prices, cfg["sectors"], [w], cfg["screening"]["min_data_share"])
    dist = dist[[k in pairs("distance top 6") for k in zip(dist.A, dist.B, strict=True)]]
    out["distance top 6"] = run_distance(prices, dist, DISTANCE_N, RULES["paper"],
                                         cfg["backtest"]["cost"])
    rows = []
    for rule, (daily, trades) in out.items():
        stops = int((trades.reason == "stop_loss").sum()) if len(trades) else 0
        rows.append({"window": str(w["obs_start"].date()), "rule": rule,
                     "pairs": len(pairs(rule)), "total_return": daily.sum(), **metrics(daily),
                     "trades": len(trades), "stop_losses": stops})
    return pd.DataFrame(rows)


def make_results(prices, cfg, today):
    ended = [w for w in windows_until(today, cfg) if w["obs_end"] <= pd.Timestamp(today)]
    due = [w for w in ended if picks_path(w).exists() and not results_path(w).exists()]
    if not due:
        raise SystemExit("No finished window is waiting for results.")
    for w in due:
        if prices.index[-1] < w["obs_end"] - pd.Timedelta(days=7):
            raise SystemExit(f"Data stops at {prices.index[-1].date()}, before "
                             f"{w['obs_end'].date()}. Download again later.")
        saved = pd.read_csv(picks_path(w))
        now = choose(prices, w, cfg)
        same = lambda f: set(f[["rule", "A", "B"]].itertuples(index=False, name=None))
        if same(saved) != same(now):   # adjusted prices can be revised; saved picks still decide
            print("WARNING: picks recomputed today differ from the saved ones; trading the saved ones.")
        table = trade(prices, saved, w, cfg)
        table.to_csv(results_path(w), index=False)
        print(table.to_string(index=False))
    pd.concat(pd.read_csv(p) for p in sorted(DIR.glob("results_*.csv"))).to_csv(
        DIR / "summary.csv", index=False)


def main(argv=None):
    step = (argv or sys.argv[1:] or [""])[0]
    if step not in ("picks", "results"):
        raise SystemExit("usage: python3 -m pairs_breakdown.forward picks|results")
    cfg, today = load_config(), date.today()
    if pd.Timestamp(today) < FIRST:
        raise SystemExit(f"The forward test starts on {FIRST.date()}. Nothing to do before then.")
    prices = fetch(cfg, today)
    (make_picks if step == "picks" else make_results)(prices, cfg, today)


if __name__ == "__main__":
    main()
