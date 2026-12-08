"""Step 1: download daily prices, keep the raw copy, clean and report."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "close.csv"
CLEAN = ROOT / "data" / "processed" / "close.csv"
REPORT = ROOT / "results" / "data_quality.csv"
FINGERPRINT = ROOT / "results" / "data_fingerprint.json"


def load_config(path=ROOT / "config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def tickers(cfg):
    return [s for group in cfg["sectors"].values() for s in group]


def download(cfg):
    """Fetch adjusted closes. Never overwrites an existing raw file."""
    if RAW.exists():
        print(f"Using saved raw data: {RAW}")
        return pd.read_csv(RAW, index_col=0, parse_dates=True)
    import yfinance as yf

    d = cfg["data"]
    names = [t + d["suffix"] for t in tickers(cfg)]
    frame = yf.download(names, start=d["start"], end=d["end"],
                        auto_adjust=True, progress=False)["Close"]
    frame.columns = [c.removesuffix(d["suffix"]) for c in frame.columns]
    failed = [t for t in tickers(cfg)
              if t not in frame.columns or frame[t].isna().all()]
    if failed:  # do not save a partial file that would be reused later
        raise RuntimeError(f"No data for: {failed}")
    RAW.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RAW)
    return frame


def clean(raw, max_missing, jump_flag):
    """Return (clean prices, per-stock quality report).

    Gaps stay as NaN: filling them would invent prices.
    """
    prices = raw.sort_index()
    prices = prices[~prices.index.duplicated()]
    prices = prices.where(prices > 0)
    prices = prices.dropna(how="all")          # holidays
    # a day where nearly every price repeats is a copied row, not trading
    copied = (prices == prices.shift(1)).mean(axis=1) > 0.8
    if copied.any():
        print("Dropped copied days:", [str(d.date()) for d in prices.index[copied]])
    prices = prices[~copied]

    rows = {}
    for name in prices.columns:
        s = prices[name]
        valid = s.dropna()
        moves = valid.pct_change(fill_method=None).abs()
        rows[name] = {
            "first_date": s.first_valid_index(),
            "last_date": s.last_valid_index(),
            "missing_share": s.isna().mean(),
            "big_jumps": int((moves > jump_flag).sum()),
            "jump_dates": " ".join(str(x.date()) for x in moves[moves > jump_flag].index),
        }
    report = pd.DataFrame.from_dict(rows, orient="index")
    report["kept"] = report.missing_share <= max_missing
    return prices.loc[:, report.index[report.kept]], report


def fingerprint(path):
    """SHA-256 of a price file plus its shape, so a rerun can prove it used the same data."""
    prices = pd.read_csv(path, index_col=0)
    return {"file": str(path.relative_to(ROOT)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "stocks": prices.shape[1], "days": len(prices),
            "first_day": prices.index[0], "last_day": prices.index[-1]}


def check_fingerprint():
    """Save the fingerprint the first time; afterwards say whether the data still matches it."""
    now = fingerprint(CLEAN)
    if not FINGERPRINT.exists():
        FINGERPRINT.write_text(json.dumps(now, indent=2) + "\n")
        print(f"saved data fingerprint {now['sha256'][:12]}")
        return True
    saved = json.loads(FINGERPRINT.read_text())
    same = saved["sha256"] == now["sha256"]
    print("data matches the published results" if same else
          f"WARNING: data differs from the published results ({saved['sha256'][:12]} expected, "
          f"{now['sha256'][:12]} found); numbers may not match the README")
    return same


def main():
    cfg = load_config()
    prices, report = clean(download(cfg), cfg["data"]["max_missing"],
                           cfg["data"]["jump_flag"])
    for path in (CLEAN, REPORT):
        path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(CLEAN)
    report.to_csv(REPORT)
    print(report.to_string())
    print(f"\n{prices.shape[1]} stocks, {len(prices)} days saved to {CLEAN}")
    check_fingerprint()


if __name__ == "__main__":
    main()
