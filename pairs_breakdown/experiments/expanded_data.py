"""Experiment 2 data: download the new stocks into their own raw file (never overwritten)."""

from pairs_breakdown.data import ROOT, load_config


def main():
    cfg = load_config()
    e, d = cfg["expansion"], cfg["data"]
    raw = ROOT / e["raw"]
    if raw.exists():
        print("Raw file already exists, not downloading:", raw)
        return
    import yfinance as yf
    names = [t for group in e["sectors"].values() for t in group]
    frame = yf.download([t + d["suffix"] for t in names], start=d["start"], end=d["end"],
                        auto_adjust=True, progress=False)["Close"]
    frame.columns = [c.removesuffix(d["suffix"]) for c in frame.columns]
    failed = [t for t in names if t not in frame.columns or frame[t].isna().all()]
    if failed:
        raise SystemExit(f"No data for {failed}; nothing saved.")
    frame.to_csv(raw)
    print(f"Saved {frame.shape[1]} stocks to {raw}")


if __name__ == "__main__":
    main()
