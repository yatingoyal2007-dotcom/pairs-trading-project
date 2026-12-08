"""Charts for the README, drawn from saved results."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pairs_breakdown.data import ROOT

R = ROOT / "results"


def save(name):
    plt.tight_layout()
    plt.savefig(R / "figures" / name, dpi=150)
    plt.close()


def main():
    dev = pd.read_csv(R / "daily_returns.csv", index_col=0, parse_dates=True)["return"]
    final = pd.read_csv(R / "final" / "daily.csv", index_col=0, parse_dates=True)["all pairs"]
    all_days = pd.concat([dev, final])
    plt.figure(figsize=(9, 4))
    plt.plot(all_days.cumsum() * 100)
    plt.axvline(pd.Timestamp("2025-01-01"), color="red", ls=":", label="held-back period starts")
    plt.axhline(0, color="grey", lw=0.8)
    plt.ylabel("Cumulative return, % of gross capital")
    plt.title("All selected pairs, 0.1% cost per side")
    plt.legend()
    save("equity.png")

    trades = pd.read_csv(R / "trades.csv")
    g = trades.groupby("reason").net_return.agg(["count", "sum"])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    ax[0].bar(g.index, g["count"])
    ax[0].set_title("Trades by exit reason, 2018-2024")
    ax[1].bar(g.index, g["sum"] * 100)
    ax[1].set_title("Sum of trade returns, %")
    for a in ax:
        a.tick_params(axis="x", labelrotation=20)
    save("exits.png")

    s = pd.read_csv(R / "final" / "screening.csv")
    n = s.groupby("obs_start").selected.sum()
    plt.figure(figsize=(9, 3.5))
    plt.bar([d[:7] for d in n.index], n.values)
    plt.xticks(rotation=60)
    plt.title("Pairs selected per window (of 63)")
    save("selections.png")


if __name__ == "__main__":
    main()
