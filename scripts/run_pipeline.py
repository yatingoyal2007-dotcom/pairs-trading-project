"""Run the whole study in order. Saved raw data is reused, so no download happens twice.

    python scripts/run_pipeline.py              # main study
    python scripts/run_pipeline.py --experiments  # also experiments 1-7 and the dashboard
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pairs_breakdown import backtest, charts, dashboard, data, holdout, model, report, screening  # noqa: E402
from pairs_breakdown.experiments import (  # noqa: E402
    distance,
    expanded_data,
    expanded_universe,
    expanding_window,
    johansen,
    kalman,
    robustness,
    rolling_beta,
)


def step(name, fn):
    print(f"\n=== {name} ===", flush=True)
    fn()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", action="store_true")
    args = parser.parse_args()
    step("1. Data", data.main)
    step("2. Screening", screening.main)
    step("   Screening report", report.main)
    step("3. Backtest", backtest.main)
    step("4. Breakdown model", model.main)
    if (holdout.DIR / "summary.json").exists():
        print("\n=== 5. Held-back test === already run once; kept as is")
    else:
        step("5. Held-back test (one time only)", holdout.main)
    step("   Charts", charts.main)
    if args.experiments:
        step("Experiment 1: rolling beta", rolling_beta.main)
        step("Experiment 2: data", expanded_data.main)
        step("Experiment 2: expanded universe", expanded_universe.main)
        step("Experiment 3: robustness heatmaps", robustness.main)
        step("Experiment 4: expanding training window", expanding_window.main)
        step("Experiment 5: Kalman-filter hedge ratio", kalman.main)
        step("Experiment 6: distance-method baseline", distance.main)
        step("Experiment 7: Johansen cross-check", johansen.main)
        step("Interactive dashboard", dashboard.main)


if __name__ == "__main__":
    main()
