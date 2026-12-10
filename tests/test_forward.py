import numpy as np
import pandas as pd
import pytest

from pairs_breakdown import forward
from pairs_breakdown.data import load_config


def synthetic(seed=0):
    """Six stocks in one sector from 2025 to mid-2027: three share a common driver."""
    days = pd.bdate_range("2025-01-01", "2027-06-30")
    rng = np.random.default_rng(seed)
    base = np.cumsum(rng.normal(0, 1, len(days)))
    cols = {f"S{i}": 100 + base * (1 + i / 10) + rng.normal(0, 1, len(days)) for i in range(3)}
    cols |= {f"R{i}": 100 + np.cumsum(rng.normal(0, 1, len(days))) for i in range(3)}
    return pd.DataFrame(cols, index=days).clip(lower=1)


def config():
    cfg = load_config()
    cfg["sectors"] = {"test": ["S0", "S1", "S2", "R0", "R1", "R2"]}
    return cfg


def test_no_window_before_the_start_date():
    cfg = config()
    assert forward.windows_until("2026-12-31", cfg) == []
    first = forward.windows_until("2027-01-01", cfg)[0]
    assert first["obs_start"] == pd.Timestamp("2027-01-01")
    assert first["form_start"] == pd.Timestamp("2025-01-01")
    assert first["obs_end"] == pd.Timestamp("2027-07-01")


def test_refuses_a_period_already_seen():
    with pytest.raises(ValueError):
        forward.choose(synthetic(), forward.window("2026-07-01", config()), config())


def test_top_k_keeps_lowest_p_values_among_selected():
    t = pd.DataFrame({"obs_start": ["w"] * 5, "p_value": [0.04, 0.01, 0.2, 0.02, 0.03],
                      "selected": [True, True, False, True, True]})
    kept = forward.top_k(t, 3)
    assert kept[kept.selected].p_value.tolist() == [0.01, 0.02, 0.03]


def test_picks_ignore_trading_period_and_trade_runs():
    cfg, prices = config(), synthetic()
    w = forward.window("2027-01-01", cfg)
    picks = forward.choose(prices, w, cfg)
    changed = prices.copy()
    changed.loc["2027-01-01":] *= 3
    pd.testing.assert_frame_equal(picks, forward.choose(changed, w, cfg))
    assert len(picks[picks.rule == "top 3 by p-value"]) <= 3
    table = forward.trade(prices, picks, w, cfg)
    assert set(table.rule) == {"top 3 by p-value", "all selected", "distance top 6"}
