"""Rolling windows: past `formation` data, then the following observation period."""
import pandas as pd


def make_windows(first_day, formation_months, step_months, lock_from):
    """Dicts of half-open ranges [start, end). None reaches past lock_from."""
    start = pd.Timestamp(first_day).replace(day=1)
    lock = pd.Timestamp(lock_from)
    out = []
    while True:
        split = start + pd.DateOffset(months=formation_months)
        end = split + pd.DateOffset(months=step_months)
        if end > lock:
            return out
        out.append({"form_start": start, "obs_start": split, "obs_end": end})
        start += pd.DateOffset(months=step_months)


def formation_slice(prices, w):
    return prices[(prices.index >= w["form_start"]) & (prices.index < w["obs_start"])]


def expanding_windows(first_day, first_test_year, last_test_year):
    """Learn from first_day up to each test year, then trade that calendar year."""
    start = pd.Timestamp(first_day).replace(month=1, day=1)
    return [{"form_start": start, "obs_start": pd.Timestamp(f"{y}-01-01"),
             "obs_end": pd.Timestamp(f"{y + 1}-01-01")}
            for y in range(first_test_year, last_test_year + 1)]
