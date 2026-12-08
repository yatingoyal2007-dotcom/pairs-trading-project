from pairs_breakdown.data import load_config, tickers


def test_new_stocks_are_unique_and_not_in_original_list():
    cfg = load_config()
    new = [t for g in cfg["expansion"]["sectors"].values() for t in g]
    assert len(new) == 29 == len(set(new))
    assert not set(new) & set(tickers(cfg))
