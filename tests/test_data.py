from src.data import load_prices


def test_prices_are_clean():
    prices = load_prices()

    assert prices.index.is_monotonic_increasing
    assert prices.index.is_unique
    assert prices.notna().all()
    assert (prices > 0).all()
