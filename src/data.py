"""Load the S&P 500 data that ships with the arch package (no internet needed)."""

import pandas as pd
from arch.data import sp500


def load_prices() -> pd.Series:
    """Return daily S&P 500 adjusted close prices, oldest first."""
    data = sp500.load()
    return data["Adj Close"].sort_index()
