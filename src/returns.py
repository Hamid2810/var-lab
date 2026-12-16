"""Turn prices into returns."""

import numpy as np
import pandas as pd


def log_returns(prices: pd.Series) -> pd.Series:
    """Daily log returns: ln(today / yesterday)."""
    today = prices
    yesterday = prices.shift(1)
    returns = np.log(today / yesterday)
    # Day 1 has no previous price, so drop it. We use iloc[1:] rather than
    # dropna() so that any other missing value stays visible.
    return returns.iloc[1:]
