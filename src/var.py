"""Value at Risk forecasts that only use past returns."""

import pandas as pd


def historical_var(returns: pd.Series, window: int = 500, level: float = 0.99) -> pd.Series:
    """VaR forecast for each day, as a positive loss, from the previous `window` returns."""
    tail = 1 - level
    cutoff = returns.rolling(window).quantile(tail)
    # A day's cutoff includes that day's return, so it can only be used tomorrow.
    forecast = cutoff.shift(1)
    return -forecast


def normal_var(returns: pd.Series, window: int = 500) -> pd.Series:
    """99% VaR forecast for each day, assuming the past `window` returns are normal."""
    mean = returns.rolling(window).mean()
    std = returns.rolling(window).std()
    cutoff = mean - 2.33 * std  # 1% of a normal distribution lies below this
    forecast = cutoff.shift(1)
    return -forecast


def normal_es(returns: pd.Series, window: int = 500) -> pd.Series:
    """99% Expected Shortfall forecast, assuming the past `window` returns are normal."""
    mean = returns.rolling(window).mean()
    std = returns.rolling(window).std()
    tail_average = mean - 2.67 * std  # average of the worst 1% of a normal distribution
    forecast = tail_average.shift(1)
    return -forecast
