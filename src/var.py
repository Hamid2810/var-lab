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


def ewma_var(returns: pd.Series, weight: float = 0.94) -> pd.Series:
    """99% VaR forecast where recent days count more (RiskMetrics-style EWMA).

    Assumes normal returns with a mean of zero.
    """
    variance = (returns**2).ewm(alpha=1 - weight, adjust=False).mean()
    std = variance**0.5
    cutoff = -2.33 * std
    forecast = cutoff.shift(1)
    return -forecast


def standardized_returns(returns: pd.Series, std: pd.Series) -> pd.Series:
    """How many standard deviations each return was, given that day's expected std."""
    z_score = returns / std
    return z_score


def filtered_var(returns: pd.Series, window: int = 500, weight: float = 0.94) -> pd.Series:
    """99% VaR from filtered historical simulation.

    EWMA says how wild the market is now; past standardized returns say how fat
    the tails are, replacing the normal curve's 2.33.
    """
    variance = (returns**2).ewm(alpha=1 - weight, adjust=False).mean()
    std = (variance**0.5).shift(1)  # today's std, known last night
    z = standardized_returns(returns, std)
    multiplier = z.rolling(window).quantile(0.01).shift(1)  # excludes today's z
    cutoff = multiplier * std  # both parts are already shifted
    return -cutoff
