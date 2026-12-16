"""Check VaR forecasts against what actually happened."""

import numpy as np
import pandas as pd


def breach_distance(breaches: pd.Series, p: float = 0.01) -> float:
    """How many standard deviations the breach count is from what we expect.

    Positive means too many breaches (VaR too low), negative means too few.
    """
    n = breaches.count()  # days
    x = breaches.sum()  # actual breaches
    expected = n * p
    luck = (n * p * (1 - p)) ** 0.5  # assumes breaches are independent
    return (x - expected) / luck


def log_likelihood(rate: float, n: int, x: int) -> float:
    """How well a breach rate explains x breaches in n days (closer to 0 is better).

    Only works when 0 < x < n and 0 < rate < 1, because log(0) is undefined.
    """
    return x * np.log(rate) + (n - x) * np.log(1 - rate)


def kupiec(breaches: pd.Series, p: float = 0.01) -> float:
    """Kupiec test statistic. Above 3.84, reject the model at the 5% level."""
    n = breaches.count()
    x = breaches.sum()
    observed = x / n
    score_observed = log_likelihood(observed, n, x)
    score_promised = log_likelihood(p, n, x)
    return 2 * (score_observed - score_promised)


def rate_after_breach(breaches: pd.Series) -> float:
    """Breach rate on days that come right after a breach."""
    # Day 1 has no known yesterday, so drop it from both columns.
    # fill_value keeps the column True/False; the filled value itself is dropped.
    yesterday = breaches.shift(1, fill_value=False).iloc[1:]
    today = breaches.iloc[1:]
    after_breach = today[yesterday]
    return after_breach.mean()


def rate_after_no_breach(breaches: pd.Series) -> float:
    """Breach rate on days that do not come right after a breach."""
    yesterday = breaches.shift(1, fill_value=False).iloc[1:]
    today = breaches.iloc[1:]
    after_no_breach = today[~yesterday]
    return after_no_breach.mean()


def christoffersen(breaches: pd.Series) -> float:
    """Christoffersen independence test. Above 3.84, breaches depend on yesterday.

    Needs at least one breach and one non-breach in each group (see log_likelihood).
    """
    yesterday = breaches.shift(1, fill_value=False).iloc[1:]
    today = breaches.iloc[1:]

    # count days (n) and breaches (x) in each group
    n_after, x_after = yesterday.sum(), today[yesterday].sum()
    n_none, x_none = (~yesterday).sum(), today[~yesterday].sum()
    n, x = n_after + n_none, x_after + x_none

    # no bunching: one rate for every day
    score_one = log_likelihood(x / n, n, x)

    # bunching: a separate rate for each group
    score_after = log_likelihood(x_after / n_after, n_after, x_after)
    score_none = log_likelihood(x_none / n_none, n_none, x_none)
    score_two = score_after + score_none

    return 2 * (score_two - score_one)


def expected_shortfall(returns: pd.Series, var: float | pd.Series) -> float:
    """Average loss, as a positive number, on the days that were worse than VaR."""
    average = returns[returns < -var].mean()
    return -average
