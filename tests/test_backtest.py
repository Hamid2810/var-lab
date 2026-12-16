import pandas as pd
import pytest

from src.backtest import (
    breach_distance,
    christoffersen,
    expected_shortfall,
    kupiec,
    log_likelihood,
    rate_after_breach,
    rate_after_no_breach,
)


def make_breaches(x, n):
    return pd.Series([True] * x + [False] * (n - x))


def test_breach_distance():
    # n=100, p=0.5: expected 50, luck 5
    assert breach_distance(make_breaches(50, 100), p=0.5) == pytest.approx(0)
    assert breach_distance(make_breaches(60, 100), p=0.5) == pytest.approx(2)
    assert breach_distance(make_breaches(40, 100), p=0.5) == pytest.approx(-2)


def test_log_likelihood_two_coin_flips():
    assert log_likelihood(0.5, n=2, x=1) == pytest.approx(-1.386, abs=1e-3)


def test_kupiec():
    # exactly the promised rate scores 0
    assert kupiec(make_breaches(5, 100), p=0.05) == pytest.approx(0)
    # by hand: 2 * (60 ln 0.6 + 40 ln 0.4 - 100 ln 0.5) = 4.027
    assert kupiec(make_breaches(60, 100), p=0.5) == pytest.approx(4.027, abs=1e-3)


def test_rate_after_breach():
    # days 3 and 4 follow a breach; only day 3 is a breach itself
    breaches = pd.Series([False, True, True, False, False])
    assert rate_after_breach(breaches) == pytest.approx(0.5)


def test_rate_after_no_breach():
    # days 2, 5 and 6 follow a day without a breach; only day 2 is a breach
    breaches = pd.Series([False, True, True, False, False, False])
    assert rate_after_no_breach(breaches) == pytest.approx(1 / 3)


def test_christoffersen():
    # the rate is 1/2 in both groups, so yesterday does not matter
    same = pd.Series([False, True, True, False, False])
    assert christoffersen(same) == pytest.approx(0)

    # by hand: 2/3 after a breach, 1/4 after none, 3/7 overall
    bunched = pd.Series([False, True, True, True, False, False, False, False])
    assert christoffersen(bunched) == pytest.approx(1.243, abs=1e-3)


def test_expected_shortfall():
    # with VaR 2.5, the bad days are -3, -5 and -4
    returns = pd.Series([1.0, -3.0, 2.0, -5.0, -4.0])
    assert expected_shortfall(returns, var=2.5) == pytest.approx(4.0)
