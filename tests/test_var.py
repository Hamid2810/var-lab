import numpy as np
import pandas as pd
import pytest

from src.var import ewma_var, filtered_var, historical_var, normal_es, normal_var


def test_forecast_ignores_todays_return():
    returns = pd.Series([-2.0, 1.0, -3.0, -5.0])

    # level=1.0 means "the worst return in the window", easy to check by eye
    result = historical_var(returns, window=3, level=1.0)

    assert result.iloc[:3].isna().all()          # not enough history yet
    assert result.iloc[3] == pytest.approx(3.0)  # uses -3, not today's -5


def test_normal_var_matches_hand_calculation():
    # the first three returns have mean 0 and std 1; the fourth must be ignored
    returns = pd.Series([-1.0, 0.0, 1.0, -5.0])

    result = normal_var(returns, window=3)

    assert result.iloc[:3].isna().all()
    assert result.iloc[3] == pytest.approx(2.33)


def test_normal_es_matches_hand_calculation():
    # the first three returns have mean 0 and std 1; the fourth must be ignored
    returns = pd.Series([-1.0, 0.0, 1.0, -5.0])

    result = normal_es(returns, window=3)

    assert result.iloc[:3].isna().all()
    assert result.iloc[3] == pytest.approx(2.67)


def test_ewma_var_matches_hand_calculation():
    # variance starts at 1, then 0.94 * 1 + 0.06 * 100 = 6.94 after the -10 day
    returns = pd.Series([1.0, -10.0, 3.0])

    result = ewma_var(returns)

    assert pd.isna(result.iloc[0])
    assert result.iloc[1] == pytest.approx(2.33)
    assert result.iloc[2] == pytest.approx(2.33 * 6.94**0.5)


def test_filtered_var_only_uses_the_past():
    rng = np.random.default_rng(0)
    returns = pd.Series(rng.normal(size=60))
    changed = returns.copy()
    changed.iloc[-1] = -50.0  # a crash on the last day

    before = filtered_var(returns, window=20)
    after = filtered_var(changed, window=20)

    assert before.iloc[-1] > 0
    assert after.iloc[-1] == pytest.approx(before.iloc[-1])
