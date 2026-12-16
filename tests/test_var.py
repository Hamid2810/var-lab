import pandas as pd
import pytest

from src.var import historical_var, normal_es, normal_var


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
