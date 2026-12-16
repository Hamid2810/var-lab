import pandas as pd
import pytest

from src.returns import log_returns


def test_matches_hand_calculation():
    result = log_returns(pd.Series([100, 110, 99]))

    assert len(result) == 2
    assert result.iloc[0] == pytest.approx(0.09531, abs=1e-5)
    assert result.iloc[1] == pytest.approx(-0.10536, abs=1e-5)
