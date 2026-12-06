import numpy as np
import pandas as pd
import pytest

from riskengine.config import DEFAULT_WEIGHTS
from riskengine.portfolio import align_weights, portfolio_returns, risk_contributions, simple_returns


def test_weights_follow_ticker_names_not_column_order(synthetic_prices):
    returns = simple_returns(synthetic_prices)
    assert list(returns.columns) == ["GLD", "QQQ", "SPY", "TLT", "XLE"]
    expected = sum(returns[t] * w for t, w in DEFAULT_WEIGHTS.items())
    pd.testing.assert_series_equal(
        portfolio_returns(returns, DEFAULT_WEIGHTS), expected.rename("portfolio")
    )


def test_align_weights_rejects_mismatch():
    with pytest.raises(ValueError):
        align_weights({"SPY": 1.0}, ["SPY", "QQQ"])
    with pytest.raises(ValueError):
        align_weights({"SPY": 0.5, "QQQ": 0.4}, ["SPY", "QQQ"])


def test_risk_contributions_sum_to_volatility(synthetic_prices):
    cov = simple_returns(synthetic_prices).cov()
    rc = risk_contributions(cov, DEFAULT_WEIGHTS)
    w = align_weights(DEFAULT_WEIGHTS, cov.columns)
    assert np.isclose(rc["component_vol"].sum(), np.sqrt(w @ cov @ w))
    assert np.isclose(rc["pct_contribution"].sum(), 1.0)
