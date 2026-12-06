import numpy as np
import pandas as pd
import pytest

from riskengine import stress
from riskengine.config import DEFAULT_WEIGHTS
from riskengine.numerics import bisection, newton_bisection
from riskengine.portfolio import log_returns


def test_newton_matches_bisection_and_converges_faster():
    f = lambda x: x**3 - 2 * x - 5
    fp = lambda x: 3 * x**2 - 2
    newton = newton_bisection(f, fp, 2.0, 3.0)
    bisect = bisection(f, 2.0, 3.0)
    assert newton.converged and bisect.converged
    assert np.isclose(newton.root, 2.0945514815423265, atol=1e-10)
    assert np.isclose(bisect.root, newton.root, atol=1e-10)
    assert newton.iterations < bisect.iterations


def test_newton_falls_back_to_bisection_when_step_leaves_bracket():
    result = newton_bisection(np.arctan, lambda x: 1 / (1 + x**2), -5.0, 20.0, x0=15.0)
    assert result.converged
    assert abs(result.root) < 1e-10
    assert result.bisection_steps > 0


def test_bracket_must_change_sign():
    with pytest.raises(ValueError):
        newton_bisection(lambda x: x**2 + 1, lambda x: 2 * x, -1.0, 1.0)


def test_historical_stress_return_matches_attribution(synthetic_prices):
    scenarios = {"window": ("2019-03-01", "2019-06-28")}
    results, attribution = stress.historical_stress(synthetic_prices, DEFAULT_WEIGHTS, 100_000, scenarios)
    row = results.loc["window"]
    assert np.isclose(row["pnl"], attribution.loc["window"].sum())
    assert np.isclose(row["pnl"], row["portfolio_return"] * 100_000)
    assert row["max_drawdown"] <= min(0.0, row["portfolio_return"]) + 1e-12


def test_hypothetical_stress_uses_ticker_names():
    results, _ = stress.hypothetical_stress(DEFAULT_WEIGHTS, 100_000)
    expected = 0.30 * -0.30 + 0.20 * -0.40 + 0.20 * 0.10 + 0.15 * 0.10 + 0.15 * -0.40
    assert np.isclose(results.loc["Severe Equity Crash", "portfolio_return"], expected)


@pytest.mark.parametrize("target", [0.05, 0.20, 0.40])
def test_reverse_stress_hits_target_loss(synthetic_prices, target):
    cov = log_returns(synthetic_prices).cov()
    direction = stress.covariance_stress_direction(cov, DEFAULT_WEIGHTS)
    outcome = stress.reverse_stress(DEFAULT_WEIGHTS, direction, target, cov)
    assert np.isclose(outcome["portfolio_return"], -target, atol=1e-9)
    assert np.isclose(outcome["mahalanobis_distance"], outcome["scale"], rtol=1e-9)


def test_reverse_stress_unreachable_target_raises():
    direction = pd.Series({"SPY": -0.1, "QQQ": 0.0, "TLT": 0.0, "GLD": 0.0, "XLE": 0.0})
    with pytest.raises(ValueError):
        stress.reverse_stress(DEFAULT_WEIGHTS, direction, 0.5)
