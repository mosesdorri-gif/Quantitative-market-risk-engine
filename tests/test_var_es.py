import numpy as np
import pytest
from scipy import stats

from riskengine import es, var
from riskengine.montecarlo import monte_carlo_var_es


@pytest.fixture
def normal_sample():
    return np.random.default_rng(1).normal(0.0005, 0.01, 200_000)


def test_normal_var_es_closed_form():
    assert np.isclose(var.normal_var_from_moments(0.0, 1.0, 0.99), 2.326347874, atol=1e-8)
    assert np.isclose(es.normal_es_from_moments(0.0, 1.0, 0.99), 2.665214220, atol=1e-8)
    assert np.isclose(es.normal_es_from_moments(0.0, 1.0, 0.975), 2.337802092, atol=1e-8)


@pytest.mark.parametrize("confidence", [0.95, 0.975, 0.99])
def test_estimators_agree_on_normal_data(normal_sample, confidence):
    v = var.normal_var(normal_sample, confidence)
    e = es.normal_es(normal_sample, confidence)
    assert np.isclose(var.historical_var(normal_sample, confidence), v, rtol=0.02)
    assert np.isclose(es.historical_es(normal_sample, confidence), e, rtol=0.02)
    assert np.isclose(var.cornish_fisher_var(normal_sample, confidence), v, rtol=0.02)
    assert np.isclose(es.cornish_fisher_es(normal_sample, confidence), e, rtol=0.02)
    assert e > v


def test_student_t_es_matches_numerical_integral():
    dof, loc, scale, c = 4.0, 0.001, 0.008, 0.99
    alpha = 1 - c
    levels = np.linspace(1e-7, alpha, 200_001)
    numeric = -(loc + scale * np.trapezoid(stats.t.ppf(levels, dof), levels) / alpha)
    assert np.isclose(es.student_t_es_from_params(dof, loc, scale, c), numeric, rtol=1e-3)


def test_student_t_var_matches_scipy():
    assert np.isclose(
        var.student_t_var_from_params(5.0, 0.0, 0.01, 0.99), -0.01 * stats.t.ppf(0.01, 5.0)
    )


def test_ewma_volatility_is_causal():
    r = np.random.default_rng(2).normal(0, 0.01, 100)
    sigma = var.ewma_volatility(r).to_numpy()
    r_changed = r.copy()
    r_changed[60] = 0.5
    sigma_changed = var.ewma_volatility(r_changed).to_numpy()
    assert np.allclose(sigma[:61], sigma_changed[:61])
    assert sigma_changed[61] > sigma[61]


def test_horizon_and_dollar_scaling():
    assert np.isclose(var.scale_to_horizon(0.02, 10), 0.02 * np.sqrt(10))
    assert var.to_dollars(0.02, 100_000) == 2_000


def test_monte_carlo_is_reproducible(synthetic_prices):
    log_r = np.log(synthetic_prices / synthetic_prices.shift(1)).dropna()
    weights = {"SPY": 0.3, "QQQ": 0.2, "TLT": 0.2, "GLD": 0.15, "XLE": 0.15}
    first = monte_carlo_var_es(log_r, weights, 0.99, n_simulations=20_000, rng=7)
    second = monte_carlo_var_es(log_r, weights, 0.99, n_simulations=20_000, rng=7)
    assert first == second
    assert first[1] > first[0] > 0
