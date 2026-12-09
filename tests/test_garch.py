import numpy as np
import pytest
from scipy.optimize import minimize

from riskengine import garch

TRUE = {"mu": 0.0004, "omega": 2e-6, "alpha": 0.08, "beta": 0.90}


@pytest.fixture(scope="module")
def simulated():
    return garch.simulate_garch(4000, **TRUE, rng=1)


@pytest.fixture(scope="module")
def fit(simulated):
    return garch.fit_garch(simulated)


def test_newton_mle_recovers_true_parameters(fit):
    assert fit.converged
    for name, value in TRUE.items():
        assert abs(fit.params()[name] - value) < 3 * fit.std_errors[name]


def test_newton_mle_matches_independent_optimizer(simulated, fit):
    r = simulated * garch.SCALE
    result = minimize(
        lambda theta: -garch.log_likelihood(theta, r),
        [r.mean(), 0.05 * r.var(), 0.05, 0.90],
        method="Nelder-Mead",
        options={"maxiter": 20_000, "xatol": 1e-10, "fatol": 1e-10},
    )
    scipy_ll = -result.fun - len(r) * np.log(garch.SCALE)
    assert fit.log_likelihood >= scipy_ll - 1e-6


def test_numerical_derivatives_on_quadratic():
    f = lambda x: -(x[0] - 1) ** 2 - 3 * (x[1] + 2) ** 2 + x[0] * x[1]
    x = np.array([0.5, 0.3])
    assert np.allclose(garch.numerical_gradient(f, x), [-2 * (0.5 - 1) + 0.3, -6 * (0.3 + 2) + 0.5], atol=1e-6)
    assert np.allclose(garch.numerical_hessian(f, x), [[-2, 1], [1, -6]], atol=1e-4)


def test_variance_forecast_reverts_to_long_run(fit):
    path = garch.forecast_variance(fit, 2000)
    assert np.isclose(path[-1], fit.long_run_variance, rtol=1e-6)
    assert np.isclose(path[0], fit.omega + fit.alpha * fit.last_residual**2 + fit.beta * fit.last_variance)


def test_conditional_variance_matches_loop():
    e = np.random.default_rng(4).normal(0, 1, 50)
    fast = garch.conditional_variance(e, 0.1, 0.1, 0.8)
    slow = [np.mean(e**2)]
    for t in range(1, 50):
        slow.append(0.1 + 0.1 * e[t - 1] ** 2 + 0.8 * slow[-1])
    assert np.allclose(fast, slow)


def test_garch_es_exceeds_var(fit):
    assert garch.garch_es(fit, 0.99) > garch.garch_var(fit, 0.99) > 0
    assert garch.garch_var(fit, 0.99, horizon=10) > garch.garch_var(fit, 0.99)


def test_infeasible_parameters_have_no_likelihood():
    assert garch.log_likelihood(np.array([0, 1, 0.5, 0.6]), np.zeros(10)) == -np.inf
