import numpy as np

from riskengine.portfolio import align_weights
from riskengine.var import _alpha


def simulate_portfolio_returns(asset_log_returns, weights, n_simulations=100_000, horizon_days=1, rng=None):
    rng = np.random.default_rng(rng)
    w = align_weights(weights, asset_log_returns.columns).to_numpy()
    mean = asset_log_returns.mean().to_numpy() * horizon_days
    cov = asset_log_returns.cov().to_numpy() * horizon_days
    simulated_log = rng.multivariate_normal(mean, cov, size=n_simulations)
    return np.expm1(simulated_log) @ w


def var_es_from_simulations(simulated_returns, confidence=0.99):
    threshold = np.quantile(simulated_returns, _alpha(confidence))
    var = -threshold
    es = -simulated_returns[simulated_returns <= threshold].mean()
    return float(var), float(es)


def monte_carlo_var_es(asset_log_returns, weights, confidence=0.99, n_simulations=100_000, horizon_days=1, rng=None):
    simulated = simulate_portfolio_returns(asset_log_returns, weights, n_simulations, horizon_days, rng)
    return var_es_from_simulations(simulated, confidence)
