import numpy as np
import pandas as pd

TRADING_DAYS = 252


def align_weights(weights, columns):
    weights = pd.Series(weights, dtype=float)
    missing = set(columns) - set(weights.index)
    extra = set(weights.index) - set(columns)
    if missing or extra:
        raise ValueError(f"weights and assets do not match: missing={sorted(missing)}, extra={sorted(extra)}")
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError(f"weights must sum to 1, got {weights.sum():.6f}")
    return weights.reindex(columns)


def simple_returns(prices):
    return prices.pct_change().dropna(how="all")


def log_returns(prices):
    return np.log(prices / prices.shift(1)).dropna(how="all")


def portfolio_returns(asset_simple_returns, weights):
    w = align_weights(weights, asset_simple_returns.columns)
    return (asset_simple_returns @ w).rename("portfolio")


def annualized_mean(returns, periods=TRADING_DAYS):
    return returns.mean() * periods


def annualized_volatility(returns, periods=TRADING_DAYS):
    return returns.std() * np.sqrt(periods)


def portfolio_volatility(covariance, weights):
    w = align_weights(weights, covariance.columns)
    return float(np.sqrt(w @ covariance @ w))


def risk_contributions(covariance, weights):
    w = align_weights(weights, covariance.columns)
    sigma = np.sqrt(w @ covariance @ w)
    marginal = covariance @ w / sigma
    component = w * marginal
    return pd.DataFrame(
        {
            "weight": w,
            "marginal_vol": marginal,
            "component_vol": component,
            "pct_contribution": component / sigma,
        }
    )
