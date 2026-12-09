import numpy as np
import pandas as pd

from riskengine.numerics import newton_bisection
from riskengine.portfolio import align_weights

HISTORICAL_SCENARIOS = {
    "2015 China Devaluation": ("2015-08-17", "2015-08-25"),
    "2018 Volatility Spike": ("2018-01-26", "2018-02-08"),
    "2018 Q4 Selloff": ("2018-09-20", "2018-12-24"),
    "COVID Crash": ("2020-02-19", "2020-03-23"),
    "2022 Inflation and Rate Shock": ("2022-01-03", "2022-10-12"),
    "2025 Tariff Shock": ("2025-02-19", "2025-04-08"),
}

HYPOTHETICAL_SCENARIOS = {
    "Equity Crash": {"SPY": -0.20, "QQQ": -0.25, "TLT": 0.05, "GLD": 0.05, "XLE": -0.25},
    "Severe Equity Crash": {"SPY": -0.30, "QQQ": -0.40, "TLT": 0.10, "GLD": 0.10, "XLE": -0.40},
    "Interest Rate Shock": {"SPY": -0.08, "QQQ": -0.12, "TLT": -0.15, "GLD": -0.05, "XLE": 0.02},
    "Commodity Shock": {"SPY": -0.05, "QQQ": -0.05, "TLT": 0.02, "GLD": -0.10, "XLE": -0.20},
    "Inflation Shock": {"SPY": -0.10, "QQQ": -0.15, "TLT": -0.12, "GLD": 0.08, "XLE": 0.15},
    "Broad Market Selloff": {"SPY": -0.15, "QQQ": -0.20, "TLT": -0.05, "GLD": -0.05, "XLE": -0.20},
}


def max_drawdown(values):
    values = pd.Series(values, dtype=float)
    return float((values / values.cummax() - 1).min())


def historical_stress(prices, weights, portfolio_value, scenarios=HISTORICAL_SCENARIOS):
    w = align_weights(weights, prices.columns)
    rows, attribution = [], []
    for name, (start, end) in scenarios.items():
        window = prices.loc[start:end]
        if len(window) < 2:
            continue
        growth = window / window.iloc[0]
        asset_returns = growth.iloc[-1] - 1
        path = growth @ w
        asset_pnl = asset_returns * w * portfolio_value
        rows.append(
            {
                "scenario": name,
                "start": window.index[0].date(),
                "end": window.index[-1].date(),
                "portfolio_return": float(asset_returns @ w),
                "pnl": float(asset_pnl.sum()),
                "max_drawdown": max_drawdown(path),
            }
        )
        attribution.append(asset_pnl.rename(name))
    return pd.DataFrame(rows).set_index("scenario"), pd.DataFrame(attribution)


def hypothetical_stress(weights, portfolio_value, scenarios=HYPOTHETICAL_SCENARIOS):
    shocks = pd.DataFrame(scenarios).T
    w = align_weights(weights, shocks.columns)
    attribution = shocks * w * portfolio_value
    results = pd.DataFrame(
        {"portfolio_return": shocks @ w, "pnl": attribution.sum(axis=1)}
    )
    return results, attribution


def covariance_stress_direction(covariance, weights):
    w = align_weights(weights, covariance.columns)
    direction = -(covariance @ w)
    return direction / np.sqrt(w @ covariance @ w)


def mahalanobis_distance(shock, covariance):
    x = shock.reindex(covariance.columns).to_numpy()
    return float(np.sqrt(x @ np.linalg.solve(covariance.to_numpy(), x)))


def reverse_stress(weights, direction, target_loss, covariance=None, k_max=1_000.0):
    direction = pd.Series(direction, dtype=float)
    w = align_weights(weights, direction.index).to_numpy()
    d = direction.to_numpy()

    def excess_loss(k):
        return float(w @ np.expm1(k * d)) + target_loss

    def slope(k):
        return float(w @ (d * np.exp(k * d)))

    hi = 1.0
    while excess_loss(hi) > 0:
        hi *= 2
        if hi > k_max:
            raise ValueError("target loss is not reachable along this direction")
    result = newton_bisection(excess_loss, slope, 0.0, hi, x0=hi / 2)
    log_shock = pd.Series(result.root * d, index=direction.index)
    outcome = {
        "scale": result.root,
        "asset_returns": np.expm1(log_shock),
        "portfolio_return": float(w @ np.expm1(log_shock.to_numpy())),
        "iterations": result.iterations,
        "newton_steps": result.newton_steps,
        "bisection_steps": result.bisection_steps,
    }
    if covariance is not None:
        outcome["mahalanobis_distance"] = mahalanobis_distance(log_shock, covariance)
    return outcome
