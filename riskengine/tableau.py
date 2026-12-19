import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from riskengine import backtest, stress
from riskengine.config import DEFAULT_WEIGHTS, PORTFOLIO_VALUE
from riskengine.data import load_prices
from riskengine.db import METHODS
from riskengine.portfolio import align_weights, simple_returns

ML_RESULTS = Path("results/ml")
ML_LABELS = {
    "lstm": "LSTM",
    "lstm_hybrid": "LSTM hybrid",
    "patchtst": "PatchTST",
    "patchtst_hybrid": "PatchTST hybrid",
    "garch": "GARCH(1,1)",
    "ewma": "EWMA",
    "rolling_normal": "Rolling 250-day",
}
METHOD_LABELS = {
    "historical": "Historical",
    "normal": "Normal",
    "student_t": "Student-t",
    "cornish_fisher": "Cornish-Fisher",
    "ewma": "EWMA",
    "filtered_historical": "Filtered historical",
    "monte_carlo": "Monte Carlo",
    "garch": "GARCH(1,1)",
}


def _title(column):
    return column.replace("_", " ").title().replace("Es Z2", "ES Z2")


def traffic_light(count):
    if count <= 4:
        return "Green"
    if count <= 9:
        return "Yellow"
    return "Red"


def daily_risk(realized, forecasts, portfolio_value):
    frames = []
    for method, confidence in forecasts.columns.droplevel("measure").unique():
        var = forecasts[(method, confidence, "var")]
        es = forecasts[(method, confidence, "es")]
        breach = (-realized > var).astype(int)
        rolling = breach.rolling(250).sum()
        frames.append(
            pd.DataFrame(
                {
                    "Date": realized.index,
                    "Method": METHOD_LABELS.get(method, method),
                    "Method Family": METHODS[method][0].replace("_", " ").title() if method in METHODS else "Machine Learning",
                    "Confidence": confidence,
                    "Confidence Label": f"{confidence:.1%}",
                    "Portfolio Return": realized.to_numpy(),
                    "Loss USD": -realized.to_numpy() * portfolio_value,
                    "VaR": var.to_numpy(),
                    "ES": es.to_numpy(),
                    "VaR USD": var.to_numpy() * portfolio_value,
                    "ES USD": es.to_numpy() * portfolio_value,
                    "Breach": breach.to_numpy(),
                    "Breaches Last 250": rolling.to_numpy(),
                    "Traffic Light": [
                        traffic_light(c) if confidence == 0.99 and np.isfinite(c) else None for c in rolling.to_numpy()
                    ],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def backtest_summary(summary):
    table = summary.copy()
    table["method"] = table["method"].map(lambda m: METHOD_LABELS.get(m, m))
    table["passes_kupiec"] = table["kupiec_p"] >= 0.05
    table["passes_conditional_coverage"] = table["conditional_coverage_p"] >= 0.05
    table["traffic_light"] = table["traffic_light"].str.title()
    return table.rename(columns=_title)


def portfolio_nav(realized_full, portfolio_value):
    nav = (1 + realized_full).cumprod() * portfolio_value
    return pd.DataFrame(
        {
            "Date": realized_full.index,
            "Portfolio Return": realized_full.to_numpy(),
            "Portfolio Value": nav.to_numpy(),
            "Running Peak": nav.cummax().to_numpy(),
            "Drawdown": (nav / nav.cummax() - 1).to_numpy(),
            "Rolling 63d Vol": (realized_full.rolling(63).std() * np.sqrt(252)).to_numpy(),
        }
    )


def stress_table(prices, weights, portfolio_value):
    historical, historical_pnl = stress.historical_stress(prices, weights, portfolio_value)
    hypothetical, hypothetical_pnl = stress.hypothetical_stress(weights, portfolio_value)
    rows = []
    for kind, results, pnl in (("Historical", historical, historical_pnl), ("Hypothetical", hypothetical, hypothetical_pnl)):
        for scenario, asset_pnl in pnl.iterrows():
            for ticker, value in asset_pnl.items():
                rows.append(
                    {
                        "Scenario": scenario,
                        "Scenario Type": kind,
                        "Ticker": ticker,
                        "Asset PnL": value,
                        "Portfolio Return": results.loc[scenario, "portfolio_return"],
                        "Max Drawdown": results.loc[scenario, "max_drawdown"] if "max_drawdown" in results else None,
                    }
                )
    return pd.DataFrame(rows)


def correlations(prices):
    corr = simple_returns(prices).corr()
    return corr.rename_axis(index="Ticker 1", columns="Ticker 2").stack().rename("Correlation").reset_index()


def ml_tables(results_dir=ML_RESULTS):
    forecasts = pd.read_csv(results_dir / "forecasts_tableau.csv", parse_dates=["date"])
    vol = forecasts.query("var_method == 'normal'")[["date", "model", "realized_return", "forecast_vol_annual", "realized_abs_return", "prob_up"]]
    vol = vol.assign(model=vol["model"].map(ML_LABELS), realized_abs_return=vol["realized_abs_return"] * np.sqrt(252))
    vol.columns = ["Date", "Model", "Realized Return", "Forecast Vol Annual", "Realized Move Annualized", "Prob Up"]
    scores = pd.read_csv(results_dir / "forecast_metrics.csv").assign(model=lambda d: d["model"].map(ML_LABELS))
    scores.columns = ["Model", "QLIKE", "MSE", "MZ Intercept", "MZ Slope", "MZ R2", "DM vs GARCH", "DM p vs GARCH"]
    var_bt = pd.read_csv(results_dir / "var_backtest.csv")
    var_bt["Model"] = var_bt["method"].str.replace("_filtered", "").map(ML_LABELS)
    var_bt["Quantiles"] = np.where(var_bt["method"].str.endswith("_filtered"), "Filtered", "Normal")
    var_bt["traffic_light"] = var_bt["traffic_light"].str.title()
    var_bt = var_bt.drop(columns="method").rename(columns=lambda c: c if c[0].isupper() else _title(c))
    return vol, scores, var_bt


def export(output="tableau", weights=DEFAULT_WEIGHTS, portfolio_value=PORTFOLIO_VALUE, n_simulations=10_000):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    prices = load_prices()
    returns = simple_returns(prices)
    w = align_weights(weights, prices.columns)
    realized, forecasts = backtest.rolling_forecasts(returns, w, n_simulations=n_simulations)
    files = {
        "daily_risk.csv": daily_risk(realized, forecasts, portfolio_value),
        "backtest_summary.csv": backtest_summary(backtest.summarize(realized, forecasts)),
        "portfolio_nav.csv": portfolio_nav(returns @ w, portfolio_value),
        "stress_tests.csv": stress_table(prices, w, portfolio_value),
        "correlations.csv": correlations(prices),
    }
    if (ML_RESULTS / "forecasts_tableau.csv").exists():
        vol, scores, var_bt = ml_tables()
        files.update({"ml_vol_forecasts.csv": vol, "ml_model_scores.csv": scores, "ml_var_backtest.csv": var_bt})
    for name, frame in files.items():
        frame.to_csv(output / name, index=False, float_format="%.6g")
        print(f"{name:<24}{len(frame):>9,} rows")
    return files


def main():
    parser = argparse.ArgumentParser(description="Write Tableau-ready CSV extracts")
    parser.add_argument("--output", default="tableau")
    args = parser.parse_args()
    export(args.output)


if __name__ == "__main__":
    main()
