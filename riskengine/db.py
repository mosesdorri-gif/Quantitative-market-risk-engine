import argparse
import os
from pathlib import Path
from importlib.resources import files

import numpy as np
import pandas as pd

from riskengine import backtest, stress
from riskengine.config import DEFAULT_WEIGHTS, PORTFOLIO_VALUE, ROLLING_WINDOW
from riskengine.data import load_prices
from riskengine.portfolio import align_weights, log_returns, simple_returns

DEFAULT_URL = "postgresql+psycopg://risk:risk@localhost:5432/riskengine"

ASSETS = {
    "SPY": ("SPDR S&P 500 ETF", "US equities"),
    "QQQ": ("Invesco QQQ Trust", "US equities"),
    "TLT": ("iShares 20+ Year Treasury Bond ETF", "Government bonds"),
    "GLD": ("SPDR Gold Shares", "Commodities"),
    "XLE": ("Energy Select Sector SPDR Fund", "US equities"),
}

METHODS = {
    "historical": ("nonparametric", "Empirical quantile of the last 250 days"),
    "normal": ("parametric", "Normal distribution with rolling mean and volatility"),
    "student_t": ("parametric", "Student-t fitted by maximum likelihood"),
    "cornish_fisher": ("parametric", "Normal quantile adjusted for skew and kurtosis"),
    "ewma": ("volatility", "RiskMetrics EWMA volatility, lambda 0.94"),
    "filtered_historical": ("volatility", "Historical quantile of EWMA-standardized returns"),
    "monte_carlo": ("simulation", "Multivariate normal simulation of asset returns"),
    "garch": ("volatility", "GARCH(1,1) fitted by maximum likelihood"),
}

ML_RESULTS = "results/ml/forecasts_tableau.csv"
ML_MODELS = ("lstm", "lstm_hybrid", "patchtst", "patchtst_hybrid")
ML_CONFIDENCE_COLUMNS = {0.95: "95", 0.975: "97_5", 0.99: "99"}

TABLES = (
    "fact_stress_results",
    "fact_risk_forecasts",
    "fact_portfolio_returns",
    "fact_returns",
    "fact_prices",
    "dim_scenario",
    "dim_method",
    "dim_date",
    "dim_asset",
    "run_metadata",
)


def get_engine(url=None):
    from sqlalchemy import create_engine

    return create_engine(url or os.environ.get("DATABASE_URL", DEFAULT_URL))


def _sql(name):
    return files("riskengine").joinpath("sql", name).read_text()


def create_schema(engine):
    with engine.begin() as conn:
        conn.exec_driver_sql(_sql("schema.sql"))
        conn.exec_driver_sql(_sql("views.sql"))


def ml_forecast_rows(ml_forecasts):
    rows = []
    frame = ml_forecasts[ml_forecasts["model"].isin(ML_MODELS)]
    for (model, var_method), group in frame.groupby(["model", "var_method"]):
        name = model if var_method == "normal" else f"{model}_{var_method}"
        for confidence, tag in ML_CONFIDENCE_COLUMNS.items():
            rows.append(
                pd.DataFrame(
                    {
                        "date_key": pd.to_datetime(group["date"]).dt.date,
                        "method": name,
                        "confidence": confidence,
                        "var": group[f"var_{tag}"].to_numpy(),
                        "es": group[f"es_{tag}"].to_numpy(),
                    }
                )
            )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def build_tables(prices, weights=DEFAULT_WEIGHTS, portfolio_value=PORTFOLIO_VALUE, window=ROLLING_WINDOW, ml_forecasts=None, **forecast_kwargs):
    w = align_weights(weights, prices.columns)
    asset_ids = {ticker: i + 1 for i, ticker in enumerate(prices.columns)}
    ml_rows = ml_forecast_rows(ml_forecasts) if ml_forecasts is not None else pd.DataFrame()
    methods = dict(METHODS)
    for name in (ml_rows["method"].unique() if len(ml_rows) else []):
        architecture = "LSTM" if name.startswith("lstm") else "PatchTST (Hugging Face transformers)"
        detail = " on top of EWMA" if "hybrid" in name else ""
        quantile = ", empirical residual quantiles" if name.endswith("filtered") else ", normal quantiles"
        methods[name] = ("machine_learning", f"{architecture} volatility forecast{detail}{quantile}")
    method_ids = {name: i + 1 for i, name in enumerate(methods)}

    dim_asset = pd.DataFrame(
        {
            "asset_id": list(asset_ids.values()),
            "ticker": list(asset_ids),
            "name": [ASSETS.get(t, (t, "Other"))[0] for t in asset_ids],
            "asset_class": [ASSETS.get(t, (t, "Other"))[1] for t in asset_ids],
            "weight": [w[t] for t in asset_ids],
        }
    )

    dates = prices.index
    dim_date = pd.DataFrame(
        {
            "date_key": dates.date,
            "year": dates.year,
            "quarter": dates.quarter,
            "month": dates.month,
            "month_name": dates.strftime("%B"),
            "year_month": dates.strftime("%Y-%m"),
            "day_of_week": dates.dayofweek,
            "is_month_end": pd.Series(dates.to_period("M"), index=dates).ne(
                pd.Series(dates.to_period("M"), index=dates).shift(-1)
            ).to_numpy(),
        }
    )

    dim_method = pd.DataFrame(
        {
            "method_id": list(method_ids.values()),
            "method_name": list(method_ids),
            "family": [methods[m][0] for m in method_ids],
            "description": [methods[m][1] for m in method_ids],
        }
    )

    fact_prices = (
        prices.rename(columns=asset_ids)
        .rename_axis(columns="asset_id")
        .stack()
        .rename("adj_close")
        .reset_index()
        .rename(columns={prices.index.name or "index": "date_key"})
    )
    fact_prices["date_key"] = pd.to_datetime(fact_prices["date_key"]).dt.date

    simple = simple_returns(prices)
    logs = log_returns(prices)
    fact_returns = pd.DataFrame(
        {
            "simple_return": simple.rename(columns=asset_ids).stack(),
            "log_return": logs.rename(columns=asset_ids).stack(),
        }
    ).rename_axis(["date_key", "asset_id"]).reset_index()
    fact_returns["date_key"] = pd.to_datetime(fact_returns["date_key"]).dt.date

    portfolio = simple @ w
    fact_portfolio_returns = pd.DataFrame({"date_key": portfolio.index.date, "portfolio_return": portfolio.to_numpy()})

    realized, forecasts = backtest.rolling_forecasts(simple, w, window=window, **forecast_kwargs)
    long = forecasts.stack(["method", "confidence"], future_stack=True).reset_index()
    long = long.rename(columns={long.columns[0]: "date_key"})
    fact_risk_forecasts = pd.DataFrame(
        {
            "date_key": pd.to_datetime(long["date_key"]).dt.date,
            "method_id": long["method"].map(method_ids),
            "confidence": long["confidence"],
            "var": long["var"],
            "es": long["es"],
        }
    )
    if len(ml_rows):
        ml_rows = ml_rows.assign(method_id=ml_rows["method"].map(method_ids)).drop(columns="method")
        fact_risk_forecasts = pd.concat([fact_risk_forecasts, ml_rows[fact_risk_forecasts.columns]], ignore_index=True)

    historical, historical_pnl = stress.historical_stress(prices, w, portfolio_value)
    hypothetical, hypothetical_pnl = stress.hypothetical_stress(w, portfolio_value)
    scenarios = pd.concat(
        [
            historical[["start", "end"]].assign(scenario_type="historical"),
            pd.DataFrame(index=hypothetical.index, data={"start": None, "end": None, "scenario_type": "hypothetical"}),
        ]
    )
    dim_scenario = pd.DataFrame(
        {
            "scenario_id": np.arange(1, len(scenarios) + 1),
            "scenario_name": scenarios.index,
            "scenario_type": scenarios["scenario_type"].to_numpy(),
            "start_date": scenarios["start"].to_numpy(),
            "end_date": scenarios["end"].to_numpy(),
        }
    )
    scenario_ids = dict(zip(dim_scenario["scenario_name"], dim_scenario["scenario_id"]))
    pnl = pd.concat([historical_pnl, hypothetical_pnl[historical_pnl.columns if len(historical_pnl) else hypothetical_pnl.columns]])
    exposure = w * portfolio_value
    fact_stress_results = (
        pnl.rename_axis(index="scenario", columns="ticker").stack().rename("pnl").reset_index()
    )
    fact_stress_results["asset_return"] = fact_stress_results["pnl"] / fact_stress_results["ticker"].map(exposure)
    fact_stress_results = pd.DataFrame(
        {
            "scenario_id": fact_stress_results["scenario"].map(scenario_ids),
            "asset_id": fact_stress_results["ticker"].map(asset_ids),
            "asset_return": fact_stress_results["asset_return"],
            "pnl": fact_stress_results["pnl"],
        }
    )

    run_metadata = pd.DataFrame(
        {
            "data_start": [dates[0].date()],
            "data_end": [dates[-1].date()],
            "portfolio_value": [portfolio_value],
            "rolling_window": [window],
        }
    )

    return {
        "dim_asset": dim_asset,
        "dim_date": dim_date,
        "dim_method": dim_method,
        "dim_scenario": dim_scenario,
        "fact_prices": fact_prices,
        "fact_returns": fact_returns,
        "fact_portfolio_returns": fact_portfolio_returns,
        "fact_risk_forecasts": fact_risk_forecasts,
        "fact_stress_results": fact_stress_results,
        "run_metadata": run_metadata,
    }


LOAD_ORDER = (
    "dim_asset",
    "dim_date",
    "dim_method",
    "dim_scenario",
    "fact_prices",
    "fact_returns",
    "fact_portfolio_returns",
    "fact_risk_forecasts",
    "fact_stress_results",
    "run_metadata",
)


def load(engine, tables):
    create_schema(engine)
    with engine.begin() as conn:
        conn.exec_driver_sql("TRUNCATE " + ", ".join(f"risk.{t}" for t in TABLES) + " RESTART IDENTITY")
        for name in LOAD_ORDER:
            tables[name].to_sql(name, conn, schema="risk", if_exists="append", index=False, chunksize=5_000, method="multi")


def query(engine, sql, **params):
    from sqlalchemy import text

    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn, params=params)


def main():
    parser = argparse.ArgumentParser(description="Load the risk engine into PostgreSQL")
    parser.add_argument("command", choices=["init", "load"], help="init creates the schema and views, load also fills them")
    parser.add_argument("--url", default=None, help="SQLAlchemy URL, defaults to DATABASE_URL or the docker-compose database")
    parser.add_argument("--refresh", action="store_true", help="download fresh prices before loading")
    args = parser.parse_args()
    engine = get_engine(args.url)
    if args.command == "init":
        create_schema(engine)
        print("Schema and views created")
        return
    ml_path = Path(ML_RESULTS)
    ml_forecasts = pd.read_csv(ml_path) if ml_path.exists() else None
    tables = build_tables(load_prices(refresh=args.refresh), ml_forecasts=ml_forecasts)
    load(engine, tables)
    for name in LOAD_ORDER:
        print(f"{name:<24}{len(tables[name]):>8,} rows")


if __name__ == "__main__":
    main()
