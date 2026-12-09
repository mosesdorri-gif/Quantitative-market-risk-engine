import os

import numpy as np
import pandas as pd
import pytest

from riskengine import backtest, db, stress
from riskengine.config import DEFAULT_WEIGHTS, PORTFOLIO_VALUE
from riskengine.portfolio import simple_returns

pytestmark = pytest.mark.skipif("DATABASE_URL" not in os.environ, reason="DATABASE_URL is not set")


@pytest.fixture(scope="module")
def prices():
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2019-06-03", "2022-12-30")
    vols = np.array([0.009, 0.014, 0.011, 0.009, 0.018])
    corr = np.full((5, 5), 0.3) + 0.7 * np.eye(5)
    shocks = rng.multivariate_normal(np.full(5, 2e-4), corr * np.outer(vols, vols), size=len(dates))
    shocks *= np.sqrt(rng.standard_t(4, size=(len(dates), 1)) ** 2 / 2 + 0.2)
    levels = 100 * np.exp(np.cumsum(shocks, axis=0))
    frame = pd.DataFrame(levels, index=dates, columns=["GLD", "QQQ", "SPY", "TLT", "XLE"])
    frame.index.name = "Date"
    return frame


@pytest.fixture(scope="module")
def engine(prices):
    engine = db.get_engine()
    tables = db.build_tables(prices, n_simulations=2_000)
    db.load(engine, tables)
    return engine


@pytest.fixture(scope="module")
def python_backtest(prices):
    realized, forecasts = backtest.rolling_forecasts(simple_returns(prices), DEFAULT_WEIGHTS, n_simulations=2_000)
    return realized, forecasts, backtest.summarize(realized, forecasts)


def test_row_counts(engine, prices):
    counts = db.query(
        engine,
        "SELECT (SELECT count(*) FROM risk.fact_prices) AS prices, (SELECT count(*) FROM risk.fact_portfolio_returns) AS returns",
    ).iloc[0]
    assert counts["prices"] == prices.size
    assert counts["returns"] == len(prices) - 1


def test_sql_backtest_matches_python(engine, python_backtest):
    _, _, summary = python_backtest
    sql = db.query(engine, "SELECT * FROM risk.v_backtest_summary")
    sql["confidence"] = sql["confidence"].astype(float)
    merged = summary.merge(sql, left_on=["method", "confidence"], right_on=["method_name", "confidence"], suffixes=("", "_sql"))
    assert len(merged) == len(summary) == len(db.METHODS) * 3
    assert (merged["breaches"] == merged["breaches_sql"]).all()
    for column in ("kupiec_p", "independence_p", "conditional_coverage_p", "es_z2"):
        assert np.allclose(merged[column], merged[f"{column}_sql"], atol=1e-9), column


def test_sql_traffic_light_matches_python(engine, python_backtest):
    realized, forecasts, _ = python_backtest
    sql = db.query(
        engine,
        "SELECT DISTINCT ON (method_name) method_name, traffic_light, breaches_last_250 FROM risk.v_rolling_breaches "
        "WHERE confidence = 0.99 ORDER BY method_name, date_key DESC",
    ).set_index("method_name")
    for method in db.METHODS:
        flags = backtest.breaches(realized, forecasts[(method, 0.99, "var")])
        zone, count = backtest.traffic_light(flags, 0.99)
        assert sql.loc[method, "breaches_last_250"] == count
        assert sql.loc[method, "traffic_light"] == zone


def test_sql_percentile_var_matches_numpy(engine, prices):
    portfolio = simple_returns(prices) @ DEFAULT_WEIGHTS.reindex(prices.columns)
    sql = db.query(engine, "SELECT * FROM risk.v_historical_var_by_year").set_index("year")
    for year, group in portfolio.groupby(portfolio.index.year):
        assert np.isclose(sql.loc[year, "var_99"], -np.quantile(group, 0.01))
        assert np.isclose(sql.loc[year, "var_95"], -np.quantile(group, 0.05))


def test_sql_correlations_match_pandas(engine, prices):
    expected = simple_returns(prices).corr()
    sql = db.query(engine, "SELECT * FROM risk.v_asset_correlations").pivot(index="ticker_1", columns="ticker_2", values="correlation")
    assert np.allclose(sql.loc[expected.index, expected.columns], expected)


def test_sql_drawdown_matches_python(engine, prices):
    portfolio = simple_returns(prices) @ DEFAULT_WEIGHTS.reindex(prices.columns)
    expected = stress.max_drawdown((1 + portfolio).cumprod())
    sql = db.query(engine, "SELECT min(drawdown) AS mdd FROM risk.v_portfolio_nav").iloc[0, 0]
    assert np.isclose(sql, expected)


def test_sql_stress_matches_python(engine, prices):
    historical, _ = stress.historical_stress(prices, DEFAULT_WEIGHTS, PORTFOLIO_VALUE)
    hypothetical, _ = stress.hypothetical_stress(DEFAULT_WEIGHTS, PORTFOLIO_VALUE)
    expected = pd.concat([historical["portfolio_return"], hypothetical["portfolio_return"]])
    sql = db.query(engine, "SELECT scenario_name, portfolio_return FROM risk.v_stress_summary").set_index("scenario_name")["portfolio_return"]
    assert np.allclose(sql.loc[expected.index], expected)


def test_reload_is_idempotent(engine, prices):
    before = db.query(engine, "SELECT count(*) AS n FROM risk.fact_risk_forecasts").iloc[0, 0]
    db.load(engine, db.build_tables(prices.iloc[:400], n_simulations=500))
    db.load(engine, db.build_tables(prices, n_simulations=2_000))
    after = db.query(engine, "SELECT count(*) AS n FROM risk.fact_risk_forecasts").iloc[0, 0]
    assert before == after


def test_ml_forecasts_load_as_extra_methods(prices):
    dates = prices.index[-50:]
    rows = []
    for model in ("lstm", "patchtst_hybrid"):
        for var_method in ("normal", "filtered"):
            rows.append(pd.DataFrame({
                "date": dates, "model": model, "var_method": var_method,
                "var_95": 0.01, "es_95": 0.012, "var_97_5": 0.012, "es_97_5": 0.014, "var_99": 0.015, "es_99": 0.017,
            }))
    tables = db.build_tables(prices, ml_forecasts=pd.concat(rows), n_simulations=500)
    methods = set(tables["dim_method"]["method_name"])
    assert {"lstm", "lstm_filtered", "patchtst_hybrid", "patchtst_hybrid_filtered"} <= methods
    ml_ids = tables["dim_method"].query("family == 'machine_learning'")["method_id"]
    assert tables["fact_risk_forecasts"]["method_id"].isin(ml_ids).sum() == 4 * 3 * 50
