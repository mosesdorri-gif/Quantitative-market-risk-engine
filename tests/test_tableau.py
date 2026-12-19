from functools import partial
from pathlib import Path

import pandas as pd

from riskengine import backtest, tableau


def test_tableau_export_writes_consistent_extracts(synthetic_prices, tmp_path, monkeypatch):
    monkeypatch.setattr(tableau, "load_prices", lambda: synthetic_prices)
    monkeypatch.setattr(tableau, "ML_RESULTS", Path(tmp_path / "missing"))
    monkeypatch.setattr(tableau.backtest, "rolling_forecasts", partial(backtest.rolling_forecasts, n_simulations=1_000))
    files = tableau.export(tmp_path / "out")
    assert {"daily_risk.csv", "backtest_summary.csv", "portfolio_nav.csv", "stress_tests.csv", "correlations.csv"} <= set(files)
    daily = pd.read_csv(tmp_path / "out" / "daily_risk.csv")
    summary = pd.read_csv(tmp_path / "out" / "backtest_summary.csv")
    counted = daily.groupby(["Method", "Confidence"])["Breach"].sum().rename("Breaches").reset_index()
    merged = summary.merge(counted, on=["Method", "Confidence"], suffixes=("", "_daily"))
    assert len(merged) == len(summary) == 24
    assert (merged["Breaches"] == merged["Breaches_daily"]).all()
    assert set(daily["Traffic Light"].dropna()) <= {"Green", "Yellow", "Red"}
    assert daily.loc[daily["Confidence"] != 0.99, "Traffic Light"].isna().all()
