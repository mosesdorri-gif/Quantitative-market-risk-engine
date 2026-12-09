from functools import partial

from riskengine import backtest, report


def test_report_runs_end_to_end(synthetic_prices, tmp_path, monkeypatch):
    monkeypatch.setattr(report, "load_prices", lambda refresh=False: synthetic_prices)
    monkeypatch.setattr(report.backtest, "rolling_forecasts", partial(backtest.rolling_forecasts, n_simulations=1_000))
    results = report.run(output=tmp_path)
    assert (tmp_path / "summary.md").exists()
    assert set(results) == {"estimates", "backtest", "historical_stress", "hypothetical_stress", "reverse_stress", "garch_fit"}
    estimates = results["estimates"].dropna()
    assert (estimates["es"] >= estimates["var"]).all()
    assert (results["reverse_stress"]["scale"].diff().dropna() > 0).all()
