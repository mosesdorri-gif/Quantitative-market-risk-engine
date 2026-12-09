import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from riskengine import backtest, es, garch, stress, var
from riskengine.config import CONFIDENCE_LEVELS, DEFAULT_WEIGHTS, PORTFOLIO_VALUE
from riskengine.data import load_prices
from riskengine.montecarlo import monte_carlo_var_es
from riskengine.portfolio import log_returns, portfolio_returns, simple_returns


def point_estimates(asset_returns, weights, confidence_levels=CONFIDENCE_LEVELS, seed=42):
    r = portfolio_returns(asset_returns, weights)
    asset_log = np.log1p(asset_returns)
    garch_fit = garch.fit_garch(r.to_numpy())
    rows = []
    for c in confidence_levels:
        mc_var, mc_es = monte_carlo_var_es(asset_log, weights, c, rng=seed)
        estimates = {
            "historical": (var.historical_var(r, c), es.historical_es(r, c)),
            "normal": (var.normal_var(r, c), es.normal_es(r, c)),
            "student_t": (var.student_t_var(r, c), es.student_t_es(r, c)),
            "cornish_fisher": (var.cornish_fisher_var(r, c), es.cornish_fisher_es(r, c)),
            "ewma": (var.ewma_var(r, c), es.ewma_es(r, c)),
            "filtered_historical": (var.filtered_historical_var(r, c), es.filtered_historical_es(r, c)),
            "monte_carlo": (mc_var, mc_es),
            "garch": (garch.garch_var(garch_fit, c), garch.garch_es(garch_fit, c)),
        }
        for method, (v, e) in estimates.items():
            rows.append({"method": method, "confidence": c, "var": v, "es": e})
    return pd.DataFrame(rows)


def run(refresh=False, output="results", weights=DEFAULT_WEIGHTS, portfolio_value=PORTFOLIO_VALUE):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    prices = load_prices(refresh=refresh)
    asset_returns = simple_returns(prices)

    estimates = point_estimates(asset_returns, weights)
    estimates["var_usd"] = estimates["var"] * portfolio_value
    estimates["es_usd"] = estimates["es"] * portfolio_value

    realized, forecasts = backtest.rolling_forecasts(asset_returns, weights)
    summary = backtest.summarize(realized, forecasts)

    historical, historical_pnl = stress.historical_stress(prices, weights, portfolio_value)
    hypothetical, hypothetical_pnl = stress.hypothetical_stress(weights, portfolio_value)

    covariance = log_returns(prices).cov()
    reverse = []
    for target in (0.10, 0.20, 0.30):
        direction = stress.covariance_stress_direction(covariance, weights)
        outcome = stress.reverse_stress(weights, direction, target, covariance)
        reverse.append(
            {
                "target_loss": target,
                "scale": outcome["scale"],
                "mahalanobis_distance": outcome["mahalanobis_distance"],
                "iterations": outcome["iterations"],
                **{f"{k}_return": v for k, v in outcome["asset_returns"].items()},
            }
        )
    reverse = pd.DataFrame(reverse)

    garch_fit = garch.fit_garch(portfolio_returns(asset_returns, weights).to_numpy())
    garch_table = pd.DataFrame(
        {"estimate": garch_fit.params(), "std_error": garch_fit.std_errors}
    )
    garch_table.loc["persistence", "estimate"] = garch_fit.persistence
    garch_table.loc["half_life_days", "estimate"] = garch_fit.half_life
    garch_table.loc["long_run_annual_vol", "estimate"] = np.sqrt(garch_fit.long_run_variance * 252)
    garch_table.loc["log_likelihood", "estimate"] = garch_fit.log_likelihood

    estimates.to_csv(output / "point_estimates.csv", index=False)
    summary.to_csv(output / "backtest_summary.csv", index=False)
    historical.to_csv(output / "historical_stress.csv")
    historical_pnl.to_csv(output / "historical_stress_attribution.csv")
    hypothetical.to_csv(output / "hypothetical_stress.csv")
    hypothetical_pnl.to_csv(output / "hypothetical_stress_attribution.csv")
    reverse.to_csv(output / "reverse_stress.csv", index=False)
    garch_table.to_csv(output / "garch_fit.csv")

    with open(output / "summary.md", "w") as fh:
        fh.write(f"Data: {prices.index[0].date()} to {prices.index[-1].date()}, {len(prices)} trading days\n\n")
        for title, frame in [
            ("Point estimates", estimates),
            ("Backtest", summary),
            ("Historical stress", historical),
            ("Hypothetical stress", hypothetical),
            ("Reverse stress", reverse),
            ("GARCH(1,1) fit", garch_table),
        ]:
            fh.write(f"## {title}\n\n{frame.to_markdown(floatfmt='.4f')}\n\n")
    return {
        "estimates": estimates,
        "backtest": summary,
        "historical_stress": historical,
        "hypothetical_stress": hypothetical,
        "reverse_stress": reverse,
        "garch_fit": garch_table,
    }


def main():
    parser = argparse.ArgumentParser(description="Run the full market risk report")
    parser.add_argument("--refresh", action="store_true", help="download fresh prices instead of using the snapshot")
    parser.add_argument("--output", default="results", help="folder for CSV and markdown output")
    args = parser.parse_args()
    results = run(refresh=args.refresh, output=args.output)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for name, frame in results.items():
            print(f"\n{name}\n{frame}")


if __name__ == "__main__":
    main()
