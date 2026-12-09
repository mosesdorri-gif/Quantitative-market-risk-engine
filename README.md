# Quantitative Market Risk Engine

[![tests](https://github.com/mosesdorri-gif/Quantitative-market-risk-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/mosesdorri-gif/Quantitative-market-risk-engine/actions/workflows/tests.yml)

A Python risk engine for a multi-asset ETF portfolio. It estimates Value at Risk (VaR) and Expected Shortfall (ES) with eight methods, backtests every method on ten years of out-of-sample data, and runs historical, hypothetical and reverse stress tests.

The logic lives in a tested Python package, `riskengine`. The notebooks walk through it step by step, one command builds the full report, and another loads everything into a PostgreSQL star schema where the backtests and risk analytics also run as SQL views.

## Portfolio

| Ticker | Exposure | Weight |
|---|---|---|
| SPY | US equities | 30% |
| QQQ | Nasdaq-100 equities | 20% |
| TLT | Long-term US Treasuries | 20% |
| GLD | Gold | 15% |
| XLE | Energy equities | 15% |

Daily adjusted closes from January 2015 to December 2025, downloaded with yfinance and saved in `data/prices.csv` so every run uses the same data.

## Quick start

```bash
pip install -e ".[dev]"
python -m riskengine.report            # full report into results/
python -m riskengine.report --refresh  # download fresh prices first
pytest                                 # run the test suite
jupyter lab                            # open the notebooks

docker compose up -d                   # start PostgreSQL 16
python -m riskengine.db load           # load prices, returns, forecasts and stress results
DATABASE_URL=postgresql+psycopg://risk:risk@localhost:5432/riskengine pytest tests/test_db.py
```

```python
from riskengine import DEFAULT_WEIGHTS, load_prices, simple_returns, portfolio_returns
from riskengine import var, es

returns = portfolio_returns(simple_returns(load_prices()), DEFAULT_WEIGHTS)
var.historical_var(returns, 0.99), es.historical_es(returns, 0.99)
```

## Project layout

```
riskengine/
  config.py       tickers, weights, dates, confidence levels
  data.py         download and cache prices
  portfolio.py    returns, weight alignment, volatility, risk contributions
  var.py          historical, normal, Student-t, Cornish-Fisher, EWMA, filtered historical VaR
  es.py           Expected Shortfall for each method
  montecarlo.py   seeded multivariate Monte Carlo VaR and ES
  garch.py        GARCH(1,1) fitted by Newton-Raphson maximum likelihood
  quadrature.py   trapezoid, Simpson and Gauss-Legendre integration, ES as an integral of VaR
  backtest.py     rolling forecasts, Kupiec, Christoffersen, Basel traffic light, Acerbi-Szekely
  stress.py       historical, hypothetical and reverse stress tests
  numerics.py     Newton's method with bisection fallback
  report.py       command-line report
  db.py           PostgreSQL loader and query helper
  sql/            star schema and analytics views
tests/            unit tests (pytest)
01-08 notebooks   data exploration, portfolio risk, Monte Carlo, backtesting, stress testing, GARCH, ES quadrature, SQL analytics
docker-compose.yml  local PostgreSQL
results/          output of the latest report run
```

## Methods

All figures are one-day losses as a fraction of portfolio value, unless stated otherwise. Portfolio returns are built from simple returns, because a portfolio's simple return is exactly the weighted sum of its assets' simple returns. Weights are matched to assets by ticker name.

**VaR models**

| Method | How it works |
|---|---|
| Historical | Empirical quantile of past returns |
| Normal | μ + z<sub>α</sub>σ |
| Student-t | Student-t fitted by maximum likelihood, which allows fat tails |
| Cornish-Fisher | Normal quantile adjusted for sample skew and kurtosis |
| EWMA | Normal with RiskMetrics volatility, σ²<sub>t</sub> = λσ²<sub>t-1</sub> + (1-λ)r²<sub>t-1</sub>, λ = 0.94 |
| Filtered historical | Historical quantile of EWMA-standardized returns, rescaled by current volatility |
| Monte Carlo | 10,000 to 100,000 draws from a multivariate normal fitted to asset log returns, seeded |
| GARCH(1,1) | σ²<sub>t</sub> = ω + αε²<sub>t-1</sub> + βσ²<sub>t-1</sub>, fitted by maximum likelihood with a hand-written Newton-Raphson solver |

**Expected Shortfall** is the average loss beyond VaR. It uses closed forms for the normal, Student-t, EWMA and GARCH models, and tail averages for the historical, filtered historical and Monte Carlo models. Cornish-Fisher has no closed form, so its ES is computed as Acerbi and Tasche's integral of VaR over the tail, ES<sub>α</sub> = −(1/α)∫<sub>0</sub><sup>α</sup> q(u) du, using 64-point Gauss-Legendre quadrature.

**Numerical methods, all written from scratch and tested against SciPy or NumPy:**
- *Newton-Raphson maximum likelihood* for GARCH. It uses finite-difference gradients and Hessians, a backtracking line search that keeps the parameters valid, and standard errors from the inverse Hessian. It reaches the same optimum as SciPy's Nelder-Mead to within 10⁻⁹.
- *Trapezoid, Simpson and Gauss-Legendre quadrature.* The Gauss-Legendre nodes are the roots of the Legendre polynomial, found with Newton's method. For the 99% normal ES with 64 points, the errors are about 2×10⁻², 1×10⁻² and 3×10⁻⁵ respectively.
- *Newton's method with a bisection fallback* for the reverse stress test.

**Backtesting.** Each day's forecast uses only the previous 250 trading days. The tests are:
- **Kupiec POF**: is the breach rate right?
- **Christoffersen independence**: do breaches cluster?
- **Conditional coverage**: both of the above together
- **Basel traffic light**: breaches in the last 250 days
- **Acerbi-Székely Z2 for ES**: 0 is ideal, and values below about −0.7 at 97.5% mean ES understates tail losses

**Stress testing.**
- *Historical scenarios* replay real windows, with start-to-end return, peak-to-trough drawdown and P&L by asset.
- *Hypothetical scenarios* apply chosen shocks.
- *Reverse stress test* finds the most plausible market move that produces a target loss. It moves along the covariance-implied direction and solves Σ w<sub>i</sub>(e<sup>k d<sub>i</sub></sup> − 1) = −L with Newton's method, falling back to bisection.

## PostgreSQL analytics

`python -m riskengine.db load` writes about 91,000 rows into a star schema in the `risk` schema:

| Table | Grain | Rows |
|---|---|---|
| `dim_asset`, `dim_method`, `dim_scenario` | asset, VaR method, stress scenario | 5, 8, 12 |
| `dim_date` | trading day, with year, quarter, month and month-end flag | 2,766 |
| `fact_prices`, `fact_returns` | asset × day | 13,830 |
| `fact_portfolio_returns` | day | 2,765 |
| `fact_risk_forecasts` | day × method × confidence: VaR and ES | 60,360 |
| `fact_stress_results` | scenario × asset: return and P&L | 60 |

The analytics run as SQL views:

| View | What it computes | SQL used |
|---|---|---|
| `v_backtest_summary` | Kupiec, Christoffersen independence and conditional coverage, with p-values and the ES Z2 statistic | `lag()`, conditional aggregates, `erfc` |
| `v_rolling_breaches` | Breaches in the trailing 250 days and the Basel traffic light zone | window frames `ROWS BETWEEN 249 PRECEDING` |
| `v_portfolio_nav`, `v_drawdown_by_year` | Portfolio value, running peak, drawdown and yearly return and volatility | running `sum(ln(1 + r))`, running `max()` |
| `v_historical_var_by_year` | Historical VaR and ES by year | `percentile_cont`, `FILTER` |
| `v_asset_correlations` | Correlation and annualized covariance for every asset pair | `corr()`, `covar_samp()` |
| `v_monthly_risk` | Monthly return, realized volatility, best and worst day | grouping on `dim_date` |
| `v_stress_summary` | Portfolio return, P&L and largest losing asset per scenario | `array_agg(... ORDER BY)` |
| `v_backtest_daily`, `v_latest_risk` | Daily forecasts against realized losses in dollars, and the latest VaR and ES per method | `DISTINCT ON` |

`tests/test_db.py` loads a synthetic portfolio into a real PostgreSQL (in CI it runs as a service container) and checks every view against the Python engine: breach counts, test p-values to 10⁻⁹, traffic lights, percentiles, correlations, drawdowns and stress returns.

The rolling traffic light makes model quality easy to see. Over 2,266 days with a full 250-day history, normal VaR sat in the red zone on 681 days and Monte Carlo on 619. Filtered historical simulation was never red.

## Results

Generated by `python -m riskengine.report` on the committed data snapshot. The full tables are in [`results/`](results/).

**One-day VaR and ES at 99%, full sample, $100,000 portfolio**

| Method | VaR | ES |
|---|---|---|
| Historical | $2,225 | $3,384 |
| Normal | $1,822 | $2,094 |
| Student-t | $2,812 | $5,467 |
| Cornish-Fisher | $4,506 | $7,563 |
| EWMA (as of Dec 2025) | $1,221 | $1,399 |
| Filtered historical (as of Dec 2025) | $1,593 | $2,069 |
| Monte Carlo | $1,802 | $2,074 |
| GARCH(1,1) (as of Dec 2025) | $1,235 | $1,424 |

**Backtest at 99%, 2,515 out-of-sample days, 25.2 breaches expected**

| Method | Breaches | Kupiec p | Independence p | Cond. coverage p | ES Z2 |
|---|---|---|---|---|---|
| Historical | 34 | 0.092 | <0.001 | <0.001 | −0.72 |
| Normal | 48 | <0.001 | <0.001 | <0.001 | −1.88 |
| Student-t | 38 | 0.017 | <0.001 | <0.001 | −0.73 |
| Cornish-Fisher | 30 | **0.346** | 0.005 | 0.012 | −0.37 |
| EWMA | 48 | <0.001 | 0.077 | <0.001 | −1.36 |
| Filtered historical | 41 | 0.004 | 0.032 | 0.001 | −0.67 |
| Monte Carlo | 47 | <0.001 | <0.001 | <0.001 | −1.85 |
| GARCH(1,1) | 52 | <0.001 | 0.117 | <0.001 | −1.42 |

**Backtest at 97.5%, 62.9 breaches expected**

| Method | Breaches | Kupiec p | Cond. coverage p | ES Z2 |
|---|---|---|---|---|
| Historical | 85 | 0.007 | <0.001 | −0.48 |
| Normal | 94 | <0.001 | <0.001 | −0.98 |
| Student-t | 97 | <0.001 | <0.001 | −0.64 |
| Cornish-Fisher | 57 | 0.446 | 0.005 | −0.02 |
| EWMA | 85 | 0.007 | 0.022 | −0.62 |
| Filtered historical | 74 | 0.167 | **0.331** | −0.23 |
| Monte Carlo | 95 | <0.001 | <0.001 | −1.00 |
| GARCH(1,1) | 88 | 0.003 | 0.006 | −0.62 |

**Historical stress scenarios**

| Scenario | Window | Portfolio return | Max drawdown | P&L |
|---|---|---|---|---|
| COVID Crash | 2020-02-19 to 2020-03-23 | −21.8% | −23.5% | −$21,804 |
| 2022 Inflation and Rate Shock | 2022-01-03 to 2022-10-12 | −14.5% | −18.4% | −$14,497 |
| 2018 Q4 Selloff | 2018-09-20 to 2018-12-24 | −12.6% | −13.0% | −$12,608 |
| 2025 Tariff Shock | 2025-02-19 to 2025-04-08 | −12.2% | −12.2% | −$12,215 |
| 2018 Volatility Spike | 2018-01-26 to 2018-02-08 | −8.3% | −8.3% | −$8,279 |
| 2015 China Devaluation | 2015-08-17 to 2015-08-25 | −7.7% | −7.7% | −$7,680 |

**GARCH(1,1) fit, full sample:** α = 0.138 (SE 0.015), β = 0.849 (SE 0.014), persistence 0.987, so a volatility shock has a half-life of about 54 trading days. The long-run annual volatility is 14.8%.

**Reverse stress test.** The most plausible one-day move that loses 10% of the portfolio is roughly SPY −12.9%, QQQ −14.8%, XLE −16.3%, GLD −3.6% and TLT −1.0%. That move is 13.3 daily standard deviations away in Mahalanobis distance, so a 10% loss realistically needs several bad days in a row rather than one.

### What the results show

- **Returns have fat tails.** The normal and Monte Carlo models breach almost twice as often as they should at 99%, and their ES understates tail losses (Z2 ≈ −1.9).
- **No single model wins everywhere.** Cornish-Fisher gets the 99% breach rate right but over-reserves on the full sample, where COVID's extreme kurtosis inflates the expansion. Filtered historical simulation is the only model that passes conditional coverage at 97.5%, the confidence level used by Basel's FRTB for ES.
- **Breaches cluster** for every fixed-window model. Only the models that track current volatility (EWMA, GARCH and filtered historical) pass or come close to passing the independence test.
- **GARCH fixes the timing but not the size.** GARCH(1,1) passes the independence test at 97.5% and 99%, so its breaches no longer cluster. It still breaches about twice as often as it should at 99%, because normal shocks are too thin-tailed. Fat-tailed shocks (GARCH-t) or GARCH-filtered historical simulation are the natural next step.
- **Diversification held up in COVID but not in 2022.** In March 2020, TLT gained while equities fell. In 2022, stocks and bonds fell together.

## References

Each paper below is implemented in the engine.

| Paper | What it adds | Where |
|---|---|---|
| J.P. Morgan/Reuters (1996). *RiskMetrics Technical Document*, 4th ed. | EWMA volatility with λ = 0.94 | `var.ewma_volatility` |
| Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327. | GARCH(1,1) volatility model | `garch.py`, notebook 06 |
| Zangari, P. (1996). A VaR methodology for portfolios that include options. *RiskMetrics Monitor*, Q1, 4–12. | Cornish-Fisher VaR | `var.cornish_fisher_var` |
| Barone-Adesi, G., Giannopoulos, K. & Vosper, L. (1999). VaR without correlations for portfolios of derivative securities. *Journal of Futures Markets*, 19(5), 583–602. | Filtered historical simulation | `var.filtered_historical_var` |
| Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*, 3(2), 73–84. | Proportion of failures test | `backtest.kupiec_pof` |
| Christoffersen, P. (1998). Evaluating interval forecasts. *International Economic Review*, 39(4), 841–862. | Independence and conditional coverage tests | `backtest.christoffersen_*` |
| Basel Committee on Banking Supervision (1996). *Supervisory framework for the use of backtesting in conjunction with the internal models approach to market risk capital requirements.* | Traffic light zones | `backtest.traffic_light` |
| Acerbi, C. & Tasche, D. (2002). On the coherence of expected shortfall. *Journal of Banking & Finance*, 26(7), 1487–1503. | ES as an integral of VaR | `quadrature.py`, notebook 07 |
| Acerbi, C. & Székely, B. (2014). Backtesting expected shortfall. *Risk*, December 2014. | Z2 ES backtest | `backtest.acerbi_szekely_z2` |
| Basel Committee on Banking Supervision (2019). *Minimum capital requirements for market risk* (FRTB). | 97.5% ES as the regulatory standard | confidence levels |

## Limitations

- One-day horizon. Multi-day figures use square-root-of-time scaling or a simulated normal horizon, and neither captures volatility clustering across days.
- The Monte Carlo and parametric models assume a constant distribution within each 250-day window.
- The Cornish-Fisher expansion is unreliable when kurtosis is extreme.
- Prices are ETF closes with dividends reinvested. There are no transaction costs, rebalancing or intraday moves.
- Hypothetical shocks are judgement calls, not calibrated to a model.

## Roadmap

- An LSTM volatility forecaster benchmarked against EWMA, GARCH and a Hugging Face PatchTST model, with forecasts fed into VaR and ES backtests
- A model and dataset published on the Hugging Face Hub
- A Power BI dashboard

## Disclaimer

This project is for educational and research purposes only. Its risk estimates depend on historical data, modeling assumptions and portfolio construction choices. They are not investment advice or a guarantee of future performance.
