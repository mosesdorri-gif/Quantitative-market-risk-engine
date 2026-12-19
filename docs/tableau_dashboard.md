# Building the Tableau Public dashboard

Tableau Public is free, but it only connects to files, so the dashboard reads the CSV extracts in [`tableau/`](../tableau). Rebuild them at any time with:

```bash
python -m riskengine.tableau
```

| File | Grain | Used for |
|---|---|---|
| `daily_risk.csv` | day × VaR method × confidence (60k rows) | VaR vs loss chart, breaches, traffic light |
| `backtest_summary.csv` | method × confidence | Backtest scorecard |
| `portfolio_nav.csv` | day | Portfolio value, drawdown, rolling volatility |
| `stress_tests.csv` | scenario × asset | Stress test P&L |
| `correlations.csv` | asset pair | Correlation heatmap |
| `ml_vol_forecasts.csv` | day × model (2018–2025) | Neural network vs GARCH volatility |
| `ml_model_scores.csv` | model | QLIKE leaderboard |
| `ml_var_backtest.csv` | model × quantile type × confidence | ML VaR scorecard |

The finished dashboard is three dashboards joined as a story, plus one parameter. Expect about 1 to 2 hours the first time.

## 1. Set up

1. Install **Tableau Public** (desktop app, free) from public.tableau.com and sign in with a free Tableau Public account.
2. **Connect → To a File → Text file**, then open `tableau/daily_risk.csv`.
3. Add the other CSVs as **separate data sources** (Data → New Data Source). Don't join them. Each sheet uses one source.
4. In every source, check that `Date` is a **Date** type (click the type icon above the column if it isn't).

## 2. Parameter and calculated fields (in `daily_risk`)

**Parameter `Confidence Level`:** Float, list of values 0.95, 0.975 and 0.99, with display names 95%, 97.5% and 99%. Current value 0.99. Right-click it and choose **Show Parameter**.

| Field | Formula |
|---|---|
| `Selected Confidence` | `[Confidence] = [Confidence Level]` |
| `Breach Loss` | `IF [Breach] = 1 THEN [Loss USD] END` |
| `Breach Rate` | `SUM([Breach]) / COUNT([Breach])` |
| `Expected Rate` | `1 - AVG([Confidence])` |
| `Coverage Ratio` | `[Breach Rate] / [Expected Rate]` |

In `backtest_summary`: `Verdict` = `IF [Passes Conditional Coverage] THEN "Pass" ELSEIF [Passes Kupiec] THEN "Clusters" ELSE "Fail" END`

In `portfolio_nav`: `Drawdown %` = `[Drawdown]` (format it as a percentage).

## 3. Sheets

| # | Sheet | Source | How to build it |
|---|---|---|---|
| 1 | **KPI tiles** | `daily_risk` | Filter `Selected Confidence` = True and `Date` = latest (Top 1 by MAX Date). Text: `AVG([VaR USD])` and `AVG([ES USD])` by `Method`. |
| 2 | **VaR vs realized loss** | `daily_risk` | Columns: `Date` (continuous, Day). Rows: `Loss USD` and `VaR USD` on a dual axis (synchronized). `Method` as a single-value dropdown filter, `Selected Confidence` = True. Add `Breach Loss` as red circles. |
| 3 | **Traffic light timeline** | `daily_risk` | Filter `Confidence` = 0.99. Columns: `Date`. Rows: `Method`. Mark: Square, colour by `Traffic Light` (Green #2e7d32, Yellow #f9a825, Red #c62828). |
| 4 | **Backtest scorecard** | `backtest_summary` | Rows: `Method`. Columns: `Confidence`. Text: `Breaches`, `Expected` and `Conditional Coverage P`. Colour by `Verdict`. |
| 5 | **Portfolio value and drawdown** | `portfolio_nav` | `Portfolio Value` line on top, `Drawdown` area underneath, both against `Date`. |
| 6 | **Stress P&L by asset** | `stress_tests` | Rows: `Scenario` (sorted by `Portfolio Return`). Columns: `SUM(Asset PnL)`. Colour: `Ticker`. Stacked bars. `Scenario Type` as a filter. |
| 7 | **Correlation heatmap** | `correlations` | Rows: `Ticker 1`. Columns: `Ticker 2`. Square marks, colour by `Correlation` (diverging, −1 to 1), label with `Correlation`. |
| 8 | **NN vs GARCH volatility** | `ml_vol_forecasts` | `Forecast Vol Annual` by `Date`, colour by `Model`. Filter `Model` to GARCH(1,1), LSTM hybrid and PatchTST hybrid. Add `Realized Move Annualized` as grey circles. Add a date-range filter so viewers can zoom in on 2020. |
| 9 | **Model leaderboard** | `ml_model_scores` | Rows: `Model`, sorted ascending by `QLIKE`. Bars: `QLIKE`. Tooltip: `DM vs GARCH` and `DM p vs GARCH`. Add a reference line at GARCH's value. |
| 10 | **ML VaR scorecard** | `ml_var_backtest` | Rows: `Model`. Columns: `Quantiles` and `Confidence`. Text: `Conditional Coverage P`. Colour: p ≥ 0.05 green, otherwise red. |

## 4. Dashboards (size: Automatic, or 1400 × 900)

1. **Risk overview**: KPI tiles across the top. VaR vs loss (sheet 2) large on the left. Traffic light (3) and scorecard (4) on the right. Use the `Method` filter on sheet 2 as a dashboard action (Dashboard → Actions → Filter, source: sheet 4).
2. **Portfolio and stress**: sheet 5 on top, sheets 6 and 7 side by side underneath.
3. **Machine learning vs GARCH**: sheet 8 across the top, sheets 9 and 10 underneath. Add a text box: *"Walk-forward out-of-sample 2018–2025. Lower QLIKE is better. The LSTM hybrid beats GARCH on QLIKE, but not significantly (Diebold–Mariano p = 0.51)."*

Put a text box on each dashboard with the title, the portfolio weights and "Data: daily ETF closes 2015–2025".

## 5. Publish

1. **Story → New Story**, and add the three dashboards as story points.
2. **File → Save to Tableau Public**. The workbook name becomes the URL.
3. On public.tableau.com, open the viz, then **Settings → Show viz on profile** and choose **Allow downloads**.
4. Copy the link and add it to the README's dashboard badge and to your resume.

## Resume line

> Built a three-page Tableau Public dashboard on 77k rows of model output, covering daily VaR vs realized loss for 8 models, a rolling Basel traffic light, stress-test P&L attribution, and an LSTM/PatchTST vs GARCH volatility leaderboard.
