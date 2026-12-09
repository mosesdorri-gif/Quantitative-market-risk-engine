CREATE OR REPLACE VIEW risk.v_portfolio_nav AS
WITH growth AS (
    SELECT
        date_key,
        portfolio_return,
        exp(sum(ln(1 + portfolio_return)) OVER (ORDER BY date_key)) AS nav
    FROM risk.fact_portfolio_returns
)
SELECT
    date_key,
    portfolio_return,
    nav,
    max(nav) OVER (ORDER BY date_key) AS running_peak,
    nav / max(nav) OVER (ORDER BY date_key) - 1 AS drawdown
FROM growth;

CREATE OR REPLACE VIEW risk.v_drawdown_by_year AS
SELECT
    d.year,
    exp(sum(ln(1 + n.portfolio_return))) - 1 AS annual_return,
    stddev_samp(n.portfolio_return) * sqrt(252) AS annual_volatility,
    min(n.portfolio_return) AS worst_day,
    min(n.drawdown) AS max_drawdown_from_all_time_peak
FROM risk.v_portfolio_nav n
JOIN risk.dim_date d USING (date_key)
GROUP BY d.year;

CREATE OR REPLACE VIEW risk.v_backtest_daily AS
SELECT
    f.date_key,
    m.method_name,
    m.family,
    f.confidence,
    p.portfolio_return,
    -p.portfolio_return AS loss,
    f.var,
    f.es,
    (-p.portfolio_return > f.var) AS is_breach,
    f.var * r.portfolio_value AS var_usd,
    f.es * r.portfolio_value AS es_usd,
    -p.portfolio_return * r.portfolio_value AS loss_usd
FROM risk.fact_risk_forecasts f
JOIN risk.dim_method m USING (method_id)
JOIN risk.fact_portfolio_returns p USING (date_key)
CROSS JOIN LATERAL (
    SELECT portfolio_value FROM risk.run_metadata ORDER BY run_id DESC LIMIT 1
) r;

CREATE OR REPLACE VIEW risk.v_rolling_breaches AS
SELECT
    date_key,
    method_name,
    confidence,
    is_breach,
    sum(is_breach::int) OVER w AS breaches_last_250,
    count(*) OVER w AS window_days,
    CASE
        WHEN confidence <> 0.99 OR count(*) OVER w < 250 THEN NULL
        WHEN sum(is_breach::int) OVER w <= 4 THEN 'green'
        WHEN sum(is_breach::int) OVER w <= 9 THEN 'yellow'
        ELSE 'red'
    END AS traffic_light
FROM risk.v_backtest_daily
WINDOW w AS (PARTITION BY method_name, confidence ORDER BY date_key ROWS BETWEEN 249 PRECEDING AND CURRENT ROW);

CREATE OR REPLACE VIEW risk.v_backtest_summary AS
WITH flagged AS (
    SELECT
        method_name,
        confidence,
        is_breach,
        loss,
        es,
        lag(is_breach) OVER (PARTITION BY method_name, confidence ORDER BY date_key) AS prev_breach
    FROM risk.v_backtest_daily
),
counts AS (
    SELECT
        method_name,
        confidence,
        count(*)::double precision AS n,
        sum(is_breach::int)::double precision AS x,
        1 - confidence::double precision AS p,
        sum(CASE WHEN NOT prev_breach AND NOT is_breach THEN 1 ELSE 0 END)::double precision AS n00,
        sum(CASE WHEN NOT prev_breach AND is_breach THEN 1 ELSE 0 END)::double precision AS n01,
        sum(CASE WHEN prev_breach AND NOT is_breach THEN 1 ELSE 0 END)::double precision AS n10,
        sum(CASE WHEN prev_breach AND is_breach THEN 1 ELSE 0 END)::double precision AS n11,
        sum(CASE WHEN is_breach THEN loss / es ELSE 0 END) AS tail_ratio_sum
    FROM flagged
    GROUP BY method_name, confidence
),
rates AS (
    SELECT
        *,
        x / n AS p_hat,
        coalesce(n01 / nullif(n00 + n01, 0), 0) AS pi01,
        coalesce(n11 / nullif(n10 + n11, 0), 0) AS pi11,
        coalesce((n01 + n11) / nullif(n00 + n01 + n10 + n11, 0), 0) AS pi
    FROM counts
),
xlogy AS (
    SELECT
        *,
        risk.xlogy(n - x, 1 - p) + risk.xlogy(x, p) AS ll_null,
        risk.xlogy(n - x, 1 - p_hat) + risk.xlogy(x, p_hat) AS ll_alt,
        risk.xlogy(n00 + n10, 1 - pi) + risk.xlogy(n01 + n11, pi) AS ll_ind_null,
        risk.xlogy(n00, 1 - pi01) + risk.xlogy(n01, pi01)
            + risk.xlogy(n10, 1 - pi11) + risk.xlogy(n11, pi11) AS ll_ind_alt
    FROM rates
),
stats AS (
    SELECT
        *,
        -2 * (ll_null - ll_alt) AS kupiec_lr,
        greatest(-2 * (ll_ind_null - ll_ind_alt), 0) AS independence_lr
    FROM xlogy
)
SELECT
    method_name,
    confidence,
    n::int AS observations,
    x::int AS breaches,
    n * p AS expected_breaches,
    p_hat AS breach_rate,
    kupiec_lr,
    erfc(sqrt(kupiec_lr / 2)) AS kupiec_p,
    independence_lr,
    erfc(sqrt(independence_lr / 2)) AS independence_p,
    kupiec_lr + independence_lr AS conditional_coverage_lr,
    exp(-(kupiec_lr + independence_lr) / 2) AS conditional_coverage_p,
    1 - tail_ratio_sum / (n * p) AS es_z2,
    erfc(sqrt(kupiec_lr / 2)) >= 0.05 AS passes_kupiec,
    exp(-(kupiec_lr + independence_lr) / 2) >= 0.05 AS passes_conditional_coverage
FROM stats;

CREATE OR REPLACE VIEW risk.v_historical_var_by_year AS
SELECT
    d.year,
    count(*) AS days,
    -percentile_cont(0.05) WITHIN GROUP (ORDER BY p.portfolio_return) AS var_95,
    -percentile_cont(0.01) WITHIN GROUP (ORDER BY p.portfolio_return) AS var_99,
    -avg(p.portfolio_return) FILTER (
        WHERE p.portfolio_return <= q.q01
    ) AS es_99
FROM risk.fact_portfolio_returns p
JOIN risk.dim_date d USING (date_key)
JOIN (
    SELECT d2.year, percentile_cont(0.01) WITHIN GROUP (ORDER BY p2.portfolio_return) AS q01
    FROM risk.fact_portfolio_returns p2
    JOIN risk.dim_date d2 USING (date_key)
    GROUP BY d2.year
) q ON q.year = d.year
GROUP BY d.year;

CREATE OR REPLACE VIEW risk.v_asset_correlations AS
SELECT
    a1.ticker AS ticker_1,
    a2.ticker AS ticker_2,
    corr(r1.simple_return, r2.simple_return) AS correlation,
    covar_samp(r1.simple_return, r2.simple_return) * 252 AS annual_covariance
FROM risk.fact_returns r1
JOIN risk.fact_returns r2 USING (date_key)
JOIN risk.dim_asset a1 ON a1.asset_id = r1.asset_id
JOIN risk.dim_asset a2 ON a2.asset_id = r2.asset_id
GROUP BY a1.ticker, a2.ticker;

CREATE OR REPLACE VIEW risk.v_monthly_risk AS
SELECT
    d.year_month,
    min(d.date_key) AS month_start,
    exp(sum(ln(1 + p.portfolio_return))) - 1 AS monthly_return,
    stddev_samp(p.portfolio_return) * sqrt(252) AS realized_annual_vol,
    min(p.portfolio_return) AS worst_day,
    max(p.portfolio_return) AS best_day,
    count(*) AS trading_days
FROM risk.fact_portfolio_returns p
JOIN risk.dim_date d USING (date_key)
GROUP BY d.year_month;

CREATE OR REPLACE VIEW risk.v_stress_summary AS
SELECT
    s.scenario_name,
    s.scenario_type,
    s.start_date,
    s.end_date,
    sum(r.asset_return * a.weight) AS portfolio_return,
    sum(r.pnl) AS pnl,
    min(r.asset_return) AS worst_asset_return,
    (array_agg(a.ticker ORDER BY r.pnl))[1] AS largest_loss_asset
FROM risk.fact_stress_results r
JOIN risk.dim_scenario s USING (scenario_id)
JOIN risk.dim_asset a USING (asset_id)
GROUP BY s.scenario_name, s.scenario_type, s.start_date, s.end_date;

CREATE OR REPLACE VIEW risk.v_latest_risk AS
SELECT DISTINCT ON (method_name, confidence)
    date_key,
    method_name,
    confidence,
    var,
    es,
    var_usd,
    es_usd
FROM risk.v_backtest_daily
ORDER BY method_name, confidence, date_key DESC;
