CREATE SCHEMA IF NOT EXISTS risk;

CREATE OR REPLACE FUNCTION risk.xlogy(x DOUBLE PRECISION, y DOUBLE PRECISION)
RETURNS DOUBLE PRECISION
LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE WHEN x = 0 THEN 0 ELSE x * ln(y) END
$$;

CREATE TABLE IF NOT EXISTS risk.dim_asset (
    asset_id     SMALLINT PRIMARY KEY,
    ticker       TEXT NOT NULL UNIQUE,
    name         TEXT NOT NULL,
    asset_class  TEXT NOT NULL,
    weight       NUMERIC(6, 4) NOT NULL CHECK (weight >= 0 AND weight <= 1)
);

CREATE TABLE IF NOT EXISTS risk.dim_date (
    date_key      DATE PRIMARY KEY,
    year          SMALLINT NOT NULL,
    quarter       SMALLINT NOT NULL,
    month         SMALLINT NOT NULL,
    month_name    TEXT NOT NULL,
    year_month    TEXT NOT NULL,
    day_of_week   SMALLINT NOT NULL,
    is_month_end  BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS risk.dim_method (
    method_id    SMALLINT PRIMARY KEY,
    method_name  TEXT NOT NULL UNIQUE,
    family       TEXT NOT NULL,
    description  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS risk.fact_prices (
    date_key   DATE NOT NULL REFERENCES risk.dim_date (date_key),
    asset_id   SMALLINT NOT NULL REFERENCES risk.dim_asset (asset_id),
    adj_close  DOUBLE PRECISION NOT NULL CHECK (adj_close > 0),
    PRIMARY KEY (date_key, asset_id)
);

CREATE TABLE IF NOT EXISTS risk.fact_returns (
    date_key       DATE NOT NULL REFERENCES risk.dim_date (date_key),
    asset_id       SMALLINT NOT NULL REFERENCES risk.dim_asset (asset_id),
    simple_return  DOUBLE PRECISION NOT NULL,
    log_return     DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (date_key, asset_id)
);

CREATE TABLE IF NOT EXISTS risk.fact_portfolio_returns (
    date_key          DATE PRIMARY KEY REFERENCES risk.dim_date (date_key),
    portfolio_return  DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS risk.fact_risk_forecasts (
    date_key    DATE NOT NULL REFERENCES risk.dim_date (date_key),
    method_id   SMALLINT NOT NULL REFERENCES risk.dim_method (method_id),
    confidence  NUMERIC(5, 4) NOT NULL CHECK (confidence > 0 AND confidence < 1),
    var         DOUBLE PRECISION NOT NULL,
    es          DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (date_key, method_id, confidence)
);

CREATE TABLE IF NOT EXISTS risk.dim_scenario (
    scenario_id    SMALLINT PRIMARY KEY,
    scenario_name  TEXT NOT NULL UNIQUE,
    scenario_type  TEXT NOT NULL CHECK (scenario_type IN ('historical', 'hypothetical')),
    start_date     DATE,
    end_date       DATE
);

CREATE TABLE IF NOT EXISTS risk.fact_stress_results (
    scenario_id       SMALLINT NOT NULL REFERENCES risk.dim_scenario (scenario_id),
    asset_id          SMALLINT NOT NULL REFERENCES risk.dim_asset (asset_id),
    asset_return      DOUBLE PRECISION NOT NULL,
    pnl               DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (scenario_id, asset_id)
);

CREATE TABLE IF NOT EXISTS risk.run_metadata (
    run_id           SERIAL PRIMARY KEY,
    loaded_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    data_start       DATE NOT NULL,
    data_end         DATE NOT NULL,
    portfolio_value  DOUBLE PRECISION NOT NULL,
    rolling_window   INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_forecasts_method ON risk.fact_risk_forecasts (method_id, confidence, date_key);
CREATE INDEX IF NOT EXISTS idx_returns_asset ON risk.fact_returns (asset_id, date_key);
