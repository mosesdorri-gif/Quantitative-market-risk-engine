import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

from riskengine.config import CONFIDENCE_LEVELS, ROLLING_WINDOW
from riskengine.es import cornish_fisher_es_from_moments, normal_es_from_moments, student_t_es_from_params
from riskengine.garch import conditional_variance, fit_garch
from riskengine.montecarlo import var_es_from_simulations
from riskengine.portfolio import align_weights
from riskengine.var import (
    _alpha,
    cornish_fisher_quantile,
    ewma_volatility,
    fit_student_t,
    normal_var_from_moments,
    student_t_var_from_params,
)

METHODS = (
    "historical",
    "normal",
    "student_t",
    "cornish_fisher",
    "ewma",
    "filtered_historical",
    "monte_carlo",
    "garch",
)


def _tail(values, confidence):
    threshold = np.quantile(values, _alpha(confidence))
    return -threshold, -values[values <= threshold].mean()


def rolling_forecasts(
    asset_simple_returns,
    weights,
    window=ROLLING_WINDOW,
    confidence_levels=CONFIDENCE_LEVELS,
    methods=METHODS,
    ewma_lambda=0.94,
    n_simulations=10_000,
    seed=42,
    garch_window=1000,
    garch_refit_every=21,
):
    w = align_weights(weights, asset_simple_returns.columns)
    portfolio = (asset_simple_returns @ w).to_numpy()
    asset_log = np.log1p(asset_simple_returns.to_numpy())
    dates = asset_simple_returns.index
    sigma = ewma_volatility(pd.Series(portfolio, index=dates), ewma_lambda).to_numpy()
    standardized = portfolio / sigma
    rng = np.random.default_rng(seed)
    w_array = w.to_numpy()

    rows = []
    garch_fit = None
    for t in range(window, len(portfolio)):
        past = portfolio[t - window : t]
        row = {}
        mean, std = past.mean(), past.std(ddof=1)
        if "student_t" in methods:
            t_params = fit_student_t(past)
        if "cornish_fisher" in methods:
            skew, kurt = stats.skew(past), stats.kurtosis(past)
        if "garch" in methods:
            garch_past = portfolio[max(0, t - garch_window) : t]
            if garch_fit is None or (t - window) % garch_refit_every == 0:
                garch_fit = fit_garch(garch_past)
            e = garch_past - garch_fit.mu
            v = conditional_variance(e, garch_fit.omega, garch_fit.alpha, garch_fit.beta)
            garch_sigma = np.sqrt(garch_fit.omega + garch_fit.alpha * e[-1] ** 2 + garch_fit.beta * v[-1])
        if "monte_carlo" in methods:
            past_log = asset_log[t - window : t]
            simulated = np.expm1(
                rng.multivariate_normal(past_log.mean(axis=0), np.cov(past_log, rowvar=False), size=n_simulations)
            ) @ w_array
        for c in confidence_levels:
            a = _alpha(c)
            if "historical" in methods:
                row[("historical", c, "var")], row[("historical", c, "es")] = _tail(past, c)
            if "normal" in methods:
                row[("normal", c, "var")] = normal_var_from_moments(mean, std, c)
                row[("normal", c, "es")] = normal_es_from_moments(mean, std, c)
            if "student_t" in methods:
                row[("student_t", c, "var")] = student_t_var_from_params(*t_params, c)
                row[("student_t", c, "es")] = student_t_es_from_params(*t_params, c)
            if "cornish_fisher" in methods:
                z_cf = cornish_fisher_quantile(stats.norm.ppf(a), skew, kurt)
                row[("cornish_fisher", c, "var")] = -(mean + z_cf * std)
                row[("cornish_fisher", c, "es")] = cornish_fisher_es_from_moments(mean, std, skew, kurt, c)
            if "ewma" in methods:
                row[("ewma", c, "var")] = normal_var_from_moments(0.0, sigma[t], c)
                row[("ewma", c, "es")] = normal_es_from_moments(0.0, sigma[t], c)
            if "filtered_historical" in methods:
                q, tail_mean = _tail(standardized[t - window : t], c)
                row[("filtered_historical", c, "var")] = q * sigma[t]
                row[("filtered_historical", c, "es")] = tail_mean * sigma[t]
            if "monte_carlo" in methods:
                row[("monte_carlo", c, "var")], row[("monte_carlo", c, "es")] = var_es_from_simulations(simulated, c)
            if "garch" in methods:
                row[("garch", c, "var")] = normal_var_from_moments(garch_fit.mu, garch_sigma, c)
                row[("garch", c, "es")] = normal_es_from_moments(garch_fit.mu, garch_sigma, c)
        rows.append(row)

    forecasts = pd.DataFrame(rows, index=dates[window:])
    forecasts.columns = pd.MultiIndex.from_tuples(forecasts.columns, names=["method", "confidence", "measure"])
    realized = pd.Series(portfolio[window:], index=dates[window:], name="portfolio")
    return realized, forecasts


def breaches(realized, var):
    return (-realized > var).astype(bool)


def kupiec_pof(breach_flags, confidence):
    flags = np.asarray(breach_flags, dtype=bool)
    n, x = len(flags), int(flags.sum())
    p = _alpha(confidence)
    p_hat = x / n
    log_null = xlogy(n - x, 1 - p) + xlogy(x, p)
    log_alt = xlogy(n - x, 1 - p_hat) + xlogy(x, p_hat)
    statistic = float(-2 * (log_null - log_alt))
    return statistic, float(stats.chi2.sf(statistic, df=1))


def _transition_counts(flags):
    prev, curr = flags[:-1], flags[1:]
    n00 = int(np.sum(~prev & ~curr))
    n01 = int(np.sum(~prev & curr))
    n10 = int(np.sum(prev & ~curr))
    n11 = int(np.sum(prev & curr))
    return n00, n01, n10, n11


def christoffersen_independence(breach_flags):
    flags = np.asarray(breach_flags, dtype=bool)
    n00, n01, n10, n11 = _transition_counts(flags)
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    log_null = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    log_alt = xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11)
    statistic = float(max(-2 * (log_null - log_alt), 0.0))
    return statistic, float(stats.chi2.sf(statistic, df=1))


def christoffersen_conditional_coverage(breach_flags, confidence):
    pof, _ = kupiec_pof(breach_flags, confidence)
    ind, _ = christoffersen_independence(breach_flags)
    statistic = pof + ind
    return statistic, float(stats.chi2.sf(statistic, df=2))


def traffic_light(breach_flags, confidence=0.99, last_n=250):
    flags = np.asarray(breach_flags, dtype=bool)[-last_n:]
    x = int(flags.sum())
    cumulative = stats.binom.cdf(x, len(flags), _alpha(confidence))
    if cumulative < 0.95:
        zone = "green"
    elif cumulative < 0.9999:
        zone = "yellow"
    else:
        zone = "red"
    return zone, x


def acerbi_szekely_z2(realized, var, es, confidence):
    r = np.asarray(realized, dtype=float)
    v = np.asarray(var, dtype=float)
    e = np.asarray(es, dtype=float)
    hit = -r > v
    losses = -r
    return float(1.0 - np.sum(losses[hit] / e[hit]) / (len(r) * _alpha(confidence)))


def summarize(realized, forecasts):
    records = []
    for method, confidence in forecasts.columns.droplevel("measure").unique():
        var = forecasts[(method, confidence, "var")]
        es = forecasts[(method, confidence, "es")]
        flags = breaches(realized, var)
        _, pof_p = kupiec_pof(flags, confidence)
        _, ind_p = christoffersen_independence(flags)
        _, cc_p = christoffersen_conditional_coverage(flags, confidence)
        zone, last_year = traffic_light(flags, confidence)
        records.append(
            {
                "method": method,
                "confidence": confidence,
                "observations": len(flags),
                "breaches": int(flags.sum()),
                "expected": len(flags) * _alpha(confidence),
                "breach_rate": flags.mean(),
                "kupiec_p": pof_p,
                "independence_p": ind_p,
                "conditional_coverage_p": cc_p,
                "breaches_last_250": last_year,
                "traffic_light": zone,
                "es_z2": acerbi_szekely_z2(realized, var, es, confidence) if es.notna().all() else np.nan,
            }
        )
    return pd.DataFrame(records)
