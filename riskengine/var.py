import numpy as np
import pandas as pd
from scipy import stats

MIN_T_DOF = 2.1
MAX_T_DOF = 200.0


def _alpha(confidence):
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    return 1.0 - confidence


def historical_var(returns, confidence=0.99):
    return float(-np.quantile(np.asarray(returns), _alpha(confidence)))


def normal_var_from_moments(mean, std, confidence=0.99):
    return float(-(mean + stats.norm.ppf(_alpha(confidence)) * std))


def normal_var(returns, confidence=0.99):
    r = np.asarray(returns)
    return normal_var_from_moments(r.mean(), r.std(ddof=1), confidence)


def fit_student_t(returns):
    dof, loc, scale = stats.t.fit(np.asarray(returns))
    return float(np.clip(dof, MIN_T_DOF, MAX_T_DOF)), float(loc), float(scale)


def student_t_var_from_params(dof, loc, scale, confidence=0.99):
    return float(-(loc + scale * stats.t.ppf(_alpha(confidence), dof)))


def student_t_var(returns, confidence=0.99):
    return student_t_var_from_params(*fit_student_t(returns), confidence)


def cornish_fisher_quantile(z, skew, excess_kurtosis):
    return (
        z
        + (z**2 - 1) * skew / 6
        + (z**3 - 3 * z) * excess_kurtosis / 24
        - (2 * z**3 - 5 * z) * skew**2 / 36
    )


def cornish_fisher_var(returns, confidence=0.99):
    r = np.asarray(returns)
    z = stats.norm.ppf(_alpha(confidence))
    z_cf = cornish_fisher_quantile(z, stats.skew(r), stats.kurtosis(r))
    return float(-(r.mean() + z_cf * r.std(ddof=1)))


def ewma_volatility(returns, lam=0.94, seed_window=30):
    r = pd.Series(returns, dtype=float)
    variance = np.empty(len(r))
    variance[0] = r.iloc[:seed_window].var(ddof=1)
    values = r.to_numpy()
    for t in range(1, len(r)):
        variance[t] = lam * variance[t - 1] + (1 - lam) * values[t - 1] ** 2
    return pd.Series(np.sqrt(variance), index=r.index, name="ewma_vol")


def ewma_var(returns, confidence=0.99, lam=0.94):
    r = pd.Series(returns, dtype=float)
    sigma_next = np.sqrt(lam * ewma_volatility(r, lam).iloc[-1] ** 2 + (1 - lam) * r.iloc[-1] ** 2)
    return float(-stats.norm.ppf(_alpha(confidence)) * sigma_next)


def filtered_historical_var(returns, confidence=0.99, lam=0.94):
    r = pd.Series(returns, dtype=float)
    sigma = ewma_volatility(r, lam)
    standardized = r / sigma
    sigma_next = np.sqrt(lam * sigma.iloc[-1] ** 2 + (1 - lam) * r.iloc[-1] ** 2)
    return float(-np.quantile(standardized, _alpha(confidence)) * sigma_next)


def scale_to_horizon(one_day_var, horizon_days):
    return one_day_var * np.sqrt(horizon_days)


def to_dollars(risk_fraction, portfolio_value):
    return risk_fraction * portfolio_value
