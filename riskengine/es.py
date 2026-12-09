import numpy as np
import pandas as pd
from scipy import stats

from riskengine.var import _alpha, ewma_volatility, fit_student_t


def historical_es(returns, confidence=0.99):
    r = np.asarray(returns)
    threshold = np.quantile(r, _alpha(confidence))
    return float(-r[r <= threshold].mean())


def normal_es_from_moments(mean, std, confidence=0.99):
    alpha = _alpha(confidence)
    z = stats.norm.ppf(alpha)
    return float(-(mean - std * stats.norm.pdf(z) / alpha))


def normal_es(returns, confidence=0.99):
    r = np.asarray(returns)
    return normal_es_from_moments(r.mean(), r.std(ddof=1), confidence)


def student_t_es_from_params(dof, loc, scale, confidence=0.99):
    alpha = _alpha(confidence)
    q = stats.t.ppf(alpha, dof)
    tail = stats.t.pdf(q, dof) * (dof + q**2) / ((dof - 1) * alpha)
    return float(-(loc - scale * tail))


def student_t_es(returns, confidence=0.99):
    return student_t_es_from_params(*fit_student_t(returns), confidence)


def filtered_historical_es(returns, confidence=0.99, lam=0.94):
    r = pd.Series(returns, dtype=float)
    sigma = ewma_volatility(r, lam)
    standardized = (r / sigma).to_numpy()
    sigma_next = np.sqrt(lam * sigma.iloc[-1] ** 2 + (1 - lam) * r.iloc[-1] ** 2)
    threshold = np.quantile(standardized, _alpha(confidence))
    return float(-standardized[standardized <= threshold].mean() * sigma_next)


def cornish_fisher_es_from_moments(mean, std, skew, excess_kurtosis, confidence=0.99, nodes=64):
    from riskengine.quadrature import expected_shortfall_from_quantile
    from riskengine.var import cornish_fisher_quantile

    def quantile(u):
        return mean + std * cornish_fisher_quantile(stats.norm.ppf(u), skew, excess_kurtosis)

    return expected_shortfall_from_quantile(quantile, confidence, "gauss_legendre", nodes)


def cornish_fisher_es(returns, confidence=0.99):
    r = np.asarray(returns)
    return cornish_fisher_es_from_moments(r.mean(), r.std(ddof=1), stats.skew(r), stats.kurtosis(r), confidence)


def ewma_es(returns, confidence=0.99, lam=0.94):
    r = pd.Series(returns, dtype=float)
    sigma_next = np.sqrt(lam * ewma_volatility(r, lam).iloc[-1] ** 2 + (1 - lam) * r.iloc[-1] ** 2)
    return normal_es_from_moments(0.0, sigma_next, confidence)
