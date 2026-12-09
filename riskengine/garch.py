from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.signal import lfilter

SCALE = 100.0
PARAM_NAMES = ("mu", "omega", "alpha", "beta")


@dataclass
class GarchFit:
    mu: float
    omega: float
    alpha: float
    beta: float
    std_errors: dict
    log_likelihood: float
    iterations: int
    converged: bool
    last_residual: float
    last_variance: float

    @property
    def persistence(self):
        return self.alpha + self.beta

    @property
    def long_run_variance(self):
        return self.omega / (1 - self.persistence)

    @property
    def half_life(self):
        return np.log(0.5) / np.log(self.persistence)

    def params(self):
        return {"mu": self.mu, "omega": self.omega, "alpha": self.alpha, "beta": self.beta}


def _feasible(theta):
    _, omega, alpha, beta = theta
    return omega > 0 and alpha >= 0 and beta >= 0 and alpha + beta < 1


def conditional_variance(residuals, omega, alpha, beta, initial_variance=None):
    e2 = np.asarray(residuals, dtype=float) ** 2
    s0 = e2.mean() if initial_variance is None else initial_variance
    drive = np.empty_like(e2)
    drive[0] = s0
    drive[1:] = omega + alpha * e2[:-1]
    variance = np.empty_like(e2)
    variance[0] = s0
    variance[1:] = lfilter([1.0], [1.0, -beta], drive[1:], zi=[beta * s0])[0]
    return variance


def log_likelihood(theta, returns):
    if not _feasible(theta):
        return -np.inf
    mu, omega, alpha, beta = theta
    e = returns - mu
    variance = conditional_variance(e, omega, alpha, beta)
    return float(-0.5 * np.sum(np.log(2 * np.pi) + np.log(variance) + e**2 / variance))


def _steps(theta):
    return 1e-4 * np.maximum(np.abs(theta), 1e-2)


def numerical_gradient(f, theta):
    h = _steps(theta)
    f0 = f(theta)
    grad = np.empty_like(theta)
    for i in range(len(theta)):
        up, down = theta.copy(), theta.copy()
        up[i] += h[i]
        down[i] -= h[i]
        f_up, f_down = f(up), f(down)
        if np.isfinite(f_up) and np.isfinite(f_down):
            grad[i] = (f_up - f_down) / (2 * h[i])
        elif np.isfinite(f_up):
            grad[i] = (f_up - f0) / h[i]
        elif np.isfinite(f_down):
            grad[i] = (f0 - f_down) / h[i]
        else:
            grad[i] = 0.0
    return grad


def numerical_hessian(f, theta):
    n = len(theta)
    h = _steps(theta)
    f0 = f(theta)
    hess = np.empty((n, n))
    for i in range(n):
        for j in range(i, n):
            if i == j:
                up, down = theta.copy(), theta.copy()
                up[i] += h[i]
                down[i] -= h[i]
                hess[i, i] = (f(up) - 2 * f0 + f(down)) / h[i] ** 2
            else:
                pp, pm, mp, mm = (theta.copy() for _ in range(4))
                pp[i] += h[i]; pp[j] += h[j]
                pm[i] += h[i]; pm[j] -= h[j]
                mp[i] -= h[i]; mp[j] += h[j]
                mm[i] -= h[i]; mm[j] -= h[j]
                hess[i, j] = hess[j, i] = (f(pp) - f(pm) - f(mp) + f(mm)) / (4 * h[i] * h[j])
    return hess


def _search_direction(grad, hess):
    if np.all(np.isfinite(hess)) and np.all(np.linalg.eigvalsh(hess) < 0):
        return -np.linalg.solve(hess, grad)
    return grad / max(1.0, np.linalg.norm(grad))


def fit_garch(returns, max_iter=200, tol=1e-9, initial=None):
    r = np.asarray(returns, dtype=float) * SCALE
    f = lambda theta: log_likelihood(theta, r)
    var = r.var()
    theta = np.array(initial if initial is not None else [r.mean(), 0.05 * var, 0.05, 0.90], dtype=float)
    ll = f(theta)
    converged = False
    iterations = 0
    for iterations in range(1, max_iter + 1):
        grad = numerical_gradient(f, theta)
        direction = _search_direction(grad, numerical_hessian(f, theta))
        step = 1.0
        while step > 1e-12:
            candidate = theta + step * direction
            candidate_ll = f(candidate)
            if candidate_ll > ll:
                break
            step *= 0.5
        else:
            converged = np.max(np.abs(grad * np.maximum(np.abs(theta), 1e-2))) < 1e-3
            break
        improvement = candidate_ll - ll
        theta, ll = candidate, candidate_ll
        if improvement < tol:
            converged = True
            break

    hess = numerical_hessian(f, theta)
    try:
        covariance = np.linalg.inv(-hess)
        se_scaled = np.sqrt(np.clip(np.diag(covariance), 0, None))
    except np.linalg.LinAlgError:
        se_scaled = np.full(4, np.nan)

    unscale = np.array([SCALE, SCALE**2, 1.0, 1.0])
    mu, omega, alpha, beta = theta / unscale
    se = se_scaled / unscale
    e = np.asarray(returns, dtype=float) - mu
    variance = conditional_variance(e * SCALE, *theta[1:]) / SCALE**2
    return GarchFit(
        mu=float(mu),
        omega=float(omega),
        alpha=float(alpha),
        beta=float(beta),
        std_errors=dict(zip(PARAM_NAMES, se.tolist())),
        log_likelihood=float(ll - len(r) * np.log(SCALE)),
        iterations=iterations,
        converged=bool(converged),
        last_residual=float(e[-1]),
        last_variance=float(variance[-1]),
    )


def forecast_variance(fit, horizon=1):
    next_variance = fit.omega + fit.alpha * fit.last_residual**2 + fit.beta * fit.last_variance
    steps = np.arange(horizon)
    return fit.long_run_variance + fit.persistence**steps * (next_variance - fit.long_run_variance)


def one_step_variance(returns, fit):
    e = np.asarray(returns, dtype=float) - fit.mu
    variance = conditional_variance(e, fit.omega, fit.alpha, fit.beta)
    return float(fit.omega + fit.alpha * e[-1] ** 2 + fit.beta * variance[-1])


def garch_var(fit, confidence=0.99, horizon=1):
    sigma = np.sqrt(forecast_variance(fit, horizon).sum())
    return float(-(fit.mu * horizon + stats.norm.ppf(1 - confidence) * sigma))


def garch_es(fit, confidence=0.99, horizon=1):
    alpha = 1 - confidence
    sigma = np.sqrt(forecast_variance(fit, horizon).sum())
    return float(-(fit.mu * horizon - sigma * stats.norm.pdf(stats.norm.ppf(alpha)) / alpha))


def simulate_garch(n, mu, omega, alpha, beta, rng=None, burn=500):
    rng = np.random.default_rng(rng)
    z = rng.standard_normal(n + burn)
    variance = omega / (1 - alpha - beta)
    out = np.empty(n + burn)
    for t in range(n + burn):
        e = np.sqrt(variance) * z[t]
        out[t] = mu + e
        variance = omega + alpha * e**2 + beta * variance
    return out[burn:]
