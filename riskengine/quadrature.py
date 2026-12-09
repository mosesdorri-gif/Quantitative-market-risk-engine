from functools import lru_cache

import numpy as np


def trapezoid(f, a, b, n):
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    return float(h * (0.5 * y[0] + y[1:-1].sum() + 0.5 * y[-1]))


def simpson(f, a, b, n):
    if n % 2:
        raise ValueError("Simpson's rule needs an even number of intervals")
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    return float(h / 3 * (y[0] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum() + y[-1]))


def _legendre_and_derivative(n, x):
    p_prev, p = np.ones_like(x), x.copy()
    for k in range(2, n + 1):
        p_prev, p = p, ((2 * k - 1) * x * p - (k - 1) * p_prev) / k
    derivative = n * (x * p - p_prev) / (x**2 - 1)
    return p, derivative


@lru_cache(maxsize=None)
def gauss_legendre_nodes(n, tol=1e-15, max_iter=100):
    if n == 1:
        return np.array([0.0]), np.array([2.0])
    i = np.arange(1, n + 1)
    x = np.cos(np.pi * (i - 0.25) / (n + 0.5))
    for _ in range(max_iter):
        p, dp = _legendre_and_derivative(n, x)
        step = p / dp
        x = x - step
        if np.max(np.abs(step)) < tol:
            break
    _, dp = _legendre_and_derivative(n, x)
    weights = 2 / ((1 - x**2) * dp**2)
    order = np.argsort(x)
    return x[order], weights[order]


def gauss_legendre(f, a, b, n):
    nodes, weights = gauss_legendre_nodes(n)
    x = 0.5 * (b - a) * nodes + 0.5 * (a + b)
    return float(0.5 * (b - a) * np.sum(weights * f(x)))


RULES = {"trapezoid": trapezoid, "simpson": simpson, "gauss_legendre": gauss_legendre}


def expected_shortfall_from_quantile(quantile, confidence, rule="gauss_legendre", n=64, lower=None):
    alpha = 1 - confidence
    if rule == "gauss_legendre":
        a = 0.0 if lower is None else lower
    else:
        a = alpha * 1e-8 if lower is None else lower
    integral = RULES[rule](quantile, a, alpha, n)
    return float(-integral / alpha)
