from dataclasses import dataclass

import numpy as np


@dataclass
class RootResult:
    root: float
    iterations: int
    converged: bool
    newton_steps: int
    bisection_steps: int


def bisection(f, lo, hi, tol=1e-12, max_iter=200):
    f_lo, f_hi = f(lo), f(hi)
    if np.sign(f_lo) == np.sign(f_hi):
        raise ValueError("f(lo) and f(hi) must have opposite signs")
    for i in range(1, max_iter + 1):
        mid = 0.5 * (lo + hi)
        f_mid = f(mid)
        if f_mid == 0 or 0.5 * (hi - lo) < tol:
            return RootResult(mid, i, True, 0, i)
        if np.sign(f_mid) == np.sign(f_lo):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return RootResult(0.5 * (lo + hi), max_iter, False, 0, max_iter)


def newton_bisection(f, fprime, lo, hi, x0=None, tol=1e-12, max_iter=100):
    f_lo, f_hi = f(lo), f(hi)
    if np.sign(f_lo) == np.sign(f_hi):
        raise ValueError("f(lo) and f(hi) must have opposite signs")
    x = 0.5 * (lo + hi) if x0 is None else float(x0)
    newton_steps = bisection_steps = 0
    for i in range(1, max_iter + 1):
        fx = f(x)
        if abs(fx) < tol:
            return RootResult(x, i, True, newton_steps, bisection_steps)
        if np.sign(fx) == np.sign(f_lo):
            lo, f_lo = x, fx
        else:
            hi = x
        slope = fprime(x)
        candidate = x - fx / slope if slope != 0 else np.nan
        if np.isfinite(candidate) and lo < candidate < hi:
            step = abs(candidate - x)
            x = candidate
            newton_steps += 1
        else:
            step = 0.5 * (hi - lo)
            x = 0.5 * (lo + hi)
            bisection_steps += 1
        if step < tol:
            return RootResult(x, i, True, newton_steps, bisection_steps)
    return RootResult(x, max_iter, False, newton_steps, bisection_steps)
