import numpy as np
import pandas as pd
import pytest

from riskengine.config import TICKERS


@pytest.fixture
def synthetic_prices():
    rng = np.random.default_rng(0)
    n = 900
    corr = np.full((5, 5), 0.3) + 0.7 * np.eye(5)
    vols = np.array([0.011, 0.014, 0.009, 0.009, 0.018])
    cov = corr * np.outer(vols, vols)
    log_r = rng.multivariate_normal(np.full(5, 0.0003), cov, size=n)
    dates = pd.bdate_range("2019-01-01", periods=n + 1)
    levels = 100 * np.exp(np.vstack([np.zeros(5), np.cumsum(log_r, axis=0)]))
    return pd.DataFrame(levels, index=dates, columns=sorted(TICKERS))
