import numpy as np
import pandas as pd

from riskengine.portfolio import align_weights, simple_returns
from riskengine.var import ewma_volatility

SCALE = 100.0


def build_features(prices, weights):
    asset = simple_returns(prices)
    w = align_weights(weights, asset.columns)
    r = (asset @ w).rename("portfolio")
    r2 = r**2
    features = pd.DataFrame(index=r.index)
    features["return"] = r * SCALE
    features["abs_return"] = r.abs() * SCALE
    for window in (5, 22, 66):
        features[f"log_rv_{window}"] = 0.5 * np.log(r2.rolling(window).mean() * SCALE**2 + 1e-6)
    sigma = ewma_volatility(r)
    next_ewma = np.sqrt(0.94 * sigma**2 + 0.06 * r2)
    features["log_ewma_vol"] = np.log(next_ewma * SCALE)
    for ticker in asset.columns:
        features[f"ret_{ticker}"] = asset[ticker] * SCALE
    features = features.dropna()
    target = r.shift(-1).reindex(features.index) * SCALE
    return features, target


def make_windows(values, sequence_length):
    n, f = values.shape
    idx = np.arange(sequence_length - 1, n)
    windows = np.lib.stride_tricks.sliding_window_view(values, (sequence_length, f))[:, 0]
    return windows.astype(np.float32), idx


class Standardizer:
    def fit(self, values):
        self.mean = values.mean(axis=0)
        self.std = values.std(axis=0) + 1e-8
        return self

    def transform(self, values):
        return (values - self.mean) / self.std
