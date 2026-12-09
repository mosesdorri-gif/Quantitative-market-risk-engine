import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from riskengine.config import DEFAULT_WEIGHTS
from riskengine.ml import evaluate
from riskengine.ml.features import build_features, make_windows
from riskengine.ml.models import LSTMVolatility, PatchTSTVolatility, gaussian_nll
from riskengine.ml.train import WalkForwardConfig, baseline_forecasts, walk_forward_nn


@pytest.fixture(scope="module")
def prices():
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2016-01-01", periods=700)
    vol = 0.01 * np.exp(np.cumsum(rng.normal(0, 0.05, len(dates))))
    shocks = rng.normal(0, 1, (len(dates), 5)) * vol[:, None] * np.array([0.9, 1.4, 1.1, 0.9, 1.8])
    levels = 100 * np.exp(np.cumsum(shocks, axis=0))
    return pd.DataFrame(levels, index=dates, columns=["GLD", "QQQ", "SPY", "TLT", "XLE"])


def test_features_do_not_look_ahead(prices):
    features, target = build_features(prices, DEFAULT_WEIGHTS)
    cutoff = prices.index[400]
    altered = prices.copy()
    altered.loc[altered.index > cutoff] *= 1.5
    altered_features, _ = build_features(altered, DEFAULT_WEIGHTS)
    pd.testing.assert_frame_equal(features.loc[:cutoff], altered_features.loc[:cutoff])
    returns = (prices.pct_change() @ DEFAULT_WEIGHTS.reindex(prices.columns)) * 100
    assert np.isclose(target.iloc[0], returns.loc[features.index[1]])


def test_make_windows_ends_at_each_row():
    values = np.arange(20, dtype=float).reshape(10, 2)
    windows, ends = make_windows(values, 4)
    assert windows.shape == (7, 4, 2)
    assert np.array_equal(windows[-1], values[-4:])
    assert np.array_equal(ends, np.arange(3, 10))


def test_gaussian_nll_is_minimized_at_true_variance():
    y = torch.randn(20_000) * 2
    losses = {v: float(gaussian_nll(torch.full_like(y, np.log(v)), y)) for v in (1.0, 4.0, 9.0)}
    assert min(losses, key=losses.get) == 4.0


@pytest.mark.parametrize("cls", [LSTMVolatility, PatchTSTVolatility])
def test_models_forward_and_save_roundtrip(cls, tmp_path):
    torch.manual_seed(0)
    model = cls(7).eval()
    x = torch.randn(4, 60, 7)
    log_var, logit = model(x)
    assert log_var.shape == logit.shape == (4,)
    model.save_pretrained(tmp_path)
    loaded = cls.from_pretrained(tmp_path).eval()
    assert torch.allclose(loaded(x)[0], log_var)


def test_qlike_and_mincer_zarnowitz_prefer_true_volatility():
    rng = np.random.default_rng(0)
    sigma = 0.01 * np.exp(rng.normal(0, 0.4, 50_000))
    r = rng.standard_normal(len(sigma)) * sigma
    assert evaluate.qlike(r, sigma).mean() < evaluate.qlike(r, sigma * 1.3).mean()
    assert evaluate.qlike(r, sigma).mean() < evaluate.qlike(r, np.full_like(sigma, sigma.mean())).mean()
    mz = evaluate.mincer_zarnowitz(r, sigma)
    assert abs(mz["mz_slope"] - 1) < 0.1


def test_diebold_mariano_detects_better_forecast():
    rng = np.random.default_rng(1)
    sigma = 0.01 * np.exp(rng.normal(0, 0.4, 5_000))
    r = rng.standard_normal(len(sigma)) * sigma
    good, bad = evaluate.qlike(r, sigma), evaluate.qlike(r, np.full_like(sigma, sigma.mean()))
    stat, p = evaluate.diebold_mariano(good, bad)
    assert stat < 0 and p < 0.001
    assert evaluate.diebold_mariano(good, good) == (0.0, 1.0)


def test_walk_forward_only_forecasts_test_period(prices):
    config = WalkForwardConfig(
        first_test_date=str(prices.index[450].date()),
        retrain_every=100,
        seeds=(0,),
        max_epochs=2,
        sequence_length=20,
        model_kwargs={"hidden_size": 8, "num_layers": 1, "dropout": 0.0},
    )
    forecasts, residuals, log, _ = walk_forward_nn(prices, DEFAULT_WEIGHTS, "lstm", config, verbose=False)
    assert forecasts.index.min() > prices.index[450]
    assert forecasts.index.max() == prices.index[-1]
    assert (forecasts["sigma"] > 0).all() and forecasts["prob_up"].between(0, 1).all()
    assert len(residuals) == len(log) == 3


def test_baselines_and_filtered_var(prices):
    starts = [prices.index[400], prices.index[550]]
    sigmas, residuals, r = baseline_forecasts(prices, DEFAULT_WEIGHTS, starts)
    test = sigmas.loc[starts[0]:]
    assert test.notna().all().all()
    frame = evaluate.var_es_forecasts(test, residuals, starts)
    assert set(frame.columns.get_level_values("method")) == {
        "ewma", "garch", "rolling_normal", "ewma_filtered", "garch_filtered", "rolling_normal_filtered"
    }
    for method in frame.columns.get_level_values("method").unique():
        assert (frame[(method, 0.99, "es")] > frame[(method, 0.99, "var")]).all()


def test_bounded_log_variance_stays_within_bound_of_anchor():
    from riskengine.ml.models import bounded_log_variance

    raw = torch.tensor([-1e6, -1.0, 0.0, 1.0, 1e6])
    base = torch.full_like(raw, 2.0)
    out = bounded_log_variance(raw, base, 2.0)
    assert torch.all(out >= 0.0) and torch.all(out <= 4.0)
    assert out[2] == 2.0
