import numpy as np
import pandas as pd
from scipy import stats

from riskengine import backtest

CONFIDENCE_LEVELS = (0.95, 0.975, 0.99)
SCALE = 100.0


def qlike(returns, sigma):
    h = (np.asarray(sigma) * SCALE) ** 2
    return np.log(h) + (np.asarray(returns) * SCALE) ** 2 / h


def squared_error(returns, sigma):
    return ((np.asarray(returns) * SCALE) ** 2 - (np.asarray(sigma) * SCALE) ** 2) ** 2


def mincer_zarnowitz(returns, sigma):
    y = (np.asarray(returns) * SCALE) ** 2
    x = (np.asarray(sigma) * SCALE) ** 2
    slope, intercept, r_value, _, _ = stats.linregress(x, y)
    return {"mz_intercept": intercept, "mz_slope": slope, "mz_r2": r_value**2}


def newey_west_variance(d, lags):
    d = np.asarray(d) - np.mean(d)
    n = len(d)
    variance = d @ d / n
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        variance += 2 * weight * (d[lag:] @ d[:-lag]) / n
    return variance


def diebold_mariano(loss_a, loss_b, lags=5):
    d = np.asarray(loss_a) - np.asarray(loss_b)
    variance = newey_west_variance(d, lags)
    if variance <= 0:
        return 0.0, 1.0
    statistic = d.mean() / np.sqrt(variance / len(d))
    return float(statistic), float(2 * stats.norm.sf(abs(statistic)))


def forecast_metrics(returns, sigmas, benchmark="garch"):
    rows = []
    bench_loss = qlike(returns, sigmas[benchmark])
    for model in sigmas.columns:
        loss = qlike(returns, sigmas[model])
        dm, p = diebold_mariano(loss, bench_loss) if model != benchmark else (np.nan, np.nan)
        rows.append(
            {
                "model": model,
                "qlike": loss.mean(),
                "mse": squared_error(returns, sigmas[model]).mean(),
                **mincer_zarnowitz(returns, sigmas[model]),
                f"dm_vs_{benchmark}": dm,
                f"dm_p_vs_{benchmark}": p,
            }
        )
    return pd.DataFrame(rows).set_index("model")


def _residual_tail(z, confidence):
    q = np.quantile(z, 1 - confidence)
    return -q, -z[z <= q].mean()


def var_es_forecasts(sigmas, residuals, block_starts, confidence_levels=CONFIDENCE_LEVELS):
    columns = {}
    block_index = np.searchsorted(np.asarray(block_starts, dtype="datetime64[ns]"), sigmas.index.values, side="right") - 1
    for model in sigmas.columns:
        sigma = sigmas[model].to_numpy()
        for c in confidence_levels:
            z = stats.norm.ppf(1 - c)
            columns[(model, c, "var")] = -z * sigma
            columns[(model, c, "es")] = sigma * stats.norm.pdf(z) / (1 - c)
            tails = np.array([_residual_tail(residuals[model][start], c) for start in block_starts])
            columns[(f"{model}_filtered", c, "var")] = tails[block_index, 0] * sigma
            columns[(f"{model}_filtered", c, "es")] = tails[block_index, 1] * sigma
    frame = pd.DataFrame(columns, index=sigmas.index)
    frame.columns = pd.MultiIndex.from_tuples(frame.columns, names=["method", "confidence", "measure"])
    return frame


def var_backtest(returns, forecasts):
    return backtest.summarize(returns, forecasts)


def direction_metrics(returns, probabilities, train_up_rate):
    from sklearn.metrics import log_loss, roc_auc_score

    up = (np.asarray(returns) > 0).astype(int)
    rows = []
    for model in probabilities.columns:
        p = np.clip(probabilities[model].to_numpy(), 1e-6, 1 - 1e-6)
        rows.append(
            {
                "model": model,
                "accuracy": ((p > 0.5) == up).mean(),
                "auc": roc_auc_score(up, p),
                "log_loss": log_loss(up, p),
                "brier": np.mean((p - up) ** 2),
            }
        )
    constant = np.full(len(up), train_up_rate)
    rows.append(
        {
            "model": "always_up_baseline",
            "accuracy": up.mean(),
            "auc": 0.5,
            "log_loss": log_loss(up, constant),
            "brier": np.mean((constant - up) ** 2),
        }
    )
    table = pd.DataFrame(rows).set_index("model")
    n = len(up)
    base = up.mean()
    table["accuracy_p_vs_always_up"] = [
        stats.binomtest(int(round(a * n)), n, base, alternative="greater").pvalue for a in table["accuracy"]
    ]
    return table
