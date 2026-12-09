import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from riskengine.config import DEFAULT_WEIGHTS, PORTFOLIO_VALUE
from riskengine.data import load_prices
from riskengine.ml import evaluate
from riskengine.ml.train import WalkForwardConfig, baseline_forecasts, walk_forward_nn

NN_MODELS = ("lstm", "patchtst")
VARIANTS = {
    "lstm": ("lstm", "none", 5.0),
    "lstm_hybrid": ("lstm", "ewma", 2.0),
    "patchtst": ("patchtst", "none", 5.0),
    "patchtst_hybrid": ("patchtst", "ewma", 2.0),
}


def save_model(directory, model, scaler, feature_names, config):
    directory = Path(directory)
    model.save_pretrained(directory)
    with open(directory / "preprocessing.json", "w") as fh:
        json.dump(
            {
                "feature_names": feature_names,
                "feature_mean": scaler.mean.tolist(),
                "feature_std": scaler.std.tolist(),
                "sequence_length": config.sequence_length,
                "return_scale": 100.0,
                "anchor": config.anchor,
                "log_variance_bound": config.log_variance_bound,
                "outputs": ["raw log-variance adjustment", "logit of next-day return being positive"],
                "log_variance": "base + bound * tanh(raw / bound), where base is 2 * log_ewma_vol when anchor is ewma, otherwise the training mean of log squared returns",
            },
            fh,
            indent=2,
        )


def tableau_export(returns, sigmas, var_es, probabilities, portfolio_value):
    rows = []
    for method in var_es.columns.get_level_values("method").unique():
        base = method.replace("_filtered", "")
        frame = pd.DataFrame(
            {
                "date": var_es.index,
                "model": base,
                "var_method": "filtered" if method.endswith("_filtered") else "normal",
                "realized_return": returns.reindex(var_es.index).to_numpy(),
                "forecast_vol": sigmas[base].to_numpy(),
                "forecast_vol_annual": sigmas[base].to_numpy() * np.sqrt(252),
                "realized_abs_return": returns.reindex(var_es.index).abs().to_numpy(),
            }
        )
        for c in sorted(var_es[method].columns.get_level_values("confidence").unique()):
            tag = f"{c * 100:g}".replace(".", "_")
            frame[f"var_{tag}"] = var_es[(method, c, "var")].to_numpy()
            frame[f"es_{tag}"] = var_es[(method, c, "es")].to_numpy()
            frame[f"breach_{tag}"] = (-frame["realized_return"] > frame[f"var_{tag}"]).astype(int)
        frame["var_99_usd"] = frame["var_99"] * portfolio_value
        frame["prob_up"] = probabilities[base].to_numpy() if base in probabilities else np.nan
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def run(output="results/ml", model_dir="models", config=None, models=tuple(VARIANTS), weights=DEFAULT_WEIGHTS):
    torch.set_num_threads(max(1, torch.get_num_threads()))
    config = config or WalkForwardConfig()
    output, model_dir = Path(output), Path(model_dir)
    output.mkdir(parents=True, exist_ok=True)
    prices = load_prices()

    nn_sigmas, nn_probs, nn_residuals, logs = {}, {}, {}, []
    for name in models:
        architecture, anchor, bound = VARIANTS[name]
        variant_config = replace(config, anchor=anchor, log_variance_bound=bound)
        forecasts, residuals, log, (model, scaler, feature_names) = walk_forward_nn(prices, weights, architecture, variant_config)
        log["model"] = name
        nn_sigmas[name] = forecasts["sigma"]
        nn_probs[name] = forecasts["prob_up"]
        nn_residuals[name] = residuals
        logs.append(log)
        save_model(model_dir / name, model, scaler, feature_names, variant_config)

    block_starts = sorted(next(iter(nn_residuals.values())).keys())
    base_sigmas, base_residuals, returns = baseline_forecasts(prices, weights, block_starts)
    test_index = next(iter(nn_sigmas.values())).index
    sigmas = pd.concat([pd.DataFrame(nn_sigmas), base_sigmas.reindex(test_index)], axis=1)
    residuals = {**nn_residuals, **base_residuals}
    realized = returns.reindex(test_index)

    metrics = evaluate.forecast_metrics(realized, sigmas)
    var_es = evaluate.var_es_forecasts(sigmas, residuals, block_starts)
    backtest_table = evaluate.var_backtest(realized, var_es)
    probabilities = pd.DataFrame(nn_probs)
    train_up_rate = float((returns[returns.index < block_starts[0]] > 0).mean())
    direction = evaluate.direction_metrics(realized, probabilities, train_up_rate)

    metrics.to_csv(output / "forecast_metrics.csv")
    backtest_table.to_csv(output / "var_backtest.csv", index=False)
    direction.to_csv(output / "direction_metrics.csv")
    pd.concat(logs).to_csv(output / "training_log.csv", index=False)
    tableau_export(realized, sigmas, var_es, probabilities, PORTFOLIO_VALUE).to_csv(
        output / "forecasts_tableau.csv", index=False, float_format="%.6g"
    )
    with open(output / "config.json", "w") as fh:
        json.dump({**asdict(config), "seeds": list(config.seeds), "test_start": str(test_index[0].date()), "test_end": str(test_index[-1].date()), "test_days": len(test_index)}, fh, indent=2)
    return {"metrics": metrics, "backtest": backtest_table, "direction": direction}


def main():
    parser = argparse.ArgumentParser(description="Walk-forward LSTM and PatchTST volatility forecasts against EWMA and GARCH")
    parser.add_argument("--output", default="results/ml")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--seeds", type=int, default=3, help="number of seeds averaged in each ensemble")
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--models", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    args = parser.parse_args()
    config = WalkForwardConfig(seeds=tuple(range(args.seeds)), max_epochs=args.max_epochs)
    results = run(args.output, args.model_dir, config, tuple(args.models))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for name, frame in results.items():
            print(f"\n{name}\n{frame}")


if __name__ == "__main__":
    main()
