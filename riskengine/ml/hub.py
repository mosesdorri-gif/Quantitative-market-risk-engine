import argparse
import json
import os
from pathlib import Path

import pandas as pd

MODEL_CARD = """---
library_name: pytorch
tags:
- finance
- volatility-forecasting
- value-at-risk
- time-series
- {architecture_tag}
---

# {title}

Next-day volatility forecaster for a five-ETF portfolio (SPY 30%, QQQ 20%, TLT 20%, GLD 15%, XLE 15%), trained as part of the [Quantitative Market Risk Engine]({repo_url}).

## Model

- **Architecture:** {architecture}
- **Inputs:** the last {sequence_length} trading days of {n_features} features: portfolio return, absolute return, 5-, 22- and 66-day realized volatility, EWMA volatility and the five asset returns. They are standardized with the statistics in `preprocessing.json`.
- **Outputs:** a log-variance adjustment and an up/down logit. Variance is `base + bound * tanh(raw / bound)`, where the base is {base_description}.
- **Loss:** Gaussian negative log-likelihood (equivalent to QLIKE), plus 0.2 × binary cross-entropy for direction.
- **Training:** walk-forward. It is retrained every 252 trading days on all earlier data, with early stopping on the last 20% of each training window. Each forecast is a 3-seed ensemble. The weights uploaded here come from the final training window (data up to January 2025).

## Out-of-sample results, {test_start} to {test_end} ({test_days} days)

| Model | QLIKE | Mincer–Zarnowitz R² | Diebold–Mariano vs GARCH (p) |
|---|---|---|---|
{metrics_rows}

Lower QLIKE is better. A negative Diebold–Mariano statistic means the model beats GARCH(1,1).

## Usage

```python
from riskengine.ml.models import {class_name}
model = {class_name}.from_pretrained("{repo_id}")
```

## Limitations

Daily closes only, one portfolio and one market regime history. This is for research and education, not trading or capital decisions.
"""


def model_card(name, repo_id, results_dir, repo_url):
    metrics = pd.read_csv(Path(results_dir) / "forecast_metrics.csv", index_col=0)
    config = json.loads((Path(results_dir) / "config.json").read_text())
    preprocessing = json.loads((Path("models") / name / "preprocessing.json").read_text())
    rows = "\n".join(
        f"| {model} | {row.qlike:.3f} | {row.mz_r2:.3f} | "
        + ("benchmark" if pd.isna(row.dm_vs_garch) else f"{row.dm_vs_garch:+.2f} ({row.dm_p_vs_garch:.3f})")
        + " |"
        for model, row in metrics.iterrows()
    )
    lstm = name.startswith("lstm")
    return MODEL_CARD.format(
        title=f"{name} volatility forecaster",
        architecture="2-layer LSTM, 64 hidden units" if lstm else "PatchTST encoder from Hugging Face transformers (patch length 10, stride 5, d_model 32, 2 layers) with a linear head",
        architecture_tag="lstm" if lstm else "patchtst",
        repo_url=repo_url,
        sequence_length=preprocessing["sequence_length"],
        n_features=len(preprocessing["feature_names"]),
        base_description="the EWMA (λ = 0.94) log variance, so the network learns a correction to RiskMetrics" if preprocessing["anchor"] == "ewma" else "the training mean of log squared returns",
        test_start=config["test_start"],
        test_end=config["test_end"],
        test_days=config["test_days"],
        metrics_rows=rows,
        class_name="LSTMVolatility" if lstm else "PatchTSTVolatility",
        repo_id=repo_id,
    )


def push_models(namespace, names, results_dir="results/ml", repo_url="https://github.com/mosesdorri-gif/Quantitative-market-risk-engine", private=False):
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    for name in names:
        repo_id = f"{namespace}/riskengine-{name.replace('_', '-')}"
        folder = Path("models") / name
        (folder / "README.md").write_text(model_card(name, repo_id, results_dir, repo_url))
        api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(folder_path=folder, repo_id=repo_id, repo_type="model")
        print(f"https://huggingface.co/{repo_id}")


DATASET_CARD = """---
tags:
- finance
- time-series
- volatility
- value-at-risk
pretty_name: ETF portfolio prices and volatility forecasts
---

# ETF portfolio prices and volatility forecasts

Data behind the [Quantitative Market Risk Engine]({repo_url}).

| File | Contents |
|---|---|
| `prices.csv` | Daily adjusted closes for SPY, QQQ, TLT, GLD and XLE, 2015-01-02 to 2025-12-31 (source: Yahoo Finance via yfinance) |
| `forecasts.csv` | Out-of-sample next-day volatility, VaR and ES forecasts, 2018–2025, one row per day × model × quantile method, for LSTM, PatchTST, their EWMA hybrids, GARCH(1,1), EWMA and 250-day rolling volatility |

Models: {model_links}

```python
from datasets import load_dataset
forecasts = load_dataset("{repo_id}", data_files="forecasts.csv")["train"].to_pandas()
```
"""


def push_dataset(namespace, model_names=(), results_dir="results/ml", repo_url="https://github.com/mosesdorri-gif/Quantitative-market-risk-engine", private=False):
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    repo_id = f"{namespace}/riskengine-etf-volatility"
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    links = ", ".join(
        f"[{name}](https://huggingface.co/{namespace}/riskengine-{name.replace('_', '-')})" for name in model_names
    )
    card = DATASET_CARD.format(repo_url=repo_url, repo_id=repo_id, model_links=links or "see the GitHub repository")
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo_id, repo_type="dataset")
    api.upload_file(path_or_fileobj="data/prices.csv", path_in_repo="prices.csv", repo_id=repo_id, repo_type="dataset")
    api.upload_file(path_or_fileobj=str(Path(results_dir) / "forecasts_tableau.csv"), path_in_repo="forecasts.csv", repo_id=repo_id, repo_type="dataset")
    print(f"https://huggingface.co/datasets/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description="Publish the trained models and dataset to the Hugging Face Hub")
    parser.add_argument("namespace", help="your Hugging Face username or organization")
    parser.add_argument("--models", nargs="+", default=["lstm_hybrid", "patchtst_hybrid"])
    parser.add_argument("--skip-dataset", action="store_true")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    push_models(args.namespace, args.models, private=args.private)
    if not args.skip_dataset:
        push_dataset(args.namespace, args.models, private=args.private)


if __name__ == "__main__":
    main()
