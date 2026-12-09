from pathlib import Path

import pytest

from riskengine.ml import hub

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(not (ROOT / "results/ml/forecast_metrics.csv").exists(), reason="ML results not generated")
def test_model_card_renders_results(monkeypatch):
    monkeypatch.chdir(ROOT)
    card = hub.model_card("lstm_hybrid", "someone/riskengine-lstm-hybrid", "results/ml", "https://github.com/example/repo")
    assert card.startswith("---\n")
    assert "| garch |" in card and "benchmark" in card
    assert "LSTMVolatility.from_pretrained(\"someone/riskengine-lstm-hybrid\")" in card
    assert "{" not in card.split("```python")[0]


def test_dataset_card_formats():
    card = hub.DATASET_CARD.format(repo_url="u", repo_id="a/b", model_links="x")
    assert 'load_dataset("a/b"' in card
