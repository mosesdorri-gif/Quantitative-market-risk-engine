import json
import re

from riskengine.dashboard import build_payload, write_dashboard


def test_payload_covers_every_method_and_confidence():
    payload = build_payload("tableau")
    daily = payload["daily"]
    assert len(payload["methods"]) == 8
    for method in payload["methods"]:
        for confidence in ("0.95", "0.975", "0.99"):
            assert len(daily["var"][method][confidence]) == len(daily["dates"])
    assert len(payload["scorecard"]) == 24
    assert {row["verdict"] for row in payload["scorecard"]} <= {"Pass", "Clusters", "Fail"}


def test_breaches_match_backtest_summary():
    payload = build_payload("tableau")
    daily = payload["daily"]
    row = next(r for r in payload["scorecard"] if r["method"] == "Filtered historical" and r["confidence"] == "0.975")
    var = daily["var"]["Filtered historical"]["0.975"]
    breaches = sum(loss > v for loss, v in zip(daily["loss"], var))
    assert abs(breaches - row["breaches"]) <= 2


def test_written_page_embeds_valid_json(tmp_path):
    path = write_dashboard("tableau", tmp_path / "index.html", "https://public.tableau.com/app/profile/x")
    html = path.read_text(encoding="utf-8")
    match = re.search(r"const DATA = (\{.*?\});\n", html, re.S)
    assert match
    assert json.loads(match.group(1))["kpis"]["max_drawdown"] < 0
    assert "Open the Tableau Public version" in html
    assert "__DATA__" not in html
