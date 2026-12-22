import argparse
import json
from pathlib import Path

import pandas as pd

TABLEAU_DIR = Path("tableau")
OUTPUT = Path("docs/index.html")
PLOTLY_CDN = "https://cdn.plot.ly/plotly-4.1.1.min.js"
METHOD_ORDER = [
    "Historical",
    "Normal",
    "Student-t",
    "Cornish-Fisher",
    "EWMA",
    "Filtered historical",
    "Monte Carlo",
    "GARCH(1,1)",
]
VOL_MODELS = ["GARCH(1,1)", "LSTM hybrid", "PatchTST hybrid"]
TICKERS = ["SPY", "QQQ", "TLT", "GLD", "XLE"]


def _read(directory, name):
    return pd.read_csv(Path(directory) / f"{name}.csv")


def _verdict(row):
    if row["Passes Conditional Coverage"]:
        return "Pass"
    if row["Passes Kupiec"]:
        return "Clusters"
    return "Fail"


def build_payload(directory=TABLEAU_DIR):
    daily = _read(directory, "daily_risk")
    dates = sorted(daily["Date"].unique())
    loss = daily.drop_duplicates("Date").set_index("Date").loc[dates, "Loss USD"].round(0)
    var = {}
    for (method, confidence), group in daily.groupby(["Method", "Confidence"]):
        series = group.set_index("Date").loc[dates, "VaR USD"].round(0)
        var.setdefault(method, {})[f"{confidence:g}"] = series.tolist()

    summary = _read(directory, "backtest_summary")
    summary["Verdict"] = summary.apply(_verdict, axis=1)
    scorecard = [
        {
            "method": row["Method"],
            "confidence": f"{row['Confidence']:g}",
            "breaches": int(row["Breaches"]),
            "expected": round(float(row["Expected"]), 1),
            "kupiec": round(float(row["Kupiec P"]), 3),
            "cc": round(float(row["Conditional Coverage P"]), 3),
            "verdict": row["Verdict"],
        }
        for _, row in summary.iterrows()
    ]

    nav = _read(directory, "portfolio_nav")
    stress = _read(directory, "stress_tests")
    stress_order = (
        stress.drop_duplicates("Scenario")
        .sort_values("Portfolio Return")["Scenario"]
        .tolist()
    )
    stress_types = stress.drop_duplicates("Scenario").set_index("Scenario")["Scenario Type"]
    stress_pnl = {
        ticker: stress[stress["Ticker"] == ticker]
        .set_index("Scenario")
        .loc[stress_order, "Asset PnL"]
        .round(0)
        .tolist()
        for ticker in TICKERS
    }
    stress_total = (
        stress.drop_duplicates("Scenario").set_index("Scenario").loc[stress_order, "Portfolio Return"]
    )

    corr = _read(directory, "correlations").pivot(index="Ticker 1", columns="Ticker 2", values="Correlation")
    corr = corr.loc[TICKERS, TICKERS].round(2)

    vol = _read(directory, "ml_vol_forecasts")
    vol_dates = sorted(vol["Date"].unique())
    realized = (
        vol.drop_duplicates("Date").set_index("Date").loc[vol_dates, "Realized Move Annualized"].round(4)
    )
    forecasts = {
        model: vol[vol["Model"] == model].set_index("Date").reindex(vol_dates)["Forecast Vol Annual"].round(4).tolist()
        for model in VOL_MODELS
    }

    scores = _read(directory, "ml_model_scores").sort_values("QLIKE", ascending=False)

    covid = stress.drop_duplicates("Scenario").set_index("Scenario").loc["COVID Crash"]
    best = scores.iloc[-1]
    garch_qlike = float(scores.set_index("Model").loc["GARCH(1,1)", "QLIKE"])
    passing = summary[(summary["Confidence"] == 0.975) & (summary["Verdict"] == "Pass")]

    return {
        "period": [dates[0], dates[-1]],
        "methods": [m for m in METHOD_ORDER if m in var],
        "kpis": {
            "final_value": float(nav["Portfolio Value"].iloc[-1]),
            "max_drawdown": float(nav["Drawdown"].min()),
            "covid": float(covid["Portfolio Return"]),
            "best_model": best["Model"],
            "best_qlike": float(best["QLIKE"]),
            "garch_qlike": garch_qlike,
            "pass_975": passing["Method"].tolist(),
            "pass_975_breaches": passing["Breaches"].astype(int).tolist(),
            "pass_975_expected": round(float(summary.loc[summary["Confidence"] == 0.975, "Expected"].iloc[0]), 1),
        },
        "daily": {"dates": dates, "loss": loss.tolist(), "var": var},
        "scorecard": scorecard,
        "nav": {
            "dates": nav["Date"].tolist(),
            "value": nav["Portfolio Value"].round(0).tolist(),
            "drawdown": nav["Drawdown"].round(4).tolist(),
        },
        "stress": {
            "scenarios": stress_order,
            "types": [stress_types[s] for s in stress_order],
            "pnl": stress_pnl,
            "total": stress_total.round(4).tolist(),
            "tickers": TICKERS,
        },
        "corr": {"tickers": TICKERS, "values": corr.values.tolist()},
        "vol": {"dates": vol_dates, "realized": realized.tolist(), "forecasts": forecasts},
        "scores": {
            "models": scores["Model"].tolist(),
            "qlike": scores["QLIKE"].round(3).tolist(),
            "dm_p": [None if pd.isna(p) else round(float(p), 3) for p in scores["DM p vs GARCH"]],
        },
    }


def render(payload, tableau_url=None):
    data = json.dumps(payload, separators=(",", ":"))
    link = ""
    if tableau_url:
        link = f'<a class="pill" href="{tableau_url}">Open the Tableau Public version</a>'
    return (
        TEMPLATE.replace("__PLOTLY__", PLOTLY_CDN)
        .replace("__TABLEAU_LINK__", link)
        .replace("__DATA__", data)
    )


def write_dashboard(directory=TABLEAU_DIR, output=OUTPUT, tableau_url=None):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(build_payload(directory), tableau_url), encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description="Build the static HTML risk dashboard")
    parser.add_argument("--data", default=str(TABLEAU_DIR))
    parser.add_argument("--output", default=str(OUTPUT))
    parser.add_argument("--tableau-url", default=None)
    args = parser.parse_args()
    path = write_dashboard(args.data, args.output, args.tableau_url)
    print(f"Wrote {path}")


TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Quantitative Market Risk Engine dashboard</title>
<script src="__PLOTLY__"></script>
<style>
.viz-root {
  color-scheme: light;
  --page: #f9f9f9;
  --surface-1: #ffffff;
  --text-primary: #191919;
  --text-secondary: #666666;
  --grid: #e7e7e7;
  --axis: #c2c2c2;
  --border: rgba(11,11,11,0.10);
  --good: #0aac23;
  --warning: #fbb315;
  --critical: #dc3c3d;
}
* { box-sizing: border-box; }
body { margin: 0; }
.viz-root { background: var(--page); color: var(--text-primary); font-family: system-ui, -apple-system, "Segoe UI", sans-serif; min-height: 100vh; }
main { max-width: 1200px; margin: 0 auto; padding: 32px 24px 48px; }
header h1 { font-size: 26px; margin: 0 0 6px; }
header p { color: var(--text-secondary); margin: 0 0 4px; font-size: 14px; line-height: 1.5; }
.links { margin: 12px 0 0; display: flex; gap: 8px; flex-wrap: wrap; }
.pill { display: inline-block; padding: 6px 12px; border-radius: 999px; border: 1px solid var(--border); background: var(--surface-1); color: var(--text-primary); text-decoration: none; font-size: 13px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin: 24px 0; }
.tile { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
.tile .label { color: var(--text-secondary); font-size: 13px; }
.tile .value { font-size: 24px; font-weight: 600; margin: 4px 0 2px; }
.tile .note { color: var(--text-secondary); font-size: 12px; }
section { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 18px 18px 8px; margin: 0 0 16px; }
section h2 { font-size: 17px; margin: 0 0 4px; }
section .sub { color: var(--text-secondary); font-size: 13px; margin: 0 0 10px; line-height: 1.45; }
.filters { display: flex; gap: 16px; flex-wrap: wrap; margin: 0 0 6px; font-size: 13px; color: var(--text-secondary); }
.filters select { margin-left: 6px; font: inherit; color: var(--text-primary); padding: 4px 8px; border-radius: 6px; border: 1px solid var(--axis); background: var(--surface-1); }
.grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr)); gap: 16px; }
.grid2 section { margin: 0; }
.chart { width: 100%; height: 380px; }
.chart.short { height: 220px; }
table { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; margin-bottom: 10px; }
th, td { padding: 7px 8px; text-align: left; border-bottom: 1px solid var(--grid); }
th { color: var(--text-secondary); font-weight: 500; }
.badge { display: inline-flex; align-items: center; gap: 4px; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }
.badge.Pass { background: var(--good); color: #ffffff; }
.badge.Clusters { background: var(--warning); color: #0b0b0b; }
.badge.Fail { background: var(--critical); color: #ffffff; }
.stats { color: var(--text-secondary); }
footer { color: var(--text-secondary); font-size: 12px; margin-top: 24px; line-height: 1.5; }
footer a, header a { color: inherit; }
</style>
</head>
<body class="viz-root">
<main>
<header>
<h1>Quantitative Market Risk Engine</h1>
<p>A $100,000 portfolio of SPY 30%, QQQ 20%, TLT 20%, GLD 15% and XLE 15%, measured with eight VaR/ES models, formal backtests, stress tests and neural network volatility forecasts.</p>
<p id="period"></p>
<div class="links">
<a class="pill" href="https://github.com/mosesdorri-gif/Quantitative-market-risk-engine">Source code on GitHub</a>
__TABLEAU_LINK__
</div>
</header>
<div class="tiles" id="tiles"></div>

<section>
<h2>One-day VaR vs realized loss</h2>
<p class="sub">Each red dot is a breach: a day when the loss was bigger than the VaR forecast made the evening before. A good model breaches about as often as its confidence level allows, and not in clusters.</p>
<div class="filters">
<label>Method<select id="method"></select></label>
<label>Confidence<select id="confidence"><option value="0.95">95%</option><option value="0.975" selected>97.5%</option><option value="0.99">99%</option></select></label>
<span id="breach-count"></span>
</div>
<div class="chart" id="var-chart"></div>
</section>

<section>
<h2>Backtest scorecard</h2>
<p class="sub">Breaches against the expected count, the Kupiec coverage p-value and the Christoffersen conditional coverage p-value. Pass means both tests pass at 5%. Clusters means the count is right but breaches bunch together. Fail means the count is wrong.</p>
<div id="scorecard"></div>
</section>

<section>
<h2>Portfolio value and drawdown</h2>
<p class="sub">Growth of $100,000 with daily rebalancing, and the fall from the running peak.</p>
<div class="chart" id="nav-chart"></div>
<div class="chart short" id="dd-chart"></div>
</section>

<div class="grid2">
<section>
<h2>Stress test P&amp;L by asset</h2>
<p class="sub">Historical crises replayed peak to trough, and hypothetical shocks. Bars below zero are losses.</p>
<div class="chart" id="stress-chart" style="height:460px"></div>
</section>
<section>
<h2>Return correlations</h2>
<p class="sub">Daily return correlation, 2015 to 2025. Bonds and gold are what diversify the equity risk.</p>
<div class="chart" id="corr-chart" style="height:460px"></div>
</section>
</div>

<section style="margin-top:16px">
<h2>Neural network vs GARCH volatility forecasts</h2>
<p class="sub">Annualized one-day-ahead volatility forecasts, walk-forward out of sample from 2018. Grey dots are the realized move. Drag on the chart to zoom into a period such as March 2020.</p>
<div class="chart" id="vol-chart"></div>
</section>

<section>
<h2>Forecast accuracy (QLIKE, lower is better)</h2>
<p class="sub">QLIKE loss over 2,010 out-of-sample days. The dashed line is GARCH(1,1). Hover for the Diebold-Mariano p-value against GARCH.</p>
<div class="chart" id="score-chart" style="height:320px"></div>
</section>

<footer>
Built with <code>python -m riskengine.dashboard</code> from the same CSV extracts that feed the Tableau workbook (<code>tableau/</code>). Daily prices from Yahoo Finance. For education only, not investment advice.
</footer>
</main>
<script>
const DATA = __DATA__;
const C = {
  s1: "#257de0", s2: "#f47230", s3: "#00b894", s4: "#f2a600", s5: "#ee7fac",
  ink: "#191919", ink2: "#666666", grid: "#e7e7e7", axis: "#c2c2c2",
  neutral: "#9c9c9c", critical: "#dc3c3d", good: "#0aac23"
};
const usd = v => "$" + Math.round(v).toLocaleString("en-US");
const pv = v => v < 0.001 ? "<0.001" : String(v);
const pct = (v, d = 1) => (v * 100).toFixed(d) + "%";
const base = {
  font: { family: 'system-ui, -apple-system, "Segoe UI", sans-serif', size: 12, color: C.ink2 },
  paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff",
  margin: { l: 76, r: 16, t: 8, b: 40 },
  xaxis: { gridcolor: C.grid, linecolor: C.axis, zeroline: false },
  yaxis: { gridcolor: C.grid, linecolor: C.axis, zerolinecolor: C.axis },
  legend: { orientation: "h", y: 1.08, x: 0 },
  hoverlabel: { bgcolor: "#ffffff", bordercolor: C.axis, font: { color: C.ink } }
};
const cfg = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d"] };
const layout = extra => {
  const out = JSON.parse(JSON.stringify(base));
  for (const k in extra) out[k] = typeof extra[k] === "object" && !Array.isArray(extra[k]) && out[k] ? Object.assign(out[k], extra[k]) : extra[k];
  return out;
};

document.getElementById("period").textContent = "Daily data from " + DATA.period[0] + " to " + DATA.period[1] + ".";

const k = DATA.kpis;
const tiles = [
  ["Portfolio value", usd(k.final_value), "Started at $100,000 in January 2015"],
  ["Maximum drawdown", pct(k.max_drawdown), "Worst fall from a running peak"],
  ["COVID crash loss", pct(k.covid), "Peak to trough, February to March 2020"],
  ["Passes both backtests at 97.5%", k.pass_975.join(", "), k.pass_975_breaches.join(", ") + " breaches vs " + k.pass_975_expected + " expected; " + k.pass_975.length + " of " + DATA.methods.length + " models pass"],
  ["Best volatility forecast", k.best_model, "QLIKE " + k.best_qlike.toFixed(3) + " vs GARCH " + k.garch_qlike.toFixed(3)]
];
document.getElementById("tiles").innerHTML = tiles.map(t =>
  '<div class="tile"><div class="label">' + t[0] + '</div><div class="value">' + t[1] + '</div><div class="note">' + t[2] + "</div></div>").join("");

const methodSel = document.getElementById("method");
methodSel.innerHTML = DATA.methods.map(m => "<option" + (m === "Filtered historical" ? " selected" : "") + ">" + m + "</option>").join("");
const confSel = document.getElementById("confidence");

function drawVar() {
  const d = DATA.daily, v = d.var[methodSel.value][confSel.value];
  const bx = [], by = [];
  d.loss.forEach((l, i) => { if (l > v[i]) { bx.push(d.dates[i]); by.push(l); } });
  const expected = (1 - parseFloat(confSel.value)) * d.dates.length;
  document.getElementById("breach-count").textContent = bx.length + " breaches vs " + expected.toFixed(1) + " expected";
  Plotly.react("var-chart", [
    { x: d.dates, y: d.loss, name: "Realized loss", type: "scatter", mode: "lines", line: { color: C.neutral, width: 1 }, hovertemplate: "Loss %{y:$,.0f}<extra></extra>" },
    { x: d.dates, y: v, name: "VaR forecast", type: "scatter", mode: "lines", line: { color: C.s1, width: 2 }, hovertemplate: "VaR %{y:$,.0f}<extra></extra>" },
    { x: bx, y: by, name: "Breach", type: "scatter", mode: "markers", marker: { color: C.critical, size: 8, line: { color: "#ffffff", width: 2 } }, hovertemplate: "Breach %{y:$,.0f}<extra></extra>" }
  ], layout({ hovermode: "x unified", yaxis: { title: { text: "Loss in USD (gains below zero)" }, tickformat: "$,.0f" } }), cfg);
}
methodSel.onchange = drawVar;
confSel.onchange = drawVar;
drawVar();

const icons = { Pass: "&#10003;", Clusters: "!", Fail: "&#10005;" };
const confs = ["0.95", "0.975", "0.99"];
const byKey = {};
DATA.scorecard.forEach(r => { byKey[r.method + "|" + r.confidence] = r; });
let html = "<table><thead><tr><th>Method</th>" + confs.map(c => "<th>" + pct(parseFloat(c), c === "0.975" ? 1 : 0) + "</th>").join("") + "</tr></thead><tbody>";
DATA.methods.forEach(m => {
  html += "<tr><td>" + m + "</td>";
  confs.forEach(c => {
    const r = byKey[m + "|" + c];
    html += '<td><span class="badge ' + r.verdict + '">' + icons[r.verdict] + " " + r.verdict + '</span> <span class="stats">' + r.breaches + " / " + r.expected + ", Kupiec p " + pv(r.kupiec) + ", CC p " + pv(r.cc) + "</span></td>";
  });
  html += "</tr>";
});
document.getElementById("scorecard").innerHTML = html + "</tbody></table>";

const n = DATA.nav;
Plotly.newPlot("nav-chart", [
  { x: n.dates, y: n.value, type: "scatter", mode: "lines", line: { color: C.s1, width: 2 }, name: "Portfolio value", hovertemplate: "%{x}<br>%{y:$,.0f}<extra></extra>" }
], layout({ showlegend: false, yaxis: { tickformat: "$,.0f" } }), cfg);
Plotly.newPlot("dd-chart", [
  { x: n.dates, y: n.drawdown, type: "scatter", mode: "lines", fill: "tozeroy", line: { color: C.critical, width: 1 }, fillcolor: "rgba(220,60,61,0.18)", name: "Drawdown", hovertemplate: "%{x}<br>%{y:.1%}<extra></extra>" }
], layout({ showlegend: false, yaxis: { tickformat: ".0%", title: { text: "Drawdown" } } }), cfg);

const s = DATA.stress;
const colors = [C.s1, C.s2, C.s3, C.s4, C.s5];
const labels = s.scenarios.map((sc, i) => sc + (s.types[i] === "Hypothetical" ? " (hyp.)" : "") + "  " + pct(s.total[i]));
Plotly.newPlot("stress-chart", s.tickers.map((t, i) => ({
  y: labels, x: s.pnl[t], name: t, type: "bar", orientation: "h",
  marker: { color: colors[i], line: { color: "#ffffff", width: 1 } },
  hovertemplate: t + " %{x:$,.0f}<extra></extra>"
})), layout({ barmode: "relative", margin: { l: 240, r: 16, t: 8, b: 40 }, yaxis: { automargin: true, autorange: "reversed", gridcolor: "rgba(0,0,0,0)" }, xaxis: { tickformat: "$,.0f" } }), cfg);

const cr = DATA.corr;
Plotly.newPlot("corr-chart", [{
  z: cr.values, x: cr.tickers, y: cr.tickers, type: "heatmap", zmin: -1, zmax: 1,
  colorscale: [[0, "#0f4a96"], [0.25, "#6aabf1"], [0.5, "#efefef"], [0.75, "#f08f8f"], [1, "#b42324"]],
  text: cr.values.map(r => r.map(v => v.toFixed(2))), texttemplate: "%{text}", textfont: { color: C.ink },
  xgap: 2, ygap: 2, hovertemplate: "%{y} vs %{x}: %{z:.2f}<extra></extra>", colorbar: { thickness: 10, tickfont: { color: C.ink2 } }
}], layout({ margin: { l: 48, r: 16, t: 8, b: 40 }, yaxis: { autorange: "reversed", gridcolor: "rgba(0,0,0,0)" }, xaxis: { gridcolor: "rgba(0,0,0,0)" } }), cfg);

const vo = DATA.vol;
const volColors = [C.s1, C.s2, C.s3];
Plotly.newPlot("vol-chart", [{
  x: vo.dates, y: vo.realized, name: "Realized move", type: "scatter", mode: "markers",
  marker: { color: "rgba(102,102,102,0.35)", size: 3 }, hovertemplate: "Realized %{y:.1%}<extra></extra>"
}].concat(Object.keys(vo.forecasts).map((m, i) => ({
  x: vo.dates, y: vo.forecasts[m], name: m, type: "scatter", mode: "lines", line: { color: volColors[i], width: 2 },
  hovertemplate: m + " %{y:.1%}<extra></extra>"
}))), layout({ hovermode: "x unified", yaxis: { tickformat: ".0%", range: [0, 0.8], title: { text: "Annualized volatility" } } }), cfg);

const sc = DATA.scores;
const garch = sc.qlike[sc.models.indexOf("GARCH(1,1)")];
Plotly.newPlot("score-chart", [{
  y: sc.models, x: sc.qlike, type: "bar", orientation: "h",
  marker: { color: sc.models.map(m => m === "GARCH(1,1)" ? C.neutral : C.s1) },
  text: sc.qlike.map(v => v.toFixed(3)), textposition: "outside", cliponaxis: false,
  customdata: sc.dm_p.map(p => p === null ? "benchmark" : "DM p vs GARCH " + p),
  hovertemplate: "%{y}: %{x:.3f}<br>%{customdata}<extra></extra>"
}], layout({ showlegend: false, margin: { l: 130, r: 48, t: 8, b: 40 }, yaxis: { gridcolor: "rgba(0,0,0,0)" },
  shapes: [{ type: "line", x0: garch, x1: garch, y0: -0.5, y1: sc.models.length - 0.5, line: { color: C.ink2, width: 1, dash: "dash" } }] }), cfg);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
