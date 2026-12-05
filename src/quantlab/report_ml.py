"""Render Experiment 002's report from its saved artifacts (no market data needed).

The HTML page is self-contained: data is embedded as JSON and drawn as SVG by a
small inline script, with hover tooltips, light and dark themes, and table views.
Static PNGs are also written for previews (e.g. on GitHub).
"""
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .ml import FEATURE_DESCRIPTIONS

STRATEGIES = [("ML", "ML model", "ml"), ("SMA", "200-day rule", "sma"),
              ("Buy and hold", "Buy and hold", "buy_and_hold")]
LIGHT = {"ML": "#257de0", "SMA": "#f47230", "Buy and hold": "#00b894", "Leaky": "#6a4ce2"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def render(output):
    destination = Path(output)
    manifest = json.loads((destination / "results.json").read_text())
    ledgers = {key: pd.read_csv(destination / f"{stem}_ledger.csv", index_col="Date", parse_dates=["Date"])
               for key, _, stem in STRATEGIES}
    predictions = pd.read_csv(destination / "ml_predictions.csv", index_col="Date", parse_dates=["Date"])
    _pngs(destination, manifest, ledgers)
    (destination / "report.html").write_text(_html(manifest, ledgers, predictions))


def _sample(index, every=5):
    """Weekly points keep the page light; the last session is always included."""
    positions = list(range(0, len(index), every))
    if positions[-1] != len(index) - 1:
        positions.append(len(index) - 1)
    return positions


def _pngs(destination, manifest, ledgers):
    plt.rcParams.update({
        "figure.dpi": 150, "font.family": "sans-serif", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True,
        "ytick.left": False, "legend.frameon": False, "text.color": INK})
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios": [3, 2]})
    for key, label, _ in STRATEGIES:
        ledger = ledgers[key]
        axes[0].plot(ledger.index, ledger.equity, color=LIGHT[key], linewidth=1.4, label=label,
                     solid_capstyle="round")
        axes[1].plot(ledger.index, ledger.drawdown * 100, color=LIGHT[key], linewidth=1.1, label=label)
        axes[0].annotate(f"${ledger.equity.iloc[-1] / 1000:,.0f}K", (ledger.index[-1], ledger.equity.iloc[-1]),
                         xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    axes[0].set_yscale("log")
    low = min(l.equity.min() for l in ledgers.values())
    high = max(l.equity.max() for l in ledgers.values())
    axes[0].set_yticks([t for t in (2e4, 5e4, 1e5, 2e5, 5e5, 1e6, 2e6, 5e6) if low * .8 <= t <= high * 1.25])
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}K"))
    axes[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_title("Growth of $100K, log scale", loc="left", fontsize=12, color=INK, pad=10)
    axes[0].legend(loc="upper left", ncols=3)
    axes[1].set_title("Drawdown from peak (%)", loc="left", fontsize=12, color=INK, pad=10)
    axes[1].axhline(0, color=AXIS, linewidth=1)
    fig.savefig(destination / "research.png")
    plt.close(fig)

    importance = manifest["feature_importance_auc_drop"]
    names = list(importance)[::-1]
    values = [importance[n] for n in names]
    fig, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    axis.barh([FEATURE_DESCRIPTIONS[n] for n in names], values, height=.55,
              color=["#257de0" if v > 0 else "#ec4647" for v in values])
    axis.axvline(0, color=AXIS, linewidth=1)
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("Out-of-sample AUC change when the feature is shuffled (positive = feature helped)")
    axis.set_title("Which features helped the model out of sample?", loc="left", fontsize=12, pad=10)
    fig.savefig(destination / "importance.png")
    plt.close(fig)


def _verdict(manifest):
    skill = manifest["classification_out_of_sample"]
    m = manifest["metrics"]
    auc = skill["auc"] or 0.5
    if auc >= 0.55 and skill["accuracy"] > skill["accuracy_always_up"]:
        lead = "The model showed some out-of-sample skill"
    elif auc > 0.52:
        lead = "The model showed weak, unreliable out-of-sample skill"
    else:
        lead = "No. The model showed no out-of-sample skill"
    beat_sma = m["ML"]["sharpe_zero_rf"] > m["SMA"]["sharpe_zero_rf"]
    beat_hold = m["ML"]["cagr"] > m["Buy and hold"]["cagr"]
    return (f"{lead}: its AUC was {auc:.2f}, where 0.50 is a coin flip. On a risk-adjusted basis it "
            f"{'beat' if beat_sma else 'trailed'} the 200-day rule, and it "
            f"{'beat' if beat_hold else 'trailed'} buy and hold on annual return.")


def _html(manifest, ledgers, predictions):
    config, skill = manifest["config"], manifest["classification_out_of_sample"]
    leak = manifest["lookahead_diagnostic"]
    index = ledgers["ML"].index
    keep = _sample(index)
    dates = [d.strftime("%Y-%m-%d") for d in index[keep]]
    probability = predictions.probability_up.reindex(index)
    data = {
        "dates": dates,
        "series": [{"key": key, "name": name, "slot": i + 1,
                    "equity": [round(v, 2) for v in ledgers[key].equity.iloc[keep]],
                    "drawdown": [round(v * 100, 3) for v in ledgers[key].drawdown.iloc[keep]]}
                   for i, (key, name, _) in enumerate(STRATEGIES)],
        "probability": [None if pd.isna(v) else round(v, 4) for v in probability.iloc[keep]],
        "invested": [int(v) for v in ledgers["ML"].target.iloc[keep]],
        "threshold": config["threshold"],
        "metrics": {key: manifest["metrics"][key] for key, _, _ in STRATEGIES},
        "leaky": leak["metrics"], "leakySkill": leak["in_sample_classification"], "skill": skill,
        "importance": [{"name": FEATURE_DESCRIPTIONS[k], "value": v}
                       for k, v in manifest["feature_importance_auc_drop"].items()],
    }
    payload = json.dumps(data, allow_nan=False).replace("</", "<\\/")
    m = manifest["metrics"]
    effective = skill["sessions"] // config["horizon"]
    return TEMPLATE.format(
        title="Can machine learning time SPY better than a 200-day rule?",
        verdict=html.escape(_verdict(manifest)),
        start=manifest["evaluation_start"], end=manifest["evaluation_end"],
        sessions=f"{manifest['sessions']:,}", refits=manifest["refits_in_evaluation"],
        model={"gbm": "Gradient boosting", "logistic": "Logistic regression"}.get(config["model"], config["model"]),
        horizon=config["horizon"], step=config["step"], purge=config["horizon"] + 1,
        threshold=f"{config['threshold']:g}", cost=f"{config['cost_bps']:g}",
        cash=f"{config['initial_cash']:,.0f}", effective=f"{effective:,}",
        leaky_cagr=f"{leak['metrics']['cagr']:.1%}", ml_cagr=f"{m['ML']['cagr']:.1%}",
        leaky_auc=f"{leak['in_sample_classification']['auc']:.2f}", ml_auc=f"{(skill['auc'] or 0):.2f}",
        sha=html.escape(manifest["data"]["sha256"]),
        downloaded=html.escape(manifest["data"].get("downloaded_at", "unknown")),
        payload=payload)


TEMPLATE = r'''<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>QuantLab · Experiment 002 · ML signal</title>
<style>
:root {{
  color-scheme: light;
  --page: #f9f9f9; --surface: #ffffff; --ink: #191919; --ink-2: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --ring: rgba(11,11,11,.10); --neutral: #efefef;
  --s1: #257de0; --s2: #f47230; --s3: #00b894; --s7: #6a4ce2; --neg: #ec4647;
  --accent-wash: rgba(37,125,224,.10);
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    color-scheme: dark;
    --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c;
    --grid: #303030; --axis: #474747; --ring: rgba(255,255,255,.10); --neutral: #383838;
    --s1: #338ced; --s2: #e76624; --s3: #00a888; --s7: #9887ef; --neg: #eb6263;
    --accent-wash: rgba(51,140,237,.14);
  }}
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--page); color: var(--ink);
  font: 16px/1.6 system-ui, -apple-system, "Segoe UI", sans-serif; }}
main {{ max-width: 1080px; margin: 0 auto; padding: 48px 24px 80px; }}
.eyebrow {{ font-size: 13px; letter-spacing: .08em; text-transform: uppercase; color: var(--ink-2); margin: 0 0 8px; }}
h1 {{ font-size: clamp(28px, 4vw, 40px); line-height: 1.15; margin: 0 0 16px; font-weight: 650; letter-spacing: -.01em; }}
h2 {{ font-size: 21px; margin: 0 0 4px; font-weight: 620; }}
.sub {{ color: var(--ink-2); margin: 0 0 20px; font-size: 15px; }}
.verdict {{ font-size: 19px; line-height: 1.5; max-width: 820px; margin: 0 0 12px; }}
.meta {{ color: var(--ink-2); font-size: 14px; margin: 0; }}
section {{ margin-top: 40px; }}
.card {{ background: var(--surface); border-radius: 14px; box-shadow: 0 0 0 1px var(--ring); padding: 24px; }}
.grid {{ display: grid; gap: 16px; }}
.g4 {{ grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); }}
.g2 {{ grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); }}
.tile h3 {{ font-size: 14px; font-weight: 550; color: var(--ink-2); margin: 0 0 14px; }}
.bars {{ display: grid; gap: 10px; }}
.bar-row {{ display: grid; grid-template-columns: 96px 1fr; align-items: center; gap: 10px; font-size: 13px; }}
.bar-row .label {{ color: var(--ink-2); white-space: nowrap; }}
.bar-track {{ position: relative; height: 22px; }}
.bar-fill {{ position: absolute; top: 4px; height: 14px; border-radius: 0 4px 4px 0; }}
.bar-fill.neg {{ border-radius: 4px 0 0 4px; }}
.bar-value {{ position: absolute; top: 0; font-size: 13px; font-weight: 600; font-variant-numeric: tabular-nums; white-space: nowrap; line-height: 22px; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 13px; color: var(--ink-2); margin: 0 0 8px; }}
.legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
.key {{ width: 14px; height: 3px; border-radius: 2px; display: inline-block; }}
.key.box {{ height: 10px; width: 10px; border-radius: 3px; }}
.chart {{ position: relative; width: 100%; }}
.chart svg {{ display: block; width: 100%; overflow: visible; }}
.chart text {{ fill: var(--ink-2); font-size: 12px; font-variant-numeric: tabular-nums; }}
.chart .end {{ fill: var(--ink); font-weight: 600; }}
.tip {{ position: absolute; pointer-events: none; background: var(--surface); color: var(--ink);
  box-shadow: 0 0 0 1px var(--ring), 0 6px 20px rgba(0,0,0,.12); border-radius: 10px; padding: 10px 12px;
  font-size: 13px; line-height: 1.5; min-width: 170px; opacity: 0; transition: opacity .08s; z-index: 2; }}
.tip b {{ display: block; margin-bottom: 4px; font-weight: 600; }}
.tip .r {{ display: flex; justify-content: space-between; gap: 16px; font-variant-numeric: tabular-nums; }}
.tip .r span:first-child {{ display: inline-flex; align-items: center; gap: 6px; color: var(--ink-2); }}
.stat {{ display: flex; flex-direction: column; gap: 4px; }}
.stat .big {{ font-size: 40px; font-weight: 650; line-height: 1.1; }}
.stat .vs {{ color: var(--ink-2); font-size: 14px; }}
.note {{ color: var(--ink-2); font-size: 14px; margin: 12px 0 0; }}
details {{ margin-top: 12px; font-size: 14px; }}
summary {{ cursor: pointer; color: var(--ink-2); }}
table {{ border-collapse: collapse; width: 100%; margin-top: 10px; font-variant-numeric: tabular-nums; }}
th, td {{ text-align: right; padding: 7px 10px; border-bottom: 1px solid var(--grid); }}
th:first-child, td:first-child {{ text-align: left; }}
thead th {{ color: var(--ink-2); font-weight: 550; }}
.prose p {{ max-width: 820px; }}
code {{ overflow-wrap: anywhere; font-size: 13px; }}
.pill {{ display: inline-block; font-size: 12px; padding: 1px 8px; border-radius: 999px; background: var(--neutral); color: var(--ink-2); margin-left: 6px; vertical-align: 2px; }}
</style>
<main>
<p class="eyebrow">QuantLab · Experiment 002 · Walk-forward ML signal</p>
<h1>{title}</h1>
<p class="verdict">{verdict}</p>
<p class="meta">SPY, {start} to {end} ({sessions} trading days) · {model}, refit {refits} times · {cost} bps per trade · ${cash} start</p>

<section>
  <h2>Scorecard</h2>
  <p class="sub">All three portfolios trade the same days with the same costs.</p>
  <div class="grid g4" id="scorecard"></div>
  <details><summary>Show all metrics as a table</summary><div id="metrics-table"></div></details>
</section>

<section class="card">
  <h2>Growth of $100K</h2>
  <p class="sub">Log scale, so equal vertical distances are equal percentage gains.</p>
  <div class="legend" id="legend-equity"></div>
  <div class="chart" id="equity"></div>
</section>

<section class="card">
  <h2>Drawdown from peak</h2>
  <p class="sub">How far each portfolio sat below its previous high. The 200-day rule's main benefit shows up here.</p>
  <div class="legend" id="legend-dd"></div>
  <div class="chart" id="drawdown"></div>
</section>

<section>
  <h2>Did the model actually learn anything?</h2>
  <p class="sub">Out-of-sample forecasts compared with trivial forecasts that need no model.</p>
  <div class="grid g4" id="skill"></div>
  <p class="note">Daily forecasts overlap by up to {horizon} days, so there are only about {effective} independent monthly outcomes. That small sample is why flexible models overfit easily here.</p>
</section>

<section class="card">
  <h2>What the model predicted</h2>
  <p class="sub">Probability that SPY rises over the next {horizon} trading days. Shaded periods are when the strategy was invested (probability at least {threshold} at the monthly refit).</p>
  <div class="legend"><span><i class="key" style="background:var(--s1)"></i>Predicted probability</span><span><i class="key" style="background:var(--axis)"></i>Threshold {threshold}</span><span><i class="key box" style="background:var(--accent-wash)"></i>Invested</span></div>
  <div class="chart" id="probability"></div>
</section>

<section class="card">
  <h2>Which features helped?</h2>
  <p class="sub">Permutation importance: how much out-of-sample AUC drops when one feature is shuffled. Right of zero means the feature helped; left means it added noise.</p>
  <div class="bars" id="importance"></div>
</section>

<section>
  <h2>How much would cheating have helped?</h2>
  <p class="sub">The same model trained on the test period's answers, then traded on them. This is lookahead bias, shown only as a warning.</p>
  <div class="grid g2" id="leak"></div>
  <p class="note">Peeking at the future turns {ml_cagr} a year into {leaky_cagr}, and an AUC of {ml_auc} into {leaky_auc}. A backtest that looks this good deserves suspicion first.</p>
</section>

<section class="prose">
  <h2>Method</h2>
  <p>Eleven trailing features from adjusted closes (momentum from 1 week to 12 months, realized volatility and its ratio, distance from the 50- and 200-day averages, and drawdown from the 1-year high) feed a classifier that estimates whether SPY's next {horizon}-day open-to-open return is positive. Every {step} trading days the model is refit on an expanding window that holds only rows whose answer was already known; the newest {purge} rows are purged. If the probability is at least {threshold}, the portfolio holds SPY from the next open until the next refit, otherwise cash. Fills, fees and metrics use the same tested simulator as Experiment 001.</p>
  <h2>Limitations</h2>
  <p>One asset and one vendor history, which is not point-in-time. Cash earns nothing and costs are fixed. Feature and model settings were chosen before this run, but trying many variants would need multiple-testing controls. Educational research, not investment advice.</p>
  <p class="note">Data: Yahoo Finance via yfinance, downloaded {downloaded}. Snapshot SHA-256 <code>{sha}</code>. Ledgers, predictions and <code>results.json</code> sit next to this file.</p>
</section>
</main>
<script id="data" type="application/json">{payload}</script>
<script>
(() => {{
const D = JSON.parse(document.getElementById("data").textContent);
const NS = "http://www.w3.org/2000/svg";
const color = slot => `var(--s${{slot}})`;
const pct = (v, d = 1) => v == null ? "N/A" : `${{(v * 100).toFixed(d)}}%`;
const money = v => v >= 1e6 ? `$${{(v / 1e6).toFixed(2)}}M` : `$${{Math.round(v / 1000)}}K`;
const fmtDate = s => new Date(s + "T00:00:00").toLocaleDateString(undefined, {{year: "numeric", month: "short", day: "numeric"}});
const el = (tag, attrs = {{}}, parent) => {{
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}};
const h = (html) => {{ const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstChild; }};

function legend(id) {{
  document.getElementById(id).innerHTML = D.series.map(s =>
    `<span><i class="key" style="background:${{color(s.slot)}}"></i>${{s.name}}</span>`).join("");
}}

/* Horizontal bar list. rows: [{{label, value, slot|fill, text}}]; handles negatives around a zero line. */
function barList(container, rows, opts = {{}}) {{
  const lo = Math.min(0, ...rows.map(r => r.value)), hi = Math.max(0, ...rows.map(r => r.value));
  const pad = (hi - lo) * 0.42 || 1;  // room for value labels
  const min = lo < 0 ? lo - pad : 0, max = hi + pad;
  const x = v => (v - min) / (max - min) * 100;
  const wrap = h(`<div class="bars"></div>`);
  if (opts.labelWidth) wrap.style.setProperty("--lw", opts.labelWidth);
  rows.forEach(r => {{
    const neg = r.value < 0;
    const left = x(Math.min(0, r.value)), width = Math.abs(x(r.value) - x(0));
    const row = h(`<div class="bar-row" ${{opts.labelWidth ? `style="grid-template-columns:${{opts.labelWidth}} 1fr"` : ""}}>
      <span class="label" title="${{r.label}}">${{r.label}}</span>
      <div class="bar-track">
        ${{lo < 0 ? `<i style="position:absolute;left:${{x(0)}}%;top:0;bottom:0;width:1px;background:var(--axis)"></i>` : ""}}
        <i class="bar-fill ${{neg ? "neg" : ""}}" style="left:${{left}}%;width:${{Math.max(width, 0.4)}}%;background:${{r.fill || color(r.slot)}}"></i>
        <span class="bar-value" style="${{neg ? `right:calc(${{100 - left}}% + 6px)` : `left:calc(${{left + width}}% + 6px)`}}">${{r.text}}</span>
      </div></div>`);
    row.title = `${{r.label}}: ${{r.text}}`;
    wrap.appendChild(row);
  }});
  container.appendChild(wrap);
}}

function scorecard() {{
  const host = document.getElementById("scorecard");
  const cards = [
    ["Annual return (CAGR)", "cagr", v => pct(v)],
    ["Sharpe ratio", "sharpe_zero_rf", v => v.toFixed(2)],
    ["Worst drawdown", "max_drawdown", v => pct(v, 0)],
    ["Ending value", "ending_equity", money],
  ];
  for (const [title, key, f] of cards) {{
    const card = h(`<div class="card tile"><h3>${{title}}</h3></div>`);
    barList(card, D.series.map(s => ({{label: s.name, value: D.metrics[s.key][key], slot: s.slot, text: f(D.metrics[s.key][key])}})));
    host.appendChild(card);
  }}
  const rows = [["Total return", "total_return", pct], ["CAGR", "cagr", pct], ["Volatility", "annualized_volatility", pct],
    ["Sharpe", "sharpe_zero_rf", v => v.toFixed(2)], ["Max drawdown", "max_drawdown", pct], ["Time invested", "exposure", pct],
    ["Trades", "trades", v => v.toLocaleString()], ["Total costs", "total_cost", v => "$" + Math.round(v).toLocaleString()],
    ["Ending value", "ending_equity", v => "$" + Math.round(v).toLocaleString()]];
  document.getElementById("metrics-table").innerHTML = `<table><thead><tr><th>Metric</th>${{D.series.map(s => `<th>${{s.name}}</th>`).join("")}}<th>Cheating model</th></tr></thead><tbody>${{
    rows.map(([n, k, f]) => `<tr><td>${{n}}</td>${{D.series.map(s => `<td>${{f(D.metrics[s.key][k])}}</td>`).join("")}}<td>${{f(D.leaky[k])}}</td></tr>`).join("")}}</tbody></table>`;
}}

function skill() {{
  const s = D.skill, host = document.getElementById("skill");
  const cards = [
    ["AUC (ranking skill)", s.auc, "Coin flip", 0.5, v => v.toFixed(2), true],
    ["Accuracy", s.accuracy, "Always say \"up\"", s.accuracy_always_up, v => pct(v), true],
    ["Brier score (lower is better)", s.brier, "Always forecast the base rate", s.brier_base_rate, v => v.toFixed(3), false],
  ];
  for (const [title, value, baseName, base, f, higherBetter] of cards) {{
    const better = higherBetter ? value > base : value < base;
    const card = h(`<div class="card tile"><h3>${{title}}</h3>
      <div class="stat"><span class="big">${{f(value)}}</span>
      <span class="vs">${{baseName}}: ${{f(base)}} <span class="pill">${{better ? "beats baseline" : "worse than baseline"}}</span></span></div></div>`);
    host.appendChild(card);
  }}
}}

function importance() {{
  const host = document.getElementById("importance");
  barList(host, D.importance.map(r => ({{label: r.name, value: r.value, fill: r.value > 0 ? "var(--s1)" : "var(--neg)",
    text: (r.value > 0 ? "+" : "") + r.value.toFixed(3)}})), {{labelWidth: "min(46%, 330px)"}});
}}

function leak() {{
  const host = document.getElementById("leak");
  const ml = D.series[0];
  const pairs = [["Annual return (CAGR)", D.metrics.ML.cagr, D.leaky.cagr, v => pct(v)],
                 ["AUC", D.skill.auc, D.leakySkill.auc, v => v.toFixed(2)]];
  for (const [title, honest, cheat, f] of pairs) {{
    const card = h(`<div class="card tile"><h3>${{title}}</h3></div>`);
    barList(card, [{{label: "Honest model", value: honest, slot: 1, text: f(honest)}},
                   {{label: "Cheating model", value: cheat, slot: 7, text: f(cheat)}}], {{labelWidth: "120px"}});
    host.appendChild(card);
  }}
}}

/* Line chart with crosshair tooltip. cfg: {{id, lines:[{{name, slot, values}}], log, yFmt, tipFmt, height, yMin, yMax, band, rule, endLabels}} */
function lineChart(cfg) {{
  const host = document.getElementById(cfg.id);
  const draw = () => {{
    host.innerHTML = "";
    const W = host.clientWidth, H = cfg.height || 360;
    const m = {{top: 12, right: cfg.endLabels ? 64 : 16, bottom: 28, left: 56}};
    const iw = W - m.left - m.right, ih = H - m.top - m.bottom;
    const n = D.dates.length;
    const tx = v => cfg.log ? Math.log10(v) : v;
    const all = cfg.lines.flatMap(l => l.values).filter(v => v != null);
    let lo = cfg.yMin ?? Math.min(...all), hi = cfg.yMax ?? Math.max(...all);
    let ticks;
    if (cfg.log) {{
      const cands = [];
      for (let e = 4; e <= 8; e++) for (const k of [1, 2, 5]) cands.push(k * 10 ** e);
      ticks = cands.filter(t => t >= lo * 0.9 && t <= hi * 1.1);
      lo = Math.min(lo, ticks[0]); hi = Math.max(hi, ticks[ticks.length - 1]);
    }} else {{
      const span = hi - lo, raw = span / 5, mag = 10 ** Math.floor(Math.log10(raw));
      const step = [1, 2, 2.5, 5, 10].map(k => k * mag).find(s => span / s <= 6);
      lo = Math.floor(lo / step) * step; hi = Math.ceil(hi / step) * step;
      ticks = []; for (let t = lo; t <= hi + step / 2; t += step) ticks.push(+t.toFixed(10));
    }}
    const x = i => m.left + i / (n - 1) * iw;
    const y = v => m.top + (1 - (tx(v) - tx(lo)) / (tx(hi) - tx(lo))) * ih;
    const svg = el("svg", {{viewBox: `0 0 ${{W}} ${{H}}`, height: H, role: "img", "aria-label": cfg.label}}, host);
    if (cfg.band) {{  // shaded spans where band[i] == 1
      let start = null;
      cfg.band.forEach((b, i) => {{
        if (b && start === null) start = i;
        if ((!b || i === n - 1) && start !== null) {{
          const end = b ? i : i - 1;
          el("rect", {{x: x(start), y: m.top, width: Math.max(x(end) - x(start), 1), height: ih, fill: "var(--accent-wash)"}}, svg);
          start = null;
        }}
      }});
    }}
    for (const t of ticks) {{
      el("line", {{x1: m.left, x2: m.left + iw, y1: y(t), y2: y(t), stroke: t === 0 ? "var(--axis)" : "var(--grid)", "stroke-width": 1}}, svg);
      el("text", {{x: m.left - 8, y: y(t) + 4, "text-anchor": "end"}}, svg).textContent = cfg.yFmt(t);
    }}
    let lastYear = null;
    const years = D.dates.map(d => +d.slice(0, 4));
    const every = iw < 560 ? 4 : 2;
    years.forEach((yr, i) => {{
      if (yr !== lastYear) {{
        if (yr % every === 0) {{
          el("line", {{x1: x(i), x2: x(i), y1: m.top + ih, y2: m.top + ih + 4, stroke: "var(--axis)"}}, svg);
          el("text", {{x: x(i), y: H - 6, "text-anchor": "middle"}}, svg).textContent = yr;
        }}
        lastYear = yr;
      }}
    }});
    el("line", {{x1: m.left, x2: m.left + iw, y1: m.top + ih, y2: m.top + ih, stroke: "var(--axis)"}}, svg);
    if (cfg.rule != null) el("line", {{x1: m.left, x2: m.left + iw, y1: y(cfg.rule), y2: y(cfg.rule), stroke: "var(--axis)", "stroke-width": 1.5, "stroke-dasharray": "5 4"}}, svg);
    for (const l of cfg.lines) {{
      let d = "", pen = false;
      l.values.forEach((v, i) => {{
        if (v == null) {{ pen = false; return; }}
        d += `${{pen ? "L" : "M"}}${{x(i).toFixed(1)}},${{y(v).toFixed(1)}}`; pen = true;
      }});
      el("path", {{d, fill: "none", stroke: color(l.slot), "stroke-width": cfg.stroke || 2, "stroke-linejoin": "round", "stroke-linecap": "round"}}, svg);
    }}
    if (cfg.endLabels) {{
      const ends = cfg.lines.map(l => ({{l, v: l.values[n - 1], py: y(l.values[n - 1])}})).sort((a, b) => a.py - b.py);
      for (let i = 1; i < ends.length; i++) ends[i].ty = Math.max(ends[i].py, (ends[i - 1].ty ?? ends[i - 1].py) + 16);
      ends.forEach(e => {{
        const ty = e.ty ?? e.py;
        el("circle", {{cx: x(n - 1), cy: e.py, r: 4, fill: color(e.l.slot), stroke: "var(--surface)", "stroke-width": 2}}, svg);
        el("text", {{x: x(n - 1) + 9, y: ty + 4, class: "end"}}, svg).textContent = cfg.endFmt(e.v);
      }});
    }}
    // Hover layer
    const cross = el("line", {{y1: m.top, y2: m.top + ih, stroke: "var(--axis)", "stroke-width": 1, opacity: 0}}, svg);
    const dots = cfg.lines.map(l => el("circle", {{r: 5, fill: color(l.slot), stroke: "var(--surface)", "stroke-width": 2, opacity: 0}}, svg));
    const tip = document.createElement("div"); tip.className = "tip"; host.appendChild(tip);
    const hit = el("rect", {{x: m.left, y: m.top, width: iw, height: ih, fill: "transparent"}}, svg);
    const move = ev => {{
      const r = svg.getBoundingClientRect();
      const px = (ev.touches ? ev.touches[0].clientX : ev.clientX) - r.left;
      const i = Math.max(0, Math.min(n - 1, Math.round((px - m.left) / iw * (n - 1))));
      cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("opacity", 1);
      cfg.lines.forEach((l, k) => {{
        const v = l.values[i];
        if (v == null) {{ dots[k].setAttribute("opacity", 0); return; }}
        dots[k].setAttribute("cx", x(i)); dots[k].setAttribute("cy", y(v)); dots[k].setAttribute("opacity", 1);
      }});
      tip.innerHTML = `<b>${{fmtDate(D.dates[i])}}</b>` + cfg.lines.map(l =>
        `<div class="r"><span><i class="key" style="background:${{color(l.slot)}}"></i>${{l.name}}</span><span>${{l.values[i] == null ? "N/A" : cfg.tipFmt(l.values[i])}}</span></div>`).join("")
        + (cfg.extraTip ? cfg.extraTip(i) : "");
      tip.style.opacity = 1;
      const left = x(i) + 14, w = tip.offsetWidth;
      tip.style.left = (left + w > W ? x(i) - w - 14 : left) + "px";
      tip.style.top = m.top + 8 + "px";
    }};
    const leave = () => {{ tip.style.opacity = 0; cross.setAttribute("opacity", 0); dots.forEach(d => d.setAttribute("opacity", 0)); }};
    hit.addEventListener("mousemove", move); hit.addEventListener("touchmove", move, {{passive: true}});
    hit.addEventListener("mouseleave", leave); hit.addEventListener("touchend", leave);
  }};
  draw();
  let last = host.clientWidth;
  new ResizeObserver(() => {{ if (host.clientWidth !== last) {{ last = host.clientWidth; draw(); }} }}).observe(host);
}}

legend("legend-equity"); legend("legend-dd");
scorecard(); skill(); importance(); leak();
lineChart({{id: "equity", label: "Growth of $100,000 for each strategy", log: true, height: 380, endLabels: true,
  lines: D.series.map(s => ({{name: s.name, slot: s.slot, values: s.equity}})),
  yFmt: v => money(v), tipFmt: v => "$" + Math.round(v).toLocaleString(), endFmt: money}});
lineChart({{id: "drawdown", label: "Drawdown from peak for each strategy", height: 260, yMax: 0, stroke: 1.5,
  lines: D.series.map(s => ({{name: s.name, slot: s.slot, values: s.drawdown}})),
  yFmt: v => v + "%", tipFmt: v => v.toFixed(1) + "%"}});
lineChart({{id: "probability", label: "Predicted probability of a rise over the next month", height: 260, yMin: 0, yMax: 1, stroke: 1.5,
  rule: D.threshold, band: D.invested, lines: [{{name: "P(up)", slot: 1, values: D.probability}}],
  yFmt: v => v.toFixed(1), tipFmt: v => v.toFixed(2),
  extraTip: i => `<div class="r"><span>Position</span><span>${{D.invested[i] ? "Invested" : "Cash"}}</span></div>`}});
}})();
</script>
</html>
'''
