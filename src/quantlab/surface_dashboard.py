"""Interactive implied volatility surface dashboard: one self-contained HTML page built from a
`quantlab-surface report` output directory (results.json, plus quotes.csv for market points).

Everything numeric is computed here in Python from the calibrated SVI parameters; the page's
JavaScript only draws and switches between expiries.
"""
import html
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .volsurface import SVI

SURFACE_MONEYNESS = np.round(np.linspace(0.70, 1.15, 181), 4)  # strike / forward on the 3D grid
SMILE_POINTS = 161
DENSITY_POINTS = 241
PLOTLY_CDN = "https://cdn.plot.ly/plotly-{version}.min.js"


def _num(x, digits=6):
    """Round for a compact payload; NaN and infinity become null."""
    if x is None:
        return None
    x = float(x)
    return round(x, digits) if math.isfinite(x) else None


def _nums(values, digits=6):
    return [_num(v, digits) for v in values]


def load_report(directory):
    """Read results.json and, when present, quotes.csv from a surface report directory."""
    directory = Path(directory)
    path = directory / "results.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `quantlab-surface report` first")
    results = json.loads(path.read_text())
    quotes_path = directory / "quotes.csv"
    quotes = pd.read_csv(quotes_path) if quotes_path.exists() else None
    return results, quotes


def interpolate_atm_vol(slices, days):
    """ATM vol at a target maturity, linear in total variance between the two bracketing expiries
    (flat-forward variance), flat in vol outside the quoted range."""
    t = np.array([s["maturity"] for s in slices])
    w = np.array([s["atm_vol"] ** 2 * s["maturity"] for s in slices])
    target = days / 365
    if target <= t[0]:
        return float(slices[0]["atm_vol"])
    if target >= t[-1]:
        return float(slices[-1]["atm_vol"])
    return float(math.sqrt(np.interp(target, t, w) / target))


def _slice_view(s, quotes):
    svi, maturity, forward = SVI(**s["svi"]), s["maturity"], s["forward"]
    span = s["k_max"] - s["k_min"]
    k = np.linspace(s["k_min"] - 0.12 * span, s["k_max"] + 0.12 * span, SMILE_POINTS)
    # Density over the region the butterfly check covers, trimmed to about -5 / +3.5 ATM standard deviations.
    sd = s["atm_vol"] * math.sqrt(maturity)
    kd = np.linspace(max(-5 * sd, s["k_min"] - 0.25 * span), min(3.5 * sd, s["k_max"] + 0.25 * span), DENSITY_POINTS)
    price = forward * np.exp(kd)
    w_flat = s["atm_vol"] ** 2 * maturity
    lognormal = np.exp(-0.5 * ((kd + w_flat / 2) / math.sqrt(w_flat)) ** 2) / math.sqrt(2 * math.pi * w_flat)
    view = {
        "expiry": s["expiry"], "days": _num(s["days"], 3), "maturity": _num(s["maturity"]),
        "forward": _num(forward, 4), "discount": _num(s["discount"]), "quotes": s["quotes"],
        "atm_vol": _num(s["atm_vol"]), "put_25d_vol": _num(s.get("put_25d_vol")),
        "call_25d_vol": _num(s.get("call_25d_vol")), "rr_25d": _num(s.get("risk_reversal_25d")),
        "bf_25d": _num(s.get("butterfly_25d")), "atm_skew": _num(s["atm_skew"]),
        "vol_rmse": _num(s["fit"]["vol_rmse"]), "min_g": _num(s["butterfly"]["min_g"]),
        "svi_inside": _num(s["pricing"]["svi"]["inside_bid_ask"]),
        "flat_inside": _num(s["pricing"]["flat"]["inside_bid_ask"]),
        "svi_params": {key: _num(v) for key, v in s["svi"].items()},
        "tails": {label: {"svi": _num(v["svi"]), "flat": _num(v["flat_black_scholes"])}
                  for label, v in s.get("tails", {}).items()},
        "smile": {"strike": _nums(forward * np.exp(k), 3), "k": _nums(k), "vol": _nums(svi.vol(k, maturity))},
        "density": {"price": _nums(price, 3), "svi": _nums(svi.density(kd) / price, 8),
                    "lognormal": _nums(lognormal / price, 8)},
        "market": None,
    }
    if quotes is not None:
        q = quotes[quotes["expiry"] == s["expiry"]].sort_values("strike")
        if len(q):
            view["market"] = {"strike": _nums(q["strike"], 3), "k": _nums(q["k"]), "kind": list(q["kind"]),
                              "bid": _nums(q["iv_bid"]), "mid": _nums(q["iv_mid"]), "ask": _nums(q["iv_ask"]),
                              "svi_inside": [bool(v) for v in q["svi_inside"]]}
    return view


def surface_grid(slices, moneyness=SURFACE_MONEYNESS, min_z=-4.0, max_z=3.0):
    """SVI implied vol by expiry and strike / forward, in two versions.

    `full` evaluates every expiry on the same moneyness grid, extrapolating SVI where needed.
    `window` gives each expiry its own row of strikes spanning only the calibration window,
    k / (ATM vol sqrt(T)) in [min_z, max_z] (the filter the fit applies to quotes), clipped to the
    grid's range and to the highest quoted strike. Rows of equal length with per-row x make a gap-free surface whose edge widens
    smoothly with maturity, instead of a staircase of missing cells."""
    lo, hi = float(np.log(moneyness[0])), float(np.log(moneyness[-1]))
    k = np.log(moneyness)
    full, window_x, window_z = [], [], []
    for s in slices:
        svi = SVI(**s["svi"])
        full.append(_nums(svi.vol(k, s["maturity"])))
        scale = s["atm_vol"] * math.sqrt(s["maturity"])
        # Calls: stop at the highest quoted strike too, where SVI's right wing can curl upward unsupported.
        row = np.linspace(max(lo, min_z * scale), min(hi, max_z * scale, s["k_max"]), len(moneyness))
        window_x.append(_nums(np.exp(row), 5))
        window_z.append(_nums(svi.vol(row, s["maturity"])))
    return {"moneyness": _nums(moneyness, 4), "days": [_num(s["days"], 3) for s in slices],
            "expiry": [s["expiry"] for s in slices], "full": full,
            "window": {"moneyness": window_x, "vol": window_z}}


def build_payload(results, quotes=None):
    snap, summary = results["snapshot"], results["summary"]
    slices = sorted(results["slices"], key=lambda s: s["maturity"])
    if len(slices) < 2:
        raise ValueError("The dashboard needs at least two calibrated expiries")
    head = next((s for s in slices if s["expiry"] == summary.get("headline_expiry")), slices[len(slices) // 2])
    law = summary["atm_skew_power_law"]
    days = np.array([s["days"] for s in slices])
    law_days = np.geomspace(days.min(), days.max(), 40)
    p80 = head.get("tails", {}).get("S_T < 0.80 F")
    return {
        "snapshot": {key: snap.get(key) for key in ("underlying", "spot", "asof", "source", "contracts", "expiries")}
                    | {"sha256": (snap.get("sha256") or "")[:16]},
        "synthetic": str(snap.get("source", "")).startswith("synthetic"),
        "config": results.get("config", {}),
        "summary": {
            "quotes": summary["quotes"], "expiries": summary["expiries"],
            "svi_inside": _num(summary["inside_bid_ask"]["svi"]),
            "flat_inside": _num(summary["inside_bid_ask"]["flat_atm_per_expiry"]),
            "one_vol_inside": _num(summary["inside_bid_ask"].get("one_vol_for_everything")),
            "svi_median_spreads": _num(summary["median_abs_error_half_spreads"]["svi"]),
            "flat_median_spreads": _num(summary["median_abs_error_half_spreads"]["flat_atm_per_expiry"]),
            "atm_30d": _num(interpolate_atm_vol(slices, 30)),
            "headline": head["expiry"], "headline_days": _num(head["days"], 3),
            "headline_rr": _num(head.get("risk_reversal_25d")),
            "headline_p80": {"svi": _num(p80["svi"]), "flat": _num(p80["flat_black_scholes"])} if p80 else None,
            "skew_alpha": _num(law["alpha"]), "skew_coefficient": _num(law["coefficient"]),
            "calendar": summary["calendar"], "butterfly_violations": summary["butterfly_violations"],
            "lee_violations": summary["lee_violations"], "by_wing": summary.get("by_wing", {}),
        },
        "skipped": results.get("skipped", []),
        "slices": [_slice_view(s, quotes) for s in slices],
        "surface": surface_grid(slices, min_z=results.get("config", {}).get("min_z") or -4.0,
                                max_z=results.get("config", {}).get("max_z") or 3.0),
        "skew_law": {"days": _nums(law_days, 3),
                     "skew": _nums(law["coefficient"] * (law_days / 365) ** law["alpha"])},
        "has_market": quotes is not None,
    }


def _plotly_tag(mode):
    if mode == "cdn":
        try:
            from plotly.offline.offline import get_plotlyjs_version
            version = get_plotlyjs_version()
        except ImportError:
            version = "3.0.1"
        return f'<script src="{PLOTLY_CDN.format(version=version)}" charset="utf-8"></script>'
    if mode == "inline":
        try:
            from plotly.offline import get_plotlyjs
        except ImportError as error:
            raise RuntimeError("Embedding plotly.js needs the `plotly` package; install it or use --plotlyjs cdn") from error
        return f"<script>{get_plotlyjs()}</script>"
    raise ValueError(f"plotlyjs must be 'inline' or 'cdn', not {mode!r}")


def render(payload, plotlyjs="inline"):
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    title = f"{payload['snapshot']['underlying']} implied volatility surface"
    return (TEMPLATE.replace("__TITLE__", html.escape(title))
            .replace("__PLOTLY__", _plotly_tag(plotlyjs))
            .replace("__DATA__", data))


def write_dashboard(report_dir, output=None, plotlyjs="inline"):
    results, quotes = load_report(report_dir)
    path = Path(output) if output else Path(report_dir) / "dashboard.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(build_payload(results, quotes), plotlyjs))
    return path


TEMPLATE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f9; --surface: #ffffff; --ink: #191919; --ink-2: #666666; --grid: #e7e7e7; --axis: #c2c2c2;
  --ring: rgba(11,11,11,0.10); --chip: #f1f2f4; --chip-on: #191919; --chip-on-ink: #ffffff;
  --svi: #257de0; --flat: #f47230; --call: #00a888; --market: #191919; --errbar: #a9b0b8;
  --good: #006c10; --bad: #c42b2c; --band: rgba(37,125,224,0.08);
  --seq: "#cce3fd,#9dc8f7,#6aabf1,#338ced,#2370cd,#1757ac,#0e3d7e";
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c; --grid: #303030; --axis: #474747;
  --ring: rgba(255,255,255,0.10); --chip: #262626; --chip-on: #efefef; --chip-on-ink: #0b0b0b;
  --svi: #338ced; --flat: #e76624; --call: #00a888; --market: #efefef; --errbar: #5d6166;
  --good: #53c556; --bad: #eb6263; --band: rgba(51,140,237,0.12);
  --seq: "#0e3d7e,#1757ac,#2370cd,#338ced,#6aabf1,#9dc8f7,#cce3fd";
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
  font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1240px; margin: 0 auto; padding: 32px 24px 64px; }
header { display: flex; justify-content: space-between; align-items: flex-start; gap: 24px; flex-wrap: wrap; }
.eyebrow { font-size: 12px; letter-spacing: .08em; text-transform: uppercase; color: var(--ink-2); margin: 0 0 6px; }
h1 { font-size: 28px; line-height: 1.2; margin: 0 0 6px; font-weight: 650; }
h2 { font-size: 17px; margin: 0; font-weight: 620; }
.sub { color: var(--ink-2); margin: 0; max-width: 780px; }
.warn { color: var(--bad); font-weight: 600; }
.theme { border: 1px solid var(--ring); background: var(--surface); color: var(--ink); border-radius: 8px;
  padding: 6px 12px; font: inherit; font-size: 13px; cursor: pointer; }
.kpis { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin: 24px 0; }
.kpi { background: var(--surface); border: 1px solid var(--ring); border-radius: 12px; padding: 14px 16px; }
.kpi .label { font-size: 12.5px; color: var(--ink-2); }
.kpi .value { font-size: 26px; font-weight: 650; margin: 2px 0; letter-spacing: -.01em; }
.kpi .note { font-size: 12.5px; color: var(--ink-2); }
.card { background: var(--surface); border: 1px solid var(--ring); border-radius: 12px; padding: 18px 18px 10px; }
.card-head { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; flex-wrap: wrap; margin-bottom: 4px; }
.card p.caption { color: var(--ink-2); font-size: 13px; margin: 2px 0 6px; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 16px; }
.explorer { display: grid; grid-template-columns: minmax(0, 1fr) 300px; gap: 16px; margin-top: 16px; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0 4px; }
.chip { border: 0; background: var(--chip); color: var(--ink); border-radius: 999px; padding: 4px 10px;
  font: inherit; font-size: 12.5px; cursor: pointer; font-variant-numeric: tabular-nums; }
.chip:hover { outline: 1px solid var(--axis); }
.chip[aria-pressed="true"] { background: var(--chip-on); color: var(--chip-on-ink); }
.toggle { display: inline-flex; gap: 6px; align-items: center; font-size: 13px; color: var(--ink-2); cursor: pointer; }
.plot { width: 100%; }
#surface { height: 640px; }
#smile { height: 520px; }
#density { height: 400px; }
#term, #skew { height: 340px; }
.stats h3 { font-size: 15px; margin: 0 0 2px; }
.stats .muted { color: var(--ink-2); font-size: 13px; margin: 0 0 10px; }
.stats dl { display: grid; grid-template-columns: 1fr auto; gap: 5px 12px; margin: 0 0 14px; font-size: 13.5px; }
.stats dt { color: var(--ink-2); }
.stats dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; }
.stats .section { font-size: 12px; letter-spacing: .06em; text-transform: uppercase; color: var(--ink-2);
  border-top: 1px solid var(--grid); padding-top: 10px; margin: 4px 0 8px; }
.legend { display: flex; gap: 16px; flex-wrap: wrap; font-size: 12.5px; color: var(--ink-2); margin: 4px 0 0; }
.legend span::before { content: ""; display: inline-block; width: 14px; height: 0; vertical-align: middle;
  margin-right: 6px; border-top: 2px solid var(--c); }
.legend span.dash::before { border-top-style: dashed; }
.legend span.dot::before { width: 7px; height: 7px; border: 0; border-radius: 50%; background: var(--c); }
table { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
th, td { padding: 7px 8px; text-align: right; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
thead th { color: var(--ink-2); font-weight: 560; font-size: 12px; }
tbody tr { cursor: pointer; }
tbody tr:hover { background: var(--band); }
tbody tr.on { background: var(--band); box-shadow: inset 3px 0 0 var(--svi); }
.table-wrap { overflow-x: auto; }
.notes { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 16px; }
.notes .card { padding-bottom: 14px; font-size: 13.5px; }
.notes p, .notes li { color: var(--ink-2); }
.notes ol { padding-left: 18px; margin: 8px 0 0; }
.notes li { margin-bottom: 6px; }
.notes b { color: var(--ink); font-weight: 600; }
footer { color: var(--ink-2); font-size: 12.5px; margin-top: 24px; }
code { font-size: 12.5px; }
@media (max-width: 1080px) { .kpis { grid-template-columns: repeat(3, 1fr); } }
@media (max-width: 860px) {
  .grid2, .explorer, .notes { grid-template-columns: 1fr; }
  .kpis { grid-template-columns: repeat(2, 1fr); }
  #surface { height: 480px; }
}
</style>
__PLOTLY__
</head>
<body>
<main>
<header>
  <div>
    <p class="eyebrow">QuantLab · Experiment 004 · Volatility surface</p>
    <h1 id="title"></h1>
    <p class="sub" id="subtitle"></p>
  </div>
  <button class="theme" id="theme" type="button">Dark mode</button>
</header>

<section class="kpis" id="kpis" aria-label="Headline numbers"></section>

<section class="card">
  <div class="card-head">
    <h2>Implied volatility surface</h2>
    <div style="display:flex;gap:18px;flex-wrap:wrap"><label class="toggle" id="quotes-toggle"><input type="checkbox" id="showquotes"> Market quotes</label><label class="toggle"><input type="checkbox" id="extrapolate"> SVI extrapolation beyond quoted strikes</label></div>
  </div>
  <p class="caption">SVI fit per expiry, Black-76 implied vol against strike as a percent of each expiry's forward. Drag to rotate, scroll to zoom. <span id="surface-note"></span></p>
  <div id="surface" class="plot"></div>
</section>

<section class="explorer">
  <div class="card">
    <div class="card-head">
      <h2 id="smile-title">Smile</h2>
      <span class="caption" style="color:var(--ink-2);font-size:12.5px">← → to step through expiries</span>
    </div>
    <div class="chips" id="chips" role="group" aria-label="Expiry"></div>
    <div class="legend" id="smile-legend"></div>
    <div id="smile" class="plot"></div>
  </div>
  <aside class="card stats" id="stats" aria-live="polite"></aside>
</section>

<section class="grid2">
  <div class="card">
    <div class="card-head">
      <h2 id="density-title">Risk-neutral distribution</h2>
      <label class="toggle"><input type="checkbox" id="logy"> Log scale</label>
    </div>
    <p class="caption">Breeden-Litzenberger density implied by the SVI smile vs. a lognormal at the same ATM vol.</p>
    <div class="legend"><span style="--c:var(--svi)">Implied by the smile</span><span class="dash" style="--c:var(--flat)">Lognormal (flat Black-Scholes)</span></div>
    <div id="density" class="plot"></div>
  </div>
  <div class="card">
    <div class="card-head"><h2>Term structure</h2></div>
    <p class="caption">ATM and 25-delta vols by expiry. Click a point to open that smile.</p>
    <div class="legend"><span class="dot" style="--c:var(--flat)">25Δ put</span><span class="dot" style="--c:var(--svi)">ATM</span><span class="dot" style="--c:var(--call)">25Δ call</span></div>
    <div id="term" class="plot"></div>
  </div>
</section>

<section class="grid2">
  <div class="card">
    <div class="card-head"><h2>ATM skew decays as a power law</h2></div>
    <p class="caption" id="skew-caption"></p>
    <div id="skew" class="plot"></div>
  </div>
  <div class="card">
    <div class="card-head"><h2>Where flat Black-Scholes fails</h2></div>
    <p class="caption">Share of quotes priced inside the bid-ask, by region. Flat = each expiry's own ATM vol.</p>
    <div class="legend"><span class="dot" style="--c:var(--svi)">SVI smile</span><span class="dot" style="--c:var(--flat)">Flat Black-Scholes</span></div>
    <div id="wings" class="plot" style="height:340px"></div>
  </div>
</section>

<section class="card" style="margin-top:16px">
  <div class="card-head"><h2>Calibration by expiry</h2><span style="color:var(--ink-2);font-size:12.5px">Click a row to open its smile</span></div>
  <div class="table-wrap"><table id="table"></table></div>
</section>

<section class="notes">
  <div class="card">
    <h2>Method</h2>
    <ol id="method"></ol>
  </div>
  <div class="card">
    <h2>Checks and caveats</h2>
    <ol id="checks"></ol>
  </div>
</section>
<footer id="footer"></footer>
</main>

<script id="payload" type="application/json">__DATA__</script>
<script>
(function () {
"use strict";
const D = JSON.parse(document.getElementById("payload").textContent);
const S = D.slices;
const $ = (id) => document.getElementById(id);
const pct = (x, d = 1) => x == null ? "–" : (100 * x).toFixed(d) + "%";
const g3 = (x) => x == null ? "–" : (Math.abs(x) < 0.0005 ? 0 : x).toFixed(3);
const pts = (x, d = 1, sign = true) => x == null ? "–" : (sign && x > 0 ? "+" : "") + (100 * x).toFixed(d);
const money = (x) => x == null ? "–" : "$" + x.toLocaleString("en-US", {minimumFractionDigits: 2, maximumFractionDigits: 2});
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const fmtDate = (iso) => new Date(iso + "T12:00:00Z").toLocaleDateString("en-US", {month: "short", day: "numeric", year: "numeric", timeZone: "UTC"});
const shortDate = (iso) => new Date(iso + "T12:00:00Z").toLocaleDateString("en-US", {month: "short", day: "numeric", timeZone: "UTC"});
const plotConfig = {responsive: true, displaylogo: false, modeBarButtonsToRemove: ["select2d", "lasso2d", "autoScale2d", "toggleSpikelines"]};
let current = S.findIndex((s) => s.expiry === D.summary.headline);
if (current < 0) current = Math.floor(S.length / 2);

// ---------- theme ----------
const stored = (() => { try { return localStorage.getItem("quantlab-theme"); } catch (e) { return null; } })();
const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
function setTheme(name) {
  document.documentElement.dataset.theme = name;
  $("theme").textContent = name === "dark" ? "Light mode" : "Dark mode";
}
setTheme(stored || (prefersDark ? "dark" : "light"));
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
function colors() {
  return {ink: css("--ink"), ink2: css("--ink-2"), grid: css("--grid"), axis: css("--axis"), surface: css("--surface"),
          svi: css("--svi"), flat: css("--flat"), call: css("--call"), market: css("--market"), errbar: css("--errbar"),
          band: css("--band"), seq: css("--seq").replace(/"/g, "").split(",")};
}
function baseLayout(c, extra) {
  const axis = {gridcolor: c.grid, linecolor: c.axis, zerolinecolor: c.grid, tickfont: {color: c.ink2, size: 11},
                title: {font: {color: c.ink2, size: 12}}, showline: true, ticks: "", automargin: true};
  const layout = {paper_bgcolor: c.surface, plot_bgcolor: c.surface, font: {family: "system-ui, -apple-system, Segoe UI, sans-serif", color: c.ink, size: 12},
                  margin: {l: 56, r: 16, t: 12, b: 48}, showlegend: false, hovermode: "closest",
                  hoverlabel: {bgcolor: c.surface, bordercolor: c.axis, font: {color: c.ink, size: 12}},
                  xaxis: Object.assign({}, axis), yaxis: Object.assign({}, axis)};
  for (const key of Object.keys(extra || {})) {
    layout[key] = (key === "xaxis" || key === "yaxis") ? Object.assign({}, axis, extra[key]) : extra[key];
  }
  return layout;
}

// ---------- static text ----------
const snap = D.snapshot, sm = D.summary;
$("title").textContent = snap.underlying + " implied volatility surface";
const asof = new Date(snap.asof);
const asofText = isNaN(asof) ? snap.asof : asof.toLocaleString("en-US", {month: "short", day: "numeric", year: "numeric", hour: "numeric", minute: "2-digit", timeZone: "America/New_York"}) + " ET";
$("subtitle").innerHTML = (D.synthetic ? '<span class="warn">Synthetic test chain, not market data.</span> ' : "") +
  esc({yahoo: "Yahoo Finance", cboe: "Cboe"}[snap.source] || snap.source) + " delayed quotes as of " + esc(asofText) + " · spot " + money(snap.spot) + " · " +
  sm.quotes.toLocaleString() + " out-of-the-money quotes calibrated across " + sm.expiries + " expiries (" +
  Math.round(S[0].days) + " to " + Math.round(S[S.length - 1].days) + " days)";

const p80 = sm.headline_p80;
const kpis = [
  ["30-day ATM vol", pct(sm.atm_30d), "interpolated in total variance"],
  ["25Δ risk reversal", pts(sm.headline_rr) + " pts", "call minus put vol, " + shortDate(sm.headline) + " expiry"],
  ["Quotes inside bid-ask", pct(sm.svi_inside, 0) + " vs " + pct(sm.flat_inside, 0), "SVI smile vs. flat Black-Scholes"],
  p80 ? ["P(fall > 20%) by " + shortDate(sm.headline), pct(p80.svi) + " vs " + pct(p80.flat), "smile-implied vs. lognormal (" + (p80.svi / p80.flat).toFixed(1) + "x)"] : null,
  ["ATM skew decay", {html: "T<sup>" + esc(sm.skew_alpha.toFixed(2).replace("-", "−")) + "</sup>"}, "power law; rough-vol benchmark ≈ T^−0.5"],
].filter(Boolean);
$("kpis").innerHTML = kpis.map(([l, v, n]) => `<div class="kpi"><div class="label">${esc(l)}</div><div class="value">${v && v.html ? v.html : esc(v)}</div><div class="note">${esc(n)}</div></div>`).join("");
$("surface-note").textContent = "Drawn over the calibration window, " + (D.config.min_z ?? -4) + " to +" + (D.config.max_z ?? 3) + " ATM standard deviations from the forward.";
if (!D.has_market) $("quotes-toggle").style.display = "none";

$("skew-caption").innerHTML = "|∂σ/∂k| at the money vs. days to expiry, log-log. Fitted exponent " + sm.skew_alpha.toFixed(2) +
  "; Heston-type models predict a flat short end, while equity indexes show roughly −0.5, a key argument for rough volatility.";

const cfg = D.config || {};
const rateText = cfg.rate == null
  ? "Forward and discount factor from a put-call parity regression near the money (European options)."
  : "SPY options are American, so the discount uses a fixed " + pct(cfg.rate, 2) + " rate and each forward comes from put-call parity on near-the-money strikes below spot, absorbing the dividend yield.";
$("method").innerHTML = [
  "<b>Forwards.</b> " + rateText,
  "<b>Implied vols.</b> Out-of-the-money puts and calls only, bid, mid and ask inverted with Black-76 on the forward.",
  "<b>SVI per expiry.</b> Total variance w(k) = a + b(ρ(k − m) + √((k − m)² + σ²)), fit by weighted least squares with each residual scaled by the quote's half-spread in vol, b(1 + |ρ|) ≤ 2 (Lee) and a butterfly-arbitrage penalty.",
  "<b>Benchmark.</b> Flat Black-Scholes prices every strike at the expiry's own ATM vol, the most generous flat model. One vol for the whole surface gets " + pct(sm.one_vol_inside) + " of quotes inside the bid-ask.",
  "<b>Density.</b> The second strike-derivative of call prices (Breeden-Litzenberger) in closed form for SVI: p(k) = g(k) / √(2πw) · exp(−d₂²/2).",
].map((t) => "<li>" + t + "</li>").join("");

const cal = sm.calendar || {violations: [], pairs_checked: 0};
const worst = cal.violations.length ? Math.min(...cal.violations.map((v) => v.worst_total_variance_gap)) : 0;
$("checks").innerHTML = [
  sm.butterfly_violations.length
    ? "<b>Butterfly.</b> g(k) &lt; 0 somewhere in " + sm.butterfly_violations.length + " slices: " + esc(sm.butterfly_violations.join(", ")) + "."
    : "<b>Butterfly.</b> Gatheral's g(k) ≥ 0 over every quoted range plus a 25% margin, so every implied density is nonnegative.",
  cal.violations.length
    ? "<b>Calendar.</b> " + cal.violations.length + " of " + cal.pairs_checked + " adjacent expiry pairs cross (worst total-variance gap " + worst.toExponential(1) + "). Slices are fit independently; gaps this small are within quote noise, and a joint SSVI fit would remove them."
    : "<b>Calendar.</b> Total variance increases with maturity at every strike checked.",
  "<b>Lee bound.</b> " + (sm.lee_violations.length ? "Fails for " + esc(sm.lee_violations.join(", ")) : "b(1 + |ρ|) ≤ 2 holds for every slice") + ".",
  "<b>In-sample.</b> SVI has 5 parameters per expiry, so inside-bid-ask rates measure shape fit, not forecasting skill. Risk-neutral probabilities include the crash-risk premium and overstate real-world odds.",
  "<b>American exercise.</b> SPY options are American and pay dividends; OTM quotes keep the early-exercise premium small, but SPX (European) is cleaner: <code>--symbol ^SPX --rate none</code>.",
].map((t) => "<li>" + t + "</li>").join("");

$("footer").innerHTML = "Built by <code>quantlab-surface dashboard</code> from <code>results.json</code>" + (D.has_market ? " and <code>quotes.csv</code>" : "") +
  (snap.sha256 ? " · snapshot fingerprint <code>" + esc(snap.sha256) + "</code>" : "") +
  (D.skipped.length ? " · skipped: " + esc(D.skipped.map((s) => s.expiry + " (" + s.reason + ")").join("; ")) : "") +
  " · Educational research, not investment advice.";

// ---------- chips and table ----------
$("chips").innerHTML = S.map((s, i) => `<button class="chip" type="button" data-i="${i}" title="${esc(fmtDate(s.expiry))}">${Math.round(s.days)}d</button>`).join("");
$("chips").addEventListener("click", (e) => { const b = e.target.closest(".chip"); if (b) select(+b.dataset.i); });
$("table").innerHTML = "<thead><tr><th>Expiry</th><th>Days</th><th>Quotes</th><th>Forward</th><th>ATM vol</th><th>25Δ put</th><th>25Δ call</th><th>RR (pts)</th><th>BF (pts)</th><th>Fit RMSE (pts)</th><th>Flat inside</th><th>SVI inside</th><th>min g(k)</th></tr></thead><tbody>" +
  S.map((s, i) => `<tr data-i="${i}"><td>${esc(fmtDate(s.expiry))}</td><td>${Math.round(s.days)}</td><td>${s.quotes}</td><td>${s.forward.toFixed(2)}</td><td>${pct(s.atm_vol)}</td><td>${pct(s.put_25d_vol)}</td><td>${pct(s.call_25d_vol)}</td><td>${pts(s.rr_25d)}</td><td>${pts(s.bf_25d, 2)}</td><td>${pts(s.vol_rmse, 2, false)}</td><td>${pct(s.flat_inside, 0)}</td><td>${pct(s.svi_inside, 0)}</td><td>${g3(s.min_g)}</td></tr>`).join("") + "</tbody>";
$("table").addEventListener("click", (e) => { const r = e.target.closest("tr[data-i]"); if (r) { select(+r.dataset.i); $("smile").scrollIntoView({behavior: "smooth", block: "center"}); } });
document.addEventListener("keydown", (e) => {
  if (e.target.closest("input, textarea, select")) return;
  if (e.key === "ArrowRight" && current < S.length - 1) select(current + 1);
  if (e.key === "ArrowLeft" && current > 0) select(current - 1);
});

// ---------- charts ----------
function drawSurface(c) {
  const g = D.surface;
  const full = $("extrapolate").checked;
  const z = full ? g.full : g.window.vol;
  const x = g.moneyness.map((m) => 100 * m);
  const xs = full ? x : g.window.moneyness.map((row) => row.map((m) => 100 * m));
  const zp = z.map((row) => row.map((v) => v == null ? null : 100 * v));
  const custom = g.expiry.map((e) => x.map(() => fmtDate(e)));
  const n = c.seq.length;
  const traces = [{
    type: "surface", x: xs, y: full ? g.days : g.days.map((d) => x.map(() => d)), z: zp, customdata: custom,
    colorscale: c.seq.map((col, i) => [i / (n - 1), col]), showscale: true,
    colorbar: {title: {text: "Implied vol (%)", side: "right", font: {color: c.ink2, size: 11}}, tickfont: {color: c.ink2, size: 11}, thickness: 12, len: 0.6, x: 0.94, outlinewidth: 0, ticksuffix: "%"},
    contours: {z: {show: true, usecolormap: false, color: c.surface, width: 1, highlight: false, start: 0, end: 200, size: 2}},
    lighting: {ambient: 0.85, diffuse: 0.35, specular: 0.05, roughness: 0.9}, opacity: 1,
    hovertemplate: "%{customdata} (%{y:.0f}d)<br>Strike %{x:.1f}% of forward<br>Implied vol %{z:.1f}%<extra>SVI</extra>",
  }];
  if (D.has_market && $("showquotes").checked) {
    const mx = [], my = [], mz = [], mt = [];
    S.forEach((s) => { if (!s.market) return; s.market.k.forEach((k, j) => {
      const m = 100 * Math.exp(k);
      if (m < x[0] - 0.01 || m > x[x.length - 1] + 0.01) return;
      mx.push(m); my.push(s.days); mz.push(100 * s.market.mid[j]);
      mt.push(fmtDate(s.expiry) + " · " + s.market.kind[j] + " " + s.market.strike[j]);
    }); });
    traces.push({type: "scatter3d", mode: "markers", x: mx, y: my, z: mz, text: mt,
      marker: {size: 2.2, color: c.market, opacity: 0.8},
      hovertemplate: "%{text}<br>Strike %{x:.1f}% of forward<br>Market mid %{z:.1f}%<extra>Quote</extra>"});
  }
  const ax = (title, extra) => Object.assign({title: {text: title, font: {color: c.ink2, size: 12}}, gridcolor: c.grid, linecolor: c.axis,
    zerolinecolor: c.grid, tickfont: {color: c.ink2, size: 11}, backgroundcolor: c.surface, showbackground: true}, extra);
  const ticks = [7, 14, 30, 60, 90, 180, 365, 730].filter((t) => t >= g.days[0] * 0.8 && t <= g.days[g.days.length - 1] * 1.25);
  const layout = baseLayout(c, {margin: {l: 0, r: 0, t: 0, b: 0},
    scene: {xaxis: ax("Strike / forward (%)", {ticksuffix: "%"}),
            yaxis: ax("Days to expiry", {type: "log", tickvals: ticks, ticktext: ticks.map(String)}),
            zaxis: ax("Implied vol (%)", {ticksuffix: "%"}),
            camera: {eye: {x: 0.85, y: -1.75, z: 0.62}, center: {x: 0, y: 0, z: -0.15}},
            aspectmode: "manual", aspectratio: {x: 1.35, y: 1.25, z: 0.75}}});
  Plotly.react("surface", traces, layout, plotConfig);
}

function drawSmile(c) {
  const s = S[current];
  const svi = {type: "scatter", mode: "lines", x: s.smile.strike, y: s.smile.vol.map((v) => 100 * v), customdata: s.smile.k.map((k) => 100 * Math.exp(k)),
    line: {color: c.svi, width: 2.2}, hovertemplate: "Strike %{x:.0f} (%{customdata:.1f}% of fwd)<br>SVI vol %{y:.2f}%<extra></extra>"};
  const flat = {type: "scatter", mode: "lines", x: [s.smile.strike[0], s.smile.strike[s.smile.strike.length - 1]],
    y: [100 * s.atm_vol, 100 * s.atm_vol], line: {color: c.flat, width: 2, dash: "dash"}, hoverinfo: "skip"};
  const traces = [flat];
  let ylo = 100 * Math.min(...s.smile.vol), yhi = 100 * Math.max(...s.smile.vol);
  if (s.market) {
    const m = s.market;
    const mid = m.mid.map((v) => 100 * v);
    const up = m.ask.map((v, i) => v == null ? 0 : Math.max(0, 100 * v - mid[i]));
    const down = m.bid.map((v, i) => v == null ? mid[i] - 0 : Math.max(0, mid[i] - 100 * v));
    const text = m.strike.map((k, i) => `${m.kind[i]} ${k} · bid ${pct(m.bid[i])} / ask ${pct(m.ask[i])}` + (m.svi_inside[i] ? " · SVI inside" : ""));
    traces.push({type: "scatter", mode: "markers", x: m.strike, y: mid, text: text,
      marker: {color: c.market, size: 5}, error_y: {type: "data", symmetric: false, array: up, arrayminus: down, color: c.errbar, thickness: 1.2, width: 0},
      hovertemplate: "%{text}<br>Mid vol %{y:.2f}%<extra></extra>"});
    const sorted = mid.filter((v) => v != null).sort((a, b) => a - b);
    ylo = Math.min(ylo, sorted[0]);
    yhi = Math.min(Math.max(yhi, sorted[Math.floor(0.98 * (sorted.length - 1))]), 2.5 * 100 * s.atm_vol);
  }
  traces.push(svi);
  const pad = (yhi - ylo) * 0.08;
  const layout = baseLayout(c, {
    xaxis: {title: {text: "Strike ($)"}}, yaxis: {title: {text: "Implied vol (%)"}, ticksuffix: "%", range: [Math.max(0, ylo - pad), yhi + pad]},
    shapes: [{type: "line", x0: s.forward, x1: s.forward, yref: "paper", y0: 0, y1: 1, line: {color: c.axis, width: 1, dash: "dot"}}],
    annotations: [{x: s.forward, yref: "paper", y: 1, text: "forward " + s.forward.toFixed(0), showarrow: false, yanchor: "bottom", font: {size: 11, color: c.ink2}},
                  {xref: "paper", x: 1, y: 100 * s.atm_vol, text: "flat " + pct(s.atm_vol), showarrow: false, xanchor: "right", yanchor: "bottom", font: {size: 11, color: c.ink2}}],
    margin: {l: 56, r: 16, t: 22, b: 48}});
  Plotly.react("smile", traces, layout, plotConfig);
  $("smile-title").textContent = "Smile · " + fmtDate(s.expiry) + " (" + Math.round(s.days) + " days)";
  $("smile-legend").innerHTML = (s.market ? '<span class="dot" style="--c:var(--market)">Market mid, bars = bid-ask</span>' : "") +
    '<span style="--c:var(--svi)">SVI fit</span><span class="dash" style="--c:var(--flat)">Flat Black-Scholes (ATM vol)</span>';
}

function drawDensity(c) {
  const s = S[current], d = s.density, log = $("logy").checked;
  const traces = [
    {type: "scatter", mode: "lines", x: d.price, y: d.lognormal.map((v) => 100 * v), line: {color: c.flat, width: 2, dash: "dash"}, hovertemplate: "S<sub>T</sub> = %{x:.0f}<br>Lognormal %{y:.3f}% per $1<extra></extra>"},
    {type: "scatter", mode: "lines", x: d.price, y: d.svi.map((v) => v == null ? null : 100 * v), line: {color: c.svi, width: 2.2}, fill: "tozeroy", fillcolor: c.band, hovertemplate: "S<sub>T</sub> = %{x:.0f}<br>Smile-implied %{y:.3f}% per $1<extra></extra>"},
  ];
  const peak = 100 * Math.max(...d.svi.filter((v) => v != null), ...d.lognormal);
  const layout = baseLayout(c, {xaxis: {title: {text: snap.underlying + " price at expiry ($)"}},
    yaxis: log ? {title: {text: "Probability per $1 (%, log)"}, type: "log", range: [Math.log10(peak) - 4, Math.log10(peak) + 0.15], exponentformat: "none"}
               : {title: {text: "Probability per $1 (%)"}, rangemode: "tozero", ticksuffix: "%"},
    shapes: [{type: "line", x0: s.forward, x1: s.forward, yref: "paper", y0: 0, y1: 1, line: {color: c.axis, width: 1, dash: "dot"}},
             {type: "line", x0: 0.8 * s.forward, x1: 0.8 * s.forward, yref: "paper", y0: 0, y1: 1, line: {color: c.axis, width: 1, dash: "dot"}}],
    annotations: [{x: s.forward, yref: "paper", y: 1, text: "forward", showarrow: false, yanchor: "bottom", font: {size: 11, color: c.ink2}},
                  {x: 0.8 * s.forward, yref: "paper", y: 1, text: "−20%", showarrow: false, yanchor: "bottom", font: {size: 11, color: c.ink2}}],
    margin: {l: 64, r: 16, t: 22, b: 48}});
  Plotly.react("density", traces, layout, plotConfig);
  $("density-title").textContent = "Risk-neutral distribution · " + shortDate(s.expiry);
}

function drawTerm(c) {
  const days = S.map((s) => s.days), dates = S.map((s) => fmtDate(s.expiry));
  const series = [["25Δ put", "put_25d_vol", c.flat], ["ATM", "atm_vol", c.svi], ["25Δ call", "call_25d_vol", c.call]];
  const traces = series.map(([name, key, color]) => ({type: "scatter", mode: "lines+markers", name: name, x: days, y: S.map((s) => s[key] == null ? null : 100 * s[key]),
    customdata: dates, line: {color: color, width: 2}, marker: {color: color, size: 8, line: {color: c.surface, width: 2}},
    hovertemplate: "%{customdata} (%{x:.0f}d)<br>" + name + " %{y:.2f}%<extra></extra>"}));
  const ticks = [7, 14, 30, 60, 90, 180, 365, 730].filter((t) => t >= days[0] * 0.8 && t <= days[days.length - 1] * 1.25);
  const s = S[current];
  const layout = baseLayout(c, {xaxis: {title: {text: "Days to expiry (log scale)"}, type: "log", tickvals: ticks, ticktext: ticks.map(String)},
    yaxis: {title: {text: "Implied vol (%)"}, ticksuffix: "%"}, hovermode: "x unified",
    shapes: [{type: "line", x0: s.days, x1: s.days, yref: "paper", y0: 0, y1: 1, line: {color: c.axis, width: 1}}]});
  Plotly.react("term", traces, layout, plotConfig);
}

function drawSkew(c) {
  const days = S.map((s) => s.days);
  const ticks = [7, 14, 30, 60, 90, 180, 365, 730].filter((t) => t >= days[0] * 0.8 && t <= days[days.length - 1] * 1.25);
  const traces = [
    {type: "scatter", mode: "lines", x: D.skew_law.days, y: D.skew_law.skew, line: {color: c.ink2, width: 1.5, dash: "dash"},
     hovertemplate: "Power law %{y:.3f}<extra></extra>"},
    {type: "scatter", mode: "markers", x: days, y: S.map((s) => Math.abs(s.atm_skew)), customdata: S.map((s) => fmtDate(s.expiry)),
     marker: {color: c.svi, size: 9, line: {color: c.surface, width: 2}}, hovertemplate: "%{customdata} (%{x:.0f}d)<br>|ATM skew| %{y:.3f}<extra></extra>"},
  ];
    const layout = baseLayout(c, {xaxis: {title: {text: "Days to expiry (log scale)"}, type: "log", tickvals: ticks, ticktext: ticks.map(String)},
    yaxis: {title: {text: "|∂σ/∂k| at the money (log)"}, type: "log"},
    annotations: [{xref: "paper", yref: "paper", x: 0.98, y: 0.96, text: "dashed: fit ∝ T<sup>" + sm.skew_alpha.toFixed(2) + "</sup>",
                   showarrow: false, xanchor: "right", yanchor: "top", font: {size: 12, color: c.ink2}}]});
  Plotly.react("skew", traces, layout, plotConfig);
}

function drawWings(c) {
  const entries = Object.entries(sm.by_wing).filter(([, v]) => v.quotes);
  if (!entries.length) { $("wings").textContent = "No regional breakdown in results.json."; return; }
  const names = entries.map(([k, v]) => k.replace("put wing (k < -5%)", "Put wing (K < 95% F)").replace("call wing (k > 5%)", "Call wing (K > 105% F)").replace("near the money", "Near the money") + "<br><span style='font-size:11px'>" + v.quotes + " quotes</span>");
  const bar = (key, name, color) => ({type: "bar", name: name, y: names, x: entries.map(([, v]) => v[key] == null ? 0 : 100 * v[key]), orientation: "h",
    marker: {color: color, line: {color: c.surface, width: 2}}, text: entries.map(([, v]) => pct(v[key], 0)), textposition: "outside", cliponaxis: false,
    textfont: {color: c.ink, size: 12}, hovertemplate: name + ": %{x:.1f}% inside bid-ask<extra></extra>"});
  const traces = [bar("svi_inside", "SVI smile", c.svi), bar("flat_inside", "Flat Black-Scholes", c.flat)];
  const layout = baseLayout(c, {barmode: "group", bargap: 0.35, bargroupgap: 0.08,
    xaxis: {title: {text: "Quotes priced inside the bid-ask (%)"}, ticksuffix: "%", range: [0, Math.max(60, 100 * Math.max(...entries.map(([, v]) => v.svi_inside || 0)) + 12)]},
    yaxis: {autorange: "reversed", showline: false, gridcolor: "rgba(0,0,0,0)"}, margin: {l: 140, r: 24, t: 8, b: 48}});
  Plotly.react("wings", traces, layout, plotConfig);
}

function drawStats() {
  const s = S[current], p = s.svi_params;
  const tails = Object.entries(s.tails || {}).map(([label, v]) => `<dt>${esc(label.replace("S_T", "S"))}</dt><dd>${pct(v.svi)} <span style="color:var(--ink-2)">vs ${pct(v.flat)}</span></dd>`).join("");
  $("stats").innerHTML = `<h3>${esc(fmtDate(s.expiry))}</h3><p class="muted">${s.days.toFixed(1)} days · ${s.quotes} quotes calibrated</p>
    <dl><dt>Forward</dt><dd>${s.forward.toFixed(2)}</dd><dt>ATM vol</dt><dd>${pct(s.atm_vol, 2)}</dd>
    <dt>25Δ put / call</dt><dd>${pct(s.put_25d_vol)} / ${pct(s.call_25d_vol)}</dd>
    <dt>25Δ risk reversal</dt><dd>${pts(s.rr_25d, 2)} pts</dd><dt>25Δ butterfly</dt><dd>${pts(s.bf_25d, 2)} pts</dd>
    <dt>ATM skew ∂σ/∂k</dt><dd>${s.atm_skew.toFixed(3)}</dd></dl>
    <div class="section">Fit quality</div>
    <dl><dt>Vol RMSE</dt><dd>${pts(s.vol_rmse, 2, false)} pts</dd><dt>Inside bid-ask: SVI</dt><dd>${pct(s.svi_inside, 0)}</dd>
    <dt>Inside bid-ask: flat BS</dt><dd>${pct(s.flat_inside, 0)}</dd><dt>min g(k), no-arb if ≥ 0</dt><dd>${g3(s.min_g)}</dd></dl>
    ${tails ? '<div class="section">Risk-neutral odds: smile vs lognormal</div><dl>' + tails + "</dl>" : ""}
    <div class="section">SVI parameters</div>
    <dl><dt>a</dt><dd>${p.a.toFixed(4)}</dd><dt>b</dt><dd>${p.b.toFixed(4)}</dd><dt>ρ</dt><dd>${p.rho.toFixed(3)}</dd><dt>m</dt><dd>${p.m.toFixed(4)}</dd><dt>σ</dt><dd>${p.sigma.toFixed(4)}</dd></dl>`;
}

function select(i) {
  current = Math.max(0, Math.min(S.length - 1, i));
  document.querySelectorAll(".chip").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.i === current)));
  document.querySelectorAll("#table tbody tr").forEach((r) => r.classList.toggle("on", +r.dataset.i === current));
  const c = colors();
  drawSmile(c); drawDensity(c); drawStats();
  Plotly.relayout("term", {"shapes[0].x0": S[current].days, "shapes[0].x1": S[current].days});
}

function drawAll() {
  const c = colors();
  drawSurface(c); drawTerm(c); drawSkew(c); drawWings(c);
  select(current);
}

$("extrapolate").addEventListener("change", () => drawSurface(colors()));
$("showquotes").addEventListener("change", () => drawSurface(colors()));
$("logy").addEventListener("change", () => drawDensity(colors()));
$("theme").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  setTheme(next);
  try { localStorage.setItem("quantlab-theme", next); } catch (e) { /* file:// may block storage */ }
  drawAll();
});
drawAll();
$("term").on("plotly_click", (e) => { if (e.points && e.points.length) select(e.points[0].pointIndex); });
$("skew").on("plotly_click", (e) => { const pt = e.points && e.points.find((q) => q.curveNumber === 1); if (pt) select(pt.pointIndex); });
})();
</script>
</body>
</html>
'''
