"""Run the first research experiment and produce auditable report artifacts."""
import argparse
from dataclasses import asdict, dataclass
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .backtest import metrics, moving_average_targets, simulate
from .data import load_prices


@dataclass(frozen=True)
class Config:
    start: str = "2005-01-01"
    end: str = "2025-01-01"
    window: int = 200
    cost_bps: float = 5.0
    initial_cash: float = 100_000.0


def run(config, cache_dir="data/cache", output="reports/spy_sma200", refresh=False):
    start, end = pd.Timestamp(config.start), pd.Timestamp(config.end)
    if start >= end:
        raise ValueError("Start must precede exclusive end date")
    # Calendar padding is deliberately generous; actual warm-up is checked below.
    fetch_start = (start - pd.Timedelta(days=max(400, config.window * 3))).date().isoformat()
    prices, provenance = load_prices(fetch_start, config.end, cache_dir, refresh)
    targets, average = moving_average_targets(prices, config.window)
    evaluation = prices.loc[(prices.index >= start) & (prices.index < end)]
    if len(evaluation) < 2:
        raise ValueError("At least two evaluation sessions are required")
    targets = targets.reindex(evaluation.index)
    if targets.isna().any():
        raise ValueError("Insufficient prior history for a fully warmed-up signal")
    ledgers = {
        "SMA": simulate(evaluation, targets, config.initial_cash, config.cost_bps),
        "Buy and hold": simulate(evaluation, pd.Series(1.0, index=evaluation.index),
                                 config.initial_cash, config.cost_bps),
    }
    results = {name: metrics(ledger, config.initial_cash) for name, ledger in ledgers.items()}
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    for name, ledger in ledgers.items():
        ledger.to_csv(destination / ("sma_ledger.csv" if name == "SMA" else "buy_hold_ledger.csv"))
    manifest = {"config": asdict(config), "data": provenance, "metrics": results,
                "evaluation_start": str(evaluation.index[0].date()),
                "evaluation_end": str(evaluation.index[-1].date()), "sessions": len(evaluation)}
    (destination / "results.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True, layout="constrained")
    for name, ledger in ledgers.items():
        axes[0].plot(ledger.index, ledger.equity, label=name, linewidth=1.4)
        axes[1].plot(ledger.index, ledger.drawdown * 100, label=name, linewidth=1)
    axes[0].set(yscale="log", ylabel="Portfolio value ($, log)", title="SPY: next-open SMA versus buy and hold")
    axes[0].legend()
    axes[1].set(ylabel="Drawdown (%)")
    axes[2].plot(evaluation.index, evaluation.Close, label="Adjusted close", linewidth=1)
    axes[2].plot(evaluation.index, average.reindex(evaluation.index), label=f"{config.window}-session SMA", linewidth=1)
    axes[2].set(ylabel="Adjusted price ($)")
    axes[2].legend()
    for axis in axes:
        axis.grid(alpha=.2)
    fig.savefig(destination / "research.png")
    plt.close(fig)
    percent = {"total_return", "cagr", "annualized_volatility", "max_drawdown", "exposure"}
    rows = []
    for key in results["SMA"]:
        cells = []
        for name in ledgers:
            value = results[name][key]
            cells.append("N/A" if value is None else f"{value:.2%}" if key in percent else f"{value:,.2f}")
        rows.append(f"<tr><th>{key.replace('_', ' ')}</th><td>{cells[0]}</td><td>{cells[1]}</td></tr>")
    difference = results["SMA"]["cagr"] - results["Buy and hold"]["cagr"]
    report = f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>QuantLab · SPY research</title>
<style>body{{max-width:1050px;margin:48px auto;padding:0 24px;font:17px/1.65 system-ui;color:#192a3c;background:#fafbfc}}h1,h2{{line-height:1.2}}img{{width:100%}}table{{border-collapse:collapse;width:100%}}th,td{{text-align:right;padding:9px;border-bottom:1px solid #ccd5df}}th:first-child{{text-align:left}}code{{overflow-wrap:anywhere}}.eyebrow{{color:#356b80}}</style>
<p class="eyebrow">QUANTLAB / EXPERIMENT 001 / DESCRIPTIVE BASELINE</p>
<h1>Does a 200-session trend filter improve SPY’s return and drawdown profile?</h1>
<p>Actual window: {manifest['evaluation_start']} to {manifest['evaluation_end']} ({len(evaluation):,} sessions).
Configured moving average: {config.window} sessions. Starting capital: ${config.initial_cash:,.0f}.
One-way cost: {config.cost_bps:g} basis points of traded notional, applied to both portfolios.</p>
<h2>Method</h2><p>At session t’s close, hold SPY if its adjusted close is strictly above its trailing
{config.window}-session simple moving average, including that close; otherwise hold cash. Execute the
resulting target at session t+1’s adjusted open. Warm-up observations precede the evaluation window.
Buy and hold purchases at the first evaluation open. A signal at the final close cannot trade inside this sample.</p>
<p>The simulator carries existing units across overnight gaps before trading. Purchases reserve cash for
fees; sales deduct fees from proceeds. Fractional adjusted units are allowed, with no leverage, shorts,
taxes, cash interest, or final forced liquidation. Costs combine commission and slippage into a fixed
proportional charge. Open fills assume sufficient liquidity; they do not model an auction order book.</p>
<h2>Results</h2><table><tr><th>Metric</th><th>SMA</th><th>Buy and hold</th></tr>{''.join(rows)}</table>
<img src="research.png" alt="Equity curves, drawdowns, and SPY adjusted price with moving average">
<p>The SMA portfolio’s annualized compound return differs from buy and hold by {difference * 100:+.2f}
percentage points. Compare this with maximum drawdown and cash exposure: a smoother path can come with
lower market participation. This single historical comparison does not establish predictive skill.</p>
<h2>Metric conventions</h2><p>CAGR uses 252 sessions per year. Volatility is sample daily standard deviation
annualized by √252; Sharpe uses arithmetic mean daily return, zero risk-free rate, and √252 scaling.
The first return includes the first open-to-close move and entry cost relative to initial cash.
Drawdown includes initial cash in the high-water mark. Exposure is the fraction of sessions held after
opening trades; trades counts each entry or exit; turnover sums traded notional / pretrade opening equity.</p>
<h2>Data and reproducibility</h2><p>Yahoo Finance via yfinance, daily auto-adjusted Open and Close.
Adjustment incorporates splits and dividends as a total-return approximation; these are adjusted units,
not literal executable share prices or a separately modeled dividend cash ledger. Historical adjustments
may be revised, so this is not point-in-time data. Missing or invalid prices are rejected, not forward-filled;
exchange-calendar completeness is not independently certified.</p>
<p>Downloaded: {html.escape(provenance['downloaded_at'])}. Snapshot SHA-256:
<code>{provenance['sha256']}</code>. The adjacent results.json records parameters and provenance;
CSV ledgers expose daily positions, trades, costs, and equity. Retain the ignored local cache for exact replay.
A fresh vendor download may differ. Raw vendor data is excluded from the public repository.</p>
<h2>Limitations and next milestones</h2><p>The 200-session rule is a familiar preselected baseline, not an
optimized parameter. This entire period is descriptive research, not a held-out test; no significance or
out-of-sample claim is made. One asset, one period, retrospective data, zero cash yield, fixed costs, and
simplified fills limit conclusions. Future milestones: experiment tracking; prespecified train/validation/test
and walk-forward evaluation with cost and parameter sensitivity; a dashboard; and an LLM research assistant
whose suggestions must pass deterministic tests and review. No LLM makes trading decisions in this milestone.</p>
<p>Source: <a href="https://github.com/ranaroussi/yfinance">yfinance documentation and source</a>.
Educational research, not an investment recommendation.</p></html>'''
    (destination / "report.html").write_text(report)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2005-01-01", help="Inclusive evaluation start")
    parser.add_argument("--end", default="2025-01-01", help="Exclusive evaluation end")
    parser.add_argument("--window", type=int, default=200)
    parser.add_argument("--cost-bps", type=float, default=5.0)
    parser.add_argument("--initial-cash", type=float, default=100_000.0)
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--output", default="reports/spy_sma200")
    parser.add_argument("--refresh", action="store_true", help="Replace cached vendor snapshot")
    args = parser.parse_args()
    try:
        result = run(Config(args.start, args.end, args.window, args.cost_bps, args.initial_cash),
                     args.cache_dir, args.output, args.refresh)
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"Experiment failed: {error}\n")
    print(json.dumps(result["metrics"], indent=2))
    print(f"Report: {Path(args.output).resolve() / 'report.html'}")


if __name__ == "__main__":
    main()
