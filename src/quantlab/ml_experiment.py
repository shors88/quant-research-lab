"""Experiment 002: walk-forward ML signal versus the SMA rule and buy and hold on SPY."""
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
from .ml import (FEATURE_DESCRIPTIONS, classification_report, leaky_in_sample,
                 permutation_importance, walk_forward)


@dataclass(frozen=True)
class MLConfig:
    start: str = "2005-01-01"
    end: str = "2025-01-01"
    history_start: str = "1993-01-01"  # earliest data used for features and training
    model: str = "gbm"
    horizon: int = 21
    step: int = 21
    min_train: int = 756
    threshold: float = 0.5
    sma_window: int = 200
    cost_bps: float = 5.0
    initial_cash: float = 100_000.0
    seed: int = 0
    importance_repeats: int = 5


NAMES = {"ML": "ML walk-forward", "SMA": "SMA rule", "Buy and hold": "Buy and hold"}


def run(config, cache_dir="data/cache", output="reports/spy_ml", refresh=False):
    start, end = pd.Timestamp(config.start), pd.Timestamp(config.end)
    if not pd.Timestamp(config.history_start) < start < end:
        raise ValueError("Dates must satisfy history start < start < exclusive end")
    prices, provenance = load_prices(config.history_start, config.end, cache_dir, refresh)
    result = walk_forward(prices, config.horizon, config.step, config.min_train,
                          config.model, config.threshold, config.seed)
    evaluation = prices.loc[(prices.index >= start) & (prices.index < end)]
    if len(evaluation) < 2:
        raise ValueError("At least two evaluation sessions are required")
    ml_targets = result.targets.reindex(evaluation.index)
    sma_targets = moving_average_targets(prices, config.sma_window)[0].reindex(evaluation.index)
    if ml_targets.isna().any() or sma_targets.isna().any():
        raise ValueError("Insufficient prior history for out-of-sample predictions; "
                         "use an earlier history start or a later evaluation start")
    leaky_targets, in_sample = leaky_in_sample(prices, evaluation.index, config.horizon,
                                               config.step, config.model, config.threshold, config.seed)
    portfolios = {"ML": ml_targets, "SMA": sma_targets,
                  "Buy and hold": pd.Series(1.0, index=evaluation.index)}
    ledgers = {name: simulate(evaluation, targets, config.initial_cash, config.cost_bps)
               for name, targets in portfolios.items()}
    results = {name: metrics(ledger, config.initial_cash) for name, ledger in ledgers.items()}
    leaky = metrics(simulate(evaluation, leaky_targets, config.initial_cash, config.cost_bps),
                    config.initial_cash)
    oos_index = result.probabilities.index.intersection(evaluation.index)
    oos_index = oos_index[result.forward.loc[oos_index].notna()]
    skill = classification_report(result.probabilities.loc[oos_index], result.forward.loc[oos_index],
                                  config.threshold)
    importance = permutation_importance(result, oos_index, config.importance_repeats, config.seed)
    in_window = [[str(d.date()), n] for d, n in result.refits if start <= d < end]

    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    for name, ledger in ledgers.items():
        ledger.to_csv(destination / f"{name.lower().replace(' ', '_')}_ledger.csv")
    pd.DataFrame({"probability_up": result.probabilities.reindex(evaluation.index),
                  "target": ml_targets, "fold": result.fold.reindex(evaluation.index),
                  "realized_forward_return": result.forward.reindex(evaluation.index)}
                 ).to_csv(destination / "ml_predictions.csv")
    manifest = {
        "config": asdict(config), "data": provenance, "metrics": results,
        "classification_out_of_sample": skill, "feature_importance_auc_drop": importance,
        "lookahead_diagnostic": {"in_sample_classification": in_sample, "metrics": leaky,
                                 "warning": "Trained on the evaluation labels; not a strategy."},
        "refits_in_evaluation": len(in_window),
        "first_refit": in_window[0] if in_window else None,
        "evaluation_start": str(evaluation.index[0].date()),
        "evaluation_end": str(evaluation.index[-1].date()), "sessions": len(evaluation)}
    (destination / "results.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    _charts(destination, ledgers, result.probabilities.reindex(evaluation.index), ml_targets,
            importance, config.threshold)
    (destination / "report.html").write_text(_report(manifest, config))
    return manifest


def _charts(destination, ledgers, probabilities, targets, importance, threshold):
    plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True, layout="constrained")
    for name, ledger in ledgers.items():
        axes[0].plot(ledger.index, ledger.equity, label=NAMES[name], linewidth=1.3)
        axes[1].plot(ledger.index, ledger.drawdown * 100, label=NAMES[name], linewidth=1)
    axes[0].set(yscale="log", ylabel="Portfolio value ($, log)",
                title="SPY: walk-forward ML signal versus SMA rule and buy and hold")
    axes[0].legend()
    axes[1].set(ylabel="Drawdown (%)")
    axes[2].plot(probabilities.index, probabilities, linewidth=.8, label="Out-of-sample P(next month up)")
    axes[2].axhline(threshold, color="grey", linestyle="--", linewidth=.8, label="Threshold")
    axes[2].fill_between(targets.index, 0, targets, alpha=.12, step="post", label="Invested")
    axes[2].set(ylabel="Probability", ylim=(0, 1))
    axes[2].legend(loc="lower left")
    for axis in axes:
        axis.grid(alpha=.2)
    fig.savefig(destination / "research.png")
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    names = list(importance)[::-1]
    axis.barh([FEATURE_DESCRIPTIONS[n] for n in names], [importance[n] for n in names])
    axis.axvline(0, color="grey", linewidth=.8)
    axis.set(xlabel="Out-of-sample AUC lost when shuffled", title="Permutation feature importance")
    axis.grid(alpha=.2, axis="x")
    fig.savefig(destination / "importance.png")
    plt.close(fig)


def _report(manifest, config):
    results, skill = manifest["metrics"], manifest["classification_out_of_sample"]
    leak = manifest["lookahead_diagnostic"]
    percent = {"total_return", "cagr", "annualized_volatility", "max_drawdown", "exposure"}

    def fmt(key, value):
        return "N/A" if value is None else f"{value:.2%}" if key in percent else f"{value:,.2f}"

    rows = "".join(
        f"<tr><th>{key.replace('_', ' ')}</th>"
        + "".join(f"<td>{fmt(key, results[name][key])}</td>" for name in NAMES)
        + f"<td>{fmt(key, leak['metrics'][key])}</td></tr>" for key in results["ML"])
    top = list(manifest["feature_importance_auc_drop"].items())
    importance_rows = "".join(f"<tr><th>{html.escape(FEATURE_DESCRIPTIONS[n])}</th><td>{v:+.4f}</td></tr>"
                              for n, v in top)
    auc = "N/A" if skill["auc"] is None else f"{skill['auc']:.3f}"
    in_auc = leak["in_sample_classification"]["auc"]
    in_auc = "N/A" if in_auc is None else f"{in_auc:.3f}"
    return f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>QuantLab · SPY ML signal</title>
<style>body{{max-width:1050px;margin:48px auto;padding:0 24px;font:17px/1.65 system-ui;color:#192a3c;background:#fafbfc}}h1,h2{{line-height:1.2}}img{{width:100%}}table{{border-collapse:collapse;width:100%}}th,td{{text-align:right;padding:9px;border-bottom:1px solid #ccd5df}}th:first-child{{text-align:left}}code{{overflow-wrap:anywhere}}.eyebrow{{color:#356b80}}.warn{{color:#8a3b12}}</style>
<p class="eyebrow">QUANTLAB / EXPERIMENT 002 / WALK-FORWARD ML SIGNAL</p>
<h1>Can a machine-learning model timing SPY beat a 200-session trend rule?</h1>
<p>Evaluation: {manifest['evaluation_start']} to {manifest['evaluation_end']} ({manifest['sessions']:,} sessions),
{manifest['refits_in_evaluation']} monthly refits. Model: {html.escape(config.model)}. Horizon: {config.horizon} sessions.
One-way cost: {config.cost_bps:g} bps for every portfolio. Starting capital: ${config.initial_cash:,.0f}.</p>
<h2>Method</h2><p>Eleven trailing features from adjusted closes (momentum at 1 week to 12 months, realized
volatility and its ratio, distance from 50- and 200-session averages, and drawdown from the 1-year high)
feed a classifier that estimates the probability that SPY's next {config.horizon}-session open-to-open return is positive.
Every {config.step} sessions the model is refit on an expanding window that contains only rows whose
label was fully known at that close; the most recent {config.horizon + 1} rows are purged. If the predicted probability is
at least {config.threshold:g}, the portfolio holds SPY from the next open until the following refit; otherwise it holds cash.
Trading, fees and metrics use the same simulator as Experiment 001.</p>
<h2>Results</h2><table><tr><th>Metric</th><th>ML</th><th>SMA</th><th>Buy and hold</th><th class="warn">Leaky ML (invalid)</th></tr>{rows}</table>
<img src="research.png" alt="Equity, drawdown and predicted probability">
<h2>Did the model learn anything?</h2>
<p>Out-of-sample AUC: <b>{auc}</b> (0.5 is a coin flip). Accuracy: {skill['accuracy']:.1%} versus
{skill['accuracy_always_up']:.1%} for always predicting the majority outcome. Brier score: {skill['brier']:.4f} versus
{skill['brier_base_rate']:.4f} for always forecasting the base rate (lower is better). Daily labels overlap
by up to {config.horizon} sessions, so the effective sample is closer to {skill['sessions'] // config.horizon:,} independent months.</p>
<table><tr><th>Feature (permutation importance)</th><th>AUC drop</th></tr>{importance_rows}</table>
<img src="importance.png" alt="Permutation feature importance">
<h2 class="warn">Lookahead diagnostic</h2><p>The last column trains one model on the whole evaluation
period, then trades on its own training labels. Its in-sample AUC is {in_auc}. The gap between that column
and the walk-forward column is what lookahead bias and overfitting would have added. It is shown only as a warning.</p>
<h2>Limitations</h2><p>One asset, one vendor history (not point-in-time), zero cash yield and fixed costs.
The feature set and model settings were chosen before running this experiment, but they are still choices; results
from trying many variants would need multiple-testing controls. Educational research, not investment advice.</p>
<p>Data: Yahoo Finance via yfinance, snapshot SHA-256 <code>{manifest['data']['sha256']}</code>.</p></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = MLConfig()
    parser.add_argument("--start", default=defaults.start, help="Inclusive evaluation start")
    parser.add_argument("--end", default=defaults.end, help="Exclusive evaluation end")
    parser.add_argument("--history-start", default=defaults.history_start)
    parser.add_argument("--model", choices=["gbm", "logistic"], default=defaults.model)
    parser.add_argument("--horizon", type=int, default=defaults.horizon)
    parser.add_argument("--step", type=int, default=defaults.step, help="Sessions between refits")
    parser.add_argument("--min-train", type=int, default=defaults.min_train)
    parser.add_argument("--threshold", type=float, default=defaults.threshold)
    parser.add_argument("--sma-window", type=int, default=defaults.sma_window)
    parser.add_argument("--cost-bps", type=float, default=defaults.cost_bps)
    parser.add_argument("--initial-cash", type=float, default=defaults.initial_cash)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--output", default="reports/spy_ml")
    parser.add_argument("--refresh", action="store_true", help="Replace cached vendor snapshot")
    args = parser.parse_args()
    config = MLConfig(args.start, args.end, args.history_start, args.model, args.horizon, args.step,
                      args.min_train, args.threshold, args.sma_window, args.cost_bps,
                      args.initial_cash, args.seed)
    try:
        result = run(config, args.cache_dir, args.output, args.refresh)
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"Experiment failed: {error}\n")
    summary = {name: {k: result["metrics"][name][k] for k in ("cagr", "sharpe_zero_rf", "max_drawdown")}
               for name in result["metrics"]}
    print(json.dumps({"metrics": summary, "classification": result["classification_out_of_sample"],
                      "feature_importance": result["feature_importance_auc_drop"]}, indent=2))
    print(f"Report: {Path(args.output).resolve() / 'report.html'}")


if __name__ == "__main__":
    main()
