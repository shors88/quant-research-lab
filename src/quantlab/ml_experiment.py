"""Experiment 002: walk-forward ML signal versus the SMA rule and buy and hold on SPY."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import pandas as pd

from .backtest import metrics, moving_average_targets, simulate
from .data import load_prices
from .report_ml import render
from .ml import classification_report, leaky_in_sample, permutation_importance, walk_forward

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
    render(destination)
    return manifest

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
    parser.add_argument("--render-only", action="store_true",
                        help="Redraw report.html and charts from the artifacts already in --output")
    args = parser.parse_args()
    if args.render_only:
        try:
            render(args.output)
        except (OSError, KeyError, ValueError) as error:
            parser.exit(1, f"Render failed: {error}\n")
        print(f"Report: {Path(args.output).resolve() / 'report.html'}")
        return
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
