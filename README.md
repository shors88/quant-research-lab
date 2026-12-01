# QuantLab

An AI-assisted quantitative research project built around reproducible experiments, transparent assumptions, and tested portfolio accounting. The first milestone compares a SPY 200-session moving-average strategy with buy and hold. AI assists development; deterministic Python runs the research. An LLM agent is a future milestone.

## Run the experiment

Use Python 3.13 (tested on 3.13.7). From the repository root:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-deps --no-build-isolation -e .
pytest
quantlab
```

The first run needs internet access to Yahoo Finance. Later runs reuse a validated local CSV snapshot without requesting market data. Open [the research report](reports/spy_sma200/report.html) in a browser. The report includes equity, drawdown, and price/SMA charts. Adjacent `results.json` and daily ledger CSVs make the results auditable.

```sh
# Change one-way transaction cost (basis points of traded notional).
quantlab --cost-bps 10 --output reports/spy_sma200_cost10

# Dates: start inclusive, end exclusive. Defaults use a fixed historical period.
quantlab --start 2010-01-01 --end 2025-01-01 --window 200

# Explicitly replace the vendor snapshot; revised data can change results.
quantlab --refresh
```

Default evaluation: January 2005 through December 2024; $100,000 starting cash; 5 bps per entry or exit. Dates actually returned by the vendor appear in the report. Prefer a distinct `--output` directory for comparisons; existing output files are replaced. The dependency lock captures the tested environment; `pyproject.toml` describes compatible minimum versions. To develop with a newly resolved environment instead, use `python -m pip install -e '.[dev]'`.

## Research design

1. Compute the trailing 200-session average using adjusted closes, including the current close. Strictly above the average means long SPY; equal or below means cash.
2. Shift the signal one session and trade at the next adjusted open. No trade can use that same day's close. Existing holdings receive the overnight return before an opening exit.
3. Fetch warm-up history before the evaluation start and require a valid signal at every evaluated session. Both portfolios start with cash and use identical evaluation dates. Buy and hold enters at the first evaluated open.
4. Trade only on changes between long and cash. Fractional units are allowed. Entry units equal `cash / (open * (1 + cost_rate))`; exit proceeds equal `units * open * (1 - cost_rate)`. No leverage is introduced by fees.
5. Mark the portfolio at each close. The first return compares first-day equity to initial capital, so entry costs are included. Final positions remain marked to market, without an artificial liquidation.

Adjusted prices approximate reinvested dividends and account for splits; adjusted units are not literal share counts. This is simpler than a raw-price corporate-action ledger and must not be confused with exact brokerage accounting. See [yfinance's source and data-use notes](https://github.com/ranaroussi/yfinance). Vendor history may be revised; it is not a point-in-time database. Yahoo data access/use terms apply; raw snapshots are ignored by Git rather than redistributed.

Cash earns zero; no taxes, financing, market impact, auction uncertainty, or variable spreads are modeled. The fixed fee parameter combines commission and slippage. Missing/nonfinite/nonpositive prices, duplicate dates, and unsorted sessions are rejected rather than filled. Exchange-calendar completeness is not independently checked.

## Metrics and artifacts

- Total return and CAGR (252 trading sessions/year).
- Annualized sample daily volatility and Sharpe (zero risk-free rate).
- Maximum drawdown, including initial capital in the high-water mark.
- Fraction of sessions invested after opening trades, entry/exit count, total dollar costs, and cumulative traded notional divided by pretrade equity.
- Daily ledgers: cash, adjusted units, opening equity, trades, notional, fees, closing equity, returns, and drawdown.

`data/cache/` stores request-keyed price CSVs plus timestamps, source/version, request parameters, and SHA-256 fingerprints. Cache hits verify the fingerprint. Retain that local snapshot for exact numerical replay: a fresh download with the same dates can differ. `results.json` identifies the snapshot used for the published report. The public repository includes derived research artifacts, not the raw vendor cache.

## Layout and tests

```text
src/quantlab/data.py        Download, validation, and snapshot cache
src/quantlab/backtest.py    Lagged signals, trading ledger, and metrics
src/quantlab/experiment.py  CLI, comparison, charts, and HTML report
tests/                     Offline deterministic tests
reports/spy_sma200/         Initial historical experiment results
```

Tests use deliberately small, hand-checkable price paths. They cover signal warm-up and lag, exclusion of future closes, next-open entry, overnight exit returns, self-financing fees, no repeated charges for holding, daily accounting identities, compounded returns, drawdown, buy-and-hold arithmetic, cache replay/tamper detection, and complete report generation. Synthetic prices are test fixtures only; the research command never substitutes fabricated market data.

## Roadmap

This initial experiment is descriptive historical research, **not an out-of-sample performance claim**. It does not establish an investable edge.

- **Milestone 1:** reproducible SPY baseline, caching, next-open accounting, configurable costs, metrics, report, and tests.
- **Milestone 2:** experiment tracking with versioned configurations, code revisions, and immutable artifacts.
- **Milestone 3:** prespecified held-out periods, walk-forward evaluation, parameter/cost sensitivity, and multiple-testing controls.
- **Milestone 4:** dashboard for comparing experiments and inspecting trades.
- **Milestone 5:** constrained LLM research assistant with provenance, deterministic tools, and human review.

For a résumé, describe this as a tested research pipeline and explain the timing/accounting decisions. Avoid portraying a single backtest as proven alpha. Educational research, not investment advice.

## License

Code is covered by the repository's [MIT license](LICENSE). Data-provider terms are separate.
