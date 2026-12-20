# QuantLab: option pricing and a real SPY volatility surface

How wrong is Black-Scholes on a real option chain, and what does the market's implied distribution look like instead? This repository calibrates an arbitrage-checked SVI volatility surface to a live SPY chain, built on a tested option-pricing library (Black-Scholes, Greeks, implied volatility, Monte Carlo with variance reduction, Asian and barrier options). Two earlier warm-up experiments, a moving-average backtest and a walk-forward ML signal, are kept for completeness.

**[Interactive dashboard](https://shors88.github.io/quant-research-lab/reports/vol_surface/dashboard.html)** · [full report](reports/vol_surface/report.html) · [method](#experiment-004-implied-volatility-surface-from-a-real-option-chain)

![SPY implied volatility surface](reports/vol_surface/surface.png)

## Headline results (SPY chain, close of December 11, 2026)

| | SVI surface | Flat-vol Black-Scholes |
|---|---|---|
| Quotes priced inside the bid-ask spread (2,615 quotes, 20 expiries) | 37% | 2% |
| Median pricing error, in bid-ask half-spreads | 1.5 | 54 |
| Risk-neutral probability SPY ends more than 20% below its forward in 98 days | 5.2% | 1.4% |

- The put wing is where flat volatility fails worst: it never lands inside the spread on deep out-of-the-money puts, which trade about 10 vol points above at-the-money.
- At-the-money skew decays with maturity roughly as T^-0.36, a little flatter than the roughly −0.4 to −0.5 reported for equity indexes in the rough-volatility literature.
- No butterfly or Lee wing-bound violations; 3 of 19 adjacent expiry pairs show small calendar crossings, reported rather than hidden.

SPY options are American; the [method section](#experiment-004-implied-volatility-surface-from-a-real-option-chain) explains how the forward is estimated so early exercise does not bias it. Results describe one snapshot, not a trading edge.

## Setup and Experiment 001: SPY moving-average baseline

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

## Experiment 002: walk-forward ML signal

```sh
quantlab-ml                       # gradient boosting, monthly refits, 2005-2024 evaluation
quantlab-ml --model logistic --output reports/spy_ml_logistic
```

The first run downloads SPY from 1993 (cached afterwards) and takes about a minute. Open `reports/spy_ml/report.html`.

1. **Features** (all trailing, from adjusted closes up to and including session t): 1-week, 1-, 3- and 6-month momentum; 12-month momentum skipping the latest month; 1- and 3-month realized volatility and their ratio; distance from the 50- and 200-session averages; drawdown from the 1-year high.
2. **Label:** is the open-to-open return from t+1 to t+1+21 positive? A decision at t's close first trades at t+1's open.
3. **Walk-forward training:** every 21 sessions, refit on an expanding window holding only rows whose label was fully realized by that close (`s + 1 + horizon <= t`). The newest 22 rows are purged, so no training label overlaps the future. At least three years of training rows are required before the first prediction.
4. **Trading:** if P(up) ≥ 0.5 at a refit, hold SPY from the next open until the next refit, otherwise cash. The same simulator, costs and metrics as Experiment 001 are used, on identical dates, against the SMA rule and buy and hold.
5. **Skill and explanation:** out-of-sample AUC, accuracy and Brier score versus trivial base-rate forecasts, and permutation importance (AUC lost when one feature is shuffled, each row scored by the model that actually made its prediction).
6. **Lookahead diagnostic:** a deliberately invalid model trained on the whole evaluation period and traded on its own labels. The gap between it and the walk-forward result shows how much lookahead and overfitting can flatter a backtest. It is never a strategy.

Tests (`tests/test_ml.py`) perturb every price after a cutoff and require identical features, predictions and positions up to that cutoff; check purge counts at every refit; check that positions change only the session after a refit; confirm the model finds momentum planted in synthetic trending data; and confirm the leaky diagnostic overstates skill on a pure random walk.

## Experiment 003: option pricing

```sh
quantlab-options price                                   # S=K=100, T=1, r=5%, sigma=20% call
quantlab-options price --spot 4500 --strike 4600 --maturity 0.25 --rate 0.045 --sigma 0.18 --dividend 0.015 --kind put
quantlab-options iv --spot 100 --strike 105 --maturity 0.5 --rate 0.04 --price 4.10
quantlab-options report                                  # writes reports/options/report.html (~10 s)
```

No market data is needed: every input is a parameter. `src/quantlab/options.py` contains:

1. **Black-Scholes-Merton** prices for European calls and puts with a continuous dividend yield, and analytic delta, gamma, vega, theta and rho.
2. **Implied volatility** by Newton-Raphson on the analytic vega, safeguarded by bisection so it always converges, with an explicit no-arbitrage bound check (a price outside the bounds has no implied volatility and is rejected rather than "solved").
3. **Monte Carlo** under exact log-space GBM, with 95% confidence intervals and two variance-reduction techniques: antithetic variates (standard errors are computed on pair averages, since the mirrored draws are not independent) and a regression control variate on the discounted terminal stock price.
4. **Arithmetic Asian option**, which has no closed form, priced by Monte Carlo with the geometric Asian (closed form, Kemna and Vorst) as a control variate. This cuts variance by roughly 1,000x.
5. **Down-and-out barrier call**: the continuous-monitoring closed form (reflection principle), Monte Carlo with discrete monitoring, and the Broadie-Glasserman-Kou continuity correction that converts between the two.

The report shows Monte Carlo converging to Black-Scholes at the expected 1/√n rate for each method, a coverage check (out of 1,000 independent runs, how many 95% intervals contain the true price), the Asian results, and how discrete monitoring biases barrier prices. Tests (`tests/test_options.py`) check textbook reference values, put-call parity, no-arbitrage bounds, every Greek against finite differences, implied-volatility round trips across strikes, maturities and volatilities from 5% to 200%, Monte Carlo agreement with closed forms within their standard errors, variance reduction, 1/√n scaling, interval coverage, and the barrier bias and correction.

## Experiment 004: implied volatility surface from a real option chain

```sh
quantlab-surface fetch                      # download a SPY chain snapshot from Yahoo (needs internet; --source cboe also works)
quantlab-surface report                     # calibrate the latest cached snapshot; writes reports/vol_surface/report.html
quantlab-surface fetch --symbol ^SPX        # the same for SPX (European, cash-settled)
quantlab-surface report --snapshot tests/fixtures/spy_chain_synthetic.json --output /tmp/demo   # offline demo
quantlab-surface dashboard                  # rebuild the interactive dashboard from reports/vol_surface, no refitting
```

Experiment 003 assumes one volatility. This experiment asks how wrong that is on real quotes. `src/quantlab/chains.py` downloads and fingerprints snapshots (raw vendor files stay in the ignored `data/cache/options/`, like price snapshots); `src/quantlab/volsurface.py` contains the math:

1. **Forward from put-call parity.** SPY options are American: an in-the-money put's early-exercise premium biases a free parity regression (on the December 2026 chain it implied rates near −40% at short expiries). So the discount uses `--rate` (default 3.5%, continuously compounded) and each expiry's forward is the median of K + (C − P)/D over the strikes just below spot, where the put is out of the money; the dividend yield is never assumed. For European options (SPX), `--rate none` regresses C − P = D(F − K) and infers D too.
2. **Implied vols** of bid, mid and ask for out-of-the-money options with the Experiment 003 solver, applied as Black-76 on the forward.
3. **SVI per expiry** (Gatheral's raw parameterization), robust weighted least squares in vol space with each residual scaled by that quote's half bid–ask spread, parameterized so total variance cannot go negative, wings within Lee's bound, several starts, and a butterfly-arbitrage penalty applied when the unconstrained fit needs it.
4. **No-arbitrage diagnostics:** butterfly (Gatheral's g(k) ≥ 0), calendar (total variance nondecreasing in maturity) and Lee's wing bound.
5. **Where Black-Scholes breaks:** every quote priced with flat vol (each expiry's own ATM vol, and one vol for everything) versus the SVI smile, measured in bid–ask half-spreads and by moneyness region; 25-delta risk reversals and butterflies; the ATM skew term structure and its power-law exponent; the risk-neutral density in closed form (Breeden–Litzenberger) and tail probabilities versus lognormal.

Tests (`tests/test_surface.py`) run offline on a synthetic chain in CBOE format generated from an SSVI surface that is arbitrage-free by construction (bundled as `tests/fixtures/spy_chain_synthetic.json`). They check recovery of the forward, discount and smile from noisy rounded bid–ask quotes; SVI derivatives against finite differences; that the density integrates to one with mean equal to the forward; that tail probabilities equal digital prices from finite differences of smile prices; that the butterfly check flags Gatheral and Jacquier's known arbitrageable slice; calendar crossings; delta-strike inversion; and checksum tamper detection. SPY options are American; the report states how that is handled and its limits.

### Interactive dashboard

`report` also writes `dashboard.html`, a single self-contained page (plotly.js embedded, works offline; `--plotlyjs cdn` makes a ~0.5 MB file that loads plotly from its CDN instead). `quantlab-surface dashboard --report <dir>` rebuilds it from `results.json` and `quotes.csv` without refitting. It shows:

- **3D implied vol surface** by strike/forward and days to expiry, drawn over the calibration window (−4 to +3 ATM standard deviations, capped at the highest quoted strike) so it never shows unsupported extrapolation; toggles add the market quotes and SVI's full extrapolation.
- **Smile explorer**: pick an expiry (chips, ← → keys, the term-structure chart or the table) to see market mid vols with bid–ask bars, the SVI fit and the flat Black-Scholes line, plus that expiry's forward, ATM vol, 25Δ risk reversal and butterfly, fit quality, SVI parameters and tail probabilities.
- **Risk-neutral density** from the smile (Breeden–Litzenberger) against the lognormal at the same ATM vol, with a log-scale toggle for the left tail.
- **Term structure** of ATM and 25-delta put/call vols, the **ATM skew power law**, and **inside-bid–ask rates by region** for SVI versus flat Black-Scholes.
- Light and dark themes, hover readouts on every chart, and a calibration table that doubles as the data view.

All numbers are computed in Python (`src/quantlab/surface_dashboard.py`); the page only draws them. `quotes.csv` keeps derived implied vols, not vendor prices. Tests (`tests/test_dashboard.py`) check the payload against the SVI parameters and `results.json`, that every density integrates to one with the forward as its mean, the calibration window, total-variance interpolation of the 30-day ATM vol, and that the embedded JSON cannot break out of its script tag.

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
src/quantlab/ml.py          Features, labels, purged walk-forward model, importance
src/quantlab/ml_experiment.py  quantlab-ml CLI, three-way comparison, and report
src/quantlab/options.py     Black-Scholes, Greeks, implied volatility, Monte Carlo, Asian and barrier options
src/quantlab/options_experiment.py  quantlab-options CLI, convergence study, and report
src/quantlab/chains.py      Option-chain snapshots: download, fingerprint, parse, synthetic test chain
src/quantlab/volsurface.py  Put-call parity forwards, implied vols, SVI, arbitrage checks, densities
src/quantlab/surface_experiment.py  quantlab-surface CLI, flat-vol breakdown study, and report
src/quantlab/surface_dashboard.py   Interactive vol surface dashboard (plotly.js, self-contained HTML)
tests/                     Offline deterministic tests
reports/spy_sma200/         Initial historical experiment results
```

Tests use deliberately small, hand-checkable price paths. They cover signal warm-up and lag, exclusion of future closes, next-open entry, overnight exit returns, self-financing fees, no repeated charges for holding, daily accounting identities, compounded returns, drawdown, buy-and-hold arithmetic, cache replay/tamper detection, and complete report generation. Synthetic prices are test fixtures only; the research command never substitutes fabricated market data.

## Roadmap

- **Done:** SPY baseline backtest (001), walk-forward ML signal (002), option pricing library (003), real-chain volatility surface and dashboard (004).
- **Next:** surfaces across many dates instead of one snapshot, then a study of how options price scheduled events such as earnings.

None of the experiments is an out-of-sample performance claim or establishes an investable edge. Educational research, not investment advice.

## License

Code is covered by the repository's [MIT license](LICENSE). Data-provider terms are separate.
