"""Experiment 003: option pricing. Black-Scholes, implied volatility, and Monte Carlo convergence.

Subcommands:
  price   Closed-form price and Greeks plus Monte Carlo estimates for one contract
  iv      Implied volatility from an observed option price
  report  Convergence study, CI coverage, Asian and barrier pricing; writes charts and HTML
"""
import argparse
from dataclasses import asdict, dataclass
import html
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .options import (Z_95, bs_greeks, bs_price, discrete_down_and_out_call_price,
                      down_and_out_call_price, geometric_asian_price, implied_vol, mc_asian,
                      mc_down_and_out_call, mc_european)

METHODS = {"plain": (False, False), "antithetic": (True, False),
           "control": (False, True), "antithetic+control": (True, True)}


@dataclass(frozen=True)
class OptionConfig:
    spot: float = 100.0
    strike: float = 100.0
    maturity: float = 1.0
    rate: float = 0.05
    sigma: float = 0.2
    dividend: float = 0.0
    kind: str = "call"
    seed: int = 0
    paths: int = 100_000
    asian_steps: int = 252
    barrier: float = 90.0
    coverage_trials: int = 1_000
    coverage_paths: int = 2_000

    @property
    def contract(self):
        return dict(spot=self.spot, strike=self.strike, maturity=self.maturity, rate=self.rate,
                    sigma=self.sigma, dividend=self.dividend)


def price_summary(config):
    c = config.contract
    exact = float(bs_price(**c, kind=config.kind))
    other = "put" if config.kind == "call" else "call"
    parity = (float(bs_price(**c, kind="call")) - float(bs_price(**c, kind="put"))
              - (c["spot"] * math.exp(-c["dividend"] * c["maturity"])
                 - c["strike"] * math.exp(-c["rate"] * c["maturity"])))
    monte_carlo = {}
    for name, (anti, control) in METHODS.items():
        result = mc_european(**c, kind=config.kind, n_paths=config.paths, seed=config.seed,
                             antithetic=anti, control_variate=control)
        monte_carlo[name] = result.as_dict() | {"error_in_std_errors": (result.price - exact) / result.std_error}
    return {"contract": c | {"kind": config.kind}, "black_scholes": exact,
            f"black_scholes_{other}": float(bs_price(**c, kind=other)),
            "greeks": {k: float(v) for k, v in bs_greeks(**c, kind=config.kind).items()},
            "put_call_parity_residual": parity, "monte_carlo": monte_carlo}


def convergence(config, sizes):
    c, rows = config.contract, []
    for n in sizes:
        for name, (anti, control) in METHODS.items():
            result = mc_european(**c, kind=config.kind, n_paths=n, seed=config.seed,
                                 antithetic=anti, control_variate=control)
            rows.append({"paths": n, "method": name} | result.as_dict())
    return rows


def ci_coverage(config):
    """Fraction of independent 95% intervals that contain the closed-form price."""
    c = config.contract
    exact = float(bs_price(**c, kind=config.kind))
    seeds = np.random.SeedSequence(config.seed).generate_state(config.coverage_trials)
    hits = [r.ci_low <= exact <= r.ci_high for r in
            (mc_european(**c, kind=config.kind, n_paths=config.coverage_paths, seed=int(s))
             for s in seeds)]
    rate = float(np.mean(hits))
    return {"trials": config.coverage_trials, "paths_per_trial": config.coverage_paths,
            "coverage": rate, "binomial_std_error": math.sqrt(0.95 * 0.05 / config.coverage_trials)}


def asian_study(config):
    c, steps, n = config.contract, config.asian_steps, config.paths // 2
    geometric_exact = geometric_asian_price(**c, steps=steps, kind=config.kind)
    geometric_mc = mc_asian(**c, kind=config.kind, steps=steps, n_paths=n, seed=config.seed,
                            average="geometric")
    plain = mc_asian(**c, kind=config.kind, steps=steps, n_paths=n, seed=config.seed)
    control = mc_asian(**c, kind=config.kind, steps=steps, n_paths=n, seed=config.seed,
                       control_variate=True)
    return {"steps": steps, "paths": n, "european_black_scholes": float(bs_price(**c, kind=config.kind)),
            "geometric_closed_form": geometric_exact, "geometric_mc": geometric_mc.as_dict(),
            "arithmetic_plain": plain.as_dict(), "arithmetic_control_variate": control.as_dict(),
            "variance_reduction_factor": (plain.std_error / control.std_error) ** 2}


def barrier_study(config, monitoring=(4, 12, 52, 252)):
    c, n = config.contract, 4 * config.paths
    continuous = down_and_out_call_price(**c, barrier=config.barrier)
    rows = []
    for steps in monitoring:
        raw = mc_down_and_out_call(**c, barrier=config.barrier, steps=steps, n_paths=n, seed=config.seed)
        shifted = mc_down_and_out_call(**c, barrier=config.barrier, steps=steps, n_paths=n,
                                       seed=config.seed, bgk_correction=True)
        rows.append({"monitoring_dates": steps, "mc_discrete": raw.as_dict(),
                     "bgk_discrete_approximation": discrete_down_and_out_call_price(
                         **c, barrier=config.barrier, steps=steps),
                     "mc_bgk_corrected_continuous": shifted.as_dict()})
    return {"barrier": config.barrier, "paths": n, "continuous_closed_form": continuous,
            "vanilla_black_scholes": float(bs_price(**c, kind="call")), "by_monitoring": rows}


def run(config, output="reports/options"):
    if config.kind != "call":
        raise ValueError("The report studies calls (the barrier section is a down-and-out call)")
    sizes = [int(n) for n in np.unique(np.round(np.logspace(2, 6, 13)).astype(int))]
    manifest = {"config": asdict(config), "summary": price_summary(config),
                "convergence": convergence(config, sizes), "ci_coverage": ci_coverage(config),
                "asian": asian_study(config), "barrier": barrier_study(config)}
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "results.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    _charts(destination, manifest)
    (destination / "report.html").write_text(_report(manifest))
    return manifest


def _charts(destination, manifest):
    plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False})
    exact = manifest["summary"]["black_scholes"]
    rows = manifest["convergence"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for name in METHODS:
        sub = [r for r in rows if r["method"] == name]
        n = np.array([r["paths"] for r in sub])
        price = np.array([r["price"] for r in sub])
        se = np.array([r["std_error"] for r in sub])
        line, = axes[0].plot(n, price, marker="o", markersize=3, linewidth=1, label=name)
        axes[0].fill_between(n, price - Z_95 * se, price + Z_95 * se, alpha=.12, color=line.get_color())
        axes[1].loglog(n, se, marker="o", markersize=3, linewidth=1, label=name)
    plain = [r for r in rows if r["method"] == "plain"]
    reference = plain[0]["std_error"] * np.sqrt(plain[0]["paths"] / np.array([r["paths"] for r in plain]))
    axes[1].loglog([r["paths"] for r in plain], reference, "k--", linewidth=.8, label=r"$1/\sqrt{n}$")
    axes[0].axhline(exact, color="black", linewidth=.9, label="Black-Scholes")
    axes[0].set(xscale="log", xlabel="Simulated paths", ylabel="Price",
                title="Monte Carlo estimate with 95% confidence band")
    axes[1].set(xlabel="Simulated paths", ylabel="Standard error", title="Standard error versus paths")
    for axis in axes:
        axis.grid(alpha=.2)
        axis.legend()
    fig.savefig(destination / "convergence.png")
    plt.close(fig)

    barrier = manifest["barrier"]
    by = barrier["by_monitoring"]
    steps = [r["monitoring_dates"] for r in by]
    fig, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    raw = np.array([r["mc_discrete"]["price"] for r in by])
    raw_se = np.array([r["mc_discrete"]["std_error"] for r in by])
    fixed = np.array([r["mc_bgk_corrected_continuous"]["price"] for r in by])
    fixed_se = np.array([r["mc_bgk_corrected_continuous"]["std_error"] for r in by])
    axis.errorbar(steps, raw, yerr=Z_95 * raw_se, marker="o", capsize=3, label="MC, discrete monitoring")
    axis.plot(steps, [r["bgk_discrete_approximation"] for r in by], "s--", label="BGK discrete formula")
    axis.errorbar(steps, fixed, yerr=Z_95 * fixed_se, marker="^", capsize=3,
                  label="MC with BGK-shifted barrier")
    axis.axhline(barrier["continuous_closed_form"], color="black", linewidth=.9,
                 label="Continuous closed form")
    axis.set(xscale="log", xlabel="Monitoring dates per year", ylabel="Price",
             title=f"Down-and-out call, barrier {barrier['barrier']:g}")
    axis.grid(alpha=.2)
    axis.legend()
    fig.savefig(destination / "barrier.png")
    plt.close(fig)


def _report(m):
    s, cfg, asian, barrier, cov = m["summary"], m["config"], m["asian"], m["barrier"], m["ci_coverage"]
    greek_rows = "".join(f"<tr><th>{k}</th><td>{v:,.4f}</td></tr>" for k, v in s["greeks"].items())
    mc_rows = "".join(
        f"<tr><th>{html.escape(k)}</th><td>{v['price']:.4f}</td><td>{v['std_error']:.4f}</td>"
        f"<td>[{v['ci_low']:.4f}, {v['ci_high']:.4f}]</td><td>{v['error_in_std_errors']:+.2f}</td>"
        f"<td>{(s['monte_carlo']['plain']['std_error'] / v['std_error'])**2:.1f}x</td></tr>"
        for k, v in s["monte_carlo"].items())
    barrier_rows = "".join(
        f"<tr><th>{r['monitoring_dates']}</th><td>{r['mc_discrete']['price']:.4f} ± {Z_95 * r['mc_discrete']['std_error']:.4f}</td>"
        f"<td>{r['bgk_discrete_approximation']:.4f}</td>"
        f"<td>{r['mc_bgk_corrected_continuous']['price']:.4f} ± {Z_95 * r['mc_bgk_corrected_continuous']['std_error']:.4f}</td></tr>"
        for r in barrier["by_monitoring"])
    ap, ac = asian["arithmetic_plain"], asian["arithmetic_control_variate"]
    return f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>QuantLab · Option pricing</title>
<style>body{{max-width:1050px;margin:48px auto;padding:0 24px;font:17px/1.65 system-ui;color:#192a3c;background:#fafbfc}}h1,h2{{line-height:1.2}}img{{width:100%}}table{{border-collapse:collapse;width:100%}}th,td{{text-align:right;padding:9px;border-bottom:1px solid #ccd5df}}th:first-child{{text-align:left}}.eyebrow{{color:#356b80}}</style>
<p class="eyebrow">QUANTLAB / EXPERIMENT 003 / OPTION PRICING</p>
<h1>Black-Scholes, and how fast Monte Carlo gets there</h1>
<p>Contract: European {cfg['kind']}, spot {cfg['spot']:g}, strike {cfg['strike']:g}, maturity {cfg['maturity']:g} years,
rate {cfg['rate']:.2%}, volatility {cfg['sigma']:.2%}, dividend yield {cfg['dividend']:.2%}. All inputs are parameters; no market data is used.
Seed {cfg['seed']}.</p>
<h2>Closed form</h2><p>Black-Scholes call <b>{s['black_scholes']:.4f}</b>, put {s['black_scholes_put']:.4f}.
Put-call parity residual C − P − (S e<sup>−qT</sup> − K e<sup>−rT</sup>) = {s['put_call_parity_residual']:.1e}.</p>
<table><tr><th>Greek</th><th>Value</th></tr>{greek_rows}</table>
<p>Vega and rho are per 1.00 change in volatility or rate (divide by 100 for per point). Theta is per year.</p>
<h2>Monte Carlo with {cfg['paths']:,} paths</h2>
<table><tr><th>Method</th><th>Price</th><th>Std error</th><th>95% CI</th><th>Error (SEs)</th><th>Variance reduction</th></tr>{mc_rows}</table>
<p>Antithetic variates pair every normal draw Z with −Z; the pair average is one sample, so the standard error is
computed on pairs. The control variate is the discounted terminal stock price, whose expectation S<sub>0</sub>e<sup>−qT</sup> is known exactly.
"Variance reduction" is how many times more plain paths would be needed for the same standard error.</p>
<img src="convergence.png" alt="Monte Carlo convergence">
<p>The standard error falls as 1/√n for every method; variance reduction shifts the line down rather than changing the slope.
<b>Are the intervals honest?</b> Across {cov['trials']:,} independent runs of {cov['paths_per_trial']:,} plain paths,
{cov['coverage']:.1%} of the 95% intervals contained the Black-Scholes price (binomial standard error {cov['binomial_std_error']:.1%}).</p>
<h2>Asian option (no closed form)</h2>
<p>An arithmetic-average Asian call with {asian['steps']} monitoring dates has no closed-form price. Its geometric-average sibling does,
and the two payoffs are almost perfectly correlated, so the geometric option is an excellent control variate.</p>
<table><tr><th>Quantity</th><th>Value</th></tr>
<tr><th>European call (Black-Scholes)</th><td>{asian['european_black_scholes']:.4f}</td></tr>
<tr><th>Geometric Asian, closed form</th><td>{asian['geometric_closed_form']:.4f}</td></tr>
<tr><th>Geometric Asian, MC (check)</th><td>{asian['geometric_mc']['price']:.4f} ± {Z_95 * asian['geometric_mc']['std_error']:.4f}</td></tr>
<tr><th>Arithmetic Asian, plain MC</th><td>{ap['price']:.4f} ± {Z_95 * ap['std_error']:.4f}</td></tr>
<tr><th>Arithmetic Asian, geometric control variate</th><td><b>{ac['price']:.4f} ± {Z_95 * ac['std_error']:.4f}</b></td></tr>
<tr><th>Variance reduction factor</th><td>{asian['variance_reduction_factor']:,.0f}x</td></tr></table>
<p>Averaging lowers volatility, so the Asian is cheaper than the European, and by the AM-GM inequality the arithmetic Asian is worth at least the geometric one.</p>
<h2>Barrier option: discrete monitoring bias</h2>
<p>A down-and-out call with barrier {barrier['barrier']:g} dies if the price touches the barrier. The closed form assumes continuous monitoring:
<b>{barrier['continuous_closed_form']:.4f}</b> (vanilla {barrier['vanilla_black_scholes']:.4f}). A simulation that checks only on discrete dates misses crossings between them
and overprices. The Broadie-Glasserman-Kou correction shifts the barrier by e<sup>±0.5826σ√Δt</sup> to translate between the two.</p>
<table><tr><th>Monitoring dates</th><th>MC, discrete</th><th>BGK discrete formula</th><th>MC, shifted to continuous</th></tr>{barrier_rows}</table>
<img src="barrier.png" alt="Barrier option monitoring bias">
<p>Even daily monitoring (252 dates) leaves a bias of several standard errors, so a naive simulation of a continuous barrier is wrong by more than its own confidence interval.
The correction is asymptotic in Δt, so with very few monitoring dates (4 per year) it is visibly less accurate.</p>
<h2>Limitations</h2><p>Black-Scholes assumes constant volatility and rates, continuous trading without costs, and lognormal prices.
Real option markets show a volatility smile, which is exactly what implied volatility measures. Educational research, not investment advice.</p></html>'''


def _add_contract(parser):
    d = OptionConfig()
    parser.add_argument("--spot", type=float, default=d.spot)
    parser.add_argument("--strike", type=float, default=d.strike)
    parser.add_argument("--maturity", type=float, default=d.maturity, help="Years")
    parser.add_argument("--rate", type=float, default=d.rate, help="Continuously compounded, e.g. 0.05")
    parser.add_argument("--dividend", type=float, default=d.dividend, help="Continuous yield")
    parser.add_argument("--kind", choices=["call", "put"], default=d.kind)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = OptionConfig()
    price = sub.add_parser("price", help="Closed form, Greeks and Monte Carlo for one contract")
    _add_contract(price)
    price.add_argument("--sigma", type=float, default=d.sigma)
    price.add_argument("--paths", type=int, default=d.paths)
    price.add_argument("--seed", type=int, default=d.seed)
    iv = sub.add_parser("iv", help="Implied volatility from an option price")
    _add_contract(iv)
    iv.add_argument("--price", type=float, required=True)
    report = sub.add_parser("report", help="Convergence, Asian and barrier study with HTML report")
    _add_contract(report)
    report.add_argument("--sigma", type=float, default=d.sigma)
    report.add_argument("--paths", type=int, default=d.paths)
    report.add_argument("--seed", type=int, default=d.seed)
    report.add_argument("--barrier", type=float, default=d.barrier)
    report.add_argument("--coverage-trials", type=int, default=d.coverage_trials)
    report.add_argument("--output", default="reports/options")
    args = parser.parse_args(argv)
    contract = dict(spot=args.spot, strike=args.strike, maturity=args.maturity, rate=args.rate,
                    dividend=args.dividend, kind=args.kind)
    try:
        if args.command == "iv":
            vol = implied_vol(args.price, **contract)
            print(json.dumps({"implied_vol": vol, "contract": contract, "price": args.price}, indent=2))
        elif args.command == "price":
            config = OptionConfig(**contract, sigma=args.sigma, paths=args.paths, seed=args.seed)
            print(json.dumps(price_summary(config), indent=2))
        else:
            config = OptionConfig(**contract, sigma=args.sigma, paths=args.paths, seed=args.seed,
                                  barrier=args.barrier, coverage_trials=args.coverage_trials)
            result = run(config, args.output)
            print(json.dumps({"black_scholes": result["summary"]["black_scholes"],
                              "ci_coverage": result["ci_coverage"]["coverage"],
                              "asian_arithmetic": result["asian"]["arithmetic_control_variate"]["price"],
                              "barrier_continuous": result["barrier"]["continuous_closed_form"]}, indent=2))
            print(f"Report: {Path(args.output).resolve() / 'report.html'}")
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"Failed: {error}\n")


if __name__ == "__main__":
    main()
