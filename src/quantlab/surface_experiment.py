"""Experiment 004: calibrate to a real option chain. Implied vol surface, SVI fits, and where flat-vol
Black-Scholes breaks down.

Subcommands:
  fetch   Download a delayed-quotes chain snapshot into the local cache (needs network)
  report     Fit the surface for a cached snapshot and write charts, results.json, an HTML report and
             the interactive dashboard
  dashboard  Rebuild the interactive dashboard (3D surface, smiles, densities, term structure) from an
             existing report directory, with no refitting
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
import matplotlib.ticker
import numpy as np
import pandas as pd

from .chains import fetch_cboe, fetch_yahoo, latest_snapshot, load_snapshot
from .surface_dashboard import write_dashboard
from .volsurface import (SVI, black_price, butterfly_check, calendar_check, fit_svi, implied_forward,
                         lognormal_prob_below, power_law_fit, slice_implied_vols, strike_for_delta,
                         vol_half_spread)

INK, MUTED, GRID = "#191919", "#666666", "#e3e6ea"
SVI_COLOR, FLAT_COLOR = "#257de0", "#f47230"
BUTTERFLY_TOLERANCE = 1e-3  # g(k) above -0.001 is numerically zero density, not a tradeable butterfly
WINGS = {"put wing (k < -5%)": (-np.inf, -0.05), "near the money": (-0.05, 0.05),
         "call wing (k > 5%)": (0.05, np.inf)}


# Per-quote calibration table written next to results.json; the dashboard draws market smiles from it.
# Derived implied vols only: raw vendor prices stay in the ignored data/cache/, like the snapshots.
QUOTE_COLUMNS = ["expiry", "maturity", "kind", "strike", "k", "iv_bid", "iv_mid", "iv_ask", "iv_svi",
                 "svi_inside", "flat_inside"]


@dataclass(frozen=True)
class SurfaceConfig:
    min_days: float = 7.0
    max_days: float = 730.0
    min_quotes: int = 30  # thinly quoted expiries give unstable 5-parameter fits
    headline_days: float = 91.0
    parity_band: float = 0.05
    min_bid: float = 0.05  # a 1-cent bid on a far-wing option carries no information about vol
    min_z: float = -4.0  # keep k / (ATM vol sqrt(T)) in [min_z, max_z], beyond that quotes are mostly noise
    max_z: float = 3.0
    rate: float | None = 0.035  # continuously compounded; None = infer D from parity (European only)


def _price(row, forward, discount, maturity, vol):
    return float(black_price(forward, discount, row.strike, maturity, vol, row.kind))


def analyze_slice(snapshot, expiry, quotes, config):
    maturity = snapshot.maturity(expiry)
    parity = implied_forward(quotes, snapshot.spot, band=config.parity_band, maturity=maturity, rate=config.rate)
    forward, discount = parity["forward"], parity["discount"]
    iv = slice_implied_vols(quotes[quotes["bid"] >= config.min_bid], forward, discount, maturity)
    if len(iv):
        rough_atm = float(iv.loc[iv["k"].abs().nsmallest(4).index, "iv_mid"].median())
        z = iv["k"] / (rough_atm * math.sqrt(maturity))
        iv = iv[(z >= config.min_z) & (z <= config.max_z)].reset_index(drop=True)
    if len(iv) < config.min_quotes:
        raise ValueError(f"only {len(iv)} usable out-of-the-money quotes")
    weights = vol_half_spread(iv)
    svi, stats = fit_svi(iv["k"], iv["iv_mid"], maturity, weights)
    atm_vol = float(svi.vol(0.0, maturity))
    k_put, k_call = strike_for_delta(svi, maturity, 0.75), strike_for_delta(svi, maturity, 0.25)
    vol_put = float(svi.vol(k_put, maturity)) if math.isfinite(k_put) else math.nan
    vol_call = float(svi.vol(k_call, maturity)) if math.isfinite(k_call) else math.nan
    atm_skew = float(svi.dw(0.0)) / (2 * math.sqrt(float(svi.w(0.0)) * maturity))

    iv = iv.assign(iv_svi=svi.vol(iv["k"], maturity), half_spread_vol=weights)
    iv["svi_price"] = [_price(r, forward, discount, maturity, r.iv_svi) for r in iv.itertuples()]
    iv["flat_price"] = [_price(r, forward, discount, maturity, atm_vol) for r in iv.itertuples()]
    half = (iv["ask"] - iv["bid"]) / 2
    pricing = {}
    for model in ("flat", "svi"):
        err = iv[f"{model}_price"] - iv["mid"]
        iv[f"{model}_error"] = err
        iv[f"{model}_error_spreads"] = err / half.where(half > 0, 0.005)
        iv[f"{model}_inside"] = (iv[f"{model}_price"] >= iv["bid"] - 1e-9) & (iv[f"{model}_price"] <= iv["ask"] + 1e-9)
    for model in ("flat", "svi"):
        pricing[model] = {"inside_bid_ask": float(iv[f"{model}_inside"].mean()),
                          "median_abs_error_half_spreads": float(iv[f"{model}_error_spreads"].abs().median()),
                          "mean_abs_error_dollars": float(iv[f"{model}_error"].abs().mean())}

    # Check butterfly arbitrage where the smile is used: the quoted range plus a quarter of its width
    # on each side (the same region the fit penalizes); far outside it SVI is pure extrapolation.
    span = iv["k"].max() - iv["k"].min()
    k_grid = np.linspace(iv["k"].min() - 0.25 * span, iv["k"].max() + 0.25 * span, 601)
    tails = {}
    for label, k in (("S_T < 0.80 F", math.log(0.8)), ("S_T < 0.90 F", math.log(0.9)),
                     ("S_T > 1.10 F", math.log(1.1))):
        smile = float(svi.prob_below(k))
        flat = float(lognormal_prob_below(k, atm_vol**2 * maturity))
        if label.startswith("S_T >"):
            smile, flat = 1 - smile, 1 - flat
        tails[label] = {"svi": smile, "flat_black_scholes": flat}
    return {"expiry": expiry.isoformat(), "days": maturity * 365, "maturity": maturity,
            "forward": forward, "discount": discount, "implied_rate": -math.log(discount) / maturity,
            "implied_carry": math.log(forward / snapshot.spot) / maturity,
            "parity_method": parity["method"], "parity_pairs": parity["pairs_used"], "parity_residual_std": parity["parity_residual_std"],
            "quotes": int(len(iv)), "k_min": float(iv["k"].min()), "k_max": float(iv["k"].max()),
            "svi": svi, "fit": stats, "butterfly": butterfly_check(svi, k_grid),
            "lee_wing_slope": svi.b * (1 + abs(svi.rho)), "atm_vol": atm_vol,
            "put_25d_vol": vol_put, "call_25d_vol": vol_call, "risk_reversal_25d": vol_call - vol_put,
            "butterfly_25d": 0.5 * (vol_put + vol_call) - atm_vol, "atm_skew": atm_skew,
            "pricing": pricing, "tails": tails, "table": iv}


def analyze(snapshot, config=SurfaceConfig()):
    slices, skipped = [], []
    for expiry, quotes in snapshot.quotes.groupby("expiry"):
        days = snapshot.maturity(expiry) * 365
        if not config.min_days <= days <= config.max_days:
            continue
        try:
            slices.append(analyze_slice(snapshot, expiry, quotes, config))
        except (ValueError, RuntimeError) as error:
            skipped.append({"expiry": expiry.isoformat(), "reason": str(error)})
    if len(slices) < 2:
        raise ValueError("Fewer than two expiries could be calibrated")
    table = pd.concat([s["table"].assign(expiry=s["expiry"], maturity=s["maturity"]) for s in slices],
                      ignore_index=True)
    k_grid = np.linspace(-0.4, 0.2, 121)
    headline = min(slices, key=lambda s: abs(s["days"] - config.headline_days))
    one_vol = min(slices, key=lambda s: abs(s["days"] - 30))["atm_vol"]
    one_vol_prices = [float(black_price(s["forward"], s["discount"], r.strike, s["maturity"], one_vol, r.kind))
                      for s in slices for r in s["table"].itertuples()]
    one_vol_inside = float(np.mean((np.array(one_vol_prices) >= table["bid"] - 1e-9)
                                   & (np.array(one_vol_prices) <= table["ask"] + 1e-9)))
    summary = {
        "quotes": int(len(table)), "expiries": len(slices),
        "inside_bid_ask": {"svi": float(table["svi_inside"].mean()), "flat_atm_per_expiry": float(table["flat_inside"].mean()),
                           "one_vol_for_everything": one_vol_inside, "one_vol": one_vol},
        "median_abs_error_half_spreads": {"svi": float(table["svi_error_spreads"].abs().median()),
                                          "flat_atm_per_expiry": float(table["flat_error_spreads"].abs().median())},
        "by_wing": {}, "headline_expiry": headline["expiry"],
        "atm_skew_power_law": power_law_fit([s["maturity"] for s in slices], [s["atm_skew"] for s in slices]),
        "calendar": calendar_check(slices, k_grid),
        "butterfly_violations": [s["expiry"] for s in slices if s["butterfly"]["min_g"] < -BUTTERFLY_TOLERANCE],
        "lee_violations": [s["expiry"] for s in slices if s["lee_wing_slope"] > 2]}
    atm = table["expiry"].map({s["expiry"]: s["atm_vol"] for s in slices})
    for wing, (lo, hi) in WINGS.items():
        mask = (table["k"] > lo) & (table["k"] <= hi)
        part = table[mask]
        summary["by_wing"][wing] = {
            "quotes": int(len(part)),
            "flat_inside": float(part["flat_inside"].mean()) if len(part) else None,
            "svi_inside": float(part["svi_inside"].mean()) if len(part) else None,
            "flat_mean_vol_gap": float((part["iv_mid"] - atm[mask]).mean()) if len(part) else None}
    return {"snapshot": snapshot.summary(), "config": asdict(SurfaceConfig()) | asdict(config),
            "summary": summary, "slices": slices, "skipped": skipped, "table": table}


def _finite(value):
    """NaN (for example a 25-delta strike that does not exist) becomes JSON null."""
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return None
    return value


def _jsonable(result):
    slices = []
    for s in result["slices"]:
        slices.append({k: v for k, v in s.items() if k not in ("svi", "table")} | {"svi": s["svi"].as_dict()})
    return {"snapshot": result["snapshot"], "config": result["config"], "summary": result["summary"],
            "slices": slices, "skipped": result["skipped"]}


def run(snapshot, output="reports/vol_surface", config=SurfaceConfig(), plotlyjs="inline"):
    result = analyze(snapshot, config)
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    manifest = _jsonable(result)
    (destination / "results.json").write_text(json.dumps(_finite(manifest), indent=2, default=float, allow_nan=False) + "\n")
    fits = pd.DataFrame([{"expiry": s["expiry"], "days": s["days"], "forward": s["forward"],
                          "discount": s["discount"], "quotes": s["quotes"], **s["svi"].as_dict(),
                          "atm_vol": s["atm_vol"], "rr_25d": s["risk_reversal_25d"], "bf_25d": s["butterfly_25d"],
                          "vol_rmse": s["fit"]["vol_rmse"], "svi_inside": s["pricing"]["svi"]["inside_bid_ask"],
                          "flat_inside": s["pricing"]["flat"]["inside_bid_ask"], "min_g": s["butterfly"]["min_g"]}
                         for s in result["slices"]])
    fits.to_csv(destination / "svi_fits.csv", index=False, float_format="%.6g")
    result["table"][QUOTE_COLUMNS].to_csv(destination / "quotes.csv", index=False, float_format="%.6g")
    _charts(destination, result)
    (destination / "report.html").write_text(_report(result))
    if plotlyjs != "none":
        write_dashboard(destination, plotlyjs=plotlyjs)
    return result


def _style(axis):
    axis.grid(color=GRID, linewidth=.6)
    axis.tick_params(colors=MUTED, labelsize=9)
    for spine in ("left", "bottom"):
        axis.spines[spine].set_color("#b8bec6")


def _smile_panels(result):
    slices = result["slices"]
    if len(slices) <= 6:
        return slices
    targets = np.geomspace(slices[0]["days"], slices[-1]["days"], 6)
    chosen = {min(range(len(slices)), key=lambda i: abs(math.log(slices[i]["days"] / t))) for t in targets}
    return [slices[i] for i in sorted(chosen)]


def _charts(destination, result):
    plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK})
    panels = _smile_panels(result)
    cols = 3
    rows = math.ceil(len(panels) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.9 * rows), layout="constrained", squeeze=False)
    for axis, s in zip(axes.flat, panels):
        t, svi = s["table"], s["svi"]
        lower = (t["iv_mid"] - t["iv_bid"]).fillna(t["iv_mid"] - 0.0).clip(lower=0)
        upper = (t["iv_ask"] - t["iv_mid"]).clip(lower=0)
        axis.errorbar(t["k"], 100 * t["iv_mid"], yerr=100 * np.vstack([lower, upper]), fmt="o", ms=2,
                      color=INK, ecolor="#9aa3ad", elinewidth=.8, capsize=0, zorder=2, label="Market mid and bid–ask")
        grid = np.linspace(t["k"].min(), t["k"].max(), 300)
        axis.plot(grid, 100 * svi.vol(grid, s["maturity"]), color=SVI_COLOR, lw=1.6, alpha=.9, zorder=3, label="SVI fit")
        axis.axhline(100 * s["atm_vol"], color=FLAT_COLOR, lw=2, ls="--", label="Flat Black-Scholes (ATM vol)")
        axis.set_title(f"{s['expiry']}  ({s['days']:.0f} days)", fontsize=10, loc="left")
        axis.set_xlabel("Log-moneyness ln(K/F)")
        axis.set_ylabel("Implied vol (%)")
        top = np.nanpercentile(100 * t["iv_ask"], 98)
        axis.set_ylim(max(0, 100 * t["iv_mid"].min() - 3), top + 3)
        _style(axis)
    for axis in list(axes.flat)[len(panels):]:
        axis.set_visible(False)
    axes.flat[0].legend(frameon=False, fontsize=8.5)
    fig.savefig(destination / "smiles.png")
    plt.close(fig)

    slices = result["slices"]
    cmap = matplotlib.colormaps["Blues"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
    k = np.linspace(-0.4, 0.2, 300)
    for i, s in enumerate(slices):
        axes[0].plot(k, s["svi"].w(k), color=cmap(0.35 + 0.6 * i / max(len(slices) - 1, 1)), lw=1.4)
    axes[0].set(xlabel="Log-moneyness ln(K/F)", ylabel="Total implied variance σ²T",
                title="Total variance by expiry (darker = longer)")
    days = np.array([s["days"] for s in slices])
    axes[1].plot(days, [100 * s["atm_vol"] for s in slices], "o-", color=SVI_COLOR, lw=2, ms=4, label="ATM")
    axes[1].plot(days, [100 * s["put_25d_vol"] for s in slices], "o-", color=INK, lw=1.2, ms=3, label="25Δ put")
    axes[1].plot(days, [100 * s["call_25d_vol"] for s in slices], "o:", color=MUTED, lw=1.2, ms=3, label="25Δ call")
    axes[1].set(xscale="log", xlabel="Days to expiry", ylabel="Implied vol (%)", title="Term structure")
    axes[1].legend(frameon=False, fontsize=8.5)
    skew = np.abs([s["atm_skew"] for s in slices])
    law = result["summary"]["atm_skew_power_law"]
    axes[2].loglog(days, skew, "o", color=SVI_COLOR, ms=5, label="SVI ATM skew |∂σ/∂k|")
    tt = np.geomspace(days.min(), days.max(), 50)
    axes[2].loglog(tt, law["coefficient"] * (tt / 365) ** law["alpha"], color=INK, lw=1,
                   label=f"power law T^{law['alpha']:.2f}")
    axes[2].set(xlabel="Days to expiry", ylabel="|ATM skew|", title="ATM skew decays with maturity")
    axes[2].legend(frameon=False, fontsize=8.5)
    ticks = [t for t in (7, 14, 30, 60, 90, 180, 365, 730) if days.min() * .8 <= t <= days.max() * 1.25]
    for axis in axes[1:]:
        axis.set_xticks(ticks, [str(t) for t in ticks])
        axis.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[2].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2g"))
    axes[2].yaxis.set_minor_formatter(matplotlib.ticker.FormatStrFormatter("%.2g"))
    for axis in axes:
        _style(axis)
    fig.savefig(destination / "surface.png")
    plt.close(fig)

    table = result["table"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained", sharey=True)
    for axis, model, color, name in ((axes[0], "flat", FLAT_COLOR, "Flat Black-Scholes at each expiry's ATM vol"),
                                     (axes[1], "svi", SVI_COLOR, "SVI smile")):
        axis.axhspan(-1, 1, color="#e6e9ed", lw=0, zorder=0, label="inside bid–ask (±1)")
        axis.scatter(table["k"], table[f"{model}_error_spreads"], s=8, color=color, alpha=.7, linewidths=0, zorder=2)
        inside = table[f"{model}_inside"].mean()
        axis.set_title(f"{name}: {inside:.0%} of quotes inside bid–ask", fontsize=10, loc="left")
        axis.set_xlabel("Log-moneyness ln(K/F)")
        axis.set_yscale("symlog", linthresh=1)
        _style(axis)
    axes[0].set_ylabel("Model − market mid, in half-spreads")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.savefig(destination / "pricing_error.png")
    plt.close(fig)

    head = next(s for s in slices if s["expiry"] == result["summary"]["headline_expiry"])
    svi, maturity, forward = head["svi"], head["maturity"], head["forward"]
    k = np.linspace(-0.45, 0.25, 500)
    flat_w = head["atm_vol"] ** 2 * maturity
    lognormal = np.exp(-0.5 * ((k + flat_w / 2) / math.sqrt(flat_w)) ** 2) / math.sqrt(2 * math.pi * flat_w)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    price = forward * np.exp(k)  # density in price: q(K) = p(k) / K
    for axis, log in ((axes[0], False), (axes[1], True)):
        axis.plot(price, svi.density(k) / price, color=SVI_COLOR, lw=2, label="Implied by the SVI smile")
        axis.plot(price, lognormal / price, color=FLAT_COLOR, lw=2, ls="--", label="Lognormal (flat ATM vol)")
        axis.axvline(forward, color=MUTED, lw=.8)
        axis.set_xlabel(f"{result['snapshot']['underlying']} price at expiry")
        _style(axis)
    axes[0].set(ylabel="Risk-neutral density (per $1)",
                title=f"Risk-neutral distribution, {head['expiry']} expiry")
    axes[1].set(yscale="log", ylim=(1e-4 / forward, None), title="Same, log scale: the left tail")
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.savefig(destination / "density.png")
    plt.close(fig)


def _pct(x):
    return f"{100 * x:.1f}%"


def _report(result):
    snap, summary, slices = result["snapshot"], result["summary"], result["slices"]
    head = next(s for s in slices if s["expiry"] == summary["headline_expiry"])
    ib = summary["inside_bid_ask"]
    rate = result["config"]["rate"]
    vol_rmse = float(np.sqrt(np.mean((result["table"]["iv_svi"] - result["table"]["iv_mid"]) ** 2)))
    slice_rows = "".join(
        f"<tr><th>{s['expiry']}</th><td>{s['days']:.0f}</td><td>{s['quotes']}</td><td>{s['forward']:.2f}</td>"
        f"<td>{_pct(s['implied_rate'])}</td><td>{_pct(s['atm_vol'])}</td><td>{100 * s['risk_reversal_25d']:+.1f}</td>"
        f"<td>{100 * s['butterfly_25d']:+.2f}</td><td>{100 * s['fit']['vol_rmse']:.2f}</td>"
        f"<td>{_pct(s['pricing']['flat']['inside_bid_ask'])}</td><td>{_pct(s['pricing']['svi']['inside_bid_ask'])}</td>"
        f"<td>{'yes' if s['butterfly']['min_g'] >= -BUTTERFLY_TOLERANCE else 'no'}</td></tr>" for s in slices)
    wing_rows = "".join(
        f"<tr><th>{html.escape(w)}</th><td>{v['quotes']}</td><td>{100 * v['flat_mean_vol_gap']:+.1f}</td>"
        f"<td>{_pct(v['flat_inside'])}</td><td>{_pct(v['svi_inside'])}</td></tr>"
        for w, v in summary["by_wing"].items() if v["quotes"])
    tail_rows = "".join(
        f"<tr><th>{html.escape(label)}</th><td>{_pct(v['flat_black_scholes'])}</td><td>{_pct(v['svi'])}</td>"
        f"<td>{v['svi'] / v['flat_black_scholes']:.1f}x</td></tr>" for label, v in head["tails"].items())
    cal = summary["calendar"]
    cal_text = ("No calendar arbitrage: total variance increases with maturity at every log-moneyness checked."
                if not cal["violations"] else
                f"{len(cal['violations'])} of {cal['pairs_checked']} adjacent expiry pairs cross somewhere in k ∈ [−0.4, 0.2] where both are quoted "
                f"(worst total-variance gap {min(v['worst_total_variance_gap'] for v in cal['violations']):.2e}). "
                "Independent slice fits do not enforce calendar consistency, and small gaps between neighbouring expiries can come from "
                "quote noise and fit error rather than arbitrage that survives costs.")
    bfly = summary["butterfly_violations"]
    bfly_text = ("Every fitted smile has g(k) ≥ −0.001 over its quoted range plus a 25% margin, so every implied density there is nonnegative (no butterfly arbitrage)."
                 if not bfly else f"Butterfly arbitrage (g(k) &lt; 0 within the quoted range plus a 25% margin) in {len(bfly)} fitted slices: {', '.join(bfly)}. "
                 "The fit penalizes negative g but does not forbid it; a production calibration would impose it as a hard constraint.")
    law = summary["atm_skew_power_law"]
    synthetic = snap["source"].startswith("synthetic")
    asof = snap["asof"]
    p80 = head["tails"]["S_T < 0.80 F"]
    return f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>QuantLab · {html.escape(snap['underlying'])} implied volatility surface</title>
<style>body{{max-width:1080px;margin:48px auto;padding:0 24px;font:17px/1.65 system-ui;color:#192a3c;background:#fafbfc}}h1,h2{{line-height:1.2}}img{{width:100%}}table{{border-collapse:collapse;width:100%;font-size:15px}}th,td{{text-align:right;padding:7px 8px;border-bottom:1px solid #ccd5df}}th:first-child{{text-align:left}}.eyebrow{{color:#356b80}}.kpis{{display:flex;gap:16px;flex-wrap:wrap}}.kpi{{flex:1;min-width:200px;background:#fff;border:1px solid #dde3ea;border-radius:8px;padding:14px 18px}}.kpi b{{display:block;font-size:28px}}code{{font-size:14px}}</style>
<p class="eyebrow">QUANTLAB / EXPERIMENT 004 / IMPLIED VOLATILITY SURFACE</p>
<h1>Where Black-Scholes breaks: calibrating to the {html.escape(snap['underlying'])} option chain</h1>
<p>{"<b>Synthetic test chain, not market data.</b> " if synthetic else ""}Snapshot: {html.escape(snap['source'])} quotes as of {html.escape(asof)},
spot {snap['spot']:.2f}, {snap['contracts']:,} listed contracts across {snap['expiries']} expiries. Calibrated: {summary['quotes']:,} out-of-the-money
quotes across {summary['expiries']} expiries between {result['config']['min_days']:.0f} and {result['config']['max_days']:.0f} days.
Input fingerprint <code>{html.escape(snap.get('sha256', 'n/a')[:16])}</code>.</p>
<div class="kpis">
<div class="kpi"><b>{_pct(ib['flat_atm_per_expiry'])}</b>of quotes inside the bid–ask with flat Black-Scholes, even using each expiry's own ATM vol</div>
<div class="kpi"><b>{_pct(ib['svi'])}</b>inside the bid–ask with a 5-parameter SVI smile per expiry (RMSE {100 * vol_rmse:.2f} vol points)</div>
<div class="kpi"><b>{p80['svi'] / p80['flat_black_scholes']:.1f}x</b>the lognormal probability of a 20% fall by {head['expiry']} implied by option prices</div>
</div>
<h2>Method</h2>
<ol>
<li><b>Forward from put-call parity.</b> {"For each expiry, regress call-minus-put mid prices on strike near the money: C − P = D(F − K). The slope is −D, the intercept DF, so no rate or dividend assumption is needed."
if rate is None else f"SPY options are American, and an in-the-money American put carries an early-exercise premium that makes C − P fall too fast in strike, so freely estimating the discount factor gives nonsense (rates of −40% at short expiries on this chain). Instead the discount uses a {rate:.2%} continuously compounded rate, and for each expiry the forward is the median of K + (C − P)/D over the six strikes nearest spot from below, where the put is out of the money. The forward then absorbs the dividend yield, which is never assumed."}</li>
<li><b>Implied vols.</b> Out-of-the-money options only (puts below the forward, calls above), from bid, mid and ask, with the safeguarded Newton solver of Experiment 003 applied to Black-76 on the forward.</li>
<li><b>SVI per expiry.</b> Fit total variance w(k) = a + b(ρ(k − m) + √((k − m)² + σ²)) to mid vols by robust weighted least squares, each residual divided by that quote's half bid–ask spread in vol (a residual of ±1 means "at the bid or ask"), with b ≤ 2 (Lee's bound) and a penalty that pushes out butterfly arbitrage where the unconstrained fit has it.</li>
<li><b>Flat Black-Scholes benchmark.</b> Price every quote with one vol per expiry: the smile's at-the-money vol. That is the most generous flat-vol model; one vol for the whole surface ({_pct(ib['one_vol'])}, the 30-day ATM) gets only {_pct(ib['one_vol_for_everything'])} of quotes inside the bid–ask.</li>
<li><b>No-arbitrage checks.</b> Butterfly (Gatheral's g(k) ≥ 0, equivalent to a nonnegative density), calendar (total variance nondecreasing in maturity), and Lee's moment bound on the wings.</li>
</ol>
<h2>The smile</h2>
<img src="smiles.png" alt="Implied volatility smiles by expiry with SVI fits">
<p>Every expiry shows the equity skew: out-of-the-money puts trade at much higher implied vols than at-the-money options, and the smile steepens as expiry approaches.
A flat line, which is what Black-Scholes assumes, cannot pass through these points.</p>
<table><tr><th>Region</th><th>Quotes</th><th>Avg market vol − ATM vol (pts)</th><th>Flat BS inside bid–ask</th><th>SVI inside bid–ask</th></tr>{wing_rows}</table>
<h2>Pricing error</h2>
<img src="pricing_error.png" alt="Pricing error in half-spreads, flat Black-Scholes versus SVI">
<p>Flat Black-Scholes underprices downside puts by many bid–ask spreads and overprices upside calls: the market charges for crash risk that a lognormal model says is rare.
Median absolute error: {summary['median_abs_error_half_spreads']['flat_atm_per_expiry']:.1f} half-spreads for flat Black-Scholes and {summary['median_abs_error_half_spreads']['svi']:.2f} for SVI.
The SVI numbers are in-sample (5 parameters per expiry against {summary['quotes'] / summary['expiries']:.0f} quotes on average), so they measure how well the shape fits, not forecasting skill.</p>
<h2>What the market implies about the distribution</h2>
<img src="density.png" alt="Risk-neutral density implied by SVI versus lognormal">
<p>The second derivative of call prices in strike is the risk-neutral density (Breeden and Litzenberger, 1978); for SVI it has a closed form.
For the {head['expiry']} expiry ({head['days']:.0f} days, forward {head['forward']:.2f}), the market-implied distribution has a far fatter left tail and a thinner right tail than the lognormal at the same ATM vol:</p>
<table><tr><th>Event at expiry</th><th>Lognormal (flat ATM vol)</th><th>Implied by SVI smile</th><th>Ratio</th></tr>{tail_rows}</table>
<p>These are risk-neutral probabilities: they include the premium investors pay for crash insurance, so they overstate real-world odds. That premium is the point. It is what the skew prices.</p>
<h2>Term structure and skew</h2>
<img src="surface.png" alt="Total variance, term structure, ATM skew">
<p>ATM skew |∂σ/∂k| falls with maturity roughly as T<sup>{law['alpha']:.2f}</sup>. Classical stochastic-volatility models such as Heston predict a skew that is flat at short maturities;
the steep short-end power law observed in equity indexes (exponent near −0.5) is a key motivation for rough volatility models (Gatheral, Jaisson and Rosenbaum, 2018).</p>
<table><tr><th>Expiry</th><th>Days</th><th>Quotes</th><th>Forward</th><th>{"Implied rate" if rate is None else "Rate used"}</th><th>ATM vol</th><th>25Δ RR (pts)</th><th>25Δ BF (pts)</th><th>Fit RMSE (pts)</th><th>Flat inside</th><th>SVI inside</th><th>No butterfly arb</th></tr>{slice_rows}</table>
<h2>Arbitrage checks</h2>
<p>{bfly_text} {cal_text} Lee's bound b(1 + |ρ|) ≤ 2 {"holds for every slice" if not summary['lee_violations'] else "fails for " + ", ".join(summary['lee_violations'])}.</p>
{"<p>Skipped expiries: " + html.escape("; ".join(f"{s['expiry']} ({s['reason']})" for s in result['skipped'])) + ".</p>" if result['skipped'] else ""}
<h2>Limitations</h2>
<p>SPY options are American and SPY pays dividends. Using out-of-the-money options and near-the-money put-call parity keeps the early-exercise premium small, but the European
formulas are an approximation; SPX options (European, cash-settled) avoid this and the same code runs on them with <code>--symbol ^SPX --rate none</code> (free parity regression). Quotes are delayed snapshot
quotes, not trades; the snapshot is one moment, so this is a cross-section, not a time series. Each expiry is fit independently; a joint arbitrage-free surface
(for example SSVI) is the natural next step, and would feed a local-volatility model for pricing the path-dependent options of Experiment 003 consistently with the smile.
Educational research, not investment advice.</p></html>'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch", help="Download a chain snapshot into the cache")
    fetch.add_argument("--symbol", default="SPY", help="e.g. SPY, or _SPX / ^SPX for the index")
    fetch.add_argument("--source", choices=["yahoo", "cboe"], default="yahoo")
    fetch.add_argument("--cache-dir", default="data/cache/options")
    report = sub.add_parser("report", help="Calibrate the surface and write the report")
    report.add_argument("--snapshot", help="Cached snapshot file (default: latest for --symbol)")
    report.add_argument("--symbol", default="SPY")
    report.add_argument("--cache-dir", default="data/cache/options")
    report.add_argument("--min-quotes", type=int, default=SurfaceConfig.min_quotes)
    report.add_argument("--min-days", type=float, default=SurfaceConfig.min_days)
    report.add_argument("--max-days", type=float, default=SurfaceConfig.max_days)
    report.add_argument("--rate", default=str(SurfaceConfig.rate),
                        help="Continuously compounded rate for discounting, or 'none' to infer it from "
                             "put-call parity (European options only)")
    report.add_argument("--output", default="reports/vol_surface")
    plotly_help = ("inline embeds plotly.js so the page works offline (~5 MB); cdn loads it from cdn.plot.ly "
                   "(small file, needs internet)")
    report.add_argument("--plotlyjs", choices=["inline", "cdn", "none"], default="inline",
                        help=plotly_help + "; none skips the dashboard")
    dash = sub.add_parser("dashboard", help="Build the interactive dashboard from an existing report directory")
    dash.add_argument("--report", default="reports/vol_surface", help="Directory with results.json (and quotes.csv)")
    dash.add_argument("--output", help="Output HTML file (default: <report>/dashboard.html)")
    dash.add_argument("--plotlyjs", choices=["inline", "cdn"], default="inline", help=plotly_help)
    args = parser.parse_args(argv)
    try:
        if args.command == "fetch":
            fetcher = fetch_cboe if args.source == "cboe" else fetch_yahoo
            print(f"Saved {fetcher(args.symbol, args.cache_dir)}")
            return
        if args.command == "dashboard":
            print(f"Dashboard: {write_dashboard(args.report, args.output, args.plotlyjs).resolve()}")
            return
        path = args.snapshot or latest_snapshot(args.cache_dir, args.symbol.lstrip("_^"))
        result = run(load_snapshot(path), args.output, SurfaceConfig(min_days=args.min_days, max_days=args.max_days, min_quotes=args.min_quotes,
                                                                       rate=None if args.rate.lower() == "none" else float(args.rate)),
                     args.plotlyjs)
        print(json.dumps(result["summary"]["inside_bid_ask"] | {"expiries": result["summary"]["expiries"],
                                                                "quotes": result["summary"]["quotes"]}, indent=2))
        print(f"Report: {Path(args.output).resolve() / 'report.html'}")
        if args.plotlyjs != "none":
            print(f"Dashboard: {Path(args.output).resolve() / 'dashboard.html'}")
    except (ValueError, RuntimeError, FileNotFoundError, OSError) as error:
        parser.exit(1, f"Failed: {error}\n")


if __name__ == "__main__":
    main()
