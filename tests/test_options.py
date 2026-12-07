import json
import math

import numpy as np
import pytest

from quantlab.options import (bs_greeks, bs_price, discrete_down_and_out_call_price,
                              down_and_out_call_price, geometric_asian_price, implied_vol, mc_asian,
                              mc_down_and_out_call, mc_european)
from quantlab.options_experiment import OptionConfig, main, run

BASE = dict(spot=100.0, strike=100.0, maturity=1.0, rate=0.05, sigma=0.2)
GRID = [dict(spot=s, strike=k, maturity=t, rate=r, sigma=v, dividend=q)
        for s, k, t, r, v, q in [(100, 100, 1, .05, .2, 0), (100, 120, .25, .01, .35, .02),
                                 (80, 100, 2, .03, .15, .01), (150, 100, .5, 0, .5, 0),
                                 (100, 95, 3, .07, .25, .04)]]


def test_textbook_reference_values():
    # Hull, Options, Futures and Other Derivatives: S=K=100, T=1, r=5%, sigma=20%.
    assert bs_price(**BASE) == pytest.approx(10.450583572185565, abs=1e-12)
    assert bs_price(**BASE, kind="put") == pytest.approx(5.573526022256971, abs=1e-12)
    greeks = bs_greeks(**BASE)
    assert greeks["delta"] == pytest.approx(0.636831, abs=1e-6)
    assert greeks["gamma"] == pytest.approx(0.018762, abs=1e-6)
    assert greeks["vega"] == pytest.approx(37.524035, abs=1e-6)


@pytest.mark.parametrize("c", GRID)
def test_put_call_parity(c):
    lhs = bs_price(**c) - bs_price(**c, kind="put")
    rhs = c["spot"] * math.exp(-c["dividend"] * c["maturity"]) - c["strike"] * math.exp(-c["rate"] * c["maturity"])
    assert lhs == pytest.approx(rhs, abs=1e-10)


@pytest.mark.parametrize("c", GRID)
def test_no_arbitrage_bounds_and_monotonicity(c):
    call = bs_price(**c)
    forward = c["spot"] * math.exp(-c["dividend"] * c["maturity"])
    disc_k = c["strike"] * math.exp(-c["rate"] * c["maturity"])
    assert max(forward - disc_k, 0) < call < forward
    assert bs_price(**(c | {"sigma": c["sigma"] * 1.1})) > call
    assert bs_price(**(c | {"strike": c["strike"] * 1.1})) < call


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("c", GRID)
def test_greeks_match_finite_differences(c, kind):
    greeks = bs_greeks(**c, kind=kind)

    def price(**bump):
        return bs_price(**(c | bump), kind=kind)

    h = 1e-4 * c["spot"]
    delta = (price(spot=c["spot"] + h) - price(spot=c["spot"] - h)) / (2 * h)
    gamma = (price(spot=c["spot"] + h) - 2 * price() + price(spot=c["spot"] - h)) / h**2
    e = 1e-5
    vega = (price(sigma=c["sigma"] + e) - price(sigma=c["sigma"] - e)) / (2 * e)
    rho = (price(rate=c["rate"] + e) - price(rate=c["rate"] - e)) / (2 * e)
    theta = -(price(maturity=c["maturity"] + e) - price(maturity=c["maturity"] - e)) / (2 * e)
    assert greeks["delta"] == pytest.approx(delta, abs=1e-6)
    assert greeks["gamma"] == pytest.approx(gamma, rel=1e-3, abs=1e-6)
    assert greeks["vega"] == pytest.approx(vega, rel=1e-6, abs=1e-6)
    assert greeks["rho"] == pytest.approx(rho, rel=1e-6, abs=1e-6)
    assert greeks["theta"] == pytest.approx(theta, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("c", GRID)
@pytest.mark.parametrize("vol", [0.05, 0.2, 0.8, 2.0])
def test_implied_vol_round_trip(c, kind, vol):
    params = {k: v for k, v in c.items() if k != "sigma"}
    price = float(bs_price(**params, sigma=vol, kind=kind))
    lower = max(params["spot"] * math.exp(-params["dividend"] * params["maturity"])
                - params["strike"] * math.exp(-params["rate"] * params["maturity"]), 0)
    if kind == "put":
        lower = max(params["strike"] * math.exp(-params["rate"] * params["maturity"])
                    - params["spot"] * math.exp(-params["dividend"] * params["maturity"]), 0)
    if price - lower < 1e-9:  # no time value left: volatility is not identifiable
        pytest.skip("price indistinguishable from intrinsic value")
    assert implied_vol(price, **params, kind=kind) == pytest.approx(vol, rel=1e-6)


def test_implied_vol_rejects_arbitrage_prices():
    with pytest.raises(ValueError, match="no-arbitrage"):
        implied_vol(3.0, 100, 100, 1, .05)       # below the lower bound S - K e^{-rT} = 4.88
    with pytest.raises(ValueError, match="no-arbitrage"):
        implied_vol(100.5, 100, 100, 1, .05)     # a call cannot be worth more than the stock


@pytest.mark.parametrize("anti,control", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_mc_european_within_ci_of_black_scholes(anti, control, kind):
    exact = bs_price(**BASE, dividend=0.02, kind=kind)
    for seed in range(3):
        result = mc_european(**BASE, dividend=0.02, kind=kind, n_paths=200_000, seed=seed,
                             antithetic=anti, control_variate=control)
        assert abs(result.price - exact) < 4 * result.std_error
        assert result.ci_low < result.price < result.ci_high


def test_variance_reduction_lowers_standard_error():
    se = {(a, c): mc_european(**BASE, n_paths=100_000, seed=1, antithetic=a, control_variate=c).std_error
          for a in (False, True) for c in (False, True)}
    assert se[(True, False)] < 0.8 * se[(False, False)]
    assert se[(False, True)] < 0.5 * se[(False, False)]


def test_antithetic_counts_pairs_as_one_sample():
    result = mc_european(**BASE, n_paths=1_001, seed=0, antithetic=True)
    assert result.paths == 1_000 and result.samples == 500


def test_standard_error_scales_with_inverse_square_root():
    small = mc_european(**BASE, n_paths=10_000, seed=3).std_error
    large = mc_european(**BASE, n_paths=1_000_000, seed=3).std_error
    assert small / large == pytest.approx(10, rel=0.05)


def test_confidence_interval_coverage_is_close_to_95_percent():
    exact = bs_price(**BASE)
    results = [mc_european(**BASE, n_paths=1_000, seed=s) for s in range(600)]
    hits = [r.ci_low <= exact <= r.ci_high for r in results]
    # 95% nominal; binomial SE with 600 trials is ~0.9 points.
    assert 0.92 < np.mean(hits) < 0.98


def test_geometric_asian_mc_matches_closed_form_and_ordering():
    exact = geometric_asian_price(**BASE, steps=52)
    mc = mc_asian(**BASE, steps=52, n_paths=200_000, seed=0, average="geometric")
    assert abs(mc.price - exact) < 4 * mc.std_error
    arithmetic = mc_asian(**BASE, steps=52, n_paths=50_000, seed=0, control_variate=True)
    assert exact < arithmetic.price < bs_price(**BASE)  # AM-GM, and averaging lowers volatility


def test_geometric_asian_with_one_date_is_european():
    assert geometric_asian_price(**BASE, steps=1) == pytest.approx(bs_price(**BASE), abs=1e-12)
    assert geometric_asian_price(**BASE, steps=1, kind="put") == pytest.approx(
        bs_price(**BASE, kind="put"), abs=1e-12)


def test_asian_control_variate_is_consistent_and_much_tighter():
    plain = mc_asian(**BASE, steps=52, n_paths=100_000, seed=4)
    control = mc_asian(**BASE, steps=52, n_paths=100_000, seed=4, control_variate=True)
    assert control.std_error < plain.std_error / 10
    assert abs(plain.price - control.price) < 4 * plain.std_error


def test_down_and_out_limits():
    vanilla = bs_price(**BASE)
    assert down_and_out_call_price(**BASE, barrier=1e-6) == pytest.approx(vanilla, abs=1e-9)
    prices = [down_and_out_call_price(**BASE, barrier=h) for h in (60, 80, 90, 99)]
    assert all(a > b for a, b in zip(prices, prices[1:]))
    assert prices[-1] > 0


def test_barrier_discrete_bias_and_bgk_correction():
    continuous = down_and_out_call_price(**BASE, barrier=90)
    raw = mc_down_and_out_call(**BASE, barrier=90, steps=50, n_paths=200_000, seed=0)
    fixed = mc_down_and_out_call(**BASE, barrier=90, steps=50, n_paths=200_000, seed=0, bgk_correction=True)
    assert raw.price - continuous > 10 * raw.std_error          # naive discrete MC is biased up
    assert abs(fixed.price - continuous) < 4 * fixed.std_error  # BGK shift removes the bias
    approx = discrete_down_and_out_call_price(**BASE, barrier=90, steps=50)
    assert abs(raw.price - approx) < 4 * raw.std_error


def test_input_validation():
    with pytest.raises(ValueError):
        bs_price(-1, 100, 1, .05, .2)
    with pytest.raises(ValueError):
        bs_price(100, 100, 0, .05, .2)
    with pytest.raises(ValueError):
        bs_price(100, 100, 1, .05, .2, kind="straddle")
    with pytest.raises(ValueError):
        down_and_out_call_price(**BASE, barrier=105)


def test_report_and_cli(tmp_path, capsys):
    config = OptionConfig(paths=4_000, asian_steps=12, coverage_trials=50, coverage_paths=500)
    manifest = run(config, tmp_path)
    for name in ("results.json", "report.html", "convergence.png", "barrier.png"):
        assert (tmp_path / name).stat().st_size > 0
    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved["summary"]["black_scholes"] == pytest.approx(10.450583572185565)
    assert abs(saved["summary"]["put_call_parity_residual"]) < 1e-10
    assert {r["method"] for r in manifest["convergence"]} == {
        "plain", "antithetic", "control", "antithetic+control"}
    main(["iv", "--price", "10.450583572185565"])
    assert json.loads(capsys.readouterr().out)["implied_vol"] == pytest.approx(0.2, rel=1e-8)
    with pytest.raises(SystemExit):
        main(["iv", "--price", "200"])
