import json
import math
from pathlib import Path
import shutil

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from quantlab.chains import (load_snapshot, parse_cboe, parse_occ, synthetic_cboe, synthetic_surface)
from quantlab.surface_experiment import SurfaceConfig, analyze, main, run
from quantlab.volsurface import (SVI, black_price, butterfly_check, calendar_check, fit_svi, implied_forward,
                                 lognormal_prob_below, power_law_fit, slice_implied_vols, strike_for_delta,
                                 vol_half_spread)

FIXTURE = Path(__file__).parent / "fixtures" / "spy_chain_synthetic.json"
RATE, DIVIDEND, SPOT = 0.04, 0.012, 600.0
# Gatheral and Jacquier (2014), Example 3.1: a raw SVI slice (T = 1) with butterfly arbitrage.
ARBITRAGEABLE = SVI(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)


@pytest.fixture(scope="module")
def snapshot():
    return parse_cboe(synthetic_cboe())


EUROPEAN = SurfaceConfig(rate=None, min_quotes=8)  # synthetic quotes are European: infer D from parity


@pytest.fixture(scope="module")
def result(snapshot):
    return analyze(snapshot, EUROPEAN)


def test_bundled_fixture_matches_generator():
    assert json.loads(FIXTURE.read_text()) == synthetic_cboe(expiries_days=(14, 63, 182), strike_step=10.0)


def test_parse_occ_symbols():
    assert parse_occ("SPY261218C00600000") == ("SPY", __import__("datetime").date(2026, 12, 18), "call", 600.0)
    assert parse_occ("SPXW 270115P04512500")[2:] == ("put", 4512.5)
    with pytest.raises(ValueError):
        parse_occ("SPY 600 call")


def test_snapshot_parsing_and_maturity(snapshot):
    q = snapshot.quotes
    assert snapshot.spot == SPOT and snapshot.asof.utcoffset().total_seconds() == -5 * 3600
    assert set(q["kind"]) == {"call", "put"} and not q.duplicated(["expiry", "kind", "strike"]).any()
    first = q["expiry"].min()
    # 14 calendar days from the 4:15 p.m. quote to the 4:00 p.m. expiry close.
    assert snapshot.maturity(first) == pytest.approx((14 - 0.25 / 24) / 365)


def test_checksum_sidecar_detects_tampering(tmp_path):
    path = tmp_path / "SPY-cboe-x.json"
    shutil.copy(FIXTURE, path)
    path.with_suffix(".meta.json").write_text(json.dumps({"sha256": "0" * 64}))
    with pytest.raises(ValueError, match="checksum"):
        load_snapshot(path)
    path.with_suffix(".meta.json").unlink()
    assert load_snapshot(path).metadata["sha256"]


def test_svi_derivatives_match_finite_differences():
    s, k, h = ARBITRAGEABLE, np.linspace(-1, 1, 21), 1e-5
    assert s.dw(k) == pytest.approx((s.w(k + h) - s.w(k - h)) / (2 * h), abs=1e-8)
    assert s.d2w(k) == pytest.approx((s.w(k + h) - 2 * s.w(k) + s.w(k - h)) / h**2, abs=1e-4)


def test_butterfly_check_flags_known_arbitrage_and_passes_ssvi():
    grid = np.linspace(-1.5, 1.5, 601)
    assert butterfly_check(ARBITRAGEABLE, grid)["min_g"] < 0
    for maturity in (0.02, 0.25, 1.0, 3.0):
        assert butterfly_check(synthetic_surface(maturity), grid)["min_g"] > 0


def test_calendar_check_flags_crossing_slices():
    k = np.linspace(-0.5, 0.5, 101)
    good = [{"expiry": str(t), "maturity": t, "svi": synthetic_surface(t)} for t in (0.1, 0.5, 1.0)]
    assert calendar_check(good, k)["violations"] == []
    bad = good + [{"expiry": "1.5", "maturity": 1.5, "svi": synthetic_surface(0.3)}]
    assert len(calendar_check(bad, k)["violations"]) == 1


@pytest.mark.parametrize("maturity", [0.05, 0.25, 1.0])
def test_density_is_a_probability_with_the_right_mean(maturity):
    s = synthetic_surface(maturity)
    lo, hi = -40.0, 10.0  # the linear SVI wings give exponential, not Gaussian, tails in k
    assert quad(s.density, lo, hi, limit=500, points=[0.0])[0] == pytest.approx(1, abs=1e-6)
    # Martingale: E[S_T / F] = E[e^k] = 1.
    assert quad(lambda k: math.exp(k) * s.density(k), lo, hi, limit=500, points=[0.0])[0] == pytest.approx(1, abs=1e-6)
    for k in (-0.3, -0.1, 0.0, 0.1):
        assert float(s.prob_below(k)) == pytest.approx(quad(s.density, lo, k, limit=500)[0], abs=1e-7)


def test_prob_below_is_the_digital_put_from_smile_prices():
    # P(S_T < K) = (dPut/dK) / D with the vol varying along the smile.
    maturity, forward, discount = 0.5, 610.0, math.exp(-RATE * 0.5)
    s = synthetic_surface(maturity)

    def put(strike):
        return float(black_price(forward, discount, strike, maturity, s.vol(math.log(strike / forward), maturity), "put"))

    for strike in (480.0, 560.0, 610.0, 650.0):
        h = 1e-3
        digital = (put(strike + h) - put(strike - h)) / (2 * h) / discount
        assert float(s.prob_below(math.log(strike / forward))) == pytest.approx(digital, abs=1e-6)


def test_flat_smile_reduces_to_lognormal():
    flat = SVI(a=0.04, b=0.0, rho=0.0, m=0.0, sigma=0.1)
    k = np.linspace(-0.5, 0.5, 11)
    assert flat.prob_below(k) == pytest.approx(lognormal_prob_below(k, 0.04), abs=1e-12)


def test_strike_for_delta_hits_the_target():
    s, maturity = synthetic_surface(0.25), 0.25
    for target in (0.25, 0.5, 0.75):
        k = strike_for_delta(s, maturity, target)
        w = float(s.w(k))
        assert ndtr(-k / math.sqrt(w) + math.sqrt(w) / 2) == pytest.approx(target, abs=1e-10)


def test_power_law_recovers_exponent():
    t = np.array([0.02, 0.1, 0.5, 1, 2])
    assert power_law_fit(t, -0.3 * t**-0.42) == pytest.approx({"alpha": -0.42, "coefficient": 0.3})


def test_forward_and_discount_recovered_from_put_call_parity(snapshot):
    for expiry, quotes in snapshot.quotes.groupby("expiry"):
        maturity = snapshot.maturity(expiry)
        parity = implied_forward(quotes, snapshot.spot)
        assert parity["forward"] == pytest.approx(SPOT * math.exp((RATE - DIVIDEND) * maturity), abs=0.01)
        assert parity["discount"] == pytest.approx(math.exp(-RATE * maturity), abs=2e-4)


def test_implied_vols_are_out_of_the_money_and_ordered(snapshot):
    expiry, quotes = next(iter(snapshot.quotes.groupby("expiry")))
    maturity = snapshot.maturity(expiry)
    parity = implied_forward(quotes, snapshot.spot)
    iv = slice_implied_vols(quotes, parity["forward"], parity["discount"], maturity)
    assert ((iv["kind"] == "put") == (iv["strike"] < parity["forward"])).all()
    both = iv.dropna(subset=["iv_bid"])
    assert (both["iv_bid"] <= both["iv_mid"]).all() and (iv["iv_mid"] <= iv["iv_ask"]).all()
    assert iv["iv_mid"].to_numpy() == pytest.approx(synthetic_surface(maturity).vol(iv["k"], maturity), abs=2e-3)


@pytest.mark.parametrize("maturity", [0.04, 0.25, 1.0])
def test_svi_fit_recovers_exact_smile(maturity):
    truth = synthetic_surface(maturity)
    k = np.linspace(-0.4 * math.sqrt(maturity) - 0.05, 0.2 * math.sqrt(maturity) + 0.03, 25)
    fitted, stats = fit_svi(k, truth.vol(k, maturity), maturity)
    assert stats["vol_rmse"] < 1e-5
    assert fitted.vol(k, maturity) == pytest.approx(truth.vol(k, maturity), abs=5e-5)


def test_svi_fit_needs_enough_quotes():
    with pytest.raises(ValueError):
        fit_svi([0.0, 0.1, 0.2], [0.2, 0.2, 0.2], 0.5)


def test_vol_half_spread_has_a_floor():
    import pandas as pd
    iv = pd.DataFrame({"iv_bid": [math.nan, 0.199999], "iv_mid": [0.2, 0.2], "iv_ask": [0.21, 0.200001]})
    assert vol_half_spread(iv).tolist() == pytest.approx([0.01, 0.001])


def test_pipeline_recovers_synthetic_surface(result):
    summary = result["summary"]
    assert summary["expiries"] == 6 and not result["skipped"]
    assert summary["inside_bid_ask"]["svi"] > 0.97
    assert summary["inside_bid_ask"]["flat_atm_per_expiry"] < 0.2
    assert summary["calendar"]["violations"] == [] and summary["butterfly_violations"] == []
    for s in result["slices"]:
        truth = synthetic_surface(s["maturity"])
        k = np.linspace(s["k_min"], s["k_max"], 9)
        assert s["svi"].vol(k, s["maturity"]) == pytest.approx(truth.vol(k, s["maturity"]), abs=2e-3)
        assert s["implied_rate"] == pytest.approx(RATE, abs=5e-3)
        assert s["risk_reversal_25d"] < 0  # equity skew: puts richer than calls
        if s["maturity"] < 0.3:  # a 20% fall is deep in the left tail only for short expiries
            assert s["tails"]["S_T < 0.80 F"]["svi"] > 2 * s["tails"]["S_T < 0.80 F"]["flat_black_scholes"]


def test_flat_black_scholes_misprices_the_wings_in_the_expected_direction(result):
    table = result["table"]
    puts, calls = table[table["k"] < -0.1], table[table["k"] > 0.1]
    assert (puts["flat_error"] < 0).mean() > 0.95  # downside puts look too cheap at ATM vol
    assert (calls["flat_error"] > 0).mean() > 0.95  # upside calls look too expensive


def test_report_from_bundled_fixture(tmp_path):
    out = tmp_path / "report"
    main(["report", "--snapshot", str(FIXTURE), "--output", str(out), "--min-quotes", "8"])
    for name in ("report.html", "results.json", "svi_fits.csv", "smiles.png", "surface.png",
                 "pricing_error.png", "density.png"):
        assert (out / name).stat().st_size > 0
    manifest = json.loads((out / "results.json").read_text())
    assert manifest["summary"]["expiries"] == 3
    assert manifest["snapshot"]["sha256"] == __import__("hashlib").sha256(FIXTURE.read_bytes()).hexdigest()
    assert "Synthetic test chain, not market data" in (out / "report.html").read_text()
    quotes = __import__("pandas").read_csv(out / "quotes.csv")
    assert len(quotes) == manifest["summary"]["quotes"]
    assert (quotes["iv_bid"].fillna(0) <= quotes["iv_mid"] + 1e-12).all() and (quotes["iv_mid"] <= quotes["iv_ask"] + 1e-12).all()


def test_report_requires_a_snapshot(tmp_path):
    with pytest.raises(SystemExit):
        main(["report", "--cache-dir", str(tmp_path)])


def _as_yahoo(raw):
    import pandas as pd
    rows = []
    for o in raw["data"]["options"]:
        _, expiry, kind, strike = parse_occ(o["option"])
        rows.append({"contractSymbol": o["option"], "lastTradeDate": "2026-01-09 20:59:31+00:00", "strike": strike,
                     "lastPrice": o["last_trade_price"], "bid": o["bid"], "ask": o["ask"], "volume": o["volume"],
                     "openInterest": o["open_interest"], "expiry": expiry.isoformat(), "kind": kind})
    return pd.DataFrame(rows)


def test_yahoo_snapshot_uses_the_last_session_close_not_the_download_time(tmp_path):
    raw = synthetic_cboe()
    path = tmp_path / "SPY-yahoo-raw.csv"
    _as_yahoo(raw).to_csv(path, index=False)
    # Downloaded on Sunday: the quotes are Friday's closing quotes.
    path.with_suffix(".json").write_text(json.dumps({"spot": SPOT, "utc_time": "2026-01-11T19:41:51Z"}))
    snap = load_snapshot(path)
    reference = parse_cboe(raw)
    assert snap.asof == reference.asof.replace(minute=0)  # 4:00 p.m. New York on Friday 2026-01-09
    assert snap.metadata["asof_inferred_from_last_trade"]
    assert len(snap.quotes) == len(reference.quotes)
    result = analyze(snap, EUROPEAN)
    assert result["summary"]["inside_bid_ask"]["svi"] > 0.97


def test_fixed_rate_forward_is_robust_to_american_put_premium():
    snap = parse_cboe(synthetic_cboe(american_put_premium=1.0))
    expiry, quotes = sorted(snap.quotes.groupby("expiry"))[3]
    maturity = snap.maturity(expiry)
    true_forward = SPOT * math.exp((RATE - DIVIDEND) * maturity)
    free = implied_forward(quotes, SPOT)
    fixed = implied_forward(quotes, SPOT, maturity=maturity, rate=RATE)
    assert free["discount"] > math.exp(-RATE * maturity) + 0.002  # regression overstates D
    assert abs(fixed["forward"] - true_forward) < 0.02 < abs(free["forward"] - true_forward)


def test_svi_fit_avoids_butterfly_arbitrage_when_data_has_it():
    k = np.linspace(-0.6, 0.6, 30)
    iv = ARBITRAGEABLE.vol(k, 1.0)
    grid = np.linspace(-0.75, 0.75, 301)
    free, _ = fit_svi(k, iv, 1.0, butterfly_penalty=0)
    assert butterfly_check(free, grid)["min_g"] < 0
    constrained, stats = fit_svi(k, iv, 1.0)
    assert butterfly_check(constrained, grid)["min_g"] > -1e-3
    assert stats["vol_rmse"] < 0.02


def test_svi_fit_respects_lee_bound_and_keeps_vertex_near_data():
    # A smile that is a straight line in k tempts an unconstrained fit to push b and m to extremes.
    k = np.linspace(-0.3, 0.05, 30)
    iv = 0.2 - 0.6 * k
    params, _ = fit_svi(k, iv, 0.05)
    assert params.b * (1 + abs(params.rho)) <= 2 + 1e-12
    assert k.min() - 0.05 <= params.m <= k.max() + 0.05
