import json
import math
from pathlib import Path
import re

import numpy as np
import pytest

from quantlab.chains import parse_cboe, synthetic_cboe
from quantlab.surface_dashboard import (build_payload, interpolate_atm_vol, load_report, render, surface_grid,
                                        write_dashboard)
from quantlab.surface_experiment import SurfaceConfig, main, run
from quantlab.volsurface import SVI

FIXTURE = Path(__file__).parent / "fixtures" / "spy_chain_synthetic.json"
COMMITTED = Path(__file__).parent.parent / "reports" / "vol_surface"
EUROPEAN = SurfaceConfig(rate=None, min_quotes=8)


@pytest.fixture(scope="module")
def report_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("surface")
    run(parse_cboe(synthetic_cboe()), out, EUROPEAN, plotlyjs="cdn")
    return out


@pytest.fixture(scope="module")
def payload(report_dir):
    return build_payload(*load_report(report_dir))


def embedded_payload(page):
    match = re.search(r'<script id="payload" type="application/json">(.*?)</script>', page, re.S)
    assert match, "payload script tag missing"
    return json.loads(match.group(1))


def test_report_writes_dashboard_with_market_quotes(report_dir, payload):
    page = (report_dir / "dashboard.html").read_text()
    assert embedded_payload(page) == json.loads(json.dumps(payload))
    assert payload["has_market"] and payload["synthetic"]
    results = json.loads((report_dir / "results.json").read_text())
    assert len(payload["slices"]) == results["summary"]["expiries"]
    assert sum(len(s["market"]["strike"]) for s in payload["slices"]) == results["summary"]["quotes"]


def test_slices_sorted_and_smiles_match_svi(payload, report_dir):
    results = json.loads((report_dir / "results.json").read_text())
    days = [s["days"] for s in payload["slices"]]
    assert days == sorted(days)
    for view, raw in zip(payload["slices"], sorted(results["slices"], key=lambda s: s["maturity"])):
        svi = SVI(**raw["svi"])
        k = np.array(view["smile"]["k"])
        assert np.allclose(view["smile"]["vol"], svi.vol(k, raw["maturity"]), atol=2e-6)
        assert np.allclose(view["smile"]["strike"], raw["forward"] * np.exp(k), atol=2e-3)
        # The smile covers the quoted range with a margin on both sides.
        assert k.min() < raw["k_min"] and k.max() > raw["k_max"]
        market = view["market"]
        assert all(b is None or b <= m + 1e-9 for b, m in zip(market["bid"], market["mid"]))
        assert all(m <= a + 1e-9 for m, a in zip(market["mid"], market["ask"]))


def test_densities_are_probabilities_with_the_forward_as_mean(payload):
    for view in payload["slices"]:
        price = np.array(view["density"]["price"])
        for key in ("svi", "lognormal"):
            pdf = np.array(view["density"][key])
            assert (pdf >= -1e-12).all()
            mass = np.trapezoid(pdf, price)
            assert mass == pytest.approx(1, abs=0.02), (view["expiry"], key, mass)
            mean = np.trapezoid(pdf * price, price) / mass
            assert mean == pytest.approx(view["forward"], rel=0.01)


def test_surface_window_follows_the_calibration_filter(payload):
    surface, config = payload["surface"], payload["config"]
    m = np.array(surface["moneyness"])
    assert len(surface["full"]) == len(payload["slices"]) and all(len(r) == len(m) for r in surface["full"])
    for view, xs, vols in zip(payload["slices"], surface["window"]["moneyness"], surface["window"]["vol"]):
        k = np.log(xs)
        z = k / (view["atm_vol"] * math.sqrt(view["maturity"]))
        assert np.all(np.diff(k) > 0) and len(k) == len(m)
        assert z.min() >= config["min_z"] - 1e-3 and z.max() <= config["max_z"] + 1e-3
        assert k.min() >= np.log(m[0]) - 1e-6 and k.max() <= np.log(m[-1]) + 1e-6
        svi = SVI(**view["svi_params"])
        assert np.allclose(vols, svi.vol(k, view["maturity"]), atol=1e-4)


def test_surface_window_stops_at_the_highest_quoted_strike():
    s = {"svi": {"a": 0.01, "b": 0.1, "rho": -0.5, "m": 0.0, "sigma": 0.1}, "maturity": 1.0, "atm_vol": 0.2,
         "days": 365.0, "expiry": "2027-12-17", "k_max": 0.05}
    grid = surface_grid([s], moneyness=np.linspace(0.7, 1.15, 11))
    assert max(grid["window"]["moneyness"][0]) == pytest.approx(math.exp(0.05), abs=1e-4)
    assert min(grid["window"]["moneyness"][0]) == pytest.approx(0.7, abs=1e-4)  # -4 sd = -0.8 is clipped to the grid


def test_atm_vol_interpolates_in_total_variance():
    slices = [{"maturity": 0.1, "atm_vol": 0.30}, {"maturity": 0.3, "atm_vol": 0.20}]
    assert interpolate_atm_vol(slices, 0.1 * 365) == pytest.approx(0.30)
    assert interpolate_atm_vol(slices, 0.3 * 365) == pytest.approx(0.20)
    w = 0.5 * (0.30**2 * 0.1 + 0.20**2 * 0.3)  # halfway in time is halfway in total variance
    assert interpolate_atm_vol(slices, 0.2 * 365) == pytest.approx(math.sqrt(w / 0.2))
    assert interpolate_atm_vol(slices, 5) == 0.30 and interpolate_atm_vol(slices, 400) == 0.20


def test_headline_numbers_match_results(payload, report_dir):
    summary = json.loads((report_dir / "results.json").read_text())["summary"]
    s = payload["summary"]
    assert s["svi_inside"] == pytest.approx(summary["inside_bid_ask"]["svi"], abs=1e-6)
    assert s["flat_inside"] == pytest.approx(summary["inside_bid_ask"]["flat_atm_per_expiry"], abs=1e-6)
    assert s["skew_alpha"] == pytest.approx(summary["atm_skew_power_law"]["alpha"], abs=1e-6)
    assert s["headline"] == summary["headline_expiry"]


def test_render_is_safe_json_and_supports_both_plotly_modes(payload):
    hostile = json.loads(json.dumps(payload))
    hostile["skipped"] = [{"expiry": "2027-01-01", "reason": "</script><script>alert(1)</script>"}]
    page = render(hostile, plotlyjs="cdn")
    assert page.count("</script>") == page.count("<script")  # the reason cannot close the payload tag
    assert embedded_payload(page)["skipped"][0]["reason"].startswith("</script>")
    assert 'src="https://cdn.plot.ly/plotly-' in page and len(page) < 1_000_000
    assert "NaN" not in re.search(r'type="application/json">(.*?)</script>', page, re.S).group(1)
    inline = render(payload, plotlyjs="inline")
    assert "cdn.plot.ly/plotly-" not in inline and len(inline) > 1_000_000
    with pytest.raises(ValueError):
        render(payload, plotlyjs="svg")


def test_dashboard_without_quotes_csv(report_dir, tmp_path):
    (tmp_path / "results.json").write_text((report_dir / "results.json").read_text())
    path = write_dashboard(tmp_path, plotlyjs="cdn")
    data = embedded_payload(path.read_text())
    assert path == tmp_path / "dashboard.html"
    assert not data["has_market"] and all(s["market"] is None for s in data["slices"])


def test_cli_dashboard_and_missing_report(report_dir, tmp_path, capsys):
    out = tmp_path / "nested" / "dash.html"
    main(["dashboard", "--report", str(report_dir), "--output", str(out), "--plotlyjs", "cdn"])
    assert out.exists() and "Dashboard:" in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:
        main(["dashboard", "--report", str(tmp_path / "missing")])
    assert error.value.code == 1


def test_report_can_skip_the_dashboard(tmp_path):
    main(["report", "--snapshot", str(FIXTURE), "--output", str(tmp_path), "--min-quotes", "8", "--plotlyjs", "none"])
    assert (tmp_path / "results.json").exists() and not (tmp_path / "dashboard.html").exists()


@pytest.mark.skipif(not (COMMITTED / "results.json").exists(), reason="no committed SPY report")
def test_committed_spy_report_builds():
    data = build_payload(*load_report(COMMITTED))
    assert data["snapshot"]["underlying"] == "SPY" and not data["synthetic"]
    assert 0.05 < data["summary"]["atm_30d"] < 1.0
    # Equity skew: every expiry prices 25-delta puts above 25-delta calls.
    assert all(s["rr_25d"] < 0 for s in data["slices"])
