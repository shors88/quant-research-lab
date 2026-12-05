import json

import numpy as np
import pandas as pd
import pytest
import yfinance as yf

from quantlab.ml import (FEATURES, build_features, classification_report, forward_returns,
                         leaky_in_sample, walk_forward)
from quantlab.ml_experiment import MLConfig, run


def random_walk(sessions=900, seed=0, start="2010-01-01"):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range(start, periods=sessions)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, sessions)))
    opens = close * np.exp(rng.normal(0, 0.002, sessions))
    return pd.DataFrame({"Open": opens, "Close": close}, index=index)


def trending_regimes(sessions=1500, seed=0):
    """Drift sign persists for 120 sessions at a time, so momentum genuinely predicts."""
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.choice([-0.004, 0.004], sessions // 120 + 1), 120)[:sessions]
    close = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.006, sessions)))
    index = pd.bdate_range("2000-01-03", periods=sessions)
    return pd.DataFrame({"Open": close, "Close": close}, index=index)


def perturb_after(frame, position):
    changed = frame.copy()
    changed.iloc[position + 1:] *= np.linspace(0.3, 3.0, len(frame) - position - 1)[:, None]
    return changed


def test_features_use_only_past_and_current_closes():
    frame = random_walk(400)
    features = build_features(frame)
    assert list(features.columns) == FEATURES
    assert features.iloc[:252].isna().any(axis=1).all()  # 12-month warm-up
    assert features.iloc[252:].notna().all().all()
    changed = perturb_after(frame, 300)
    pd.testing.assert_frame_equal(features.iloc[:301], build_features(changed).iloc[:301])


def test_forward_return_starts_at_next_open():
    index = pd.bdate_range("2020-01-01", periods=5)
    frame = pd.DataFrame({"Open": [10, 20, 30, 40, 50], "Close": [1, 1, 1, 1, 1]}, index=index)
    forward = forward_returns(frame, 2)
    # Decided at session 0's close: buy at open 1 (20), measure at open 3 (40).
    assert forward.iloc[:2].tolist() == pytest.approx([1.0, 2 / 3])
    assert forward.iloc[2:].isna().all()


def test_walk_forward_predictions_ignore_future_prices():
    frame = random_walk(900)
    cut = 700
    original = walk_forward(frame, horizon=5, step=10, min_train=100)
    changed = walk_forward(perturb_after(frame, cut), horizon=5, step=10, min_train=100)
    known = frame.index[:cut + 1]
    pd.testing.assert_series_equal(original.probabilities.reindex(known),
                                   changed.probabilities.reindex(known))
    # Positions held through the next open depend only on information through ``cut``.
    pd.testing.assert_series_equal(original.targets.iloc[:cut + 2], changed.targets.iloc[:cut + 2])
    assert not original.probabilities.equals(changed.probabilities)


def test_training_purges_labels_not_yet_realized():
    frame = random_walk(700)
    horizon, step = 5, 10
    result = walk_forward(frame, horizon=horizon, step=step, min_train=100)
    usable = build_features(frame).notna().all(axis=1) & forward_returns(frame, horizon).notna()
    positions = np.arange(len(frame))
    for date, rows in result.refits:
        t = frame.index.get_loc(date)
        assert rows == int((usable.to_numpy() & (positions + 1 + horizon <= t)).sum())
    first = frame.index.get_loc(result.refits[0][0])
    gaps = np.diff([frame.index.get_loc(date) for date, _ in result.refits])
    assert (gaps == step).all()
    assert result.targets.iloc[:first + 1].isna().all()  # nothing before the first refit trades


def test_positions_change_only_after_refits_and_are_lagged():
    frame = random_walk(900)
    result = walk_forward(frame, horizon=5, step=10, min_train=100)
    refit_positions = [frame.index.get_loc(date) for date, _ in result.refits]
    changes = np.flatnonzero(result.targets.diff().fillna(0).to_numpy() != 0)
    assert set(changes) <= {p + 1 for p in refit_positions}
    for position in refit_positions[:-1]:
        expected = float(result.probabilities.loc[frame.index[position]] >= 0.5)
        assert result.targets.iloc[position + 1] == expected


def test_walk_forward_is_deterministic_and_learns_planted_momentum():
    frame = trending_regimes()
    first = walk_forward(frame, horizon=10, step=20, min_train=300)
    second = walk_forward(frame, horizon=10, step=20, min_train=300)
    pd.testing.assert_series_equal(first.probabilities, second.probabilities)
    skill = classification_report(first.probabilities, first.forward)
    assert skill["auc"] > 0.65


def test_leaky_diagnostic_overstates_skill_on_pure_noise():
    frame = random_walk(1500, seed=3)
    index = frame.index[300:]
    honest = walk_forward(frame, horizon=10, step=20, min_train=200)
    _, in_sample = leaky_in_sample(frame, index, horizon=10, step=20)
    oos = classification_report(honest.probabilities.reindex(index).dropna(), honest.forward)
    assert in_sample["auc"] > oos["auc"] + 0.1


@pytest.mark.parametrize("kwargs", [{"step": 0}, {"min_train": 10}, {"threshold": 1.0},
                                    {"kind": "forest"}, {"horizon": 0}])
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        walk_forward(random_walk(400), **kwargs)


def test_ml_report_is_complete_and_replayable(tmp_path, monkeypatch):
    frame = random_walk(900, start="2005-01-03")

    def download(*args, **kwargs):
        return frame.loc[(frame.index >= kwargs["start"]) & (frame.index < kwargs["end"])]
    monkeypatch.setattr(yf, "download", download)
    config = MLConfig(start="2007-06-01", end="2008-06-01", history_start="2005-01-01",
                      horizon=5, step=10, min_train=100, sma_window=50, importance_repeats=2)
    result = run(config, tmp_path / "cache", tmp_path / "report")
    report = tmp_path / "report"
    ledgers = [pd.read_csv(report / f"{name}_ledger.csv") for name in ("ml", "sma", "buy_and_hold")]
    assert all(ledger.Date.tolist() == ledgers[0].Date.tolist() for ledger in ledgers)
    assert len(ledgers[0]) == result["sessions"]
    assert set(result["metrics"]) == {"ML", "SMA", "Buy and hold"}
    assert set(result["feature_importance_auc_drop"]) == set(FEATURES)
    assert (report / "research.png").stat().st_size > 1000
    assert (report / "importance.png").stat().st_size > 1000
    page = (report / "report.html").read_text()
    assert "Walk-forward ML signal" in page and '<script id="data" type="application/json">' in page
    assert json.loads((report / "results.json").read_text()) == result
    assert run(config, tmp_path / "cache", tmp_path / "report") == result


def test_ml_run_requires_enough_history(tmp_path, monkeypatch):
    frame = random_walk(900, start="2005-01-03")
    monkeypatch.setattr(yf, "download", lambda *a, **kw: frame.loc[
        (frame.index >= kw["start"]) & (frame.index < kw["end"])])
    config = MLConfig(start="2005-06-01", end="2008-06-01", history_start="2005-01-01",
                      horizon=5, step=10, min_train=100)
    with pytest.raises(ValueError, match="history"):
        run(config, tmp_path / "cache", tmp_path / "report")


def test_render_only_rebuilds_report_from_saved_artifacts(tmp_path, monkeypatch):
    from quantlab.report_ml import render
    frame = random_walk(900, start="2005-01-03")
    monkeypatch.setattr(yf, "download", lambda *a, **kw: frame.loc[
        (frame.index >= kw["start"]) & (frame.index < kw["end"])])
    config = MLConfig(start="2007-06-01", end="2008-06-01", history_start="2005-01-01",
                      horizon=5, step=10, min_train=100, sma_window=50, importance_repeats=1)
    run(config, tmp_path / "cache", tmp_path / "report")
    page = tmp_path / "report/report.html"
    first = page.read_text()
    page.unlink()
    monkeypatch.setattr(yf, "download", lambda *a, **kw: pytest.fail("render must not download"))
    render(tmp_path / "report")
    assert page.read_text() == first
    payload = first.split('<script id="data" type="application/json">')[1].split("</script>")[0]
    data = json.loads(payload)
    assert [s["key"] for s in data["series"]] == ["ML", "SMA", "Buy and hold"]
    assert len(data["dates"]) == len(data["series"][0]["equity"]) == len(data["invested"])
