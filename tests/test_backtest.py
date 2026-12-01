import numpy as np
import pandas as pd
import pytest
from quantlab.backtest import metrics, moving_average_targets, simulate
from quantlab.data import validate


def prices(opens, closes):
    return pd.DataFrame({"Open": opens, "Close": closes}, index=pd.bdate_range("2020-01-01", periods=len(opens)))


def test_signal_is_available_only_next_session_and_requires_warmup():
    frame = prices([10]*5, [10, 10, 12, 8, 20])
    targets, _ = moving_average_targets(frame, 3)
    assert targets.iloc[:3].isna().all()
    assert targets.iloc[3:].tolist() == [1, 0]
    changed = frame.copy()
    changed.iloc[-1, 1] = 1_000_000
    pd.testing.assert_series_equal(targets, moving_average_targets(changed, 3)[0])


def test_next_open_entry_does_not_capture_prior_overnight_jump():
    frame = prices([10, 20], [10, 22])
    ledger = simulate(frame, pd.Series([0, 1], index=frame.index), 100, 0)
    assert ledger.equity.tolist() == pytest.approx([100, 110])
    assert ledger.units.iloc[-1] == 5


def test_exit_receives_overnight_return_but_not_subsequent_intraday_return():
    frame = prices([10, 15], [12, 30])
    ledger = simulate(frame, pd.Series([1, 0], index=frame.index), 100, 0)
    assert ledger.equity.tolist() == pytest.approx([120, 150])
    assert ledger['return'].tolist() == pytest.approx([.2, .25])


def test_costs_are_self_financed_and_charged_only_on_trades():
    frame = prices([10, 10, 10], [10, 10, 10])
    ledger = simulate(frame, pd.Series([1, 1, 0], index=frame.index), 100, 100)
    units = 100 / 10.1
    assert ledger.units.iloc[0] == pytest.approx(units)
    assert ledger.cost.tolist() == pytest.approx([units * .1, 0, units * .1])
    assert ledger.equity.iloc[-1] == pytest.approx(100 * .99 / 1.01)
    assert (ledger.cash >= 0).all()
    assert ledger.notional.gt(0).sum() == 2
    assert ledger.drawdown.iloc[0] == pytest.approx(1 / 1.01 - 1)


def test_daily_accounting_identity_and_compounded_returns():
    frame = prices([10, 12, 9, 8], [11, 10, 7, 9])
    ledger = simulate(frame, pd.Series([1, 1, 0, 1], index=frame.index), 100, 10)
    assert np.allclose(ledger.equity, ledger.cash + ledger.units * frame.Close)
    # Before and after each opening trade, wealth differs only by its fee.
    assert np.allclose(ledger.opening_equity - ledger.cost, ledger.cash + ledger.units * frame.Open)
    assert np.prod(1 + ledger['return']) == pytest.approx(ledger.equity.iloc[-1] / 100)


def test_buy_hold_and_metrics_hand_calculation():
    frame = prices([10, 11, 9], [11, 9, 12])
    ledger = simulate(frame, pd.Series(1, index=frame.index), 100, 0)
    result = metrics(ledger, 100)
    assert ledger.equity.tolist() == pytest.approx([110, 90, 120])
    assert result['total_return'] == pytest.approx(.2)
    assert result['max_drawdown'] == pytest.approx(90 / 110 - 1)
    assert result['cagr'] == pytest.approx(1.2 ** (252 / 3) - 1)
    assert result['trades'] == 1
    assert result['turnover'] == 1


def test_all_cash_zero_volatility_has_undefined_sharpe():
    frame = prices([10, 20], [20, 30])
    result = metrics(simulate(frame, pd.Series(0, index=frame.index), 100, 0), 100)
    assert result['sharpe_zero_rf'] is None
    assert result['total_return'] == 0


@pytest.mark.parametrize('cost', [-1, 10000, float('nan')])
def test_invalid_costs(cost):
    frame = prices([10], [10])
    with pytest.raises(ValueError):
        simulate(frame, pd.Series(1, index=frame.index), cost_bps=cost)


@pytest.mark.parametrize('bad', [0, -1, float('nan'), float('inf')])
def test_reject_bad_prices(bad):
    with pytest.raises(ValueError):
        validate(prices([10, bad], [10, 11]))


def test_reject_duplicate_or_unsorted_dates_and_missing_targets():
    frame = prices([10, 10], [10, 10])
    with pytest.raises(ValueError):
        validate(frame.iloc[::-1])
    duplicate = frame.copy()
    duplicate.index = [frame.index[0]] * 2
    with pytest.raises(ValueError):
        validate(duplicate)
    with pytest.raises(ValueError):
        simulate(frame, pd.Series([1, np.nan], index=frame.index))
