import json
import pandas as pd
import pytest
import yfinance as yf
from quantlab.data import load_prices
from quantlab.experiment import Config, run


def sample():
    index = pd.bdate_range('2019-01-01', '2020-01-10')
    return pd.DataFrame({'Open': 100 + pd.Series(range(len(index)), index=index) / 10,
                         'Close': 101 + pd.Series(range(len(index)), index=index) / 10}, index=index)


def test_cache_replay_integrity_and_refresh(tmp_path, monkeypatch):
    calls = []
    def download(*args, **kwargs):
        calls.append(kwargs)
        return sample()
    monkeypatch.setattr(yf, 'download', download)
    first, metadata = load_prices('2019-01-01', '2020-01-11', tmp_path)
    second, repeated = load_prices('2019-01-01', '2020-01-11', tmp_path)
    pd.testing.assert_frame_equal(first, second)
    assert metadata == repeated
    assert len(calls) == 1
    assert calls[0]['auto_adjust'] is True
    path = next(tmp_path.glob('*.csv'))
    path.write_text(path.read_text() + '\n')
    with pytest.raises(ValueError, match='checksum'):
        load_prices('2019-01-01', '2020-01-11', tmp_path)
    load_prices('2019-01-01', '2020-01-11', tmp_path, refresh=True)
    assert len(calls) == 2


def test_complete_report_and_equal_comparison_window(tmp_path, monkeypatch):
    def download(*args, **kwargs):
        frame = sample()
        return frame.loc[(frame.index >= kwargs['start']) & (frame.index < kwargs['end'])]
    monkeypatch.setattr(yf, 'download', download)
    config = Config(start='2020-01-01', end='2020-01-11')
    result = run(config, tmp_path / 'cache', tmp_path / 'report')
    sma = pd.read_csv(tmp_path / 'report/sma_ledger.csv')
    hold = pd.read_csv(tmp_path / 'report/buy_hold_ledger.csv')
    assert sma.Date.tolist() == hold.Date.tolist()
    assert len(sma) == result['sessions'] == 8
    assert (tmp_path / 'report/research.png').stat().st_size > 1000
    assert 'DESCRIPTIVE BASELINE' in (tmp_path / 'report/report.html').read_text()
    assert json.loads((tmp_path / 'report/results.json').read_text()) == result
    replay = run(config, tmp_path / 'cache', tmp_path / 'report')
    assert result == replay


def test_insufficient_warmup_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(yf, 'download', lambda *a, **kw: sample().iloc[-10:])
    with pytest.raises(ValueError, match='history'):
        run(Config(start='2020-01-01', end='2020-01-11'), tmp_path / 'cache', tmp_path / 'report')
