"""Long/cash simulator in dividend-adjusted price units, with next-open fills."""
import numpy as np
import pandas as pd
from .data import validate


def moving_average_targets(prices, window=200):
    if not isinstance(window, int) or window < 1:
        raise ValueError("Window must be a positive integer")
    average = prices.Close.rolling(window, min_periods=window).mean()
    signal = (prices.Close > average).astype(float).where(average.notna())
    return signal.shift(1), average  # only yesterday's close is known at today's open


def simulate(prices, targets, initial_cash=100_000.0, cost_bps=5.0):
    validate(prices)
    if not np.isfinite(initial_cash) or initial_cash <= 0:
        raise ValueError("Initial cash must be positive and finite")
    if not np.isfinite(cost_bps) or not 0 <= cost_bps < 10_000:
        raise ValueError("Cost must be finite and in [0, 10000) basis points")
    if not targets.index.equals(prices.index) or not targets.isin([0, 1]).all():
        raise ValueError("Targets must align with every price row and be 0 or 1")
    cash, units, rate = float(initial_cash), 0.0, cost_bps / 10_000
    rows = []
    for date, row in prices.iterrows():
        opening_equity = cash + units * row.Open
        target = targets.loc[date]
        traded_units, fee = 0.0, 0.0
        if target == 1 and units == 0:
            # Include the purchase fee in the budget: no accidental leverage.
            traded_units = cash / (row.Open * (1 + rate))
            fee = traded_units * row.Open * rate
            units = traded_units
            cash = 0.0
        elif target == 0 and units > 0:
            traded_units = -units
            fee = units * row.Open * rate
            cash += units * row.Open - fee
            units = 0.0
        rows.append({"Date": date, "target": target, "cash": cash, "units": units,
                     "opening_equity": opening_equity, "traded_units": traded_units,
                     "notional": abs(traded_units) * row.Open, "cost": fee,
                     "equity": cash + units * row.Close})
    ledger = pd.DataFrame(rows).set_index("Date")
    previous = ledger.equity.shift(1).fillna(initial_cash)
    ledger["return"] = ledger.equity / previous - 1
    # Include starting cash in the high-water mark, including first-day costs.
    ledger["drawdown"] = ledger.equity / ledger.equity.cummax().clip(lower=initial_cash) - 1
    return ledger


def metrics(ledger, initial_cash=100_000.0):
    returns = ledger["return"]
    years = len(ledger) / 252
    volatility = returns.std(ddof=1)
    return {
        "total_return": float(ledger.equity.iloc[-1] / initial_cash - 1),
        "cagr": float((ledger.equity.iloc[-1] / initial_cash) ** (1 / years) - 1),
        "annualized_volatility": float(volatility * np.sqrt(252)),
        "sharpe_zero_rf": float(returns.mean() / volatility * np.sqrt(252)) if volatility > 0 else None,
        "max_drawdown": float(ledger.drawdown.min()),
        "exposure": float(ledger.target.mean()),
        "trades": int((ledger.notional > 0).sum()),
        "total_cost": float(ledger.cost.sum()),
        "turnover": float((ledger.notional / ledger.opening_equity).sum()),
        "ending_equity": float(ledger.equity.iloc[-1]),
    }
