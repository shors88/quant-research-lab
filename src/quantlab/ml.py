"""Walk-forward machine-learning signal for SPY, built to make lookahead impossible.

Timeline for every decision (indices are trading sessions):

* Features for session t use adjusted closes up to and including t.
* The label for row s asks whether SPY rises over the next ``horizon`` sessions,
  measured open-to-open from s+1 to s+1+horizon, because a decision at the close
  of s can first trade at the open of s+1.
* A model refit at the close of t may only learn from rows whose label is already
  known: s + 1 + horizon <= t. Newer rows are purged from training.
* The model refit at t predicts sessions t .. t+step-1. The strategy rebalances
  only on refit days, so the position decided at t's close is held from t+1 until
  the next refit's decision takes effect.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_DESCRIPTIONS = {
    "mom_1m": "1-month return (21 sessions)",
    "mom_3m": "3-month return (63 sessions)",
    "mom_6m": "6-month return (126 sessions)",
    "mom_12_1": "12-month return skipping the latest month",
    "ret_1w": "1-week return (5 sessions)",
    "vol_1m": "1-month realized volatility, annualized",
    "vol_3m": "3-month realized volatility, annualized",
    "vol_ratio": "1-month / 3-month volatility",
    "dist_sma50": "Distance of close above its 50-session average",
    "dist_sma200": "Distance of close above its 200-session average",
    "drawdown_1y": "Distance below the trailing 1-year high",
}
FEATURES = list(FEATURE_DESCRIPTIONS)


def build_features(prices):
    """Trailing features at each close; row t never reads a price after t."""
    close = prices.Close
    log_returns = np.log(close).diff()
    vol_1m = log_returns.rolling(21, min_periods=21).std() * np.sqrt(252)
    vol_3m = log_returns.rolling(63, min_periods=63).std() * np.sqrt(252)
    frame = pd.DataFrame({
        "mom_1m": close / close.shift(21) - 1,
        "mom_3m": close / close.shift(63) - 1,
        "mom_6m": close / close.shift(126) - 1,
        "mom_12_1": close.shift(21) / close.shift(252) - 1,
        "ret_1w": close / close.shift(5) - 1,
        "vol_1m": vol_1m,
        "vol_3m": vol_3m,
        "vol_ratio": vol_1m / vol_3m,
        "dist_sma50": close / close.rolling(50, min_periods=50).mean() - 1,
        "dist_sma200": close / close.rolling(200, min_periods=200).mean() - 1,
        "drawdown_1y": close / close.rolling(252, min_periods=252).max() - 1,
    }, index=prices.index)
    return frame[FEATURES].replace([np.inf, -np.inf], np.nan)


def forward_returns(prices, horizon=21):
    """Open-to-open return from s+1 to s+1+horizon; NaN where the future is unknown."""
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Horizon must be a positive integer")
    return prices.Open.shift(-(1 + horizon)) / prices.Open.shift(-1) - 1


def make_model(kind="gbm", seed=0):
    if kind == "gbm":
        # Shallow, slow-learning trees: few, noisy monthly labels overfit easily.
        return HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=100,
            l2_regularization=1.0, early_stopping=False, random_state=seed)
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
    raise ValueError("Model must be 'gbm' or 'logistic'")


@dataclass
class WalkForward:
    probabilities: pd.Series  # out-of-sample P(up) for each predicted session
    targets: pd.Series        # 0/1 position to hold at each session's open (lagged)
    fold: pd.Series           # index into ``models`` for each predicted session
    models: list
    refits: list              # (refit date, number of training rows)
    features: pd.DataFrame
    forward: pd.Series


def walk_forward(prices, horizon=21, step=21, min_train=756, kind="gbm", threshold=0.5, seed=0):
    """Expanding-window refits every ``step`` sessions with a purged label gap."""
    if not isinstance(step, int) or step < 1:
        raise ValueError("Step must be a positive integer")
    if not isinstance(min_train, int) or min_train < 50:
        raise ValueError("Minimum training rows must be an integer of at least 50")
    if not 0 < threshold < 1:
        raise ValueError("Threshold must be between 0 and 1")
    make_model(kind, seed)  # validate the model choice before any work
    features = build_features(prices)
    forward = forward_returns(prices, horizon)
    usable = features.notna().all(axis=1).to_numpy()
    labeled = usable & forward.notna().to_numpy()
    X = features.to_numpy()
    y = (forward > 0).astype(int).to_numpy()
    positions = np.arange(len(prices))
    probabilities = pd.Series(np.nan, index=prices.index)
    decisions = pd.Series(np.nan, index=prices.index)
    fold = pd.Series(-1, index=prices.index)
    models, refits = [], []
    t = 0
    while t < len(prices):
        # Only labels fully realized by t's close (last open used <= t) are allowed.
        train = labeled & (positions + 1 + horizon <= t)
        if not usable[t] or train.sum() < min_train:
            t += 1
            continue
        if len(np.unique(y[train])) < 2:
            raise ValueError("Training labels contain one class only; use more history")
        model = make_model(kind, seed).fit(X[train], y[train])
        block = slice(t, min(t + step, len(prices)))
        rows = np.flatnonzero(usable[block]) + t
        probabilities.iloc[rows] = model.predict_proba(X[rows])[:, 1]
        fold.iloc[rows] = len(models)
        decisions.iloc[block] = float(probabilities.iloc[t] >= threshold)  # held all block
        models.append(model)
        refits.append((prices.index[t], int(train.sum())))
        t += step
    # Decided at t's close, first traded at t+1's open.
    return WalkForward(probabilities.dropna(), decisions.shift(1), fold, models, refits, features, forward)


def classification_report(probabilities, forward, threshold=0.5):
    """Out-of-sample skill versus the trivial always-up forecast. Labels overlap daily."""
    frame = pd.DataFrame({"p": probabilities, "r": forward}).dropna()
    if frame.empty:
        raise ValueError("No out-of-sample predictions with realized labels")
    y = (frame.r > 0).astype(int)
    base_rate = float(y.mean())
    return {
        "sessions": int(len(frame)),
        "base_rate_up": base_rate,
        "accuracy": float(accuracy_score(y, frame.p >= threshold)),
        "accuracy_always_up": float(max(base_rate, 1 - base_rate)),
        "auc": float(roc_auc_score(y, frame.p)) if y.nunique() == 2 else None,
        "brier": float(brier_score_loss(y, frame.p)),
        "brier_base_rate": float(base_rate * (1 - base_rate)),
        "mean_probability": float(frame.p.mean()),
    }


def permutation_importance(result, index, repeats=5, seed=0):
    """Drop in out-of-sample AUC when one feature is shuffled; each row keeps its own model."""
    frame = result.features.loc[index]
    y = (result.forward.loc[index] > 0).astype(int).to_numpy()
    folds = result.fold.loc[index].to_numpy()
    if len(np.unique(y)) < 2:
        return {}

    def auc(X):
        predicted = np.empty(len(X))
        for number in np.unique(folds):
            mask = folds == number
            predicted[mask] = result.models[number].predict_proba(X[mask])[:, 1]
        return roc_auc_score(y, predicted)

    X = frame.to_numpy()
    baseline = auc(X)
    rng = np.random.default_rng(seed)
    importance = {}
    for column, name in enumerate(FEATURES):
        drops = []
        for _ in range(repeats):
            shuffled = X.copy()
            shuffled[:, column] = rng.permutation(shuffled[:, column])
            drops.append(baseline - auc(shuffled))
        importance[name] = float(np.mean(drops))
    return dict(sorted(importance.items(), key=lambda item: -item[1]))


def leaky_in_sample(prices, index, horizon=21, step=21, kind="gbm", threshold=0.5, seed=0):
    """Deliberately wrong diagnostic: one model trained on the whole evaluation period.

    It sees every label it later trades on, so its backtest shows how much lookahead
    inflates results. It must never be reported as a strategy.
    """
    features = build_features(prices).loc[index]
    forward = forward_returns(prices, horizon).loc[index]
    train = features.notna().all(axis=1) & forward.notna()
    model = make_model(kind, seed).fit(features[train], (forward[train] > 0).astype(int))
    probabilities = pd.Series(model.predict_proba(features)[:, 1], index=index)
    decisions = pd.Series(np.nan, index=index)
    decisions.iloc[::step] = (probabilities.iloc[::step] >= threshold).astype(float)
    targets = decisions.ffill().shift(1).fillna(0.0)
    in_sample = classification_report(probabilities[train], forward[train], threshold)
    return targets, in_sample
