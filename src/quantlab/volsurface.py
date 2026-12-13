"""Implied volatility surface: forwards from put-call parity, implied vols, SVI fits, no-arbitrage
diagnostics, and smile-consistent prices and probabilities.

Conventions: for an expiry with time ``T`` (years), ``F`` is the forward and ``D`` the discount
factor, both implied from put-call parity, so no assumption about interest rates or dividends is
needed. Log-moneyness is ``k = ln(K / F)`` and total implied variance is ``w(k) = sigma_imp(k)^2 T``.
Black (1976) prices on the forward are computed with the existing Black-Scholes code by setting
spot = F and dividend yield = rate = -ln(D) / T, which makes the forward equal to F.

SVI ("stochastic volatility inspired", Gatheral 2004) raw parameterization of one smile:

    w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))

Five parameters: level ``a``, wing slope ``b``, skew/rotation ``rho``, shift ``m`` and ATM
curvature ``sigma``. It is linear in both wings, consistent with Roger Lee's moment formula.
"""
from dataclasses import asdict, dataclass
import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares
from scipy.special import ndtr

from .options import bs_price, implied_vol

MIN_HALF_SPREAD_VOL = 0.001  # floor on the vol-space weight, 0.1 vol points


@dataclass(frozen=True)
class SVI:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def w(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.sigma**2))

    def dw(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.b * (self.rho + x / np.sqrt(x * x + self.sigma**2))

    def d2w(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.b * self.sigma**2 / (x * x + self.sigma**2) ** 1.5

    def vol(self, k, maturity):
        return np.sqrt(np.maximum(self.w(k), 0.0) / maturity)

    @property
    def min_variance(self):
        """Smallest total variance on the curve; it must be nonnegative."""
        return self.a + self.b * self.sigma * math.sqrt(1 - self.rho**2)

    def g(self, k):
        """Gatheral's butterfly-arbitrage function. The implied risk-neutral density is
        nonnegative exactly where g(k) >= 0."""
        w, dw, d2w = self.w(k), self.dw(k), self.d2w(k)
        k = np.asarray(k, dtype=float)
        return (1 - k * dw / (2 * w)) ** 2 - dw**2 / 4 * (1 / w + 0.25) + d2w / 2

    def density(self, k):
        """Risk-neutral density of k = ln(S_T / F) implied by the smile (Breeden-Litzenberger
        in closed form): p(k) = g(k) / sqrt(2 pi w) * exp(-d2^2 / 2)."""
        w = self.w(k)
        d2 = -np.asarray(k, dtype=float) / np.sqrt(w) - np.sqrt(w) / 2
        return self.g(k) / np.sqrt(2 * math.pi * w) * np.exp(-0.5 * d2**2)

    def prob_below(self, k):
        """Risk-neutral P(S_T < F e^k): the undiscounted digital put, -dPut/dK / D, which equals
        N(-d2) plus a skew term n(d2) w'(k) / (2 sqrt(w))."""
        w, dw = self.w(k), self.dw(k)
        d2 = -np.asarray(k, dtype=float) / np.sqrt(w) - np.sqrt(w) / 2
        return ndtr(-d2) + np.exp(-0.5 * d2**2) / math.sqrt(2 * math.pi) * dw / (2 * np.sqrt(w))

    def as_dict(self):
        return asdict(self)


def black_price(forward, discount, strike, maturity, sigma, kind):
    rate = -math.log(discount) / maturity
    return bs_price(forward, strike, maturity, rate, sigma, dividend=rate, kind=kind)


def black_implied_vol(price, forward, discount, strike, maturity, kind):
    rate = -math.log(discount) / maturity
    return implied_vol(price, forward, strike, maturity, rate, dividend=rate, kind=kind)


def lognormal_prob_below(k, total_variance):
    """P(S_T < F e^k) for a lognormal forward with flat total variance (Black-Scholes)."""
    return ndtr(np.asarray(k, dtype=float) / math.sqrt(total_variance) + math.sqrt(total_variance) / 2)


def two_sided(quotes):
    q = quotes
    return q[(q["bid"] > 0) & (q["ask"] >= q["bid"]) & np.isfinite(q["bid"]) & np.isfinite(q["ask"])]


def implied_forward(quotes, spot, band=0.05, min_pairs=3, maturity=None, rate=None, nearest=6):
    """Forward F and discount factor D from put-call parity, C - P = D (F - K).

    With ``rate`` (and ``maturity``) given, D = exp(-rate T) is fixed and F is the median of
    K + (C - P) / D over the ``nearest`` strikes at or below spot. That is the right mode for
    American options such as SPY: an in-the-money American put carries an early-exercise premium
    that makes C - P fall too fast in K, so a free regression overstates D (implied rates far below
    zero). At strikes below spot the put is out of the money and the bias is small.

    Without ``rate``, regress C - P on K near the money: slope = -D, intercept = D F (exact for
    European options, used for SPX and the synthetic test chain).
    """
    q = two_sided(quotes).assign(mid=lambda x: (x["bid"] + x["ask"]) / 2)
    calls = q[q["kind"] == "call"].set_index("strike")["mid"]
    puts = q[q["kind"] == "put"].set_index("strike")["mid"]
    pairs = pd.concat({"call": calls, "put": puts}, axis=1, join="inner").sort_index()
    if len(pairs) < min_pairs:
        raise ValueError("Too few strikes with two-sided call and put quotes to infer the forward")
    if rate is not None:
        discount = math.exp(-rate * maturity)
        below = pairs[pairs.index <= spot]
        below = below if len(below) >= min_pairs else pairs
        order = np.argsort(np.abs(below.index.to_numpy(dtype=float) - spot))[:nearest]
        near = below.iloc[np.sort(order)]
        estimates = near.index.to_numpy(dtype=float) + (near["call"] - near["put"]).to_numpy() / discount
        forward = float(np.median(estimates))
        return {"forward": forward, "discount": discount, "pairs_used": int(len(near)),
                "parity_residual_std": float(np.std(estimates - forward)), "method": "fixed rate"}
    near = pairs[np.abs(pairs.index.to_numpy(dtype=float) / spot - 1) <= band]
    if len(near) < min_pairs:
        order = np.argsort(np.abs(pairs.index.to_numpy() / spot - 1))
        near = pairs.iloc[np.sort(order[: max(min_pairs, 8)])]
    strikes = near.index.to_numpy(dtype=float)
    diff = (near["call"] - near["put"]).to_numpy()
    slope, intercept = np.polyfit(strikes, diff, 1)
    # One refit without outliers: a single stale quote would otherwise shift F and put a kink
    # in every smile where the put side meets the call side.
    resid = diff - (intercept + slope * strikes)
    scale = 1.4826 * np.median(np.abs(resid - np.median(resid)))
    keep = np.abs(resid) <= max(4 * scale, 0.01)
    if keep.sum() >= min_pairs and not keep.all():
        strikes, diff = strikes[keep], diff[keep]
        slope, intercept = np.polyfit(strikes, diff, 1)
    discount = -slope
    if not 0.5 < discount <= 1.05:
        raise ValueError(f"Implied discount factor {discount:.4f} is implausible")
    forward = intercept / discount
    residual = diff - (intercept + slope * strikes)
    return {"forward": float(forward), "discount": float(discount), "pairs_used": int(len(strikes)),
            "parity_residual_std": float(residual.std(ddof=0)), "method": "parity regression"}


def slice_implied_vols(quotes, forward, discount, maturity):
    """Out-of-the-money quotes (puts below the forward, calls at or above) with bid, mid and ask
    implied vols. OTM options carry little early-exercise premium and are the liquid side."""
    q = two_sided(quotes)
    q = q[((q["kind"] == "put") & (q["strike"] < forward)) | ((q["kind"] == "call") & (q["strike"] >= forward))]
    rows = []
    for row in q.itertuples(index=False):
        mid = 0.5 * (row.bid + row.ask)

        def iv(price):
            try:
                return black_implied_vol(price, forward, discount, row.strike, maturity, row.kind)
            except (ValueError, RuntimeError):
                return math.nan

        iv_mid = iv(mid)
        if not math.isfinite(iv_mid):
            continue
        rows.append({"strike": float(row.strike), "kind": row.kind, "bid": float(row.bid),
                     "ask": float(row.ask), "mid": mid, "k": math.log(row.strike / forward),
                     "iv_bid": iv(row.bid), "iv_mid": iv_mid, "iv_ask": iv(row.ask)})
    out = pd.DataFrame(rows, columns=["strike", "kind", "bid", "ask", "mid", "k", "iv_bid", "iv_mid", "iv_ask"])
    return out.sort_values("strike", ignore_index=True)


def vol_half_spread(iv):
    """Half the bid-ask spread in vol units; where the bid has no implied vol, use ask - mid."""
    upper = iv["iv_ask"] - iv["iv_mid"]
    lower = iv["iv_mid"] - iv["iv_bid"]
    half = np.where(np.isfinite(lower) & np.isfinite(upper), (upper + lower) / 2, upper)
    half = np.where(np.isfinite(half), half, MIN_HALF_SPREAD_VOL)
    return np.maximum(half, MIN_HALF_SPREAD_VOL)


def fit_svi(k, iv, maturity, weights=None, butterfly_penalty=100.0):
    """Weighted least squares of SVI implied vols against market implied vols.

    Residuals are in vol space divided by ``weights`` (half the bid-ask spread in vol), so the fit
    tries hardest where quotes are tight and a residual of 1 means "at the bid or the ask".
    The parameterization uses the curve's minimum variance v >= 0 instead of ``a`` so that total
    variance can never go negative, and the wing slope is parameterized so that b (1 + |rho|) <= 2,
    Lee's moment bound, always holds. Butterfly
    arbitrage is discouraged by penalty residuals ``butterfly_penalty * max(0, -g(k))`` on a grid
    a little wider than the quotes (unconstrained SVI fits often produce negative densities).
    A soft-L1 loss (quadratic within about two half-spreads, linear
    beyond) keeps a few stale quotes from bending the whole smile. Several starting points guard
    against local minima.
    """
    k, iv = np.asarray(k, float), np.asarray(iv, float)
    weights = np.ones_like(k) if weights is None else np.asarray(weights, float)
    if len(k) < 5:
        raise ValueError("SVI needs at least five quotes")
    w_mkt = iv**2 * maturity
    span = max(k.max() - k.min(), 0.05)

    def unpack(x):
        # u in (0, 1] scales the wing slope to Lee's bound: b (1 + |rho|) = 2 u <= 2.
        v, u, rho, m, sigma = x
        b = 2 * u / (1 + abs(rho))
        return SVI(v - b * sigma * math.sqrt(1 - rho**2), b, rho, m, sigma)

    k_check = np.linspace(k.min() - 0.25 * span, k.max() + 0.25 * span, 41)

    def residual(x, penalty=0.0):
        params = unpack(x)
        fit = (params.vol(k, maturity) - iv) / weights
        if not penalty:
            return fit
        with np.errstate(divide="ignore", invalid="ignore"):
            g = np.nan_to_num(params.g(k_check), nan=-1.0)
        return np.concatenate([fit, penalty * np.maximum(0.0, -g)])

    # The vertex m stays inside the quoted range (slightly widened): otherwise a fit can treat one
    # wing as a straight line and park the vertex far outside the data with an extreme b and rho.
    lower = [1e-8, 1e-6, -0.999, k.min() - 0.1 * span, 1e-4]
    upper = [max(w_mkt.max(), 1e-6) * 2, 1.0, 0.999, k.max() + 0.1 * span, 2 * span + 1.0]
    options = dict(bounds=(lower, upper), x_scale="jac", max_nfev=4000, loss="soft_l1", f_scale=2.0)
    best = None
    for rho0 in (-0.9, -0.5, 0.0):
        for sigma0 in (0.02, 0.1, 0.3):
            for m0 in (0.0, 0.5 * (k.min() + k.max())):
                x0 = np.clip([0.8 * w_mkt.min(), 0.05 * (1 + abs(rho0)), rho0, m0, sigma0], lower, upper)
                x0[0] = min(max(x0[0], 2e-8), upper[0] * 0.99)
                fit = least_squares(residual, x0, **options)
                if best is None or fit.cost < best.cost:
                    best = fit
    if butterfly_penalty and unpack(best.x).g(k_check).min() < 0:
        # Second stage, only when needed: restart from the unconstrained optimum with the penalty.
        best = least_squares(residual, best.x, kwargs={"penalty": butterfly_penalty}, **options)
    params = unpack(best.x)
    scaled = (params.vol(k, maturity) - iv) / weights
    return params, {"weighted_rmse": float(np.sqrt(np.mean(scaled**2))),
                    "vol_rmse": float(np.sqrt(np.mean((params.vol(k, maturity) - iv) ** 2)))}


def strike_for_delta(params, maturity, call_delta):
    """Log-moneyness whose undiscounted forward call delta N(d1) equals ``call_delta`` on the smile
    (0.25 = 25-delta call, 0.75 = 25-delta put). Solved because the vol itself depends on k."""
    def error(k):
        w = float(params.w(k))
        return ndtr(-k / math.sqrt(w) + math.sqrt(w) / 2) - call_delta
    lo, hi = -3.0, 3.0
    if error(lo) * error(hi) > 0:
        return math.nan  # the smile's wing is too steep for that delta to exist in [-3, 3]
    return brentq(error, lo, hi)


def butterfly_check(params, k_grid):
    g = params.g(k_grid)
    return {"min_g": float(g.min()), "k_at_min_g": float(k_grid[int(np.argmin(g))]),
            "violation_fraction": float(np.mean(g < 0))}


def calendar_check(slices, k_grid, tolerance=1e-6):
    """Total variance must be nondecreasing in maturity at every log-moneyness (conditional on
    roughly proportional dividends); otherwise a calendar spread has negative cost. Checked on
    ``k_grid`` within the log-moneyness range quoted in both expiries."""
    ordered = sorted(slices, key=lambda s: s["maturity"])
    violations = []
    for early, late in zip(ordered, ordered[1:]):
        # Compare only where both expiries have quotes; beyond that SVI is extrapolating.
        lo = max(early.get("k_min", -np.inf), late.get("k_min", -np.inf))
        hi = min(early.get("k_max", np.inf), late.get("k_max", np.inf))
        k = k_grid[(k_grid >= lo) & (k_grid <= hi)]
        if not len(k):
            continue
        gap = late["svi"].w(k) - early["svi"].w(k)
        if gap.min() < -tolerance:
            violations.append({"early": early["expiry"], "late": late["expiry"],
                               "worst_total_variance_gap": float(gap.min()),
                               "k_range": [float(k[gap < -tolerance].min()), float(k[gap < -tolerance].max())]})
    return {"pairs_checked": max(len(ordered) - 1, 0), "violations": violations}


def power_law_fit(maturity, values):
    """Least squares fit of log|values| = c + alpha log T. Returns alpha and the constant."""
    x, y = np.log(np.asarray(maturity, float)), np.log(np.abs(np.asarray(values, float)))
    alpha, c = np.polyfit(x, y, 1)
    return {"alpha": float(alpha), "coefficient": float(math.exp(c))}
