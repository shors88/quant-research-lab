"""European option pricing: Black-Scholes closed form, Greeks, implied volatility, and Monte Carlo.

Conventions: continuously compounded risk-free rate ``r`` and dividend yield ``q``, volatility
``sigma`` and maturity ``T`` in years. Under the risk-neutral measure the underlying follows
geometric Brownian motion, dS = (r - q) S dt + sigma S dW, which is simulated exactly in log space:
S_{t+dt} = S_t exp((r - q - sigma^2/2) dt + sigma sqrt(dt) Z). There is no time-discretization
error for European payoffs; the only Monte Carlo error is statistical.
"""
from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy.special import ndtr

KINDS = ("call", "put")
Z_95 = 1.959963984540054


def _norm_pdf(x):
    return np.exp(-0.5 * np.square(x)) / math.sqrt(2 * math.pi)


def _check(spot, strike, maturity, sigma, kind):
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if np.any(np.asarray(spot) <= 0) or np.any(np.asarray(strike) <= 0):
        raise ValueError("Spot and strike must be positive")
    if np.any(np.asarray(maturity) <= 0) or np.any(np.asarray(sigma) <= 0):
        raise ValueError("Maturity and volatility must be positive")


def _d1_d2(spot, strike, maturity, rate, sigma, dividend):
    vol_sqrt_t = sigma * np.sqrt(maturity)
    d1 = (np.log(spot / strike) + (rate - dividend + 0.5 * sigma**2) * maturity) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def bs_price(spot, strike, maturity, rate, sigma, dividend=0.0, kind="call"):
    """Black-Scholes-Merton price of a European call or put (vectorized over numpy inputs)."""
    _check(spot, strike, maturity, sigma, kind)
    d1, d2 = _d1_d2(spot, strike, maturity, rate, sigma, dividend)
    forward_spot = spot * np.exp(-dividend * maturity)
    discounted_strike = strike * np.exp(-rate * maturity)
    if kind == "call":
        return forward_spot * ndtr(d1) - discounted_strike * ndtr(d2)
    return discounted_strike * ndtr(-d2) - forward_spot * ndtr(-d1)


def bs_greeks(spot, strike, maturity, rate, sigma, dividend=0.0, kind="call"):
    """Analytic Greeks. Vega and rho are per unit (1.00 = 100 vol points / 100% rate);
    theta is per year of calendar time (the derivative with respect to t, i.e. -dV/dT)."""
    _check(spot, strike, maturity, sigma, kind)
    d1, d2 = _d1_d2(spot, strike, maturity, rate, sigma, dividend)
    q_disc, r_disc = np.exp(-dividend * maturity), np.exp(-rate * maturity)
    pdf, sqrt_t = _norm_pdf(d1), np.sqrt(maturity)
    gamma = q_disc * pdf / (spot * sigma * sqrt_t)
    vega = spot * q_disc * pdf * sqrt_t
    decay = -spot * q_disc * pdf * sigma / (2 * sqrt_t)
    if kind == "call":
        delta = q_disc * ndtr(d1)
        theta = decay - rate * strike * r_disc * ndtr(d2) + dividend * spot * q_disc * ndtr(d1)
        rho = strike * maturity * r_disc * ndtr(d2)
    else:
        delta = -q_disc * ndtr(-d1)
        theta = decay + rate * strike * r_disc * ndtr(-d2) - dividend * spot * q_disc * ndtr(-d1)
        rho = -strike * maturity * r_disc * ndtr(-d2)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def implied_vol(price, spot, strike, maturity, rate, dividend=0.0, kind="call",
                tol=1e-10, max_iter=100, lower=1e-6, upper=5.0):
    """Volatility that reproduces ``price``: safeguarded Newton-Raphson.

    Newton steps use the analytic vega; any step that leaves the current bracket (or a
    near-zero vega deep in or out of the money) falls back to bisection, so the solver
    always converges because the BS price is strictly increasing in volatility.
    Prices outside the no-arbitrage bounds have no implied volatility and raise ValueError.
    """
    _check(spot, strike, maturity, 1.0, kind)
    fwd, disc_k = spot * math.exp(-dividend * maturity), strike * math.exp(-rate * maturity)
    low_bound = max(fwd - disc_k, 0.0) if kind == "call" else max(disc_k - fwd, 0.0)
    high_bound = fwd if kind == "call" else disc_k
    if not low_bound < price < high_bound:
        raise ValueError(f"Price {price:.6g} is outside the no-arbitrage bounds "
                         f"({low_bound:.6g}, {high_bound:.6g}); no implied volatility exists")

    def error(vol):
        return float(bs_price(spot, strike, maturity, rate, vol, dividend, kind)) - price

    lo, hi = lower, upper
    if error(lo) > 0 or error(hi) < 0:
        raise ValueError(f"Implied volatility is outside [{lower}, {upper}]")
    # Brenner-Subrahmanyam at-the-money approximation as the initial guess.
    vol = min(max(math.sqrt(2 * math.pi / maturity) * price / spot, lo), hi)
    for _ in range(max_iter):
        diff = error(vol)
        if abs(diff) < tol:
            return vol
        if diff > 0:
            hi = vol
        else:
            lo = vol
        vega = float(bs_greeks(spot, strike, maturity, rate, vol, dividend, kind)["vega"])
        step = vol - diff / vega if vega > 1e-12 else None
        vol = step if step is not None and lo < step < hi else 0.5 * (lo + hi)
        if hi - lo < tol:
            return vol
    raise RuntimeError("Implied volatility did not converge")


@dataclass(frozen=True)
class MCResult:
    price: float
    std_error: float
    ci_low: float
    ci_high: float
    samples: int  # independent samples behind std_error (antithetic pairs count once)
    paths: int    # simulated paths, including antithetic mirrors

    def as_dict(self):
        return asdict(self)


def _summarize(samples, paths):
    samples = np.asarray(samples, dtype=float)
    n = samples.size
    mean = float(samples.mean())
    se = float(samples.std(ddof=1) / math.sqrt(n))
    return MCResult(mean, se, mean - Z_95 * se, mean + Z_95 * se, n, paths)


def _normals(rng, n_paths, steps, antithetic):
    if antithetic:
        half = rng.standard_normal((n_paths // 2, steps))
        return np.concatenate([half, -half])
    return rng.standard_normal((n_paths, steps))


def _pair_average(values, antithetic):
    """Antithetic draws are not independent: average each pair before estimating variance."""
    if not antithetic:
        return values
    half = values.shape[0] // 2
    return 0.5 * (values[:half] + values[half:])


def gbm_paths(spot, maturity, rate, sigma, dividend, steps, normals):
    """Exact GBM on an equally spaced grid; returns prices at t_1..t_steps (shape paths x steps)."""
    dt = maturity / steps
    increments = (rate - dividend - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * normals
    return spot * np.exp(np.cumsum(increments, axis=1))


def _payoff(prices, strike, kind):
    return np.maximum(prices - strike, 0.0) if kind == "call" else np.maximum(strike - prices, 0.0)


def _control_adjust(target, control, control_mean):
    """Regression control variate: Y - b (X - E[X]) with b = Cov(Y, X) / Var(X)."""
    cov = np.cov(target, control)
    beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 0.0
    return target - beta * (control - control_mean), float(beta)


def mc_european(spot, strike, maturity, rate, sigma, dividend=0.0, kind="call", n_paths=100_000,
                seed=0, antithetic=False, control_variate=False):
    """Monte Carlo price of a European option with a 95% normal confidence interval.

    ``control_variate`` uses the discounted terminal stock price, whose risk-neutral mean
    S0 exp(-qT) is known exactly. The regression coefficient is estimated from the same
    sample, which adds an O(1/n) bias that is negligible next to the standard error.
    """
    _check(spot, strike, maturity, sigma, kind)
    if n_paths < (4 if antithetic else 2):
        raise ValueError("Too few paths")
    rng = np.random.default_rng(seed)
    normals = _normals(rng, n_paths - (n_paths % 2 if antithetic else 0), 1, antithetic)
    terminal = gbm_paths(spot, maturity, rate, sigma, dividend, 1, normals)[:, -1]
    discount = math.exp(-rate * maturity)
    values = discount * _payoff(terminal, strike, kind)
    if control_variate:
        values, _ = _control_adjust(values, discount * terminal, spot * math.exp(-dividend * maturity))
    return _summarize(_pair_average(values, antithetic), normals.shape[0])


def geometric_asian_price(spot, strike, maturity, rate, sigma, dividend=0.0, steps=252, kind="call"):
    """Closed form for a discretely monitored geometric-average Asian option.

    With monitoring dates t_i = i T / n, log of the geometric average is normal with
    mean ln S0 + (r - q - sigma^2/2) T (n+1)/(2n) and variance sigma^2 T (n+1)(2n+1)/(6n^2).
    """
    _check(spot, strike, maturity, sigma, kind)
    n = steps
    mean = math.log(spot) + (rate - dividend - 0.5 * sigma**2) * maturity * (n + 1) / (2 * n)
    std = sigma * math.sqrt(maturity * (n + 1) * (2 * n + 1) / (6 * n * n))
    expected_g = math.exp(mean + 0.5 * std * std)
    d2 = (mean - math.log(strike)) / std
    d1 = d2 + std
    discount = math.exp(-rate * maturity)
    if kind == "call":
        return discount * (expected_g * ndtr(d1) - strike * ndtr(d2))
    return discount * (strike * ndtr(-d2) - expected_g * ndtr(-d1))


def mc_asian(spot, strike, maturity, rate, sigma, dividend=0.0, kind="call", steps=252,
             n_paths=50_000, seed=0, average="arithmetic", antithetic=False, control_variate=False):
    """Monte Carlo price of a discretely monitored Asian option (no closed form when arithmetic).

    ``control_variate`` uses the geometric-average option on the same paths, whose price is
    known exactly (Kemna and Vorst, 1990). The two payoffs are almost perfectly correlated,
    which typically cuts the standard error by one to two orders of magnitude.
    """
    _check(spot, strike, maturity, sigma, kind)
    if average not in ("arithmetic", "geometric"):
        raise ValueError("average must be 'arithmetic' or 'geometric'")
    rng = np.random.default_rng(seed)
    normals = _normals(rng, n_paths - (n_paths % 2 if antithetic else 0), steps, antithetic)
    paths = gbm_paths(spot, maturity, rate, sigma, dividend, steps, normals)
    discount = math.exp(-rate * maturity)
    geometric = discount * _payoff(np.exp(np.log(paths).mean(axis=1)), strike, kind)
    if average == "geometric":
        values = geometric
    else:
        values = discount * _payoff(paths.mean(axis=1), strike, kind)
        if control_variate:
            exact = geometric_asian_price(spot, strike, maturity, rate, sigma, dividend, steps, kind)
            values, _ = _control_adjust(values, geometric, exact)
    return _summarize(_pair_average(values, antithetic), normals.shape[0])


CHUNK = 20_000
BGK_BETA = 0.5825971579390106  # -zeta(1/2) / sqrt(2 pi), Broadie-Glasserman-Kou (1997)


def down_and_out_call_price(spot, strike, barrier, maturity, rate, sigma, dividend=0.0):
    """Closed form for a continuously monitored down-and-out call with barrier <= strike.

    Reflection principle: the knocked-in part equals (H/S)^(2 lambda - 2) times a vanilla
    call on the reflected spot H^2 / S, with lambda = (r - q + sigma^2/2) / sigma^2.
    """
    _check(spot, strike, maturity, sigma, "call")
    if not 0 < barrier <= strike or barrier >= spot:
        raise ValueError("Requires 0 < barrier <= strike and barrier < spot")
    lam = (rate - dividend + 0.5 * sigma**2) / sigma**2
    knocked_in = (barrier / spot) ** (2 * lam - 2) * bs_price(
        barrier**2 / spot, strike, maturity, rate, sigma, dividend, "call")
    return float(bs_price(spot, strike, maturity, rate, sigma, dividend, "call") - knocked_in)


def discrete_down_and_out_call_price(spot, strike, barrier, maturity, rate, sigma, dividend=0.0, steps=252):
    """BGK approximation for a down-and-out call monitored at ``steps`` equally spaced dates:
    the continuous formula evaluated at the shifted barrier H exp(-0.5826 sigma sqrt(T/steps))."""
    shifted = barrier * math.exp(-BGK_BETA * sigma * math.sqrt(maturity / steps))
    return down_and_out_call_price(spot, strike, shifted, maturity, rate, sigma, dividend)


def mc_down_and_out_call(spot, strike, barrier, maturity, rate, sigma, dividend=0.0, steps=252,
                         n_paths=50_000, seed=0, bgk_correction=False):
    """Monte Carlo down-and-out call monitored at ``steps`` equally spaced dates.

    Discrete monitoring misses crossings between dates, so it is worth more than the
    continuous contract. Broadie, Glasserman and Kou (1997): a discrete barrier H behaves like a
    continuous barrier at H exp(-0.5826 sigma sqrt(dt)) (for a down barrier). ``bgk_correction``
    inverts that: it monitors discretely at H exp(+0.5826 sigma sqrt(dt)) so that the simulation
    estimates the continuously monitored contract with barrier H.
    """
    _check(spot, strike, maturity, sigma, "call")
    if not 0 < barrier < spot:
        raise ValueError("Requires 0 < barrier < spot")
    level = barrier * math.exp(BGK_BETA * sigma * math.sqrt(maturity / steps)) if bgk_correction else barrier
    rng = np.random.default_rng(seed)
    values = []
    for start in range(0, n_paths, CHUNK):  # bound memory: paths x steps floats per chunk
        size = min(CHUNK, n_paths - start)
        paths = gbm_paths(spot, maturity, rate, sigma, dividend, steps, rng.standard_normal((size, steps)))
        alive = paths.min(axis=1) > level
        values.append(np.where(alive, _payoff(paths[:, -1], strike, "call"), 0.0))
    return _summarize(math.exp(-rate * maturity) * np.concatenate(values), n_paths)
