"""Black-Scholes-Merton prices, Greeks and a safeguarded implied-vol solver.

Everything broadcasts over numpy arrays. `cp` is +1 for calls and -1 for puts.
"""
import numpy as np
from scipy.special import ndtr

SQRT_2PI = np.sqrt(2.0 * np.pi)


def _pdf(x):
    return np.exp(-0.5 * x * x) / SQRT_2PI


def _d1_d2(spot, strike, t, rate, div, vol):
    sd = vol * np.sqrt(t)
    d1 = (np.log(spot / strike) + (rate - div + 0.5 * vol * vol) * t) / sd
    return d1, d1 - sd


def price(spot, strike, t, rate, div, vol, cp):
    d1, d2 = _d1_d2(spot, strike, t, rate, div, vol)
    return cp * (spot * np.exp(-div * t) * ndtr(cp * d1)
                 - strike * np.exp(-rate * t) * ndtr(cp * d2))


def greeks(spot, strike, t, rate, div, vol, cp):
    """Per-unit Greeks. Vega is per 1.00 of vol and theta is per year."""
    d1, d2 = _d1_d2(spot, strike, t, rate, div, vol)
    df_q, df_r, rt = np.exp(-div * t), np.exp(-rate * t), np.sqrt(t)
    return {
        "delta": cp * df_q * ndtr(cp * d1),
        "gamma": df_q * _pdf(d1) / (spot * vol * rt),
        "vega": spot * df_q * _pdf(d1) * rt,
        "theta": (-spot * df_q * _pdf(d1) * vol / (2 * rt)
                  - cp * rate * strike * df_r * ndtr(cp * d2)
                  + cp * div * spot * df_q * ndtr(cp * d1)),
        "rho": cp * strike * t * df_r * ndtr(cp * d2),
    }


def implied_vol(target, spot, strike, t, rate, div, cp, tol=1e-12, max_iter=100):
    """Newton iteration kept inside a shrinking bisection bracket.

    Returns NaN where the price lies outside the static no-arbitrage bounds.
    """
    target, spot, strike, t, rate, div, cp = np.broadcast_arrays(
        *[np.asarray(a, dtype=float) for a in (target, spot, strike, t, rate, div, cp)])
    fwd_s, pv_k = spot * np.exp(-div * t), strike * np.exp(-rate * t)
    lower = np.maximum(cp * (fwd_s - pv_k), 0.0)
    upper = np.where(cp > 0, fwd_s, pv_k)
    valid = (target > lower) & (target < upper) & (t > 0)

    lo, hi = np.full(target.shape, 1e-6), np.full(target.shape, 8.0)
    vol = np.full(target.shape, 0.3)
    for _ in range(max_iter):
        diff = price(spot, strike, t, rate, div, vol, cp) - target
        if np.all(np.abs(np.where(valid, diff, 0.0)) < tol * np.maximum(spot, 1.0)):
            break
        hi = np.where(diff > 0, vol, hi)
        lo = np.where(diff <= 0, vol, lo)
        vega = greeks(spot, strike, t, rate, div, vol, cp)["vega"]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            newton = vol - diff / vega
        inside = np.isfinite(newton) & (newton > lo) & (newton < hi)
        vol = np.where(inside, newton, 0.5 * (lo + hi))
    return np.where(valid, vol, np.nan)
