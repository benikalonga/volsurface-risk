"""Heston stochastic volatility: Fourier pricing, calibration and QE simulation.

dS = (r - q) S dt + sqrt(v) S dW1
dv = kappa (theta - v) dt + xi sqrt(v) dW2,   d<W1, W2> = rho dt
"""
from dataclasses import dataclass, astuple

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from . import black


@dataclass(frozen=True)
class HestonParams:
    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    @property
    def feller_satisfied(self):
        return 2 * self.kappa * self.theta >= self.xi ** 2


# Nodes on [0, 200]. The integrand decays like exp(-u * sqrt(1 - rho^2) * ...),
# so two panels resolve the oscillation near zero without wasting tail nodes.
_X, _W = np.polynomial.legendre.leggauss(96)
_PANELS = [(0.0, 25.0), (25.0, 200.0)]
_U = np.concatenate([0.5 * (b - a) * _X + 0.5 * (b + a) for a, b in _PANELS])
_WU = np.concatenate([0.5 * (b - a) * _W for a, b in _PANELS])


def char_fn(u, t, p):
    """E[exp(i u log(S_T / F))] in the 'little trap' form of Albrecher et al.

    This branch stays continuous for long maturities, unlike the original one.
    """
    iu = 1j * u
    beta = p.kappa - p.rho * p.xi * iu
    d = np.sqrt(beta ** 2 + p.xi ** 2 * (iu + u * u))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * t)
    c = p.kappa * p.theta / p.xi ** 2 * (
        (beta - d) * t - 2.0 * np.log((1 - g * e) / (1 - g)))
    dd = (beta - d) / p.xi ** 2 * (1 - e) / (1 - g * e)
    return np.exp(c + dd * p.v0)


def price(spot, strikes, t, rate, div, p, cp=1):
    """Single-integral Lewis (2001) formula, vectorised over strikes."""
    strikes = np.atleast_1d(np.asarray(strikes, dtype=float))
    fwd = spot * np.exp((rate - div) * t)
    k = np.log(fwd / strikes)
    phi = char_fn(_U - 0.5j, t, p)
    integrand = np.real(np.exp(1j * np.outer(k, _U)) * phi) / (_U ** 2 + 0.25)
    call = np.exp(-rate * t) * (
        fwd - np.sqrt(fwd * strikes) / np.pi * (integrand @ _WU))
    put = call - np.exp(-rate * t) * (fwd - strikes)
    return np.where(np.asarray(cp) > 0, call, put)


def calibrate(spot, rate, div, quotes, guess=None):
    """Fit to (strike, maturity, implied_vol) rows.

    Residuals are price errors over vega, a first-order proxy for vol errors
    that avoids inverting Black-Scholes inside the optimiser.
    """
    quotes = np.asarray(quotes, dtype=float)
    buckets = []
    for t in np.unique(quotes[:, 1]):
        rows = quotes[quotes[:, 1] == t]
        k, iv = rows[:, 0], rows[:, 2]
        target = black.price(spot, k, t, rate, div, iv, 1)
        vega = np.maximum(black.greeks(spot, k, t, rate, div, iv, 1)["vega"], 1e-3 * spot)
        buckets.append((t, k, target, vega))

    def residuals(x):
        p = HestonParams(*x)
        return np.concatenate([(price(spot, k, t, rate, div, p) - target) / vega
                               for t, k, target, vega in buckets])

    start = astuple(guess) if guess else (0.05, 1.5, 0.05, 0.5, -0.5)
    fit = least_squares(residuals, start, x_scale=(0.05, 1.0, 0.05, 0.5, 0.5),
                        bounds=([1e-4, 0.05, 1e-4, 0.05, -0.99], [1.0, 15.0, 1.0, 3.0, 0.5]),
                        xtol=1e-12, ftol=1e-12, gtol=1e-12)
    rmse = float(np.sqrt(np.mean(fit.fun ** 2)))
    return HestonParams(*map(float, fit.x)), rmse


def simulate_terminal(spot, t, rate, div, p, paths=50_000, steps=100, seed=7):
    """Andersen's quadratic-exponential scheme, stable when Feller is violated."""
    rng = np.random.default_rng(seed)
    dt = t / steps
    e = np.exp(-p.kappa * dt)
    log_s = np.full(paths, np.log(spot))
    v = np.full(paths, p.v0)
    k0 = -p.rho * p.kappa * p.theta / p.xi * dt
    k1 = 0.5 * dt * (p.kappa * p.rho / p.xi - 0.5) - p.rho / p.xi
    k2 = 0.5 * dt * (p.kappa * p.rho / p.xi - 0.5) + p.rho / p.xi
    k3 = 0.5 * dt * (1 - p.rho ** 2)
    for _ in range(steps):
        m = p.theta + (v - p.theta) * e
        s2 = (v * p.xi ** 2 * e * (1 - e) / p.kappa
              + p.theta * p.xi ** 2 * (1 - e) ** 2 / (2 * p.kappa))
        psi = s2 / m ** 2
        z = rng.standard_normal(paths)
        with np.errstate(invalid="ignore", divide="ignore"):
            inv = 2.0 / psi
            b2 = inv - 1 + np.sqrt(inv) * np.sqrt(np.maximum(inv - 1, 0.0))
            quad = m / (1 + b2) * (np.sqrt(b2) + z) ** 2
            prob = (psi - 1) / (psi + 1)
            tail = np.maximum(1 - ndtr(z), 1e-300)
            expo = np.where(1 - tail <= prob, 0.0,
                            np.log((1 - prob) / tail) * m / (1 - prob))
        nxt = np.where(psi <= 1.5, quad, expo)
        log_s += ((rate - div) * dt + k0 + k1 * v + k2 * nxt
                  + np.sqrt(k3 * (v + nxt)) * rng.standard_normal(paths))
        v = nxt
    return np.exp(log_s)
