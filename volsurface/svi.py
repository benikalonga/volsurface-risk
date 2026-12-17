"""Raw SVI slices with butterfly and calendar arbitrage diagnostics.

w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2)), k = log(K / F),
where w is total implied variance.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class SviSlice:
    t: float
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def total_variance(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.sigma ** 2))

    def vol(self, k):
        return np.sqrt(np.maximum(self.total_variance(k), 1e-12) / self.t)

    def density_factor(self, k):
        """Gatheral's g(k). The implied density is non-negative iff g >= 0."""
        k = np.asarray(k, dtype=float)
        x = k - self.m
        r = np.sqrt(x * x + self.sigma ** 2)
        w = self.total_variance(k)
        w1 = self.b * (self.rho + x / r)
        w2 = self.b * self.sigma ** 2 / r ** 3
        return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2


def fit_slice(t, k, vols):
    """Least-squares fit with Lee's wing bound and a butterfly penalty."""
    k = np.asarray(k, dtype=float)
    w = np.asarray(vols, dtype=float) ** 2 * t
    grid = np.linspace(min(k.min(), -0.5) * 1.5, max(k.max(), 0.5) * 1.5, 81)

    def residuals(x):
        s = SviSlice(t, *x)
        wing = max(x[1] * (1 + abs(x[2])) - 2.0, 0.0)
        floor = min(x[0] + x[1] * x[4] * np.sqrt(1 - x[2] ** 2), 0.0)
        butterfly = np.minimum(s.density_factor(grid), 0.0)
        return np.concatenate([(s.total_variance(k) - w) / w.mean(),
                               0.1 * butterfly, [10 * wing, 10 * floor / w.mean()]])

    best = None
    for rho0 in (-0.6, 0.0):
        for sig0 in (0.1, 0.4):
            start = [0.5 * w.min(), 0.5 * w.mean(), rho0, 0.0, sig0]
            fit = least_squares(residuals, start, x_scale=[w.mean(), w.mean(), 0.5, 0.1, 0.1],
                                bounds=([-1, 1e-6, -0.999, -1, 1e-3], [2, 2, 0.999, 1, 2]))
            if best is None or fit.cost < best.cost:
                best = fit
    return SviSlice(float(t), *map(float, best.x))


class SviSurface:
    """Slices interpolated linearly in total variance at fixed log-moneyness."""

    def __init__(self, slices):
        self.slices = sorted(slices, key=lambda s: s.t)
        self._t = np.array([s.t for s in self.slices])

    def vol(self, k, t):
        i = int(np.searchsorted(self._t, t))
        if i == 0:
            return self.slices[0].vol(k)
        if i == len(self.slices):
            return self.slices[-1].vol(k)
        lo, hi = self.slices[i - 1], self.slices[i]
        a = (t - lo.t) / (hi.t - lo.t)
        w = (1 - a) * lo.total_variance(k) + a * hi.total_variance(k)
        return np.sqrt(w / t)

    def arbitrage_report(self, k_min=-0.6, k_max=0.6, n=241):
        k = np.linspace(k_min, k_max, n)
        return {
            "butterfly": [{"t": s.t, "min_g": float(s.density_factor(k).min())}
                          for s in self.slices if s.density_factor(k).min() < 0],
            "calendar": [{"t0": a.t, "t1": b.t,
                          "worst": float((b.total_variance(k) - a.total_variance(k)).min())}
                         for a, b in zip(self.slices, self.slices[1:])
                         if (b.total_variance(k) < a.total_variance(k) - 1e-12).any()],
        }
