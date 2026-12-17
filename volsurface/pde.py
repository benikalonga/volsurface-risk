"""Finite-difference pricer for European and American vanilla options."""
import numpy as np
from scipy.linalg import solve_banded


def fd_price(spot, strike, t, rate, div, vol, cp, american=False,
             space=400, time=200, width=5.0):
    """Crank-Nicolson on a uniform log-spot grid centred on the spot.

    The first two steps are split into four fully implicit half steps (Rannacher)
    to damp the payoff kink. Early exercise uses a penalty iteration, which keeps
    the solution within O(1/penalty) of the obstacle.
    """
    half = width * vol * np.sqrt(t) + abs(np.log(spot / strike))
    x = np.linspace(-half, half, 2 * (space // 2) + 1)
    s = spot * np.exp(x)
    h = x[1] - x[0]
    payoff = np.maximum(cp * (s - strike), 0.0)
    v = payoff.copy()

    mu, d2 = rate - div - 0.5 * vol * vol, 0.5 * vol * vol / h ** 2
    lo, mid, up = d2 - mu / (2 * h), -2 * d2 - rate, d2 + mu / (2 * h)
    n = len(x)

    def boundary(tau):
        euro = np.maximum(cp * (s[[0, -1]] * np.exp(-div * tau)
                                - strike * np.exp(-rate * tau)), 0.0)
        return np.maximum(euro, payoff[[0, -1]]) if american else euro

    def step(v, tau, dt, theta):
        rhs = v.copy()
        rhs[1:-1] += (1 - theta) * dt * (lo * v[:-2] + mid * v[1:-1] + up * v[2:])
        rhs[[0, -1]] = boundary(tau)
        bands = np.zeros((3, n))
        bands[0, 2:] = -theta * dt * up
        bands[1] = 1 - theta * dt * mid
        bands[2, :-2] = -theta * dt * lo
        bands[1, [0, -1]] = 1.0
        out = solve_banded((1, 1), bands, rhs)
        if not american:
            return out
        penalty, active = 1e8, out < payoff
        for _ in range(50):
            active[[0, -1]] = False
            b = bands.copy()
            b[1] += penalty * active
            out = solve_banded((1, 1), b, rhs + penalty * active * payoff)
            updated = out < payoff
            updated[[0, -1]] = False
            if np.array_equal(updated, active):
                break
            active = updated
        return np.maximum(out, payoff)

    dt = t / time
    schedule = [(dt / 2, 1.0)] * 4 + [(dt, 0.5)] * (time - 2)
    tau = 0.0
    for size, theta in schedule:
        tau += size
        v = step(v, tau, size, theta)
    return float(v[n // 2])
