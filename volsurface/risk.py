"""Full-revaluation portfolio risk: P&L scenarios, VaR, ES and attribution."""
from dataclasses import dataclass

import numpy as np

from . import black


@dataclass(frozen=True)
class Position:
    book: str
    strike: float
    maturity: float
    cp: int
    quantity: float


@dataclass(frozen=True)
class Market:
    spot: float
    rate: float
    div: float
    surface: object


def _arrays(positions):
    return (np.array([p.strike for p in positions], dtype=float),
            np.array([p.maturity for p in positions], dtype=float),
            np.array([p.cp for p in positions], dtype=float),
            np.array([p.quantity for p in positions], dtype=float))


def position_vols(positions, market, spot=None):
    """Sticky-moneyness vols: the smile moves together with the forward."""
    s = market.spot if spot is None else spot
    return np.array([float(market.surface.vol(
        np.log(p.strike / (s * np.exp((market.rate - market.div) * p.maturity))), p.maturity))
        for p in positions])


def portfolio_greeks(positions, market):
    k, t, cp, q = _arrays(positions)
    vols = position_vols(positions, market)
    unit = black.greeks(market.spot, k, t, market.rate, market.div, vols, cp)
    out = {name: float(q @ values) for name, values in unit.items()}
    out["value"] = float(q @ black.price(market.spot, k, t, market.rate, market.div, vols, cp))
    return out


def scenario_pnl(positions, market, spot_returns, vol_shocks, horizon=1 / 252):
    """P&L matrix [scenario, position] under joint log-spot and parallel vol moves."""
    k, t, cp, q = _arrays(positions)
    base = black.price(market.spot, k, t, market.rate, market.div,
                       position_vols(positions, market), cp)
    t1 = np.maximum(t - horizon, 1e-6)
    rows = []
    for r, dv in zip(spot_returns, vol_shocks):
        s = market.spot * np.exp(r)
        vols = np.maximum(position_vols(positions, market, s) + dv, 0.01)
        rows.append(q * (black.price(s, k, t1, market.rate, market.div, vols, cp) - base))
    return np.array(rows)


def var_es(pnl, level=0.99):
    """Historical VaR and expected shortfall, as positive loss numbers.

    ES averages the worst ceil((1 - level) n) scenarios and VaR is the mildest
    of those, so ES >= VaR always holds.
    """
    losses = np.sort(-np.asarray(pnl))[::-1]
    n_tail = max(1, int(np.ceil((1 - level) * len(losses) - 1e-9)))
    return float(losses[n_tail - 1]), float(losses[:n_tail].mean())


def component_es(pnl_matrix, groups, level=0.99):
    """Euler allocation of ES: contributions sum exactly to portfolio ES."""
    total = pnl_matrix.sum(axis=1)
    n_tail = max(1, int(np.ceil((1 - level) * len(total) - 1e-9)))
    tail = np.argsort(total, kind="stable")[:n_tail]
    contrib = -pnl_matrix[tail].mean(axis=0)
    out = {}
    for group, c in zip(groups, contrib):
        out[group] = out.get(group, 0.0) + float(c)
    return out
