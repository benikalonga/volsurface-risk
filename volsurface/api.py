"""HTTP API and static dashboard."""
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import black, demo, heston, pde, risk, svi

app = FastAPI(title="volsurface-risk")


def build_surface(quotes, spot, rate, div):
    slices = []
    for t in np.unique(quotes[:, 1]):
        rows = quotes[quotes[:, 1] == t]
        slices.append(svi.fit_slice(t, np.log(rows[:, 0] / (spot * np.exp((rate - div) * t))),
                                    rows[:, 2]))
    return svi.SviSurface(slices)


@lru_cache(maxsize=1)
def demo_state():
    quotes = demo.quotes(noise=0.001)
    surface = build_surface(quotes, demo.SPOT, demo.RATE, demo.DIV)
    params, rmse = heston.calibrate(demo.SPOT, demo.RATE, demo.DIV, quotes)
    return quotes, risk.Market(demo.SPOT, demo.RATE, demo.DIV, surface), params, rmse


@app.get("/api/surface")
def surface():
    quotes, market, params, rmse = demo_state()
    k = np.linspace(-0.4, 0.4, 41)
    t = np.linspace(0.1, 2.0, 24)
    return {
        "k": k.tolist(), "t": t.tolist(),
        "vol": [market.surface.vol(k, ti).tolist() for ti in t],
        "quotes": [{"k": float(np.log(q[0] / (market.spot * np.exp((market.rate - market.div) * q[1])))),
                    "t": float(q[1]), "vol": float(q[2])} for q in quotes],
        "arbitrage": market.surface.arbitrage_report(),
        "heston": {**asdict(params), "rmse": rmse, "feller": params.feller_satisfied},
    }


@app.get("/api/risk")
def portfolio_risk(level: float = 0.99):
    level = min(max(level, 0.5), 0.999)
    _, market, _, _ = demo_state()
    pnl = risk.scenario_pnl(demo.POSITIONS, market, *demo.scenarios())
    var, es = risk.var_es(pnl.sum(axis=1), level)
    return {
        "desk": demo.DESK, "greeks": risk.portfolio_greeks(demo.POSITIONS, market),
        "var": var, "es": es, "level": level, "pnl": pnl.sum(axis=1).tolist(),
        "components": risk.component_es(pnl, [p.book for p in demo.POSITIONS], level),
        "positions": [asdict(p) for p in demo.POSITIONS],
    }


class PriceRequest(BaseModel):
    spot: float = Field(gt=0, le=1e6)
    strike: float = Field(gt=0, le=1e6)
    maturity: float = Field(ge=0.01, le=30)
    rate: float = Field(ge=-0.1, le=0.5)
    div: float = Field(ge=0, le=0.5)
    vol: float = Field(ge=0.01, le=3)
    cp: Literal[-1, 1]


@app.post("/api/price")
def price(q: PriceRequest):
    args = (q.spot, q.strike, q.maturity, q.rate, q.div, q.vol, q.cp)
    euro = float(black.price(*args))
    amer = pde.fd_price(*args, american=True)
    return {"european": euro, "american": amer, "premium": max(amer - euro, 0.0),
            "greeks": {k: float(v) for k, v in black.greeks(*args).items()}}


app.mount("/", StaticFiles(directory=Path(__file__).parent.parent / "web", html=True))
