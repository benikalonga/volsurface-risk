import numpy as np
import pytest
from fastapi.testclient import TestClient

from volsurface import api, demo, risk, svi


@pytest.fixture(scope="module")
def market():
    surface = api.build_surface(demo.quotes(), demo.SPOT, demo.RATE, demo.DIV)
    return risk.Market(demo.SPOT, demo.RATE, demo.DIV, surface)


def test_svi_fits_quotes_within_twenty_basis_points(market):
    for strike, t, iv in demo.quotes():
        k = np.log(strike / (demo.SPOT * np.exp((demo.RATE - demo.DIV) * t)))
        assert market.surface.vol(k, t) == pytest.approx(iv, abs=2e-3)


def test_heston_generated_surface_is_arbitrage_free(market):
    report = market.surface.arbitrage_report(-0.3, 0.3)
    assert report == {"butterfly": [], "calendar": []}


def test_arbitrage_is_detected():
    # Published example of a raw SVI slice that violates the butterfly condition.
    bad = svi.SviSlice(1.0, -0.0410, 0.1331, 0.3060, 0.3586, 0.4153)
    assert svi.SviSurface([bad]).arbitrage_report(-1.5, 1.5)["butterfly"]
    hi, lo = svi.SviSlice(0.5, .04, .1, 0, 0, .1), svi.SviSlice(1.0, .02, .1, 0, 0, .1)
    assert svi.SviSurface([hi, lo]).arbitrage_report()["calendar"]


def test_small_move_pnl_matches_greeks(market):
    """Under sticky moneyness a tiny spot move also moves the vol, so use vol only."""
    g = risk.portfolio_greeks(demo.POSITIONS, market)
    pnl = risk.scenario_pnl(demo.POSITIONS, market, [0.0], [1e-5], horizon=0.0).sum()
    assert pnl == pytest.approx(g["vega"] * 1e-5, rel=1e-3)


def test_es_dominates_var_and_allocation_adds_up(market):
    pnl = risk.scenario_pnl(demo.POSITIONS, market, *demo.scenarios(400))
    var, es = risk.var_es(pnl.sum(axis=1))
    parts = risk.component_es(pnl, [p.book for p in demo.POSITIONS])
    assert es >= var > 0
    assert sum(parts.values()) == pytest.approx(es, rel=1e-12)


def test_var_on_known_distribution():
    assert risk.var_es(-np.arange(1, 101), 0.95) == (96.0, 98.0)


def test_api_round_trip():
    client = TestClient(api.app)
    assert client.get("/").status_code == 200
    s = client.get("/api/surface").json()
    assert len(s["vol"]) == len(s["t"]) and s["heston"]["rmse"] < 0.005
    assert client.get("/api/risk").json()["es"] > 0
    body = dict(spot=100, strike=110, maturity=1, rate=0.06, div=0, vol=0.25, cp=-1)
    assert client.post("/api/price", json=body).json()["premium"] > 0
    assert client.post("/api/price", json={**body, "spot": -1}).status_code == 422
