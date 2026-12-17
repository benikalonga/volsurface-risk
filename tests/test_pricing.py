import numpy as np
import pytest

from volsurface import black, demo, heston, pde

S, R, Q = 100.0, 0.05, 0.02


def test_black_scholes_reference_value():
    assert black.price(100, 100, 1, 0.05, 0, 0.2, 1) == pytest.approx(10.450583572, abs=1e-8)


def test_put_call_parity():
    k = np.linspace(50, 150, 11)
    gap = black.price(S, k, 0.7, R, Q, 0.3, 1) - black.price(S, k, 0.7, R, Q, 0.3, -1)
    np.testing.assert_allclose(gap, S * np.exp(-Q * 0.7) - k * np.exp(-R * 0.7), atol=1e-11)


@pytest.mark.parametrize("cp", [1, -1])
def test_greeks_match_finite_differences(cp):
    f = lambda s=S, t=0.8, r=R, v=0.25: black.price(s, 105, t, r, Q, v, cp)
    g, h = black.greeks(S, 105, 0.8, R, Q, 0.25, cp), 1e-4
    assert g["delta"] == pytest.approx((f(s=S + h) - f(s=S - h)) / (2 * h), rel=1e-6)
    assert g["gamma"] == pytest.approx((f(s=S + .01) - 2 * f() + f(s=S - .01)) / 1e-4, rel=1e-4)
    assert g["vega"] == pytest.approx((f(v=.25 + h) - f(v=.25 - h)) / (2 * h), rel=1e-6)
    assert g["theta"] == pytest.approx(-(f(t=.8 + h) - f(t=.8 - h)) / (2 * h), rel=1e-6)
    assert g["rho"] == pytest.approx((f(r=R + h) - f(r=R - h)) / (2 * h), rel=1e-6)


def test_implied_vol_round_trip_including_wings():
    k, vol = np.meshgrid(np.linspace(60, 160, 21), [0.08, 0.2, 0.6, 1.5])
    cp = np.where(k < S, -1, 1)
    p = black.price(S, k, 0.5, R, Q, vol, cp)
    solvable = p > 1e-7
    np.testing.assert_allclose(black.implied_vol(p, S, k, 0.5, R, Q, cp)[solvable],
                               vol[solvable], atol=1e-5)


def test_implied_vol_rejects_arbitrageable_prices():
    assert np.isnan(black.implied_vol(101.0, 100, 100, 1, 0, 0, 1))
    assert np.isnan(black.implied_vol(9.0, 100, 90, 1, 0, 0, 1))


def test_heston_collapses_to_black_scholes():
    p = heston.HestonParams(0.04, 2.0, 0.04, 1e-3, 0.0)
    k = np.array([80.0, 100.0, 120.0])
    np.testing.assert_allclose(heston.price(S, k, 1.0, R, Q, p),
                               black.price(S, k, 1.0, R, Q, 0.2, 1), atol=1e-4)


def test_heston_simulation_agrees_with_fourier():
    p, t = demo.TRUE_PARAMS, 1.0
    terminal = heston.simulate_terminal(S, t, R, Q, p, paths=200_000, steps=50)
    for k in (80.0, 100.0, 120.0):
        payoff = np.exp(-R * t) * np.maximum(terminal - k, 0)
        err = payoff.std() / np.sqrt(len(payoff))
        assert abs(payoff.mean() - heston.price(S, k, t, R, Q, p)[0]) < 4 * err + 0.02


def test_calibration_recovers_known_parameters():
    fit, rmse = heston.calibrate(demo.SPOT, demo.RATE, demo.DIV, demo.quotes())
    assert rmse < 1e-5
    for name in ("v0", "kappa", "theta", "xi", "rho"):
        assert getattr(fit, name) == pytest.approx(getattr(demo.TRUE_PARAMS, name), rel=0.02)


@pytest.mark.parametrize("cp", [1, -1])
def test_pde_converges_to_black_scholes(cp):
    exact = black.price(S, 105, 1.0, R, Q, 0.25, cp)
    coarse = abs(pde.fd_price(S, 105, 1.0, R, Q, 0.25, cp, space=100, time=50) - exact)
    fine = abs(pde.fd_price(S, 105, 1.0, R, Q, 0.25, cp, space=400, time=200) - exact)
    assert fine < 2e-3 and fine < coarse


def binomial_american_put(s, k, t, r, vol, n=2000):
    dt = t / n
    u = np.exp(vol * np.sqrt(dt))
    p, df = (np.exp(r * dt) - 1 / u) / (u - 1 / u), np.exp(-r * dt)
    v = np.maximum(k - s * u ** np.arange(n, -n - 1, -2.0), 0)
    for i in range(n - 1, -1, -1):
        v = np.maximum(df * (p * v[:-1] + (1 - p) * v[1:]), k - s * u ** np.arange(i, -i - 1, -2.0))
    return v[0]


def test_american_put_matches_binomial_tree():
    assert pde.fd_price(100, 110, 1, 0.06, 0, 0.25, -1, american=True) == pytest.approx(
        binomial_american_put(100, 110, 1, 0.06, 0.25), abs=5e-3)


def test_american_call_without_dividends_has_no_premium():
    assert pde.fd_price(100, 95, 1, 0.05, 0, 0.3, 1, american=True) == pytest.approx(
        black.price(100, 95, 1, 0.05, 0, 0.3, 1), abs=3e-3)
