"""Validation of the pricer against independent benchmarks.

    pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import kendalltau, multivariate_normal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from woac.copulas import (PAIRS, clayton_theta, equicorrelation, lower_tail_student,   # noqa: E402
                          pseudo_observations, sample_normal_scores)
from woac.data import ASSETS, load_market_data, year_fraction                       # noqa: E402
from woac.engine import Dependence, Pricer, difference                              # noqa: E402
from woac.jumps import CommonJumpModel, calibrate_merton, implied_vol, merton_vol   # noqa: E402
from woac.localvol import build_surfaces                                           # noqa: E402
from woac.market import Market                                                      # noqa: E402
from woac.product import (payoff_kernel, payoff_reference, reset_certificate,       # noqa: E402
                          seasoned_certificate)

R = np.array([[1, 0.55, 0.38], [0.55, 1, 0.52], [0.38, 0.52, 1.0]])
N = 200_000


@pytest.fixture(scope="module")
def md():
    return load_market_data()


@pytest.fixture(scope="module")
def surfaces(md):
    return build_surfaces(md)


@pytest.fixture(scope="module")
def pricer(md, surfaces):
    return Pricer(Market(md, quanto=False), reset_certificate(md), surfaces)


@pytest.fixture(scope="module")
def base(pricer):
    return pricer.price(Dependence(corr=R), N)


def test_forwards_match_data_provider(md, surfaces):
    m = Market(md)
    for s, a in zip(surfaces, ASSETS):
        date, fwd, _ = md.surfaces[a]
        t = year_fraction(fwd.index, date)
        model = m.forward(a, t, spot=s.surface_spot, start=date)
        assert np.max(np.abs(model / fwd.values - 1)) < 3e-4


def test_svi_fit_and_calendar_order(surfaces):
    for s in surfaces:
        assert max(s.rmse) < 0.05                       # volatility points
        assert np.all(np.diff(s._w, axis=0) >= 0)


def test_martingale_and_vanilla_repricing(pricer):
    x = np.concatenate([pricer.log_martingales(Dependence(corr=R), s)[0][:, -1] for s in range(8)])
    t = pricer.cert.t_obs[-1]
    for i, s in enumerate(pricer.surfaces):
        m = np.exp(x[:, i])
        assert abs(m.mean() - 1) < 0.006
        for k in (0.5, 0.7, 0.9):
            v = implied_vol(np.maximum(k - m, 0).mean(), 1.0, k, t, call=False)
            assert abs(v - s.implied_vol(np.log(k), t)) < 0.005


def test_survival_probability_against_normal_cdf(md, surfaces):
    """Flat volatility: P(worst >= 50%) is a trivariate normal probability."""
    c = reset_certificate(md)
    p = Pricer(Market(md, quanto=False), c, surfaces, smile=False)
    r = p.price(Dependence(corr=R), 400_000)
    sd = np.sqrt((p.lv[:, :, 0] ** 2 * p.dt[:, None]).sum(0))
    # covariance of integrated volatilities
    cov = np.einsum("ki,kj,k->ij", p.lv[:, :, 0], p.lv[:, :, 0], p.dt) * R
    b = (np.log(p.perf0[-1] / 0.5) - 0.5 * sd ** 2)
    exact = multivariate_normal(np.zeros(3), cov).cdf(b)
    assert abs(np.mean(r.terminal_worst >= 0.5) - exact) < 0.003


def test_payoff_by_hand(md):
    c = seasoned_certificate(md)
    df = np.ones(len(c.t_obs))
    w = np.full((1, len(df)), 0.60)
    # memory: 62%, 48%, 47%, 55% -> 0.67, 0, 0, 3 x 0.67; then stays at 60%
    w[0, :4] = 0.62, 0.48, 0.47, 0.55
    cap, ann, call, loss = payoff_kernel(w, df, c.trigger, 0.5, 0.5)
    assert ann[0] == pytest.approx(len(df)) and cap[0] == 100 and call[0] == -1 and loss[0] == 0
    # capital loss at maturity, last coupon missed
    w[0, -1] = 0.45
    cap, ann, call, loss = payoff_kernel(w, df, c.trigger, 0.5, 0.5)
    assert cap[0] == pytest.approx(45) and ann[0] == pytest.approx(len(df) - 1) and loss[0] == 1
    # autocall on 16 February 2027 (second remaining observation)
    w[0, 1] = 1.0
    cap, ann, call, loss = payoff_kernel(w, df, c.trigger, 0.5, 0.5)
    assert cap[0] == 100 and ann[0] == 2 and call[0] == 1


def test_payoff_against_reference_loop(md):
    c = reset_certificate(md)
    rng = np.random.default_rng(0)
    w = np.exp(np.cumsum(rng.normal(-0.01, 0.13, (4000, 36)), axis=1))
    df = np.exp(-0.03 * c.t_pay)
    cap, ann, _, _ = payoff_kernel(w, df, c.trigger, 0.5, 0.5)
    np.testing.assert_allclose(cap + c.coupon * ann, payoff_reference(w, c, df), rtol=1e-12)


def test_copula_margins_and_dependence():
    rng = np.random.default_rng(5)
    e = rng.standard_normal((400_000, 3))
    th = clayton_theta(0.33)
    for kind, kw in (("student", dict(corr=R, nu=4.8)), ("clayton", dict(theta=th))):
        z = sample_normal_scores(kind, e, rng, **kw)
        assert np.all(np.abs(z.mean(0)) < 0.01) and np.all(np.abs(z.std(0) - 1) < 0.01)
        for i, j in PAIRS:
            tau = kendalltau(z[:50_000, i], z[:50_000, j]).statistic
            target = 0.33 if kind == "clayton" else 2 / np.pi * np.arcsin(R[i, j])
            assert abs(tau - target) < 0.012
    z = sample_normal_scores("student", rng.standard_normal((2_000_000, 3)), rng, corr=R, nu=4.0)
    u, q = pseudo_observations(z), 0.001
    emp = np.mean((u[:, 0] < q) & (u[:, 1] < q)) / q
    assert abs(emp - lower_tail_student(0.55, 4)) < 0.05


def test_student_with_many_degrees_is_gaussian(pricer, base):
    r = pricer.price(Dependence("student", R, nu=1e4, block=36), N)
    d, _ = difference(r, base)
    assert abs(d) < 0.02


@pytest.mark.parametrize("kind", ["student", "clayton"])
def test_single_asset_law_does_not_depend_on_copula(pricer, kind):
    """Margins survive even the longest copula block."""
    dep = Dependence(kind, equicorrelation(0.5), nu=4.0, theta=1.0, block=36)
    ref = Dependence(corr=equicorrelation(0.5))
    x, y = (np.concatenate([pricer.log_martingales(d, s)[0] for s in range(8)]) for d in (dep, ref))
    for k in (5, 17, 35):
        for c in (-1.7, -1.0, -0.5, 0.0, 0.4):
            gap = (x[:, k] < c).mean(0) - (y[:, k] < c).mean(0)
            assert np.max(np.abs(gap)) < 0.005


def test_state_model_with_equal_matrices_is_gaussian(pricer, base):
    dep = Dependence("state", corr_states=np.array([R] * 3), cuts=[-0.03, 0.05])
    assert difference(pricer.price(dep, N), base)[0] == pytest.approx(0, abs=1e-9)


def test_more_correlation_is_worth_more(pricer, base):
    up = pricer.price(Dependence(corr=R + 0.1 * (1 - np.eye(3))), N)
    assert difference(up, base)[0] > 0.3


def test_fair_coupon_is_consistent(base):
    c = base.fair_coupon() / 12
    assert (base.capital + c * base.annuity).mean() == pytest.approx(100)


def test_jump_model_margins_and_correlation(surfaces, md):
    pars, _ = calibrate_merton(surfaces, 0.2)
    m = CommonJumpModel(pars, 0.2, R)
    t = reset_certificate(md).t_obs
    for share in (0.5, 1.0):
        draw = m.sampler(share, t, np.zeros((36, 3)))
        x = np.concatenate([draw(s)[0][:, -1] for s in range(16)])
        assert np.all(np.abs(np.exp(x).mean(0) - 1) < 0.012)
        assert np.max(np.abs(np.corrcoef(x.T) - R)) < 0.012
        for i in range(3):
            v = implied_vol(np.maximum(0.6 - np.exp(x[:, i]), 0).mean(), 1, 0.6, t[-1], call=False)
            assert abs(v - merton_vol(0.6, t[-1], pars[i, 0], 0.2, pars[i, 1], pars[i, 2])) < 0.006
