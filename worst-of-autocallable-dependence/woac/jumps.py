"""Merton jump diffusions with common and idiosyncratic crashes.

Every asset has the same smile-calibrated law for any share theta of common
jumps; theta only decides whether crashes arrive together. Diffusive
correlations are adjusted so that the total correlation of returns is fixed.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.special import gammaln, ndtr

from .engine import CHUNK
from .localvol import VolSurface


def bs_undiscounted(f, k, v, t, call=True):
    d1 = (np.log(f / k) + 0.5 * v * v * t) / (v * np.sqrt(t))
    c = f * ndtr(d1) - k * ndtr(d1 - v * np.sqrt(t))
    return c if call else c - f + k


def implied_vol(price, f, k, t, call=True):
    return brentq(lambda v: bs_undiscounted(f, k, v, t, call) - price, 1e-3, 3.0)


def merton_vol(k, t, sigma, lam, m, s):
    """Implied volatility of a Merton model at forward moneyness k."""
    n = np.arange(0, 60)
    kbar = np.exp(m + 0.5 * s * s) - 1
    lam2 = lam * (1 + kbar) * t
    w = np.exp(-lam2 + n * np.log(lam2) - gammaln(n + 1))
    v = np.sqrt(sigma ** 2 + n * s * s / t)
    f = np.exp(-lam * kbar * t + n * (m + 0.5 * s * s))
    price = float(np.sum(np.exp(-lam * t + n * np.log(lam * t) - gammaln(n + 1))
                         * bs_undiscounted(f, k, v, t, call=False)))
    return implied_vol(price, 1.0, k, t, call=False)


def calibrate_merton(surfaces: list[VolSurface], lam, tenors=(1.0, 2.0, 3.0),
                     strikes=(0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2)):
    """Fit (sigma, m, s) per asset for a common intensity lam."""
    pars, errs = [], []
    for s in surfaces:
        target = np.array([[s.implied_vol(np.log(k), t) for k in strikes] for t in tenors])

        def resid(p):
            return 100 * (np.array([[merton_vol(k, t, p[0], lam, p[1], p[2])
                                     for k in strikes] for t in tenors]) - target).ravel()
        r = least_squares(resid, [0.25, -0.3, 0.15], bounds=([0.05, -1.2, 0.01], [0.6, 0.0, 0.8]))
        pars.append(r.x)
        errs.append(float(np.sqrt(np.mean(r.fun ** 2))))
    return np.array(pars), errs


class CommonJumpModel:
    def __init__(self, pars, lam, corr):
        self.sig, self.m, self.s = pars.T
        self.lam, self.corr = lam, corr
        self.total = np.sqrt(self.sig ** 2 + lam * (self.m ** 2 + self.s ** 2))

    def diffusive_cov(self, theta):
        c = self.corr * np.outer(self.total, self.total) - theta * self.lam * np.outer(self.m, self.m)
        np.fill_diagonal(c, self.sig ** 2)
        return c

    def feasible(self, theta):
        return bool(np.linalg.eigvalsh(self.diffusive_cov(theta))[0] > 1e-8)

    def sampler(self, theta, t_obs, qload):
        """qload: rho_fx * sigma_fx per observation period and asset."""
        L = np.linalg.cholesky(self.diffusive_cov(theta))
        dt = np.diff(np.r_[0.0, t_obs])
        drift = -0.5 * self.sig ** 2 - self.lam * (np.exp(self.m + 0.5 * self.s ** 2) - 1)

        def draw(seed):
            rng = np.random.default_rng([seed, 33])
            h, k = CHUNK // 2, len(dt)
            z = rng.standard_normal((h, k, 3))
            j = rng.standard_normal((h, k, 3))
            n = (rng.poisson(theta * self.lam * dt[None, :, None], (h, k, 1))
                 + rng.poisson((1 - theta) * self.lam * dt[None, :, None], (h, k, 3)))
            out = []
            for sign in (1.0, -1.0):             # antithetic in both normals
                x = ((drift + qload * self.sig) * dt[:, None]
                     + sign * (z @ L.T) * np.sqrt(dt)[None, :, None]
                     + n * self.m + sign * np.sqrt(n) * self.s * j)
                out.append(np.cumsum(x, axis=1))
            return np.concatenate(out), None
        return draw
