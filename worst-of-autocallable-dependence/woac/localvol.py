"""Implied-volatility smoothing (SVI) and Dupire local volatility.

The spot is written S(t) = F(0,t) X(t) with X a unit-mean martingale, so that
discrete dividends enter through the forward only. Local volatility is a
function of y = log X, which equals forward log-moneyness.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .data import ASSETS, MarketData, year_fraction

Y_GRID = np.linspace(-3.0, 2.0, 251)


def svi_total_variance(y, p):
    a, b, rho, m, s = p
    return a + b * (rho * (y - m) + np.sqrt((y - m) ** 2 + s ** 2))


def fit_svi(y, vol, t):
    """Least-squares raw-SVI fit of one expiry, weighted in volatility."""
    w = vol ** 2 * t
    atm = np.interp(0.0, y, w)

    def resid(p):
        return (np.sqrt(np.maximum(svi_total_variance(y, p), 1e-10) / t) - vol) * 100

    best = None
    for rho0 in (-0.6, -0.2):
        for s0 in (0.1, 0.4):
            x0 = [atm * 0.6, atm, rho0, 0.0, s0]
            r = least_squares(resid, x0, bounds=([-1, 1e-5, -0.98, -1.5, 0.02],
                                                 [2, 2.0, 0.98, 1.5, 3.0]))
            if best is None or r.cost < best.cost:
                best = r
    return best.x, float(np.sqrt(np.mean(best.fun ** 2)))


class VolSurface:
    """Per-expiry SVI, total variance linear in time at fixed log-moneyness."""

    def __init__(self, md: MarketData, asset: str, min_t=0.12, vol_shift=0.0):
        date, fwd, vols = md.surfaces[asset]
        t = year_fraction(vols.index, date)
        keep = t >= min_t
        self.asset, self.t = asset, t[keep]
        self.fwd = fwd.values[keep]
        spot = 1.0
        if asset in md.yields:
            spot = md.prices[asset].loc[date]
        else:                                    # surface dated 23 Dec: implied spot
            from .market import ZeroCurve
            r = ZeroCurve(md.eur_curve).zero(t[0])
            spot = fwd.values[0] * np.exp(-r * t[0])
        self.surface_spot = float(spot)
        self.strikes = vols.columns.values.astype(float)
        self.vol = vols.values[keep] + vol_shift
        self.params, self.rmse = [], []
        for ti, fi, vi in zip(self.t, self.fwd, self.vol):
            p, e = fit_svi(np.log(self.strikes * spot / fi), vi, ti)
            self.params.append(p)
            self.rmse.append(e)
        self._w = np.array([svi_total_variance(Y_GRID, p) for p in self.params])
        self._w = np.maximum.accumulate(np.maximum(self._w, 1e-6), axis=0)

    def total_variance(self, t):
        """Total variance on Y_GRID at time t."""
        if t <= self.t[0]:
            return self._w[0] * t / self.t[0]
        if t >= self.t[-1]:
            return self._w[-1] * t / self.t[-1]
        j = np.searchsorted(self.t, t) - 1
        u = (t - self.t[j]) / (self.t[j + 1] - self.t[j])
        return (1 - u) * self._w[j] + u * self._w[j + 1]

    def implied_vol(self, y, t):
        return np.sqrt(np.interp(y, Y_GRID, self.total_variance(t)) / t)

    def local_vol(self, t0, t1, floor=0.05, cap=1.5):
        """Dupire local volatility on Y_GRID for the step (t0, t1)."""
        h = Y_GRID[1] - Y_GRID[0]
        w0, w1 = self.total_variance(t0) if t0 > 0 else 0 * Y_GRID, self.total_variance(t1)
        dwdt = (w1 - w0) / (t1 - t0)
        w = self.total_variance(0.5 * (t0 + t1))
        wy = np.gradient(w, h)
        wyy = np.gradient(wy, h)
        den = (1 - 0.5 * Y_GRID * wy / w) ** 2 - 0.25 * wy ** 2 * (0.25 + 1 / w) + 0.5 * wyy
        lv2 = dwdt / np.maximum(den, 0.05)
        return np.sqrt(np.clip(lv2, floor ** 2, cap ** 2))

    def atm_step_vol(self, t0, t1):
        """Forward at-the-money volatility of a step (flat-smile benchmark)."""
        i = np.argmin(np.abs(Y_GRID))
        w0 = self.total_variance(t0)[i] if t0 > 0 else 0.0
        return np.sqrt(max(self.total_variance(t1)[i] - w0, 1e-8) / (t1 - t0))


def build_surfaces(md: MarketData, vol_shift=(0.0, 0.0, 0.0)):
    return [VolSurface(md, a, vol_shift=s) for a, s in zip(ASSETS, vol_shift)]


def local_vol_table(surfaces, grid, smile=True):
    """Array [step, asset, y] consumed by the simulation kernels."""
    out = np.empty((len(grid) - 1, 3, len(Y_GRID)))
    for k in range(len(grid) - 1):
        for i, s in enumerate(surfaces):
            out[k, i] = (s.local_vol(grid[k], grid[k + 1]) if smile
                         else s.atm_step_vol(grid[k], grid[k + 1]))
    return out
