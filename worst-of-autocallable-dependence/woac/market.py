"""Discounting, forwards and foreign-exchange inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import ASSETS, MarketData, VALUATION_DATE, year_fraction


class ZeroCurve:
    """Zero curve quoted with annual compounding, linear in the rate."""

    def __init__(self, curve: pd.Series):
        self.t = year_fraction(curve.index, curve.index[0])
        self.r = np.log1p(curve.values)          # continuous compounding

    def zero(self, t, bump=0.0):
        return np.interp(t, self.t, self.r) + bump

    def discount(self, t, bump=0.0):
        t = np.asarray(t, dtype=float)
        return np.exp(-self.zero(t, bump) * t)


class Market:
    """Everything the pricer needs besides the volatility surfaces."""

    def __init__(self, md: MarketData, credit=True, quanto=True,
                 rate_bump=0.0, credit_bump=0.0, rho_fx=None):
        self.md = md
        self.usd, self.eur = ZeroCurve(md.usd_curve), ZeroCurve(md.eur_curve)
        self.credit, self.quanto = credit, quanto
        self.rate_bump, self.credit_bump = rate_bump, credit_bump
        self.rho_fx = np.zeros(3) if rho_fx is None else np.asarray(rho_fx, float)
        self.spot = md.prices.loc[VALUATION_DATE, list(ASSETS)].values.astype(float)

    # -- discounting -----------------------------------------------------
    def spread(self, t):
        if not self.credit:
            return np.zeros_like(np.asarray(t, dtype=float))
        s = self.md.cds
        return np.interp(t, s.index, s.values) + self.credit_bump

    def discount(self, t):
        t = np.asarray(t, dtype=float)
        return self.eur.discount(t, self.rate_bump) * np.exp(-self.spread(t) * t)

    # -- forwards --------------------------------------------------------
    def forward(self, asset: str, t, spot=None, start=VALUATION_DATE):
        """Forward price in the asset's own currency (no quanto drift)."""
        t = np.asarray(t, dtype=float)
        i = ASSETS.index(asset)
        s = self.spot[i] if spot is None else spot
        if asset in self.md.yields:
            return s * np.exp((self.usd.zero(t, self.rate_bump) - self.md.yields[asset]) * t)
        fwd = s * np.exp(self.eur.zero(t, self.rate_bump) * t)
        for ex, d in zip(year_fraction(self.md.sap_dividends.index, start),
                         self.md.sap_dividends.values):
            carry = np.exp(self.eur.zero(t, self.rate_bump) * t
                           - self.eur.zero(ex, self.rate_bump) * ex)
            fwd = fwd - np.where(t >= ex, d * carry, 0.0)
        return fwd

    def forwards(self, t):
        return np.column_stack([self.forward(a, t) for a in ASSETS])

    # -- quanto ----------------------------------------------------------
    def fx_forward_vol(self, t0, t1):
        """Forward EUR/USD volatility between two times (total variance linear)."""
        tt = np.r_[0.0, self.md.fx_vol.index.values]
        ww = np.r_[0.0, self.md.fx_vol.values ** 2 * self.md.fx_vol.index.values]
        slope = (ww[-1] - ww[-2]) / (tt[-1] - tt[-2])

        def w(t):
            t = np.asarray(t, float)
            return np.where(t <= tt[-1], np.interp(t, tt, ww), ww[-1] + slope * (t - tt[-1]))
        return np.sqrt((w(t1) - w(t0)) / (np.asarray(t1) - np.asarray(t0)))

    def quanto_loading(self, t0, t1):
        """rho(S, EURUSD) * sigma_FX for each step; zero for the EUR asset.

        EURUSD is dollars per euro, hence the positive sign in the drift of a
        USD asset paid in EUR.
        """
        out = np.zeros((len(np.atleast_1d(t0)), 3))
        if self.quanto:
            fx = self.fx_forward_vol(t0, t1)
            for i, a in enumerate(ASSETS):
                if a in self.md.yields:
                    out[:, i] = self.rho_fx[i] * fx
        return out
