"""Historical evidence on dependence."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .copulas import (fit_copulas, joint_lower, kendall_matrix, mean_offdiag,
                      pseudo_observations, tau_to_corr)
from .data import ASSETS, MarketData

HORIZON, LAG = 5, 60
QUANTILES = (0.2, 0.5)


def log_prices(md: MarketData, with_fx=False):
    cols = [*ASSETS, "EURUSD"] if with_fx else list(ASSETS)
    return np.log(md.prices[cols].dropna())


def five_day_returns(md, with_fx=False):
    return log_prices(md, with_fx).diff(HORIZON).dropna()


def base_correlation(md):
    """Kendall-implied correlation of overlapping five-day returns."""
    return tau_to_corr(kendall_matrix(five_day_returns(md).values))


def fx_correlation(md):
    r = five_day_returns(md, True)
    return r.corr().loc[list(ASSETS), "EURUSD"].values


def copula_fits(md):
    """Copula fits on non-overlapping returns, one per weekday offset."""
    lp = log_prices(md)
    raw, filt = [], []
    for k in range(HORIZON):
        x = lp.iloc[k::HORIZON].diff().dropna()
        raw.append(fit_copulas(x.values))
        vol = np.sqrt((x ** 2).ewm(alpha=0.10).mean().shift(1))
        y = (x / vol).iloc[20:].dropna()          # EWMA-devolatilised returns
        filt.append(fit_copulas(y.values))
    return raw, filt


def empirical_tail(md, qs):
    lp = log_prices(md)
    out = []
    for q in qs:
        out.append(np.mean([joint_lower(pseudo_observations(
            lp.iloc[k::HORIZON].diff().dropna().values), q) for k in range(HORIZON)]))
    return np.array(out)


def state_sample(md, exclude=None):
    """Next five-day returns together with the trailing 60-day basket return."""
    lp = log_prices(md)
    fwd = lp.shift(-HORIZON) - lp
    b = lp.mean(axis=1)
    d = fwd.assign(state=b - b.shift(LAG)).dropna()
    if exclude is not None:
        d = d[(d.index < exclude[0]) | (d.index > exclude[1])]
    return d


def state_correlations(d, cuts=None):
    x, s = d[list(ASSETS)].values, d["state"].values
    cuts = np.quantile(s, QUANTILES) if cuts is None else cuts
    lab = np.searchsorted(cuts, s, side="right")
    mats = np.array([tau_to_corr(kendall_matrix(x[lab == j])) for j in range(3)])
    return mats, np.asarray(cuts), np.bincount(lab, minlength=3)


def bootstrap_states(d, n_boot=1000, block=60, seed=7):
    """Circular block bootstrap of the average correlation in each state."""
    x, s = d[list(ASSETS)].values, d["state"].values
    cuts = np.quantile(s, QUANTILES)
    rng, n, out = np.random.default_rng(seed), len(s), []
    while len(out) < n_boot:
        i = (rng.integers(0, n, n // block + 1)[:, None] + np.arange(block)).ravel()[:n] % n
        lab = np.searchsorted(cuts, s[i], side="right")
        if np.bincount(lab, minlength=3).min() < 60:
            continue
        out.append([mean_offdiag(tau_to_corr(kendall_matrix(x[i][lab == j]))) for j in range(3)]
                   + [mean_offdiag(tau_to_corr(kendall_matrix(x[i])))])
    return np.array(out)


def window_correlation(md, start, end):
    r = five_day_returns(md).loc[start:end]
    return tau_to_corr(kendall_matrix(r.values)), len(r)


def crash_days(md, threshold=4.0, window=60, tolerance=1):
    """Daily falls larger than ``threshold`` trailing standard deviations.

    A crash is common when another asset also crashes within ``tolerance`` days.
    """
    r = log_prices(md).diff().dropna()
    scale = (1.4826 * r.abs().rolling(window).median()).shift(1)
    hit = (r / scale < -threshold).values
    n, common, rows = len(r), 0, []
    for i in range(3):
        for t in np.flatnonzero(hit[:, i]):
            near = hit[max(0, t - tolerance):t + tolerance + 1]
            shared = bool(near[:, [j for j in range(3) if j != i]].any())
            common += shared
            rows.append((r.index[t], ASSETS[i], float(r.iloc[t, i]), shared))
    return pd.DataFrame(rows, columns=["date", "asset", "return", "common"]), common / max(len(rows), 1)


def rolling_correlation(md, window=120):
    r = five_day_returns(md)
    c = [r[a].rolling(window).corr(r[b]) for a, b in
         (("AAPL", "MSFT"), ("MSFT", "SAP"), ("AAPL", "SAP"))]
    return pd.concat(c, axis=1).mean(axis=1).dropna()
