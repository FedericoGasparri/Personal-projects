"""Certificate description and payoff kernel."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numba as nb
import numpy as np
import pandas as pd

from .data import ASSETS, MarketData, STRIKE_DATE, VALUATION_DATE, year_fraction


@dataclass(frozen=True)
class Certificate:
    t_obs: np.ndarray            # observation times (years)
    t_pay: np.ndarray            # payment times
    trigger: np.ndarray          # autocall trigger; +inf when not callable
    reference: np.ndarray        # initial fixings
    coupon: float = 0.67
    coupon_barrier: float = 0.50
    capital_barrier: float = 0.50

    def with_barrier(self, b):
        return replace(self, coupon_barrier=b, capital_barrier=b)


def seasoned_certificate(md: MarketData) -> Certificate:
    """The traded certificate: remaining observations, original fixings.

    The coupon observed on 14 December 2026 is paid on 23 December and is not
    part of the value compared with the quote of that day.
    """
    s = md.schedule[md.schedule.obs > VALUATION_DATE]
    ref = md.prices.loc[STRIKE_DATE, list(ASSETS)].values.astype(float)
    return Certificate(year_fraction(s.obs), year_fraction(s.pay),
                       s.trigger.fillna(np.inf).values, ref)


def reset_certificate(md: MarketData) -> Certificate:
    """Same terms, struck at the valuation date with the full three-year life."""
    shift = VALUATION_DATE - STRIKE_DATE
    s = md.schedule
    ref = md.prices.loc[VALUATION_DATE, list(ASSETS)].values.astype(float)
    return Certificate(year_fraction(s.obs + shift), year_fraction(s.pay + shift),
                       s.trigger.fillna(np.inf).values, ref)


@nb.njit(parallel=True, cache=True)
def payoff_kernel(worst, df, trigger, cb, kb):
    """Discounted cash flows of each path.

    worst : worst-of performance [path, observation]
    Returns capital leg, coupon annuity (per unit of coupon), index of the
    autocall date (-1 if none) and a flag for a capital loss at maturity.
    """
    n, m = worst.shape
    cap, ann = np.zeros(n), np.zeros(n)
    call, loss = np.full(n, -1, np.int64), np.zeros(n, np.int64)
    for i in nb.prange(n):
        missed, alive = 0, True
        for k in range(m):
            w = worst[i, k]
            if w >= cb:
                ann[i] += df[k] * (1 + missed)      # memory: pay the arrears
                missed = 0
            else:
                missed += 1
            if w >= trigger[k]:
                cap[i], call[i], alive = 100.0 * df[k], k, False
                break
        if alive:
            w = worst[i, m - 1]
            if w >= kb:
                cap[i] = 100.0 * df[m - 1]
            else:
                cap[i], loss[i] = 100.0 * w * df[m - 1], 1
    return cap, ann, call, loss


def payoff_reference(worst, cert: Certificate, df):
    """Plain-Python payoff, one path at a time; used only for testing."""
    out = []
    for path in np.atleast_2d(worst):
        value, arrears = 0.0, 0
        for k, w in enumerate(path):
            if w >= cert.coupon_barrier:
                value += cert.coupon * (1 + arrears) * df[k]
                arrears = 0
            else:
                arrears += 1
            if w >= cert.trigger[k]:
                value += 100.0 * df[k]
                break
        else:
            w = path[-1]
            value += (100.0 if w >= cert.capital_barrier else 100.0 * w) * df[-1]
        out.append(value)
    return np.array(out)
