"""Monte Carlo engine.

All diffusion models share one idea: each asset is driven by its own Brownian
motion and its own local volatility, and the dependence model only decides how
the three Brownian motions are coupled. The law of each single asset is
therefore the same in every model, and price differences measure dependence
alone.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numba as nb
import numpy as np

from .copulas import sample_normal_scores
from .data import ASSETS
from .localvol import Y_GRID, build_surfaces, local_vol_table
from .market import Market
from .product import Certificate, payoff_kernel

STEPS_PER_PERIOD = 4                      # about one step a week
STATE_LAG_YEARS = 60 / 250                # 60 trading days
Y0, DY = float(Y_GRID[0]), float(Y_GRID[1] - Y_GRID[0])


# ------------------------------------------------------------------ models
@dataclass
class Dependence:
    """kind: gaussian | student | clayton | state"""
    kind: str = "gaussian"
    corr: np.ndarray = None               # correlation of the Brownian motions
    nu: float = None
    theta: float = None
    block: int = 1                        # observation periods per copula draw
    corr_states: np.ndarray = None        # [state, 3, 3] for kind == 'state'
    cuts: np.ndarray = None               # thresholds on the trailing return


@dataclass
class Result:
    capital: np.ndarray
    annuity: np.ndarray
    call: np.ndarray
    loss: np.ndarray
    coupon: float
    terminal_worst: np.ndarray
    occupancy: np.ndarray = field(default=None)

    @property
    def pv(self):
        return self.capital + self.coupon * self.annuity

    @staticmethod
    def _se(x):
        h = len(x) // 2                   # antithetic pairs sit h apart per chunk
        return float(x.std() / np.sqrt(len(x))) if h == 0 else float(
            _pair_means(x).std() / np.sqrt(h))

    @property
    def value(self):
        return float(self.pv.mean())

    @property
    def se(self):
        return self._se(self.pv)

    def fair_coupon(self, target=100.0):
        """Annual coupon (per 100) that makes the value equal to target."""
        return 12.0 * (target - self.capital.mean()) / self.annuity.mean()

    def fair_coupon_se(self, target=100.0):
        c = self.fair_coupon(target) / 12.0
        return 12.0 * self._se(self.capital + c * self.annuity) / self.annuity.mean()

    @property
    def p_call(self):
        return float(np.mean(self.call >= 0))

    @property
    def p_loss(self):
        return float(np.mean(self.loss))


CHUNK = 25_000


def _pair_means(x):
    y = x.reshape(-1, 2, CHUNK // 2)
    return 0.5 * (y[:, 0] + y[:, 1]).ravel()


def difference(a: Result, b: Result):
    """Value of a minus value of b with a paired standard error."""
    d = a.pv - b.pv
    return float(d.mean()), Result._se(d)


# ----------------------------------------------------------------- kernels
@nb.njit(cache=True, inline="always")
def _lookup(row, y):
    u = (y - Y0) / DY
    if u <= 0:
        return row[0]
    j = int(u)
    if j >= row.shape[0] - 1:
        return row[-1]
    f = u - j
    return row[j] * (1 - f) + row[j + 1] * f


@nb.njit(parallel=True, cache=True)
def diffuse(dB, dt, lv, qload, obs):
    """log X at observation steps, given coupled Brownian increments."""
    n, m, _ = dB.shape
    out = np.empty((n, len(obs), 3))
    for p in nb.prange(n):
        for i in range(3):
            x, o = 0.0, 0
            for k in range(m):
                s = _lookup(lv[k, i], x)
                x += (qload[k, i] * s - 0.5 * s * s) * dt[k] + s * dB[p, k, i]
                if o < len(obs) and k == obs[o]:
                    out[p, o, i] = x
                    o += 1
    return out


@nb.njit(parallel=True, cache=True)
def diffuse_state(e, dt, lv, qload, obs, chol, cuts, logf, lag, hist):
    """Correlation switches with the trailing return of the equal-weight basket.

    logf : log forward of each asset at every grid date [m+1, 3]
    lag  : for step k, index of the lagged grid date, or -1 when it falls
           before the valuation date; hist[k] is then the observed log level.
    """
    n, m, _ = e.shape
    ns = chol.shape[0]
    out = np.empty((n, len(obs), 3))
    occ = np.zeros((n, ns))
    for p in nb.prange(n):
        x = np.zeros(3)
        level = np.empty(m + 1)
        level[0] = (logf[0, 0] + logf[0, 1] + logf[0, 2]) / 3
        o = 0
        for k in range(m):
            past = level[lag[k]] if lag[k] >= 0 else hist[k]
            r = level[k] - past
            s = 0
            while s < ns - 1 and r >= cuts[s]:
                s += 1
            occ[p, s] += dt[k]
            sq = np.sqrt(dt[k])
            for i in range(3):
                z = 0.0
                for j in range(i + 1):
                    z += chol[s, i, j] * e[p, k, j]
                v = _lookup(lv[k, i], x[i])
                x[i] += (qload[k, i] * v - 0.5 * v * v) * dt[k] + v * sq * z
            level[k + 1] = (logf[k + 1, 0] + logf[k + 1, 1] + logf[k + 1, 2]
                            + x[0] + x[1] + x[2]) / 3
            if o < len(obs) and k == obs[o]:
                for i in range(3):
                    out[p, o, i] = x[i]
                o += 1
    return out, occ


# ------------------------------------------------------------------ pricer
class Pricer:
    """Prices a certificate under a dependence model by Monte Carlo."""

    def __init__(self, market: Market, cert: Certificate, surfaces=None,
                 smile=True, steps=STEPS_PER_PERIOD, lv=None):
        self.market, self.cert, self.steps = market, cert, steps
        t = np.r_[0.0, cert.t_obs]
        self.grid = np.unique(np.concatenate(
            [np.linspace(a, b, steps + 1) for a, b in zip(t[:-1], t[1:])]))
        self.dt = np.diff(self.grid)
        self.obs = np.arange(1, len(cert.t_obs) + 1) * steps - 1
        self.surfaces = surfaces or build_surfaces(market.md)
        self.lv = local_vol_table(self.surfaces, self.grid, smile) if lv is None else lv
        self.qload = market.quanto_loading(self.grid[:-1], self.grid[1:])
        self.df = market.discount(cert.t_pay)
        self.perf0 = market.forwards(cert.t_obs) / cert.reference
        self._state_inputs()

    def _state_inputs(self):
        self.logf = np.log(market_forwards(self.market, self.grid))
        px = self.market.md.prices[list(ASSETS)].dropna()
        level = np.log(px).mean(axis=1)
        age = -np.asarray((px.index - px.index[-1]).days, float) / 365.0
        self.lag = np.empty(len(self.dt), np.int64)
        self.hist = np.zeros(len(self.dt))
        for k, t in enumerate(self.grid[:-1]):
            back = t - STATE_LAG_YEARS
            if back >= 0:
                self.lag[k] = int(np.argmin(np.abs(self.grid - back)))
            else:
                self.lag[k] = -1
                self.hist[k] = np.interp(back, -age, level.values)

    def _brownian(self, dep: Dependence, e, seed):
        """Couple the three Brownian motions with a block copula.

        Over each block the normalised increment is drawn from the copula; a
        Gaussian bridge fills in the steps. Each coordinate stays a Brownian
        motion whatever the copula and the block length.
        """
        sq = np.sqrt(self.dt)
        base = np.einsum("ij,nkj->nki", np.linalg.cholesky(dep.corr), e) * sq[None, :, None]
        if dep.kind == "gaussian":
            return base
        width = dep.block * self.steps
        starts = np.arange(0, len(self.dt), width)
        span = np.add.reduceat(self.dt, starts)
        total = np.add.reduceat(base, starts, axis=1)
        rng = np.random.default_rng([seed, 77])
        g = total / np.sqrt(span)[None, :, None]            # Gaussian scores, corr R
        eps = np.einsum("ij,nkj->nki", np.linalg.inv(np.linalg.cholesky(dep.corr)), g)
        z = sample_normal_scores(dep.kind, eps, rng, dep.corr, dep.nu, dep.theta)
        shift = (z * np.sqrt(span)[None, :, None] - total)
        idx = np.repeat(np.arange(len(starts)), width)[:len(self.dt)]
        weight = self.dt / span[idx]
        return base + shift[:, idx, :] * weight[None, :, None]

    def log_martingales(self, dep: Dependence, seed):
        rng = np.random.default_rng([seed, 11])
        e = rng.standard_normal((CHUNK // 2, len(self.dt), 3))
        e = np.concatenate([e, -e])
        if dep.kind == "state":
            chol = np.linalg.cholesky(dep.corr_states)
            return diffuse_state(e, self.dt, self.lv, self.qload, self.obs, chol,
                                 np.asarray(dep.cuts, float), self.logf, self.lag, self.hist)
        dB = self._brownian(dep, e, seed)
        return diffuse(dB, self.dt, self.lv, self.qload, self.obs), None

    def price(self, dep: Dependence, n_paths=1_000_000, seed=2026) -> Result:
        return self.price_from(lambda s: self.log_martingales(dep, s), n_paths, seed)

    def price_from(self, sampler, n_paths, seed) -> Result:
        parts, occ, last = [], [], []
        c = self.cert
        for b in range(n_paths // CHUNK):
            x, o = sampler(seed * 1000 + b)
            worst = (self.perf0[None] * np.exp(x)).min(axis=2)
            parts.append(payoff_kernel(worst, self.df, c.trigger, c.coupon_barrier,
                                       c.capital_barrier))
            last.append(worst[:, -1])
            if o is not None:
                occ.append(o.mean(0))
        cap, ann, call, loss = (np.concatenate(v) for v in zip(*parts))
        w = np.mean(occ, 0) if occ else None
        return Result(cap, ann, call, loss, c.coupon, np.concatenate(last),
                      None if w is None else w / w.sum())


def market_forwards(market: Market, t):
    return market.forwards(np.asarray(t, float))
