"""Copula samplers, likelihoods and dependence measures (three assets)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, ndtri, stdtr, stdtrit
from scipy.stats import kendalltau, multivariate_normal, multivariate_t, rankdata

PAIRS = ((0, 1), (1, 2), (0, 2))
EPS = 1e-15


# ---------------------------------------------------------------- samplers
def _t_to_normal(x, nu):
    """Phi^{-1}(t_nu(x)) by interpolation on a fine table (odd function)."""
    g = np.sinh(np.linspace(0.0, np.arcsinh(1e4), 8001))
    z = -ndtri(np.maximum(stdtr(nu, -g), 1e-300))
    return np.sign(x) * np.interp(np.abs(x), g, z)


def sample_normal_scores(kind, e, rng, corr=None, nu=None, theta=None):
    """Draws with standard normal margins and the requested copula.

    e : independent standard normals, shape (..., 3); reused by the Gaussian and
        Student-t copulas so that model differences share random numbers.
    """
    if kind == "gaussian":
        return e @ np.linalg.cholesky(corr).T
    if kind == "student":
        z = e @ np.linalg.cholesky(corr).T
        half = z.shape[0] // 2                     # antithetic halves share chi2
        v = rng.chisquare(nu, (half, *z.shape[1:-1], 1)) / nu
        return _t_to_normal(z / np.sqrt(np.concatenate([v, v])), nu)
    if kind == "clayton":
        v = rng.gamma(1.0 / theta, 1.0, (*e.shape[:-1], 1))
        u = (1.0 + rng.standard_exponential(e.shape) / v) ** (-1.0 / theta)
        return ndtri(np.clip(u, EPS, 1 - EPS))
    raise ValueError(kind)


# -------------------------------------------------------------- estimation
def pseudo_observations(x):
    x = np.asarray(x, float)
    return np.column_stack([rankdata(c) for c in x.T]) / (len(x) + 1.0)


def kendall_matrix(x):
    m = np.eye(3)
    for i, j in PAIRS:
        m[i, j] = m[j, i] = kendalltau(x[:, i], x[:, j]).statistic
    return m


def tau_to_corr(tau):
    r = np.sin(np.pi * np.asarray(tau) / 2.0)
    np.fill_diagonal(r, 1.0)
    return r


def equicorrelation(rho):
    return np.full((3, 3), rho) + (1 - rho) * np.eye(3)


def mean_offdiag(m):
    return float(np.mean([m[i, j] for i, j in PAIRS]))


def clayton_theta(tau):
    return 2.0 * tau / (1.0 - tau)


def loglik_gaussian(u, corr):
    z = ndtri(u)
    return float(np.sum(multivariate_normal(np.zeros(3), corr).logpdf(z)
                        + 0.5 * np.sum(z ** 2, 1) + 1.5 * np.log(2 * np.pi)))


def loglik_student(u, corr, nu):
    x = stdtrit(nu, u)
    marg = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi)
            - (nu + 1) / 2 * np.log1p(x ** 2 / nu))
    return float(np.sum(multivariate_t(np.zeros(3), corr, nu).logpdf(x) - marg.sum(1)))


def loglik_clayton(u, th):
    s = np.sum(u ** -th, axis=1) - 2.0
    return float(np.sum(np.log1p(th) + np.log1p(2 * th)
                        - (th + 1) * np.log(u).sum(1) - (3 + 1 / th) * np.log(s)))


def fit_copulas(x):
    """Gaussian and Student-t with R from Kendall's tau; Clayton by ML."""
    u, n = pseudo_observations(x), len(x)
    tau = kendall_matrix(x)
    corr = tau_to_corr(tau)
    nu = minimize_scalar(lambda v: -loglik_student(u, corr, v), bounds=(2.1, 60),
                         method="bounded").x
    th = minimize_scalar(lambda v: -loglik_clayton(u, v), bounds=(0.02, 10),
                         method="bounded").x
    ll = {"Gaussian": (loglik_gaussian(u, corr), 3),
          "Student-t": (loglik_student(u, corr, nu), 4),
          "Clayton": (loglik_clayton(u, th), 1)}
    fit = {k: dict(loglik=v, aic=2 * p - 2 * v, bic=p * np.log(n) - 2 * v)
           for k, (v, p) in ll.items()}
    return dict(n=n, tau=tau, corr=corr, nu=float(nu), theta_ml=float(th), fit=fit)


# ---------------------------------------------------------- tail dependence
def lower_tail_student(rho, nu):
    return 2 * stdtr(nu + 1, -np.sqrt((nu + 1) * (1 - rho) / (1 + rho)))


def lower_tail_clayton(theta):
    return 2 ** (-1 / theta)


def joint_lower(u, q):
    """Average over pairs of P(U_i <= q | U_j <= q)."""
    return float(np.mean([np.mean((u[:, i] <= q) & (u[:, j] <= q)) / q for i, j in PAIRS]))
