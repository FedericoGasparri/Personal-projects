"""Runs every experiment of the paper and stores the results as JSON.

    python scripts/run_experiments.py            # one million paths, ~30-40 min
    python scripts/run_experiments.py --quick    # 100,000 paths, a few minutes
    python scripts/run_experiments.py --only copulas horizon
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from woac import copulas as cp, estimation as est                       # noqa: E402
from woac.data import ASSETS, load_market_data                          # noqa: E402
from woac.engine import CHUNK, Dependence, Pricer, difference           # noqa: E402
from woac.jumps import CommonJumpModel, calibrate_merton                # noqa: E402
from woac.localvol import build_surfaces                                # noqa: E402
from woac.market import Market                                          # noqa: E402
from woac.product import reset_certificate, seasoned_certificate        # noqa: E402

OUT = ROOT / "results"


def summary(r, base=None):
    d = dict(value=r.value, se=r.se, coupon=r.fair_coupon(), coupon_se=r.fair_coupon_se(),
             p_call=r.p_call, p_loss=r.p_loss)
    if base is not None:
        d["diff"], d["diff_se"] = difference(r, base)
        d["coupon_diff"] = r.fair_coupon() - base.fair_coupon()
    return d


class Lab:
    def __init__(self, n):
        self.n = n
        self.md = load_market_data()
        self.R = est.base_correlation(self.md)
        self.rho_fx = est.fx_correlation(self.md)
        self.market = Market(self.md, rho_fx=self.rho_fx)
        self.surf = build_surfaces(self.md)
        self.reset, self.seasoned = reset_certificate(self.md), seasoned_certificate(self.md)
        self.P = Pricer(self.market, self.reset, self.surf)
        self.S = Pricer(self.market, self.seasoned, self.surf)
        raw, _ = est.copula_fits(self.md)
        self.nu = float(np.mean([f["nu"] for f in raw]))
        self.tau = cp.mean_offdiag(cp.kendall_matrix(est.five_day_returns(self.md).values))
        self.theta = cp.clayton_theta(self.tau)
        self.Req = cp.equicorrelation(float(np.sin(np.pi * self.tau / 2)))
        self.d = est.state_sample(self.md)
        self.states, self.cuts, _ = est.state_correlations(self.d)
        self._base = {}

    def run(self, dep, pricer=None):
        return (pricer or self.P).price(dep, self.n)

    def base(self, which="P"):
        if which not in self._base:
            self._base[which] = self.run(Dependence(corr=self.R), getattr(self, which))
        return self._base[which]

    def state_dep(self, mats):
        return Dependence("state", corr_states=mats, cuts=self.cuts)

    def state_vs_constant(self, mats, pricer=None):
        """State-dependent model against the constant matrix with equal average."""
        r = self.run(self.state_dep(mats), pricer)
        avg = np.einsum("s,sij->ij", r.occupancy, mats)
        c = self.run(Dependence(corr=avg), pricer)
        d = summary(r, c)
        d.update(occupancy=r.occupancy.tolist(), avg_corr=avg.tolist(), constant=summary(c))
        return d


# ------------------------------------------------------------- experiments
def estimation(L):
    raw, filt = est.copula_fits(L.md)
    pack = lambda fs: dict(
        n=fs[0]["n"], nu=[f["nu"] for f in fs], theta_ml=[f["theta_ml"] for f in fs],
        tau=[cp.mean_offdiag(f["tau"]) for f in fs],
        fit={k: {m: float(np.mean([f["fit"][k][m] for f in fs])) for m in ("loglik", "aic", "bic")}
             for k in fs[0]["fit"]},
        best=[min(f["fit"], key=lambda k: f["fit"][k]["aic"]) for f in fs])
    boot = est.bootstrap_states(L.d)
    ex = est.state_sample(L.md, ("2020-02-15", "2020-05-31"))
    mats_ex, _, n_ex = est.state_correlations(ex)
    boot_ex = est.bootstrap_states(ex)
    crisis, n_crisis = est.window_correlation(L.md, "2020-02-19", "2020-04-30")
    crashes, share = est.crash_days(L.md)
    qs = np.linspace(0.02, 0.20, 19)
    x = est.five_day_returns(L.md).values
    vol = est.log_prices(L.md).diff().std().values * np.sqrt(252)
    rng = np.random.default_rng(1)
    tails = {}
    for name, dep in (("Gaussian", ("gaussian", L.R, None, None)),
                      ("Student-t", ("student", L.R, L.nu, None)),
                      ("Clayton", ("clayton", None, None, L.theta))):
        z = cp.sample_normal_scores(dep[0], rng.standard_normal((1_000_000, 3)), rng, *dep[1:])
        tails[name] = [cp.joint_lower(cp.pseudo_observations(z), q) for q in qs]
        tails[name + "_score_corr"] = np.corrcoef(z.T).tolist()
    ci = lambda v: np.percentile(v, [5, 95]).tolist()
    gap, gap_ex = boot[:, 0] - boot[:, 2], boot_ex[:, 0] - boot_ex[:, 2]
    return dict(
        R=L.R.tolist(), pearson=np.corrcoef(x.T).tolist(), rho_fx=L.rho_fx.tolist(),
        tau=L.tau, theta=L.theta, nu=L.nu, rho_eq=float(L.Req[0, 1]), realised_vol=vol.tolist(),
        raw=pack(raw), filtered=pack(filt), start=str(L.d.index[0].date()),
        states=L.states.tolist(), cuts=L.cuts.tolist(),
        state_mean=[cp.mean_offdiag(m) for m in L.states],
        state_ci=[ci(boot[:, j]) for j in range(3)], mean_ci=ci(boot[:, 3]),
        gap=cp.mean_offdiag(L.states[0]) - cp.mean_offdiag(L.states[2]), gap_ci=ci(gap),
        gap_ppos=float(np.mean(gap > 0)),
        gap_ex=cp.mean_offdiag(mats_ex[0]) - cp.mean_offdiag(mats_ex[2]), gap_ex_ci=ci(gap_ex),
        crisis=crisis.tolist(), crisis_mean=cp.mean_offdiag(crisis), n_crisis=n_crisis,
        crash_share=share, n_crashes=len(crashes),
        crashes=[(str(a.date()), b, c, d) for a, b, c, d in crashes.itertuples(index=False)],
        tail_q=qs.tolist(), tail_emp=est.empirical_tail(L.md, qs).tolist(), tails=tails)


def baseline(L):
    out = {}
    for w in ("P", "S"):
        b = L.base(w)
        out[w] = summary(b)
        pr = getattr(L, w)
        flat = Pricer(pr.market, pr.cert, L.surf, smile=False)
        out[w + "_flat"] = summary(L.run(Dependence(corr=L.R), flat), b)
        k = pr.cert.trigger.shape[0]
        out[w]["call_by_date"] = [float(np.mean(b.call == j)) for j in range(k)]
        out[w]["life"] = float(np.mean(np.where(b.call >= 0, pr.cert.t_obs[b.call], pr.cert.t_obs[-1])))
    return out


def copulas(L):
    b = L.base()
    out = {"Gaussian": summary(b)}
    out["Student-t"] = summary(L.run(Dependence("student", L.R, nu=L.nu)), b)
    out["Student-t (nu=3)"] = summary(L.run(Dependence("student", L.R, nu=3.0)), b)
    eq = L.run(Dependence(corr=L.Req))
    cl = L.run(Dependence("clayton", L.Req, theta=L.theta))
    out["Equicorrelated"] = summary(eq, b)
    out["Clayton"] = summary(cl, eq)
    rng = np.random.default_rng(3)
    z = cp.sample_normal_scores("clayton", rng.standard_normal((2_000_000, 3)), rng, theta=L.theta)
    rho = cp.mean_offdiag(np.corrcoef(z.T))
    lim = L.run(Dependence(corr=cp.equicorrelation(rho)))
    out["Clayton limit"] = summary(lim, eq)
    out["Clayton vs limit"] = summary(cl, lim)
    out["clayton_score_corr"] = rho
    return out


def horizon(L):
    b = L.base()
    eq = L.run(Dependence(corr=L.Req))
    out = {"blocks": [1, 3, 6, 12, 36], "student": [], "clayton": []}
    for h in out["blocks"]:
        out["student"].append(summary(L.run(Dependence("student", L.R, nu=L.nu, block=h)), b))
        out["clayton"].append(summary(L.run(Dependence("clayton", L.Req, theta=L.theta, block=h)), eq))
    return out


def state(L):
    out = {"historical": L.state_vs_constant(L.states)}
    w = np.array(out["historical"]["occupancy"])
    avg = np.einsum("s,sij->ij", w, L.states)
    crisis = L.states.copy()
    crisis[0] = np.array(est.window_correlation(L.md, "2020-02-19", "2020-04-30")[0])
    out["crisis"] = L.state_vs_constant(crisis)
    out["crisis"]["gap"] = cp.mean_offdiag(crisis[0]) - cp.mean_offdiag(crisis[2])
    out["slopes"] = []
    for k in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        m = avg + k * (L.states - avg)
        if min(np.linalg.eigvalsh(a)[0] for a in m) < 0.01:
            continue
        r = out["historical"] if k == 1.0 else L.state_vs_constant(m)
        out["slopes"].append(dict(k=k, gap=cp.mean_offdiag(m[0]) - cp.mean_offdiag(m[2]),
                                  diff=r["diff"], diff_se=r["diff_se"], coupon_diff=r["coupon_diff"]))
    return out


def _jump_setup(L, lam):
    pars, err = calibrate_merton(L.surf, lam)
    M = CommonJumpModel(pars, lam, L.R)
    grid = np.linspace(0, 1, 201)
    ok = [t for t in grid if M.feasible(t)]
    return M, pars, err, ok


def jumps(L):
    out = {}
    q = L.market.quanto_loading(np.r_[0.0, L.reset.t_obs[:-1]], L.reset.t_obs)
    for lam in (0.1, 0.2, 0.3):
        M, pars, err, ok = _jump_setup(L, lam)
        lo, hi = float(min(ok)), float(max(ok))
        lo = np.ceil(lo * 20) / 20
        shares = np.unique(np.round(np.r_[lo, np.linspace(lo, hi, 6 if lam == 0.2 else 2)], 4))
        res = [L.P.price_from(M.sampler(t, L.reset.t_obs, q), L.n, 2026) for t in shares]
        out[str(lam)] = dict(pars=pars.tolist(), rmse=err, theta_min=float(min(ok)), theta_max=hi,
                             shares=shares.tolist(), runs=[summary(r, res[0]) for r in res])
    return out


def correlation(L):
    b, out = L.base(), {"shifts": [-0.2, -0.1, 0.1, 0.2], "runs": []}
    off = 1 - np.eye(3)
    for s in out["shifts"]:
        out["runs"].append(summary(L.run(Dependence(corr=L.R + s * off)), b))
    return out


def bridge(L):
    """From the simplest model to the full one, for the traded certificate."""
    dep = Dependence(corr=L.R)
    mk = lambda **k: Market(L.md, rho_fx=L.rho_fx, **k)
    runs = [("Flat volatility, riskless discounting",
             L.run(dep, Pricer(mk(credit=False, quanto=False), L.seasoned, L.surf, smile=False))),
            ("Volatility smile", L.run(dep, Pricer(mk(credit=False, quanto=False), L.seasoned, L.surf))),
            ("Quanto adjustment", L.run(dep, Pricer(mk(credit=False), L.seasoned, L.surf))),
            ("Issuer credit", L.base("S")),
            ("State-dependent correlation", L.run(L.state_dep(L.states), L.S))]
    out, prev = [], None
    for name, r in runs:
        out.append(dict(name=name, value=r.value, se=r.se,
                        step=None if prev is None else difference(r, prev)[0],
                        step_se=None if prev is None else difference(r, prev)[1]))
        prev = r
    wide = L.run(dep, Pricer(mk(credit_bump=0.005), L.seasoned, L.surf))
    return dict(steps=out, quote=L.md.quote, p_first=float(np.mean(L.base("S").call == 1)),
                credit50=difference(wide, L.base("S"))[0])


def greeks(L):
    dep, out = Dependence(corr=L.R), {}
    for w in ("S", "P"):
        pr = getattr(L, w)
        g = dict(delta=[], vega=[], cega=[])
        for i in range(3):
            v = []
            for s in (1.01, 0.99):
                m = Market(L.md, rho_fx=L.rho_fx)
                m.spot = m.spot.copy()
                m.spot[i] *= s
                v.append(L.run(dep, Pricer(m, pr.cert, L.surf, lv=pr.lv)))
            d = difference(*v)
            g["delta"].append((d[0] / 2, d[1] / 2))
        for i in range(3):
            v = []
            for s in (0.01, -0.01):
                sh = [0.0] * 3
                sh[i] = s
                v.append(L.run(dep, Pricer(L.market, pr.cert, build_surfaces(L.md, sh))))
            d = difference(*v)
            g["vega"].append((d[0] / 2, d[1] / 2))
        for i, j in cp.PAIRS:
            v = []
            for s in (0.05, -0.05):
                R = L.R.copy()
                R[i, j] += s
                R[j, i] += s
                v.append(L.run(Dependence(corr=R), pr))
            d = difference(*v)
            g["cega"].append((d[0], d[1]))              # per +10 correlation points
        up, dn = (L.run(dep, Pricer(Market(L.md, rho_fx=L.rho_fx, credit_bump=s), pr.cert, L.surf,
                                    lv=pr.lv)) for s in (0.001, -0.001))
        d = difference(up, dn)
        g["credit"] = (d[0] / 2, d[1] / 2)              # per +10 bp
        out[w] = g
    return out


def barriers(L):
    lam = 0.2
    M, _, _, ok = _jump_setup(L, lam)
    lo = np.ceil(min(ok) * 20) / 20
    q = L.market.quanto_loading(np.r_[0.0, L.reset.t_obs[:-1]], L.reset.t_obs)
    out = {"barrier": [0.4, 0.5, 0.6, 0.7], "rows": []}
    off = 1 - np.eye(3)
    for b in out["barrier"]:
        p = Pricer(L.market, L.reset.with_barrier(b), L.surf, lv=L.P.lv)
        base = L.run(Dependence(corr=L.R), p)
        c1, c0 = (L.run(Dependence(corr=L.R + s * off), p) for s in (0.1, -0.1))
        j1, j0 = (p.price_from(M.sampler(t, L.reset.t_obs, q), L.n, 2026) for t in (max(ok), lo))
        st = L.state_vs_constant(L.states, p)
        out["rows"].append(dict(barrier=b, base=summary(base), corr=summary(c1, c0),
                                jump=summary(j1, j0), state=st))
    return out


def stress(L):
    px = L.md.prices[list(ASSETS)]
    shock = (px.loc["2020-03-23"] / px.loc["2020-02-19"]).values.astype(float)
    crisis = est.window_correlation(L.md, "2020-02-19", "2020-04-30")[0]
    out = {"shock": (shock - 1).tolist()}
    for w in ("S", "P"):
        pr, b = getattr(L, w), L.base(w)
        m = Market(L.md, rho_fx=L.rho_fx)
        m.spot = m.spot * shock
        hot = build_surfaces(L.md, (0.10,) * 3)
        rows = [("spot", L.run(Dependence(corr=L.R), Pricer(m, pr.cert, L.surf, lv=pr.lv))),
                ("spot+vol", L.run(Dependence(corr=L.R), Pricer(m, pr.cert, hot))),
                ("spot+vol+corr", L.run(Dependence(corr=crisis), Pricer(m, pr.cert, hot)))]
        out[w] = {k: summary(r, b) for k, r in rows}
    return out


def seasoned(L):
    """Dependence effects on the traded certificate."""
    b, m = L.base("S"), len(L.seasoned.t_obs)
    eq = L.run(Dependence(corr=L.Req), L.S)
    M, _, _, ok = _jump_setup(L, 0.2)
    lo = np.ceil(min(ok) * 20) / 20
    q = L.market.quanto_loading(np.r_[0.0, L.seasoned.t_obs[:-1]], L.seasoned.t_obs)
    j1, j0 = (L.S.price_from(M.sampler(t, L.seasoned.t_obs, q), L.n, 2026) for t in (max(ok), lo))
    return {"Student-t": summary(L.run(Dependence("student", L.R, nu=L.nu), L.S), b),
            "Student-t full": summary(L.run(Dependence("student", L.R, nu=L.nu, block=m), L.S), b),
            "Clayton": summary(L.run(Dependence("clayton", L.Req, theta=L.theta), L.S), eq),
            "Clayton full": summary(L.run(Dependence("clayton", L.Req, theta=L.theta, block=m), L.S), eq),
            "state": L.state_vs_constant(L.states, L.S), "jumps": summary(j1, j0)}


def robustness(L):
    b, dep, out = L.base(), Dependence(corr=L.R), {}
    fine = Pricer(L.market, L.reset, L.surf, steps=8)
    r = L.run(dep, fine)
    out["steps8"] = dict(value=r.value, se=r.se)
    t = L.run(Dependence("student", L.R, nu=L.nu), fine)
    out["steps8_student"] = dict(zip(("diff", "se"), difference(t, r)))
    s = L.P.price(dep, L.n, seed=4)
    out["seed"] = dict(value=s.value, se=s.se)
    k = [r for r in (25, 50, 100, 200, 400, 1000) if r * 1000 <= L.n]
    pv = b.pv
    out["convergence"] = [(q * 1000, float(pv[:q * 1000].mean())) for q in k]
    return out


ALL = dict(estimation=estimation, baseline=baseline, copulas=copulas, horizon=horizon, state=state,
           jumps=jumps, correlation=correlation, bridge=bridge, greeks=greeks, barriers=barriers,
           stress=stress, seasoned=seasoned, robustness=robustness)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*", choices=list(ALL))
    a = ap.parse_args()
    n = 100_000 if a.quick else 1_000_000
    lab = Lab(n // CHUNK * CHUNK)
    out = OUT / "quick" if a.quick else OUT          # quick runs never overwrite the paper's
    out.mkdir(exist_ok=True, parents=True)
    for name in a.only or ALL:
        t = time.time()
        res = ALL[name](lab)
        (out / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
        print(f"{name:12s} {time.time() - t:7.1f}s", flush=True)
