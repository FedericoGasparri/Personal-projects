"""Prices the certificate from the command line.

Examples
    python scripts/price_certificate.py
    python scripts/price_certificate.py --contract reset --model student --nu 4 --block 12
    python scripts/price_certificate.py --contract reset --model clayton --paths 200000
    python scripts/price_certificate.py --contract reset --barrier 0.6 --corr-shift 0.1
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from woac import copulas as cp, estimation as est                       # noqa: E402
from woac.data import load_market_data                                  # noqa: E402
from woac.engine import CHUNK, Dependence, Pricer                       # noqa: E402
from woac.market import Market                                          # noqa: E402
from woac.product import reset_certificate, seasoned_certificate        # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--contract", choices=["traded", "reset"], default="traded")
ap.add_argument("--model", choices=["gaussian", "student", "clayton", "state"], default="gaussian")
ap.add_argument("--nu", type=float, default=4.8, help="degrees of freedom (student)")
ap.add_argument("--block", type=int, default=1, help="months covered by one copula draw")
ap.add_argument("--barrier", type=float, default=0.5)
ap.add_argument("--corr-shift", type=float, default=0.0)
ap.add_argument("--paths", type=int, default=200_000)
ap.add_argument("--seed", type=int, default=2026)
a = ap.parse_args()

md = load_market_data()
market = Market(md, rho_fx=est.fx_correlation(md))
cert = (reset_certificate if a.contract == "reset" else seasoned_certificate)(md).with_barrier(a.barrier)
R = est.base_correlation(md) + a.corr_shift * (1 - np.eye(3))
if a.model == "clayton":
    tau = cp.mean_offdiag(cp.kendall_matrix(est.five_day_returns(md).values))
    dep = Dependence("clayton", cp.equicorrelation(np.sin(np.pi * tau / 2)),
                     theta=cp.clayton_theta(tau), block=a.block)
elif a.model == "state":
    mats, cuts, _ = est.state_correlations(est.state_sample(md))
    dep = Dependence("state", corr_states=mats, cuts=cuts)
else:
    dep = Dependence(a.model, R, nu=a.nu, block=a.block)

r = Pricer(market, cert).price(dep, max(a.paths // CHUNK, 1) * CHUNK, a.seed)
print(f"Contract            {a.contract}")
print(f"Dependence          {a.model}")
print(f"Value               {r.value:8.3f}   (s.e. {r.se:.3f})")
print(f"Fair coupon         {r.fair_coupon():8.2f}%  a year")
print(f"Autocall prob.      {100 * r.p_call:8.1f}%")
print(f"Capital-loss prob.  {100 * r.p_loss:8.1f}%")
