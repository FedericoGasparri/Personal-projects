"""Writes every number quoted in the paper as LaTeX macros and table bodies."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from woac import estimation as est                                      # noqa: E402
from woac.data import ASSETS, STRIKE_DATE, VALUATION_DATE, load_market_data   # noqa: E402
from woac.localvol import build_surfaces                                # noqa: E402
from woac.market import Market                                          # noqa: E402

RES, OUT = ROOT / "results", ROOT / "paper" / "generated"
OUT.mkdir(parents=True, exist_ok=True)
L = {p.stem: json.loads(p.read_text()) for p in RES.glob("*.json")}
M = {}


def f(x, d=2, sign=False):
    x = round(float(x), d) + 0.0
    return f"${x:{'+' if sign else ''}.{d}f}$" if (x < 0 or sign) else f"{x:.{d}f}"


def put(name, x, d=2, sign=False):
    M[name] = f(x, d, sign)


def table(name, rows):
    (OUT / f"{name}.tex").write_text("\n".join(" & ".join(r) + r" \\" for r in rows) + "\n")


md = load_market_data()
e, b, c, h = L["estimation"], L["baseline"], L["copulas"], L["horizon"]
s, j, r, g = L["state"], L["jumps"], L["correlation"], L["bridge"]
gk, bar, st, se, rb = L["greeks"], L["barriers"], L["stress"], L["seasoned"], L["robustness"]
mean3 = lambda m: (m[0][1] + m[1][2] + m[0][2]) / 3

# ---------------------------------------------------------------- inputs
names, ccy = ("Apple", "Microsoft", "SAP"), ("USD", "USD", "EUR")
surf, mk = build_surfaces(md), Market(md)
rows = []
for i, a in enumerate(ASSETS):
    k0, s0 = md.prices.loc[STRIKE_DATE, a], md.prices.loc[VALUATION_DATE, a]
    rows.append([names[i], ccy[i], f(k0), f(s0), f(100 * s0 / k0, 1), f(mk.forward(a, 2.0)),
                 f(100 * surf[i].implied_vol(np.log(0.5), 2.0), 1), f(100 * surf[i].implied_vol(0.0, 2.0), 1),
                 f(e["rho_fx"][i])])
table("inputs", rows)
labels = ("Apple--Microsoft", "Microsoft--SAP", "Apple--SAP")
idx = ((0, 1), (1, 2), (0, 2))
table("states", [[labels[n], f(e["R"][p][q])] + [f(m[p][q]) for m in e["states"]] + [f(e["crisis"][p][q])]
                 for n, (p, q) in enumerate(idx)]
      + [["Average", f(mean3(e["R"]))] + [f(v) for v in e["state_mean"]] + [f(e["crisis_mean"])]])
table("fits", [[n] + [f(e[w]["fit"][k]["loglik"], 1) if m == "loglik" else f(e[w]["fit"][k][m], 1)
                      for w in ("raw", "filtered") for m in ("loglik", "aic", "bic")]
               for n, k in (("Gaussian", "Gaussian"), ("Student-$t$", "Student-t"), ("Clayton", "Clayton"))])
put("nuHat", e["nu"], 1); put("nuMin", min(e["raw"]["nu"]), 1); put("nuMax", max(e["raw"]["nu"]), 1)
put("nuFilt", np.mean(e["filtered"]["nu"]), 1); put("tauBar", e["tau"]); put("thetaBar", e["theta"])
put("thetaML", np.mean(e["raw"]["theta_ml"])); put("rhoEq", e["rho_eq"]); put("rhoBar", mean3(e["R"]))
M["nObs"] = str(e["raw"]["n"])
put("gap", e["gap"]); put("gapLo", e["gap_ci"][0]); put("gapHi", e["gap_ci"][1])
put("gapEx", e["gap_ex"]); put("gapExLo", e["gap_ex_ci"][0]); put("gapExHi", e["gap_ex_ci"][1])
put("rhoLo", e["mean_ci"][0]); put("rhoHi", e["mean_ci"][1])
M["crashN"] = str(e["n_crashes"]); put("crashShare", 100 * e["crash_share"], 0)
put("crisisMean", e["crisis_mean"])
put("cutLo", 100 * e["cuts"][0], 1); put("cutHi", 100 * e["cuts"][1], 1)
put("rollLast", est.rolling_correlation(md).iloc[-1])
q5 = int(np.argmin(np.abs(np.array(e["tail_q"]) - 0.05)))
put("tailEmp", e["tail_emp"][q5]); put("tailG", e["tails"]["Gaussian"][q5])
put("tailT", e["tails"]["Student-t"][q5]); put("tailC", e["tails"]["Clayton"][q5])
put("scoreT", np.max(np.abs(np.array(e["tails"]["Student-t_score_corr"]) - np.array(e["R"]))), 3)
put("scoreC", c["clayton_score_corr"], 3)

# -------------------------------------------------------------- results
for k, w in (("P", "Reset"), ("S", "Traded")):
    put(f"val{w}", b[k]["value"]); put(f"se{w}", b[k]["se"], 3); put(f"cpn{w}", b[k]["coupon"], 1)
    put(f"call{w}", 100 * b[k]["p_call"], 0); put(f"loss{w}", 100 * b[k]["p_loss"], 0)
    put(f"life{w}", b[k]["life"], 1 if k == "P" else 2)
    put(f"flat{w}", b[k + "_flat"]["value"]); put(f"smile{w}", -b[k + "_flat"]["diff"], sign=True)
    put(f"smileAbs{w}", b[k + "_flat"]["diff"]); put(f"cpnFlat{w}", b[k + "_flat"]["coupon"], 1)


def line(name, x, diff=True):
    return [name, f(x["value"]), f"({f(x['se'], 3)})", (f(x["diff"], 2, True) if diff else "--"),
            (f"({f(x['diff_se'], 3)})" if diff else ""), f(x["coupon"]),
            f(100 * x["p_call"], 1), f(100 * x["p_loss"], 1)]


table("copulas", [line("Gaussian, $R$", c["Gaussian"], False),
                  line(r"Student-$t$, $R$, $\nu=\nuHat$", c["Student-t"]),
                  line(r"Student-$t$, $R$, $\nu=3$", c["Student-t (nu=3)"]), [r"\addlinespace Gaussian, one correlation",
                  *line("", c["Equicorrelated"])[1:]], line(r"Clayton, $\theta=\thetaBar$", c["Clayton"])])
put("dT", c["Student-t"]["diff"], sign=True); put("dTse", c["Student-t"]["diff_se"], 3)
put("dTthree", c["Student-t (nu=3)"]["diff"], sign=True)
put("dC", c["Clayton"]["diff"], sign=True); put("dClim", c["Clayton limit"]["diff"], sign=True)
put("dCAbs", c["Clayton"]["diff"])
for n, k in enumerate(("One", "Three", "Six", "Twelve", "Full")):
    put(f"hT{k}", h["student"][n]["diff"]); put(f"hC{k}", h["clayton"][n]["diff"])
put("hTcpn", -100 * h["student"][-1]["coupon_diff"], 0); put("hCcpn", -100 * h["clayton"][-1]["coupon_diff"], 0)
H = s["historical"]
put("dState", H["diff"]); put("dStateSe", H["diff_se"], 3); put("dStateBp", -100 * H["coupon_diff"], 0)
put("dCrisis", s["crisis"]["diff"]); put("gapCrisis", s["crisis"]["gap"])
slope = H["diff"] / e["gap"]
put("dStateHi", np.interp(e["gap_ci"][1], [x["gap"] for x in s["slopes"]], [x["diff"] for x in s["slopes"]]))
put("dStateLo", slope * max(e["gap_ci"][0], 0))
M["occ"] = ", ".join(f"{100 * x:.0f}" for x in H["occupancy"][:2]) + f" and {100 * H['occupancy'][2]:.0f}"
J = j["0.2"]
put("dJump", J["runs"][-1]["diff"]); put("dJumpSe", J["runs"][-1]["diff_se"], 2)
put("dJumpBp", -100 * J["runs"][-1]["coupon_diff"], 0); put("thMin", 100 * J["shares"][0], 0)
put("jLow", J["runs"][0]["value"]); put("jHigh", J["runs"][-1]["value"])
put("jlossLow", 100 * J["runs"][0]["p_loss"], 1); put("jlossHigh", 100 * J["runs"][-1]["p_loss"], 1)
put("dJumpA", j["0.1"]["runs"][-1]["diff"]); put("dJumpC", j["0.3"]["runs"][-1]["diff"])
put("thMinA", 100 * j["0.1"]["shares"][0], 0); put("thMinC", 100 * j["0.3"]["shares"][0], 0)
put("jrmseLo", min(J["rmse"]), 1); put("jrmseHi", max(J["rmse"]), 1)
table("jumps", [[names[i], f(100 * p[0], 1), f(p[1]), f(p[2]), f(100 * (np.exp(p[1] + p[2] ** 2 / 2) - 1), 0),
                 f(J["rmse"][i])] for i, p in enumerate(J["pars"])])
for k, x in zip(("MM", "M", "P", "PP"), r["runs"]):
    put(f"corr{k}", x["diff"], sign=True)
put("corrAvg", (r["runs"][2]["diff"] - r["runs"][1]["diff"]) / 2)

# ---------------------------------------------------------- traded product
rows = []
for x in g["steps"]:
    rows.append([x["name"], "" if x["step"] is None else f(x["step"], 2, True), f(x["value"])])
table("bridge", rows)
put("quoteBid", g["quote"][0]); put("quoteAsk", g["quote"][1]); mid = sum(g["quote"]) / 2; put("quoteMid", mid)
full = g["steps"][-1]["value"]
put("valFull", full); put("gapMid", mid - full); put("gapBid", g["quote"][0] - full)
put("pFirst", 100 * g["p_first"], 0); put("creditFifty", g["credit50"], sign=True)
move = 100 * (surf[2].surface_spot / md.prices.loc[VALUATION_DATE, "SAP"] - 1)
put("sapMove", move, 1); put("sapSpot", surf[2].surface_spot)
put("sapEffect", move * gk["S"]["delta"][2][0]); put("valAdj", full + move * gk["S"]["delta"][2][0])
put("gapAdj", mid - full - move * gk["S"]["delta"][2][0])
put("sT", se["Student-t"]["diff"], sign=True); put("sTfull", se["Student-t full"]["diff"], sign=True)
put("sC", se["Clayton"]["diff"], sign=True); put("sCfull", se["Clayton full"]["diff"], sign=True)
put("sState", se["state"]["diff"], sign=True); put("sJump", se["jumps"]["diff"], sign=True)
rows = []
for t, k in (("Spot, $+1\\%$", "delta"), ("Implied volatility, $+1$ point", "vega")):
    rows += [[t if i == 0 else "", names[i]] + [f(gk[w][k][i][0], 2, True) for w in ("S", "P")] for i in range(3)]
rows[3][0] = r"\addlinespace " + rows[3][0]
for n in range(3):
    rows.append([r"\addlinespace Correlation, $+0.10$" if n == 0 else "", labels[n]]
                + [f(gk[w]["cega"][n][0], 2, True) for w in ("S", "P")])
rows.append([r"\addlinespace Issuer spread, $+10$ bp", ""] + [f(gk[w]["credit"][0], 2, True) for w in ("S", "P")])
table("greeks", rows)
for w, n in (("S", "Traded"), ("P", "Reset")):
    put(f"vega{n}", sum(x[0] for x in gk[w]["vega"]), sign=True)
    put(f"cega{n}", sum(x[0] for x in gk[w]["cega"]), sign=True)
sh = st["shock"]
M["shock"] = ", ".join(f"${100 * x:.0f}\\%$" for x in sh[:2]) + f" and ${100 * sh[2]:.0f}\\%$"
rows = []
for n, k in (("Spot shock", "spot"), ("\\quad and volatility $+10$ points", "spot+vol"),
             ("\\quad and spring-2020 correlation", "spot+vol+corr")):
    rows.append([n] + [x for w in ("S", "P") for x in (f(st[w][k]["value"], 1), f(st[w][k]["diff"], 1, True))])
table("stress", rows)
put("stressCorrS", st["S"]["spot+vol+corr"]["value"] - st["S"]["spot+vol"]["value"], 1)
put("stressCorrP", st["P"]["spot+vol+corr"]["value"] - st["P"]["spot+vol"]["value"], 1)
hedge = sum(d[0] * 100 * x for d, x in zip(gk["P"]["delta"], sh))
put("hedgePnlAbs", abs(hedge), 1); put("spotLoss", st["P"]["spot"]["diff"], 1)
put("barJumpLo", min(x["jump"]["diff"] for x in bar["rows"])); put("barJumpHi", max(x["jump"]["diff"] for x in bar["rows"]))
put("barCorrLo", bar["rows"][0]["corr"]["diff"]); put("barCorrHi", bar["rows"][-1]["corr"]["diff"])
put("barCpnLo", bar["rows"][0]["base"]["coupon"], 1); put("barCpnHi", bar["rows"][-1]["base"]["coupon"], 1)
put("stepsEight", rb["steps8"]["value"]); put("stepsEightDiff", rb["steps8"]["value"] - b["P"]["value"], sign=True)
put("seedVal", rb["seed"]["value"]); put("stepsT", rb["steps8_student"]["diff"], sign=True)

(OUT / "numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()) + "\n")
print(len(M), "macros written")
