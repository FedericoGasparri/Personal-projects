"""Draws the figures of the paper from the stored results."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates                                      # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402
import numpy as np                                                     # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from woac import estimation as est                                     # noqa: E402
from woac.data import ASSETS, STRIKE_DATE, load_market_data            # noqa: E402
from woac.localvol import Y_GRID, build_surfaces                       # noqa: E402

RES, FIG = ROOT / "results", ROOT / "paper" / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SEQ = ["#8fbdf0", "#257de0", "#0f3f78"]
COST = 0.82

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": "#9c9c9c",
    "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "legend.frameon": False, "lines.linewidth": 1.5,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5})
PCT = "%"
EUR = "EUR"


def load(name):
    return json.loads((RES / f"{name}.json").read_text())


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def product(md):
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    p = md.prices.loc[STRIKE_DATE:, list(ASSETS)].dropna()
    p = 100 * p / p.iloc[0]
    for a, c in zip(ASSETS, (BLUE, ORANGE, AQUA)):
        ax.plot(p.index, p[a], color=c, lw=1.3, label={"AAPL": "Apple", "MSFT": "Microsoft"}.get(a, a))
    s = md.schedule.dropna()
    ax.step(s.obs, 100 * s.trigger, where="post", color=INK, lw=1.3)
    ax.text(s.obs.iloc[8], 98.5, "Autocall trigger", fontsize=8, va="bottom")
    ax.plot([STRIKE_DATE, md.schedule.obs.iloc[-1]], [50, 50], color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(s.obs.iloc[8], 52, "Coupon barrier and capital barrier", fontsize=8, va="bottom")
    ax.axvline(p.index[-1], color=MUTED, lw=0.8, ls=":")
    ax.text(p.index[-1], 146, " Valuation date", fontsize=8, color=MUTED, va="top")
    ax.set(ylim=(40, 147), ylabel=f"Level ({PCT} of initial fixing)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="upper right", ncols=3, bbox_to_anchor=(1.0, 1.02))
    save(fig, "product")


def smiles(md):
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.2), sharey=True)
    y = np.linspace(np.log(0.4), np.log(1.5), 120)
    for ax, s, a in zip(axs, build_surfaces(md), ("Apple", "Microsoft", "SAP")):
        for t0, c in zip((0.5, 1.0, 2.0), SEQ):
            j = int(np.argmin(np.abs(s.t - t0)))
            k = np.log(s.strikes * s.surface_spot / s.fwd[j])
            ax.plot(100 * np.exp(y), 100 * s.implied_vol(y, s.t[j]), color=c, lw=1.3,
                    label=f"{s.t[j]:.1f} years")
            ax.plot(100 * np.exp(k), 100 * s.vol[j], "o", color=c, ms=2.8, mew=0)
        ax.set_title(a, loc="left")
        ax.set_xlabel(f"Strike ({PCT} of forward)")
        ax.set_xticks([50, 75, 100, 125, 150])
    axs[0].set_ylabel(f"Implied volatility ({PCT})")
    axs[2].legend(loc="upper right")
    fig.tight_layout(w_pad=1)
    save(fig, "smiles")


def evidence(md, e):
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.35), width_ratios=(1.5, 1))
    r = est.rolling_correlation(md)
    axs[0].plot(r.index, r, color=BLUE, lw=1.2)
    axs[0].axhline(np.mean([e["pearson"][0][1], e["pearson"][1][2], e["pearson"][0][2]]),
                   color=INK, lw=0.9, ls=(0, (4, 3)))
    axs[0].text(r.index[-1], np.mean([e["pearson"][0][1], e["pearson"][1][2], e["pearson"][0][2]]) + 0.015,
                "Ten-year average", fontsize=8, ha="right", va="bottom",
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
    axs[0].set(ylabel="Average pairwise correlation", ylim=(0, 0.95))
    axs[0].set_title("(a) Rolling 120-day window", loc="left")
    m, ci = np.array(e["state_mean"]), np.array(e["state_ci"])
    axs[1].errorbar(range(3), m, yerr=[m - ci[:, 0], ci[:, 1] - m], fmt="o", color=BLUE, ms=5,
                    capsize=3, lw=1.2)
    for i, v in enumerate(m):
        axs[1].text(i + 0.1, v, f"{v:.2f}", fontsize=8, va="center")
    axs[1].set(xticks=range(3), xticklabels=["After falls", "Middle", "After rises"],
               xlim=(-0.4, 2.6), ylim=(0.3, 0.75))
    axs[1].grid(axis="x", visible=False)
    axs[1].set_title("(b) By trailing 60-day return", loc="left")
    fig.tight_layout(w_pad=1.2)
    save(fig, "evidence")


def tails(e):
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    q = 100 * np.array(e["tail_q"])
    ax.plot(q, e["tail_emp"], "o", color=INK, ms=3.5, label="Data")
    for n, c in (("Gaussian", BLUE), ("Student-t", ORANGE), ("Clayton", AQUA)):
        ax.plot(q, e["tails"][n], color=c, label="Student-$t$" if n == "Student-t" else n)
    ax.set(xlabel=f"Quantile level $q$ ({PCT})", ylabel=r"$\Pr(U_i\leq q \mid U_j\leq q)$",
           ylim=(0, 0.65), xlim=(1, 20.5))
    ax.legend(ncols=2, loc="lower right")
    save(fig, "tails")


def horizon(h):
    fig, ax = plt.subplots(figsize=(4.9, 2.6))
    x = np.arange(len(h["blocks"]))
    for k, c, n in (("clayton", AQUA, "Clayton"), ("student", ORANGE, "Student-$t$")):
        y = np.array([r["diff"] for r in h[k]])
        s = np.array([1.96 * r["diff_se"] for r in h[k]])
        ax.errorbar(x, y, yerr=s, color=c, marker="o", ms=4.5, capsize=2.5)
        ax.text(x[-1] + 0.12, y[-1], n, fontsize=8, va="center")
    ax.axhline(COST, color=INK, lw=0.9, ls=(0, (4, 3)))
    ax.text(0, COST + 0.05, "Cost, 0.82", fontsize=8, va="bottom")
    ax.axhline(0, color="#9c9c9c", lw=0.7)
    ax.set(xticks=x, xticklabels=["1", "3", "6", "12", "36"], xlim=(-0.2, 4.85),
           xlabel="Time spanned by one copula draw (months)",
           ylabel=f"Change in value ({EUR} per 100)")
    ax.grid(axis="x", visible=False)
    save(fig, "horizon")


def dynamic(e, s, j):
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.5))
    ax = axs[0]
    g = np.r_[0, [r["gap"] for r in s["slopes"]]]
    y = np.r_[0, [r["diff"] for r in s["slopes"]]]
    ax.axvspan(*e["gap_ci"], color=BLUE, alpha=0.12, lw=0)
    ax.plot(g, y, color=BLUE, marker="o", ms=3.5)
    ax.plot(s["historical"]["diff"] * 0 + e["gap"], s["historical"]["diff"], "o", color=BLUE, ms=7,
            mec="white", mew=1)
    ax.annotate("Estimate", (e["gap"], s["historical"]["diff"]), xytext=(e["gap"] - 0.01, 0.52),
                fontsize=8, ha="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.plot(s["crisis"]["gap"], s["crisis"]["diff"], "D", color=ORANGE, ms=5)
    ax.annotate("Spring 2020", (s["crisis"]["gap"], s["crisis"]["diff"]), xytext=(-7, 3),
                textcoords="offset points", fontsize=8, ha="right")
    ax.set(xlabel="Correlation after falls minus after rises", ylim=(0, 1.0), xlim=(0, 0.45),
           ylabel=f"Change in value ({EUR} per 100)")
    ax.set_title("(a) State-dependent correlation", loc="left")
    ax = axs[1]
    for lam, c in (("0.1", SEQ[0]), ("0.2", SEQ[1]), ("0.3", SEQ[2])):
        r = j[lam]
        ax.errorbar(100 * np.array(r["shares"]), [v["diff"] for v in r["runs"]],
                    yerr=[1.96 * v["diff_se"] for v in r["runs"]], color=c, marker="o", ms=3.5, capsize=2)
    ax.text(97, j["0.1"]["runs"][-1]["diff"] + 0.03, r"$\lambda=0.1$", fontsize=8, ha="right", va="bottom")
    ax.text(103, j["0.2"]["runs"][-1]["diff"], r"$0.2$", fontsize=8, va="center")
    ax.text(103, j["0.3"]["runs"][-1]["diff"], r"$0.3$", fontsize=8, va="center")
    ax.set(xlabel=f"Share of crashes that are common ({PCT})", xlim=(10, 112),
           xticks=[20, 40, 60, 80, 100], ylim=(-0.15, 3.0))
    ax.set_title("(b) Common against isolated crashes", loc="left")
    fig.tight_layout(w_pad=1.4)
    save(fig, "dynamic")


def ranking(b, c, h, s, j, r):
    rows = [("Volatility smile", -b["P_flat"]["diff"]),
            ("Correlation level, $\\pm0.10$", (r["runs"][1]["diff"], r["runs"][2]["diff"])),
            ("Clayton, 36-month draw", h["clayton"][-1]["diff"]),
            ("Common against isolated crashes", j["0.2"]["runs"][-1]["diff"]),
            ("Student-$t$, 36-month draw", h["student"][-1]["diff"]),
            ("Clayton, monthly draw", c["Clayton"]["diff"]),
            ("State-dependent correlation", s["historical"]["diff"]),
            ("Student-$t$, monthly draw", c["Student-t"]["diff"])]
    fig, ax = plt.subplots(figsize=(6.0, 2.75))
    ax.axvspan(-COST, COST, color="#eeeeee", lw=0)
    ax.text(0, -0.95, "Within the disclosed cost of 0.82", fontsize=8, ha="center", color=MUTED)
    for i, (n, v) in enumerate(rows):
        lo, hi = v if isinstance(v, tuple) else (min(v, 0), max(v, 0))
        ax.barh(i, hi - lo, left=lo, height=0.55, color=BLUE)
        if isinstance(v, tuple):
            ax.text(lo - 0.06, i, f"${lo:+.2f}$", ha="right", va="center", fontsize=8)
            ax.text(hi + 0.06, i, f"${hi:+.2f}$", ha="left", va="center", fontsize=8)
        else:
            ax.text(v + (0.06 if v >= 0 else -0.06), i, f"${v:+.2f}$", va="center",
                    ha="left" if v >= 0 else "right", fontsize=8)
    ax.axvline(0, color="#9c9c9c", lw=0.8)
    ax.set(yticks=range(len(rows)), yticklabels=[x[0] for x in rows], ylim=(len(rows) - 0.5, -1.4),
           xlim=(-5.2, 3.2), xlabel=f"Change in value ({EUR} per 100)")
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.grid(axis="y", visible=False)
    save(fig, "ranking")


def barriers(b):
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.4))
    x = 100 * np.array(b["barrier"])
    axs[0].plot(x, [r["base"]["coupon"] for r in b["rows"]], color=BLUE, marker="o", ms=4)
    for u, r in zip(x, b["rows"]):
        axs[0].text(u, r["base"]["coupon"] + 0.9, f"{r['base']['coupon']:.1f}", fontsize=8, ha="center")
    axs[0].set(ylabel=f"Fair coupon ({PCT} per year)", ylim=(0, 26))
    axs[0].set_title("(a) Fair coupon, baseline model", loc="left")
    for key, c, n in (("corr", BLUE, r"Correlation, $+0.20$"), ("jump", ORANGE, "Common against isolated crashes"),
                      ("state", AQUA, "State-dependent correlation")):
        axs[1].plot(x, [r[key]["diff"] for r in b["rows"]], color=c, marker="o", ms=4, label=n)
    axs[1].set(ylabel=f"Change in value ({EUR} per 100)", ylim=(0, 5.2))
    axs[1].set_title("(b) Value at stake in dependence", loc="left")
    axs[1].legend(loc="upper left", fontsize=7.5)
    for ax in axs:
        ax.set(xlabel=f"Barrier ({PCT} of initial fixing)", xticks=x, xlim=(36, 74))
    fig.tight_layout(w_pad=1.4)
    save(fig, "barriers")


if __name__ == "__main__":
    if "--quick" in sys.argv:
        RES = RES / "quick"
        FIG = RES / "figures"
    FIG.mkdir(parents=True, exist_ok=True)
    md, e = load_market_data(), load("estimation")
    product(md)
    smiles(md)
    evidence(md, e)
    tails(e)
    horizon(load("horizon"))
    dynamic(e, load("state"), load("jumps"))
    ranking(load("baseline"), load("copulas"), load("horizon"), load("state"), load("jumps"),
            load("correlation"))
    barriers(load("barriers"))
    print("figures written to", FIG)
