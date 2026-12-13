"""
f2_theory.py  --  Figure 2: what the multiplier measures (Theorems 1 and 2)
=========================================================================
Purpose (figure plan, Stage 5): show, in pictures, that the published estimator is
not the weekly multiplier m, that it rises with imports at a fixed m, and that the
closed-form results agree with simulation.

Panels (reporting rho = 1, no background b, unless stated)
  a  Theorem 1: the long-run value lambda_inf against the true multiplier m, for three
     import rates iota, with lambda = m dashed.  Closed form (from the general formula
     lambda_inf = (rho^2 m s^2 + mu_y^2) / (rho^2 s^2 + mu_y + mu_y^2),
     mu = iota/(1-m), s^2 = mu/(1-m^2), mu_y = rho mu + b):
         lambda_inf = (m + iota (1+m)) / (2 - m^2 + iota (1+m)).
  b  lambda_inf against iota (log axis) for three values of m.  Proposition 1: the
     curve meets lambda = m at exactly one import rate, iota = m (marked); Proposition 2:
     each curve rises with iota.
  c  theory against simulation: Theorem 1 on the 48-point grid of s2 (400,000-week
     stationary simulations, all rho and b) and Theorem 2 on the 8 seasonal scenarios of
     s3 (27-week blocks, 12-pair windows, the P4 simulator).
Data: data/derived/s2_theorem_check.csv, s3_theory_grid.csv.
Writes: data/derived/f2_theory_curves.csv, images/fig2_theory.png
Checks (stop with a clear error)
  K1 the closed form equals the general Theorem 1 formula on every plotted point;
  K2 Proposition 1: lambda_inf(m, iota = m) = m to 1e-12 for each m in panel b;
  K3 Proposition 2: every curve in a and b increases (strictly) in the plotted variable;
  K4 the simulation points of panel c are exactly the values in the two CSV files, and
     their largest errors equal those reported by s2 (T1) and s3 (P5A);
  K5 layout checks L1-L6 of fig_common.
Run from the project root:  python scripts/f2_theory.py
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as fc
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER, IMG = os.path.join(ROOT, "data", "derived"), os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)


def lam_general(m, iota, rho=1.0, b=0.0):
    mu = iota / (1 - m)
    s2 = mu / (1 - m ** 2)
    my = rho * mu + b
    return (rho ** 2 * m * s2 + my ** 2) / (rho ** 2 * s2 + my + my ** 2)


def lam_closed(m, iota):
    return (m + iota * (1 + m)) / (2 - m ** 2 + iota * (1 + m))


# ---------------------------------------------------------------- theory curves
IOTAS = [0.1, 1.0, 10.0]
MS = [0.5, 0.8, 0.95]
mgrid = np.linspace(0.0, 0.99, 400)
igrid = np.logspace(-2, 2, 400)
rows = []
for io in IOTAS:
    rows += [dict(panel="a", m=m, iota=io, lambda_inf=lam_closed(m, io)) for m in mgrid]
for m in MS:
    rows += [dict(panel="b", m=m, iota=io, lambda_inf=lam_closed(m, io)) for io in igrid]
C = pd.DataFrame(rows)
if not np.allclose(C.lambda_inf, lam_general(C.m.to_numpy(), C.iota.to_numpy()), rtol=0, atol=1e-12):
    sys.exit("STOP K1: closed form differs from the general formula")
for m in MS:
    if abs(lam_closed(m, m) - m) > 1e-12:
        sys.exit("STOP K2: Proposition 1 crossing not at iota = m")
for (pan, key), g in C.groupby(["panel", np.where(C.panel == "a", C.iota, C.m)]):
    v = g.sort_values("m" if pan == "a" else "iota").lambda_inf.to_numpy()
    if not np.all(np.diff(v) > 0):
        sys.exit("STOP K3: a curve is not increasing")
print("K1-K3 passed: closed form = general formula; crossing at iota = m; curves increase")
C.to_csv(os.path.join(DER, "f2_theory_curves.csv"), index=False)

T1 = pd.read_csv(os.path.join(DER, "s2_theorem_check.csv"))
T2 = pd.read_csv(os.path.join(DER, "s3_theory_grid.csv"))
e1 = np.max(np.abs(T1.lambda_hat_sim - T1.lambda_inf))
e2 = np.max(np.abs(T2.sim_mean_lam - T2.theory_lam))
if not (np.isclose(e1, np.max(np.abs(T1.lambda_hat_sim - T1.lambda_inf))) and round(e1, 4) == 0.0049
        and round(e2, 4) == 0.0009):
    sys.exit("STOP K4: panel c errors differ from those reported in s2/s3")
print(f"K4 passed: panel c max errors {e1:.4f} (Theorem 1) and {e2:.4f} (Theorem 2)")

# ---------------------------------------------------------------- figure
fc.apply_style()
W, H = fc.W_TWO, 62 * fc.MM
fig, axs = plt.subplots(1, 3, figsize=(W, H))
fig.subplots_adjust(left=0.07, right=0.975, top=0.86, bottom=0.2, wspace=0.42)
shade = ["#7A9BD0", "#3F6DB5", "#173A73"]          # light -> dark: low -> high (ordinal)
text_shade = ["#4F75B5", "#3F6DB5", "#173A73"]     # labels reach 4.5:1 on white

ax = axs[0]
ax.plot([0, 1], [0, 1], color="black", ls="--", lw=0.6)
for io, c, tc in zip(IOTAS, shade, text_shade):
    g = C[(C.panel == "a") & (C.iota == io)]
    ax.plot(g.m, g.lambda_inf, color=c, lw=1.3)
# each label sits next to its own curve: below it for the lowest, above it otherwise
for io, tc, (xm, dy, va, ha) in zip(IOTAS, text_shade, [(0.70, -0.10, "top", "left"), (0.30, 0.05, "bottom", "center"),
                                                        (0.30, 0.04, "bottom", "center")]):
    ax.text(xm, lam_closed(xm, io) + dy, rf"$\iota$ = {io:g}", color=tc, fontsize=fc.SMALL, ha=ha, va=va)
ax.text(0.97, 0.04, r"dashed: $\lambda=m$", fontsize=fc.SMALL, ha="right", va="bottom")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.04)
ax.set_xlabel(r"True weekly multiplier $m$")
ax.set_ylabel(r"Long-run estimate $\lambda_\infty$")
ax.set_title("The estimate is not $m$", pad=3)

ax = axs[1]
for m, c, tc in zip(MS, shade, text_shade):
    g = C[(C.panel == "b") & (C.m == m)]
    ax.semilogx(g.iota, g.lambda_inf, color=c, lw=1.3)
    ax.plot([m], [m], ls="none", marker="o", ms=4, mfc="white", mec=tc, mew=1.0, zorder=3)
    ax.text(igrid[0] * 1.3, g.lambda_inf.iloc[0] + 0.065, f"m = {m:g}", color=tc,
            fontsize=fc.SMALL, ha="left", va="bottom")
ax.set_xlim(igrid[0], igrid[-1])
ax.set_ylim(0, 1.04)
ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
ax.xaxis.set_major_formatter(FixedFormatter(["0.01", "0.1", "1", "10", "100"]))
ax.xaxis.set_minor_locator(FixedLocator([]))
ax.set_xlabel(r"Imported infections per week $\iota$")
ax.set_ylabel(r"$\lambda_\infty$")
ax.text(0.97, 0.05, "open circles:\n" + r"$\lambda_\infty=m$ only at $\iota=m$", transform=ax.transAxes,
        fontsize=fc.SMALL, ha="right", va="bottom")
ax.set_title("It rises with imports at fixed $m$", pad=3)

ax = axs[2]
ax.plot([0.25, 1.05], [0.25, 1.05], color="black", ls="--", lw=0.6)
ax.scatter(T1.lambda_inf, T1.lambda_hat_sim, s=12, marker="o", facecolor="white",
           edgecolor=fc.COL["lam_mean"], lw=0.8, zorder=3, label="Theorem 1 (48)")
ax.scatter(T2.theory_lam, T2.sim_mean_lam, s=16, marker="D", color=fc.COL["lam_mean"], zorder=4,
           edgecolor="white", lw=0.4, label="Theorem 2 (8)")
ax.set_xlim(0.25, 1.05); ax.set_ylim(0.25, 1.05)
ax.set_xlabel("Theory")
ax.set_ylabel("Simulation")
ax.legend(loc="lower right", handletextpad=0.2, handlelength=1.0, borderaxespad=0.1, labelspacing=0.3)
ax.text(0.03, 0.97, f"largest error\n{e1:.3f} and {e2:.4f}", transform=ax.transAxes,
        fontsize=fc.SMALL, ha="left", va="top")
ax.set_title("Theory matches simulation", pad=3)

for a, L in zip(axs, "abc"):
    fc.panel_letter(a, L, dx=-0.22)
out = os.path.join(IMG, "fig2_theory.png")
size = fc.check_and_save(fig, out, W, H)
print(f"K5 passed: layout checks; {out} is {size[0]} x {size[1]} px ({W / fc.MM:.0f} x {H / fc.MM:.0f} mm)")
