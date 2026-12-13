"""
f3_ranking.py  --  Figure 3: does the estimate rank the susceptible pool in a seasonal epidemic?
==============================================================================================
Purpose (figure plan, Stage 5): show, where the truth is known, which estimator orders
seasons by their susceptible fraction, and that Theorem 2 predicts how well.

Simulation (s2b_pilot_simulation.py, unchanged): seasonally forced stochastic epidemic,
27-week quiet block per season, susceptible fraction s ~ U(0.25, 0.38) per season,
imports varying from season to season with coefficient of variation c.  300 simulated
sites x 20 seasons per scenario; for each site the Spearman rank correlation between
each estimator and the true s.

Panels: a  median about 30 reported cases per week; b  about 250 per week (the two
count levels of the usable series).  Within a panel: import variability c = 0, 0.5, 1;
for each estimator a box (25th-75th percentile of the 300 sites), whiskers to the 5th
and 95th percentiles, and the mean across sites (white dot, the statistic used in the
pilot); black crosses: Theorem 2's prediction of that mean (s3_theory_rising.py, for
<lambda> and <I> where imports vary).

Data: data/derived/s2b_sim_sites.csv, s2b_sim_summary.csv, s3_theory_ranking.csv.
Writes: data/derived/f3_ranking_boxes.csv, images/fig3_ranking.png
Checks (stop with a clear error)
  K1 the means recomputed from the per-site file equal s2b_sim_summary.csv;
  K2 every scenario has 300 sites with a defined <lambda> and <I> correlation;
  K3 the theory points are exactly s3_theory_ranking.csv, and differ from the
     simulated means by no more than the 0.04 reported for P5(B);
  K4 layout checks L1-L6 of fig_common.
Run from the project root:  python scripts/f3_ranking.py
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as fc
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER, IMG = os.path.join(ROOT, "data", "derived"), os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)
EST = [("rs_lam", "lam_mean"), ("rs_mc", "m_c"), ("rs_meanI", "mean_I")]
LEVELS, CS = [30, 250], [0.0, 0.5, 1.0]

S = pd.read_csv(os.path.join(DER, "s2b_sim_sites.csv"))
M = pd.read_csv(os.path.join(DER, "s2b_sim_summary.csv"))
TH = pd.read_csv(os.path.join(DER, "s3_theory_ranking.csv"))
rows = []
for lev in LEVELS:
    for c in CS:
        g = S[(S.level == lev) & (S.c == c)]
        ref = M[(M.level == lev) & (M.c == c)].iloc[0]
        if len(g) != 300 or g.rs_lam.isna().any() or g.rs_meanI.isna().any():
            sys.exit(f"STOP K2: scenario level {lev}, c {c} is incomplete")
        for col, key in EST:
            v = g[col].dropna().to_numpy()
            if not np.isclose(g[col].mean(), ref[col]):
                sys.exit(f"STOP K1: mean of {col} differs from the pilot summary")
            q = np.percentile(v, [5, 25, 50, 75, 95])
            rows.append(dict(level=lev, c=c, estimator=key, sites=len(v), mean=v.mean(),
                             p5=q[0], p25=q[1], median=q[2], p75=q[3], p95=q[4]))
B = pd.DataFrame(rows)
print("K1/K2 passed: means equal the pilot summary; 300 sites per scenario")
for _, t in TH.iterrows():
    for est, col in [("lam_mean", "pred_rs_lam"), ("mean_I", "pred_rs_meanI")]:
        sim = B[(B.level == t.level) & (B.c == t.c) & (B.estimator == est)]["mean"].iloc[0]
        if abs(t[col] - sim) > 0.04 + 1e-9:
            sys.exit("STOP K3: theory and simulation differ by more than reported")
print("K3 passed: theory points within 0.04 of the simulated means")
B.to_csv(os.path.join(DER, "f3_ranking_boxes.csv"), index=False)

# ---------------------------------------------------------------- figure
fc.apply_style()
W, H = fc.W_TWO, 66 * fc.MM
fig, axs = plt.subplots(1, 2, figsize=(W, H), sharey=True)
fig.subplots_adjust(left=0.105, right=0.985, top=0.80, bottom=0.23, wspace=0.06)
off = {"lam_mean": -0.25, "m_c": 0.0, "mean_I": 0.25}
bw = 0.18
for ax, lev, title in zip(axs, LEVELS, ["About 30 reported cases per week",
                                        "About 250 reported cases per week"]):
    ax.axhline(0, color=fc.GREY, lw=0.5)
    for i, c in enumerate(CS):
        for _, key in EST:
            b = B[(B.level == lev) & (B.c == c) & (B.estimator == key)].iloc[0]
            x = i + off[key]
            col = fc.COL[key]
            ax.add_patch(plt.Rectangle((x - bw / 2, b.p25), bw, b.p75 - b.p25, facecolor=col,
                                       alpha=0.35, edgecolor=col, lw=0.8))
            ax.plot([x, x], [b.p5, b.p25], color=col, lw=0.8)
            ax.plot([x, x], [b.p75, b.p95], color=col, lw=0.8)
            ax.plot([x - bw / 2, x + bw / 2], [b["median"]] * 2, color=col, lw=1.2)
            ax.plot([x], [b["mean"]], ls="none", marker=fc.MARK[key], ms=3.6, mfc="white", mec=col,
                    mew=0.9, zorder=4)
        for _, t in TH[(TH.level == lev) & (TH.c == c)].iterrows():
            ax.plot([i + off["lam_mean"]], [t.pred_rs_lam], ls="none", marker="x", ms=4.5,
                    color="black", mew=0.9, zorder=5)
            ax.plot([i + off["mean_I"]], [t.pred_rs_meanI], ls="none", marker="x", ms=4.5,
                    color="black", mew=0.9, zorder=5)
    ax.set_xticks(range(len(CS)))
    ax.set_xticklabels(["steady\n(c = 0)", "c = 0.5", "c = 1"])
    ax.set_xlim(-0.5, len(CS) - 0.5)
    ax.set_xlabel("Season-to-season variability of imports")
    ax.set_title(title, pad=3)
axs[0].set_ylim(-0.45, 1.05)
axs[0].set_ylabel("Rank correlation with the\ntrue susceptible fraction")
plt.setp(axs[1].get_yticklabels(), visible=False)

# key above the panels (outside the data)
handles = [plt.Line2D([], [], ls="none", marker="s", ms=6, mfc=fc.COL[k], mec=fc.COL[k], alpha=0.6)
           for _, k in EST]
handles.append(plt.Line2D([], [], ls="none", marker="x", ms=4.5, color="black", mew=0.9))
labels = [r"$\langle\hat\lambda\rangle$ (published proxy)", r"$\hat m_c$ (corrected multiplier)",
          r"$\langle I\rangle$ (mean incidence)", "Theorem 2 prediction of the mean"]
fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.53, 0.995),
           handletextpad=0.3, columnspacing=1.4)
for a, L in zip(axs, "ab"):
    fc.panel_letter(a, L, dx=-0.03 if L == "b" else -0.14)
out = os.path.join(IMG, "fig3_ranking.png")
size = fc.check_and_save(fig, out, W, H)
print(f"K4 passed: layout checks; {out} is {size[0]} x {size[1]} px ({W / fc.MM:.0f} x {H / fc.MM:.0f} mm)")
