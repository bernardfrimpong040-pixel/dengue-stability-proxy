"""
fs1_sim_grid.py  --  Figure S1: the ranking result across 81 simulated settings
==============================================================================
Purpose: show whether the simulated comparison of Figure 3 holds beyond the pilot's
settings (gap 6 of the review stage).  For each count level (panel) and import
variability c (x position), each estimator's mean rank correlation with the true
susceptible fraction is shown as the mean over the 9 combinations of seasonal amplitude
(0.15, 0.30, 0.40) and reporting fraction (0.2, 0.5, 1.0) (marker), with the range over
those 9 combinations (vertical line).
Data: data/derived/s6_sim_grid.csv (s6_sim_robustness.py).
Writes: images/figS1_sim_grid.png
Checks: K1 every (level, c) cell holds 9 settings; K2 the plotted means equal the
grid's; K3 layout checks L1-L6 of fig_common.
Run from the project root:  python scripts/fs1_sim_grid.py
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
G = pd.read_csv(os.path.join(DER, "s6_sim_grid.csv"))
EST = [("rs_lam", "lam_mean"), ("rs_meanI", "mean_I"), ("rs_G", "G_hat")]
LEVELS, CS = [5, 30, 250], [0.0, 0.5, 1.0]
cells = G.groupby(["level", "c"]).size()
if not (cells == 9).all() or len(cells) != 9:
    sys.exit("STOP K1: each (level, c) cell must hold 9 settings")
print("K1 passed: 9 settings in every cell")

fc.apply_style()
W, H = fc.W_TWO, 64 * fc.MM
fig, axs = plt.subplots(1, 3, figsize=(W, H), sharey=True)
fig.subplots_adjust(left=0.10, right=0.99, top=0.79, bottom=0.2, wspace=0.07)
off = {"lam_mean": -0.22, "mean_I": 0.0, "G_hat": 0.22}
plotted = []
for ax, lev in zip(axs, LEVELS):
    ax.axhline(0, color=fc.GREY, lw=0.5)
    for i, c in enumerate(CS):
        g = G[(G.level == lev) & (G.c == c)]
        for col, key in EST:
            x = i + off[key]
            ax.plot([x, x], [g[col].min(), g[col].max()], color=fc.COL[key], lw=1.0)
            ax.plot([x], [g[col].mean()], ls="none", marker=fc.MARK[key], ms=4.4, color=fc.COL[key], zorder=3)
            plotted.append((lev, c, col, g[col].mean()))
    ax.set_xticks(range(3)); ax.set_xticklabels(["steady\n(c = 0)", "c = 0.5", "c = 1"])
    ax.set_xlim(-0.5, 2.5)
    ax.set_title(f"About {lev} reported cases per week", pad=3)
axs[0].set_ylim(-0.25, 1.05)
axs[0].set_ylabel("Rank correlation with the\ntrue susceptible fraction")
for a in axs[1:]:
    plt.setp(a.get_yticklabels(), visible=False)
fig.text(0.54, 0.015, "Season-to-season variability of imports", ha="center", va="bottom")
for (lev, c, col, val) in plotted:
    if not np.isclose(val, G[(G.level == lev) & (G.c == c)][col].mean()):
        sys.exit("STOP K2: plotted mean differs from the grid")
print("K2 passed: plotted means equal the grid")
hk = [plt.Line2D([], [], ls="none", marker=fc.MARK[k], ms=4.4, color=fc.COL[k]) for _, k in EST]
fig.legend(hk, [r"$\langle\hat\lambda\rangle$ (published proxy)", r"$\langle I\rangle$ (mean incidence)",
                r"$\hat G$ (growth term)"], loc="upper center", ncol=3, bbox_to_anchor=(0.54, 0.995),
           handletextpad=0.3, columnspacing=1.6)
for a, L in zip(axs, "abc"):
    fc.panel_letter(a, L, dx=-0.04 if L != "a" else -0.16)
out = os.path.join(IMG, "figS1_sim_grid.png")
size = fc.check_and_save(fig, out, W, H)
print(f"K3 passed: layout checks; {out} is {size[0]} x {size[1]} px ({W / fc.MM:.0f} x {H / fc.MM:.0f} mm)")
