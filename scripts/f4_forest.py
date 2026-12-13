"""
f4_forest.py  --  Figure 4: thirty countries, raw and given season year
======================================================================
Purpose (figure plan, Stage 5): show the paper's data result in one place: the proxy
and mean incidence predict next-season influenza size on raw counts in both the main
and the held-out countries; once a straight-line trend in season year is removed, the
association largely goes, and the growth term's main-set success does not survive the
pre-registered hold-out test.

Layout: one column per predictor (<lambda>, <I>, G_hat), one row per country (15 main
countries, then 15 held-out countries), with the pooled estimates of each set and of
all 30.  Filled marker: raw Pearson correlation with next-season size; open marker:
partial correlation given season year.  Pooled rows: DerSimonian-Laird random-effects
estimate (diamond) with its 95 % interval.

Data: data/derived/s4_site_results.csv, s4b_trend_partial_sites.csv (main set),
      s5_holdout_sites.csv (held-out set), s4_pooled.csv, s4b_trend_partial.csv,
      s5_holdout_pooled.csv, s5_all30_pooled.csv (pooled).
Writes: data/derived/f4_forest_rows.csv, images/fig4_forest.png
Checks (stop with a clear error)
  K1 there are 15 main and 15 held-out countries, with no country in both;
  K2 pooling the plotted per-country values again (ds_core.pooled_correlation)
     reproduces every pooled row read from the result files;
  K3 the held-out partial value of G_hat carries the verdict NOT CONFIRMED / CONFIRMED
     recorded by s5_holdout_test.py, and the figure prints that verdict;
  K4 layout checks L1-L6 of fig_common.
Run from the project root:  python scripts/f4_forest.py
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_core as dc
import fig_common as fc
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER, IMG = os.path.join(ROOT, "data", "derived"), os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)
PRED = ["lam_mean", "mean_I", "G_hat"]
rd = lambda f: pd.read_csv(os.path.join(DER, f))


def short(n):
    return (n.replace("United Kingdom, ", "UK, ").replace("Democratic Republic of the Congo", "DR Congo")
             .replace("Lao People's Democratic Republic", "Laos").replace("Iran (Islamic Republic of)", "Iran")
             .replace("Netherlands (Kingdom of the)", "Netherlands").replace("United States of America", "USA")
             .replace("Russian Federation", "Russia").replace("Republic of Korea", "South Korea"))


# ---------------------------------------------------------------- per-country values
sr = rd("s4_site_results.csv"); sr = sr[(sr.analysis == "main") & (sr.disease == "influenza")].set_index("site")
tp = rd("s4b_trend_partial_sites.csv"); tp = tp[(tp.analysis == "main") & (tp.disease == "influenza")].set_index("site")
ho = rd("s5_holdout_sites.csv").set_index("country")
rows = []
for name in sorted(sr.index):
    rows.append(dict(set="main", country=name, n=sr.loc[name, "n"], n_eff=tp.loc[name, "n_eff"],
                     **{f"r_{p}": sr.loc[name, f"r_{p}"] for p in PRED},
                     **{f"pr_{p}": tp.loc[name, f"pr_{p}"] for p in PRED}))
for name in sorted(ho.index):
    rows.append(dict(set="holdout", country=name, n=ho.loc[name, "n"], n_eff=ho.loc[name, "n_eff"],
                     **{f"r_{p}": ho.loc[name, f"r_{p}"] for p in PRED},
                     **{f"pr_{p}": ho.loc[name, f"pr_{p}"] for p in PRED}))
R = pd.DataFrame(rows)
if (R.set == "main").sum() != 15 or (R.set == "holdout").sum() != 15 or R.country.duplicated().any():
    sys.exit("STOP K1: expected 15 + 15 distinct countries")
print("K1 passed: 15 main + 15 held-out countries, none in both")
R.to_csv(os.path.join(DER, "f4_forest_rows.csv"), index=False)

# ---------------------------------------------------------------- pooled rows, rechecked
p4, t4, p5, a30 = rd("s4_pooled.csv"), rd("s4b_trend_partial.csv"), rd("s5_holdout_pooled.csv"), rd("s5_all30_pooled.csv")
POOL = {}
for p in PRED:
    q = p4[(p4.analysis == "main") & (p4.disease == "influenza") & (p4.predictor == p) & (p4.correlation == "pearson")].iloc[0]
    POOL[("main", "raw", p)] = (q.pooled, q.lo95, q.hi95)
    q = t4[(t4.analysis == "main") & (t4.disease == "influenza") & (t4.predictor == p)].iloc[0]
    POOL[("main", "partial", p)] = (q.pooled_partial, q.lo95, q.hi95)
    for setname, df in [("holdout", p5), ("all", a30)]:
        for kind, lab in [("raw", "raw_pearson"), ("partial", "partial_given_year")]:
            q = df[(df.predictor == p) & (df.correlation == lab)].iloc[0]
            POOL[(setname, kind, p)] = (q.pooled, q.lo95, q.hi95)
for (setname, kind, p), val in POOL.items():
    g = R if setname == "all" else R[R.set == setname]
    col, ncol = (f"r_{p}", "n") if kind == "raw" else (f"pr_{p}", "n_eff")
    again = dc.pooled_correlation(g[col], g[ncol])[:3]
    if not np.allclose(again, val):
        sys.exit(f"STOP K2: pooled {setname}/{kind}/{p} not reproduced from the plotted values")
v = p5[(p5.predictor == "G_hat") & (p5.correlation == "partial_given_year")].iloc[0]
rule = "CONFIRMED" if (v.pooled > 0 and v.lo95 > 0) else "NOT CONFIRMED"
if v.verdict != rule:
    sys.exit("STOP K3: recorded verdict disagrees with the rule")
print(f"K2/K3 passed: all {len(POOL)} pooled rows reproduced; held-out verdict {v.verdict}")

# ---------------------------------------------------------------- row positions (top to bottom)
ypos, labels, kinds = [], [], []
y = 0.0
def add(label, kind, step=1.0):
    global y
    ypos.append(y); labels.append(label); kinds.append(kind); y -= step
add("Main countries", "header", 1.0)
for c in R[R.set == "main"].country:
    add(short(c), "country")
add("Pooled, main 15", "pool_main", 1.4)
add("Held-out countries", "header", 1.0)
for c in R[R.set == "holdout"].country:
    add(short(c), "country")
add("Pooled, held-out 15", "pool_holdout", 1.2)
add("Pooled, all 30", "pool_all", 1.0)
ypos = np.array(ypos)

# ---------------------------------------------------------------- figure
fc.apply_style()
W, H = fc.W_TWO, 192 * fc.MM
fig, axs = plt.subplots(1, 3, figsize=(W, H), sharey=True)
fig.subplots_adjust(left=0.205, right=0.985, top=0.925, bottom=0.065, wspace=0.08)
DY = 0.17                                    # raw drawn just above, partial just below
TITLE = {"lam_mean": r"$\langle\hat\lambda\rangle$, published proxy",
         "mean_I": r"$\langle I\rangle$, mean incidence", "G_hat": r"$\hat G$, growth term"}
ci = 0
for ax, p in zip(axs, PRED):
    col = fc.COL[p]
    ax.plot([0, 0], [ypos.min() - 0.6, ypos.max() + 0.6], color="black", lw=0.6)   # zero line over the rows only
    for yy, k in zip(ypos, kinds):
        if k.startswith("pool"):
            ax.axhspan(yy - 0.5, yy + 0.5, color="#EDEDED", lw=0, zorder=0)
    i_country = 0
    countries = list(R.country)
    for yy, k, lab in zip(ypos, kinds, labels):
        if k == "country":
            r = R.iloc[i_country]; i_country += 1
            ax.plot([r[f"r_{p}"]], [yy + DY], ls="none", marker=fc.MARK[p], ms=3.4, color=col, mec=col)
            ax.plot([r[f"pr_{p}"]], [yy - DY], ls="none", marker=fc.MARK[p], ms=3.4, mfc="white", mec=col, mew=0.8)
        elif k.startswith("pool"):
            setname = k.split("_")[1]
            for kind, dy, filled in [("raw", DY + 0.05, True), ("partial", -DY - 0.05, False)]:
                est, lo, hi = POOL[(setname, kind, p)]
                ax.plot([lo, hi], [yy + dy] * 2, color=col, lw=1.1)
                ax.plot([est], [yy + dy], ls="none", marker="D", ms=4.6, mfc=col if filled else "white",
                        mec=col, mew=1.0, zorder=4)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xticklabels(["−1", "−0.5", "0", "0.5", "1"])
    ax.set_title(TITLE[p], pad=3, loc="center")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
axs[0].set_ylim(ypos.min() - 4.2, ypos.max() + 0.6)
axs[0].set_yticks(ypos)
axs[0].set_yticklabels(labels)
for t, k in zip(axs[0].get_yticklabels(), kinds):
    if k == "header":
        t.set_fontweight("bold")
    if k.startswith("pool"):
        t.set_fontstyle("italic")

# the pre-registered result, stated once, in its own space under the rows of panel c
y_note = ypos.min() - 1.0
num = (f"{v.pooled:.2f} [{v.lo95:.2f}, {v.hi95:.2f}]").replace("-0.00", "0.00").replace("-", "\u2212")
axs[2].text(-1.0, y_note, "Pre-registered hold-out test\n(open diamond, held-out row):\n"
            f"{num}, {v.verdict.lower()}", fontsize=fc.SMALL, ha="left", va="top")

# key above the panels (outside the data)
hk = [plt.Line2D([], [], ls="none", marker="o", ms=3.6, color="black"),
      plt.Line2D([], [], ls="none", marker="o", ms=3.6, mfc="white", mec="black", mew=0.8),
      plt.Line2D([0, 1], [0, 0], color="black", lw=1.1, marker="D", ms=4.6, markevery=[0])]
fig.legend(hk, ["raw correlation", "given season year (trend removed)", "pooled estimate, 95% interval"],
           loc="upper center", ncol=3, bbox_to_anchor=(0.595, 0.995), handletextpad=0.4, columnspacing=1.8)
fig.text(0.595, 0.012, "Correlation with next-season size", ha="center", va="bottom")
for a, L in zip(axs, "abc"):
    fc.panel_letter(a, L, dx=0.0, dy=1.008)
out = os.path.join(IMG, "fig4_forest.png")
size = fc.check_and_save(fig, out, W, H)
print(f"K4 passed: layout checks; {out} is {size[0]} x {size[1]} px ({W / fc.MM:.0f} x {H / fc.MM:.0f} mm)")
