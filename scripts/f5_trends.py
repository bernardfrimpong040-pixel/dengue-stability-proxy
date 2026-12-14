"""
f5_trends.py  --  Figure 5: rising testing, and what it does to the correlations
===============================================================================
Purpose (figure plan, Stage 5): show why skill on raw counts should not be read as
information about susceptibles: testing rose steeply over the period, and the
pooled correlations vanish when testing volume is divided out (positivity) or when a
straight-line trend in season year is removed.

Panels
  a  specimens processed per year in each of the 30 analysed countries, relative to
     that country's first complete reporting year (log axis); thin lines: countries;
     thick line: median across countries reporting in that year;
  b  pooled correlation with next-season size, main countries, for each predictor,
     under five readings: positive counts, raw; counts given season year; counts given
     the number of specimens tested before the season (s7_robustness.py; 12 countries); test
     positivity, raw; positivity given season year (marker: pooled estimate; line: 95 %
     interval).
Data: FluNet VIW_FNT.csv (SPEC_PROCESSED_NB), data/derived/s4_pooled.csv,
      s4b_trend_partial.csv, s7_pooled.csv, s3_flu_usability.csv, s5_holdout_sites.csv.
Writes: data/derived/f5_testing_volume.csv (country, year, specimens, relative),
        data/derived/f5_fold_change.csv (per country: mean of the first three complete
        years vs 2017-2019 and vs 2023-2025), images/fig5_trends.png
A 'complete reporting year' has specimens reported in at least 48 weeks.
Checks (stop with a clear error)
  K1 exact duplicate FluNet rows are removed and no country-week-source row repeats;
  K2 the 30 countries are those of the main and held-out sets;
  K3 the values of panel b are exactly the pooled rows of the result files;
  K4 layout checks L1-L6 of fig_common.
Run from the project root:  python scripts/f5_trends.py
"""
import os
import sys
import numpy as np
import flunet_io as fio
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as fc
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER, IMG = os.path.join(ROOT, "data", "derived"), os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)
PRED = ["lam_mean", "mean_I", "G_hat"]

# ---------------------------------------------------------------- testing volume
use = pd.read_csv(os.path.join(DER, "s3_flu_usability.csv"))
main = sorted(use[use.usable].country)
hold = sorted(pd.read_csv(os.path.join(DER, "s5_holdout_sites.csv")).country)
if len(main) != 15 or len(hold) != 15 or set(main) & set(hold):
    sys.exit("STOP K2: the analysed countries are not the 15 + 15 of the main and held-out sets")
f = pd.read_csv(os.path.join(ROOT, "data", "raw", "flunet", "VIW_FNT.csv"), low_memory=False)
f = f[f.COUNTRY_AREA_TERRITORY.isin(main + hold)].drop_duplicates()
if f.duplicated(["COUNTRY_CODE", "ISOYW", "ORIGIN_SOURCE"]).any():
    sys.exit("STOP K1: conflicting FluNet rows remain")
print("K1/K2 passed: duplicates removed; 30 analysed countries")
f["date"] = pd.to_datetime(f["ISO_WEEKSTARTDATE"])
wk = fio.weekly(f).rename(columns={"proc": "spec"})[["COUNTRY_AREA_TERRITORY", "date", "spec"]].dropna()   # validated (flunet_io.py)
wk = wk[wk.spec > 0]
wk["year"] = wk.date.dt.isocalendar().year.astype(int)
yr = (wk.groupby(["COUNTRY_AREA_TERRITORY", "year"]).agg(specimens=("spec", "sum"), weeks=("spec", "size"))
        .reset_index().rename(columns={"COUNTRY_AREA_TERRITORY": "country"}))
yr = yr[(yr.weeks >= 48) & (yr.year <= 2025)].copy()
first = yr.groupby("country").year.transform("min")
base = yr[yr.year == first].set_index("country").specimens
yr["relative"] = yr.specimens / yr.country.map(base)
yr["set"] = np.where(yr.country.isin(main), "main", "holdout")
yr.to_csv(os.path.join(DER, "f5_testing_volume.csv"), index=False)
fold = []
for c, g in yr.groupby("country"):
    g = g.sort_values("year")
    early = g.head(3).specimens.mean()
    late = g[g.year.between(2017, 2019)].specimens
    recent = g[g.year.between(2023, 2025)].specimens
    if len(g) >= 6 and len(late) >= 2 and g.year.min() <= 2012:
        fold.append(dict(country=c, first_years=f"{g.year.iloc[0]}-{g.year.iloc[min(2, len(g)-1)]}",
                         fold_2017_2019=late.mean() / early,
                         fold_2023_2025=recent.mean() / early if len(recent) >= 2 else np.nan))
FOLD = pd.DataFrame(fold)
FOLD.to_csv(os.path.join(DER, "f5_fold_change.csv"), index=False)
med_fold = float(FOLD.fold_2017_2019.median())
med_fold2 = float(FOLD.fold_2023_2025.median())
n_fold2 = int(FOLD.fold_2023_2025.notna().sum())
n_cty = yr.country.nunique()
print(f"testing volume: {n_cty} of 30 countries report specimens in complete years; "
      f"median fold change from the first three complete years: {med_fold:.1f} by 2017-2019 "
      f"({len(FOLD)} countries with data by 2012), {med_fold2:.1f} by 2023-2025 ({n_fold2} of them)")

# ---------------------------------------------------------------- pooled values for panel b
# Third review: panel b now shows the 30-country values quoted in the text, original influenza
# protocol (s7_pooled.csv), and test positivity in all countries (s11_data_sensitivity.csv).
t7 = pd.read_csv(os.path.join(DER, "s7_pooled.csv"))
s11 = pd.read_csv(os.path.join(DER, "s11_data_sensitivity.csv"))
PRED_B = ["lam_mean", "mean_I"]
VIEWS = [("Raw", "full", "none"), ("Given\nyear", "full", "year"), ("Given\nB", "testing", "B"),
         ("Given B\nand year", "testing", "B_year"), ("Positivity", "pos", "none"), ("Positivity,\ngiven year", "pos", "year")]
B = []
for lab, smp, adj in VIEWS:
    for p in PRED_B:
        if smp == "pos":
            q = s11[(s11.analysis == "positivity") & (s11.protocol == "RS") & (s11.predictor == p) & (s11.adjust == adj)].iloc[0]
            B.append(dict(view=lab.replace("\n", " "), predictor=p, pooled=q.r, lo95=q.lo, hi95=q.hi, sites=q.k, raw=adj == "none"))
        else:
            q = t7[(t7.protocol == "RS") & (t7.group == "all") & (t7["sample"] == smp) & (t7.adjust == adj)
                   & (t7.outcome == "size") & (t7.predictor == p)].iloc[0]
            B.append(dict(view=lab.replace("\n", " "), predictor=p, pooled=q.r, lo95=q.lo, hi95=q.hi, sites=q.k, raw=adj == "none"))
B = pd.DataFrame(B)
chk = t7[(t7.protocol == "RS") & (t7.group == "all") & (t7["sample"] == "testing") & (t7.adjust == "B_year")
         & (t7.outcome == "size") & (t7.predictor == "lam_mean")].r.iloc[0]
if not np.isclose(B.loc[(B.view == "Given B and year") & (B.predictor == "lam_mean"), "pooled"].iloc[0], chk):
    sys.exit("STOP K3: panel b does not match the pooled results")
print("K3 passed: panel b values are the pooled rows of s7_pooled / s11_data_sensitivity")

# ---------------------------------------------------------------- figure
fc.apply_style()
W, H = fc.W_TWO, 68 * fc.MM
fig, axs = plt.subplots(1, 2, figsize=(W, H), gridspec_kw=dict(width_ratios=[1, 1.5]))
fig.subplots_adjust(left=0.095, right=0.985, top=0.80, bottom=0.2, wspace=0.30)

ax = axs[0]
ax.axvspan(2020, 2022.99, color="#E4E4E4", lw=0)
for c, g in yr.groupby("country"):
    ax.semilogy(g.year, g.relative, color="#9A9A9A", lw=0.5)
med = yr.groupby("year").relative.agg(["median", "size"]).reset_index()
med = med[med["size"] >= 5]
ax.semilogy(med.year, med["median"], color="black", lw=1.6)
ax.set_xlim(yr.year.min() - 0.5, 2025.5)
lo_, hi_ = yr.relative.min(), yr.relative.max()
ax.set_ylim(lo_ / 1.5, hi_ * 1.5)
ticks = [t for t in [0.1, 1, 10, 100, 1000] if lo_ / 1.5 <= t <= hi_ * 1.5]
ax.yaxis.set_major_locator(FixedLocator(ticks))
ax.yaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
ax.yaxis.set_minor_locator(FixedLocator([]))
ax.set_ylabel("Specimens tested per year\n(× first complete year)")
ax.set_xlabel("Year")
ax.text(0.03, 0.97, f"black: median of {n_cty} countries", transform=ax.transAxes, ha="left", va="top",
        fontsize=fc.SMALL)
ax.set_title("Testing rose over the study period", pad=3)

ax = axs[1]
ax.axhline(0, color="black", lw=0.6)
offs = {"lam_mean": -0.14, "mean_I": 0.14}
for vi, (lab, smp, adj) in enumerate(VIEWS):
    for p in PRED_B:
        b = B[(B.view == lab.replace("\n", " ")) & (B.predictor == p)].iloc[0]
        x = vi + offs[p]
        ax.plot([x, x], [b.lo95, b.hi95], color=fc.COL[p], lw=1.1)
        ax.plot([x], [b.pooled], ls="none", marker=fc.MARK[p], ms=4.6, color=fc.COL[p],
                mfc=fc.COL[p] if b.raw else "white", mew=1.0, zorder=3)
ax.set_xticks(range(len(VIEWS)))
ax.set_xticklabels([v[0] for v in VIEWS])
ax.set_xlim(-0.5, len(VIEWS) - 0.5)
ax.set_ylim(min(-0.35, B.lo95.min() - 0.06), max(0.8, B.hi95.max() + 0.06))   # every interval in view
ax.set_ylabel("Pooled correlation with\nnext-season size")
n_pos = int(B[B.view == "Positivity"].sites.iloc[0])
ax.text(0.99, 0.97, "original influenza protocol, all countries", transform=ax.transAxes, ha="right", va="top",
        fontsize=fc.SMALL)
ax.set_title(r"$\langle\hat\lambda\rangle$ and $\langle I\rangle$ lose their skill once testing is accounted for",
             pad=3)
hk = [plt.Line2D([], [], ls="none", marker=fc.MARK[p], ms=4.6, color=fc.COL[p]) for p in PRED_B]
fig.legend(hk, [r"$\langle\hat\lambda\rangle$ (published proxy)", r"$\langle I\rangle$ (mean incidence)"],
           loc="upper center", ncol=2, bbox_to_anchor=(0.66, 0.995),
           handletextpad=0.3, columnspacing=1.6)
fc.panel_letter(axs[0], "a", dx=-0.17)
fc.panel_letter(axs[1], "b", dx=-0.13)
out = os.path.join(IMG, "fig5_trends.png")
size = fc.check_and_save(fig, out, W, H)
print(f"K4 passed: layout checks; {out} is {size[0]} x {size[1]} px ({W / fc.MM:.0f} x {H / fc.MM:.0f} mm)")
