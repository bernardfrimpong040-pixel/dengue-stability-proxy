"""
f1_estimator.py  --  Figure 1: the estimator, where it is computed, and what it predicts
======================================================================================
Purpose (figure plan, Stage 5): show exactly what quantity the paper is about, on one
country, before any theory or pooled result.  Canada is used because it has the
highest counts among the main influenza countries with a full set of seasons, so the
running estimate is defined in every week.

Panels
  a  weekly influenza-positive specimens (log scale), with the 16-week assessment
     intervals of every analysed season shaded and the excluded COVID-19 years hatched;
  b  the running estimate lambda_hat_t (12-pair through-origin regressions) on the
     same time axis, with lambda = 1 dashed;
  c  one window enlarged: the 12 pairs (y_t, y_{t+1}) and the through-origin fit
     y_{t+1} = lambda_hat y_t (the window ending on the last week of the median season's
     assessment interval);
  d  the season mean <lambda_hat> against next-season size, coloured by season year.

Data: FluNet VIW_FNT.csv (as in s3/s4) and data/derived/s4_seasons.csv.
Writes: data/derived/f1_canada_weekly.csv (week, positives, lambda_hat_t, in_block),
        data/derived/f1_canada_window.csv (the 12 pairs of panel c),
        images/fig1_estimator.png
Checks (stop with a clear error)
  K1 the mean of lambda_hat_t over each season's assessment interval equals that
     season's <lambda> in s4_seasons.csv (independent recomputation);
  K2 the slope drawn in panel c equals ds_core.lambda_window on the same 12 pairs and
     also numpy's least squares through the origin;
  K3 the correlation printed in panel d equals s4_site_results.csv for Canada;
  K4 layout checks L1-L6 of fig_common.
Run from the project root:  python scripts/f1_estimator.py
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_core as dc
import ds_seasons as ss
import fig_common as fc
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FixedLocator, FixedFormatter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER, IMG = os.path.join(ROOT, "data", "derived"), os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)
COUNTRY, EXCL = "Canada", ("2020-03-01", "2022-12-31")

# ---------------------------------------------------------------- data
f = pd.read_csv(os.path.join(ROOT, "data", "raw", "flunet", "VIW_FNT.csv"), low_memory=False)
f = f[f.COUNTRY_AREA_TERRITORY == COUNTRY].drop_duplicates()
f["date"] = pd.to_datetime(f["ISO_WEEKSTARTDATE"])
wk = f.groupby("date").agg(inf=("INF_ALL", lambda s: s.sum(min_count=1))).reset_index().dropna()
s = ss.regular_grid(wk["date"], wk["inf"].to_numpy(float))
y = s.to_numpy(float)
lam = dc.rolling_lambda(y, ss.T_WIN)
SE = pd.read_csv(os.path.join(DER, "s4_seasons.csv"))
SE = SE[(SE.analysis == "main") & (SE.disease == "influenza") & (SE.site == COUNTRY)].reset_index(drop=True)

in_block = np.zeros(len(y), bool)
blocks = []
for _, r in SE.iterrows():
    iD = int(np.where(s.index == pd.Timestamp(r.onset))[0][0])
    i_end = iD - ss.LEAD
    i_first = i_end - ss.N_ASSESS + 1
    in_block[i_first:i_end + 1] = True
    blocks.append((i_first, i_end, iD))
    if not np.isclose(np.mean(lam[i_first:i_end + 1]), r.lam_mean):          # K1
        sys.exit(f"STOP K1: season {r.season} block mean differs from s4_seasons")
print(f"K1 passed: block means of lambda_hat_t equal <lambda> for all {len(SE)} seasons")
pd.DataFrame({"week": s.index.date, "positives": y, "lambda_hat_t": lam, "in_block": in_block}) \
  .to_csv(os.path.join(DER, "f1_canada_weekly.csv"), index=False)

# panel c: last window of the median season's assessment interval
k_med = int(np.argsort(SE.lam_mean.to_numpy())[len(SE) // 2])
i_first, i_end, _ = blocks[k_med]
yw = y[i_end - ss.T_WIN:i_end + 1]
xs, ys_ = yw[:-1], yw[1:]
slope = dc.lambda_window(yw)
ls = np.linalg.lstsq(xs[:, None], ys_, rcond=None)[0][0]
if not (np.isclose(slope, lam[i_end]) and np.isclose(slope, ls)):                # K2
    sys.exit("STOP K2: panel c slope disagrees with an independent fit")
print(f"K2 passed: window slope {slope:.3f} equals the independent fits")
pd.DataFrame({"y_t": xs, "y_t_plus_1": ys_, "week_t": s.index[i_end - ss.T_WIN:i_end].date}) \
  .to_csv(os.path.join(DER, "f1_canada_window.csv"), index=False)

r_d = np.corrcoef(SE.lam_mean, SE["size"])[0, 1]
sr = pd.read_csv(os.path.join(DER, "s4_site_results.csv"))
r_ref = sr[(sr.analysis == "main") & (sr.site == COUNTRY)].r_lam_mean.iloc[0]
if not np.isclose(r_d, r_ref):                                                   # K3
    sys.exit("STOP K3: panel d correlation differs from s4_site_results")
print(f"K3 passed: panel d r = {r_d:.2f} equals the main analysis")

# ---------------------------------------------------------------- figure
fc.apply_style()
W, H = fc.W_TWO, 120 * fc.MM
fig = plt.figure(figsize=(W, H))
gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 0.75, 1.25], width_ratios=[1, 1],
                      left=0.10, right=0.93, top=0.95, bottom=0.085, hspace=0.62, wspace=0.40)
axa = fig.add_subplot(gs[0, :])
axb = fig.add_subplot(gs[1, :], sharex=axa)
axc = fig.add_subplot(gs[2, 0])
axd = fig.add_subplot(gs[2, 1])
t0 = s.index[blocks[0][0]] - pd.Timedelta(weeks=30)
view = s.index >= t0
d = s.index[view]
lo, hi = pd.Timestamp(EXCL[0]), pd.Timestamp(EXCL[1])

# a: weekly series (zero weeks drawn as open markers at a labelled floor, rule 3.3)
FLOOR = 0.5
yv = y[view]
axa.semilogy(d, np.where(yv > 0, yv, np.nan), color="black", lw=0.6)
nz = int((yv == 0).sum())
axa.plot(d[yv == 0], np.full(nz, FLOOR), ls="none", marker="o", ms=1.8, mfc="none",
         mec="black", mew=0.4)
for (a_, b_, _) in blocks:
    axa.axvspan(s.index[a_], s.index[b_], color=fc.COL["lam_mean"], alpha=0.22, lw=0)
    axb.axvspan(s.index[a_], s.index[b_], color=fc.COL["lam_mean"], alpha=0.22, lw=0)
for ax in (axa, axb):
    ax.axvspan(lo, hi, facecolor="none", edgecolor="#9A9A9A", hatch="////", lw=0)
ymax = np.nanmax(yv)
axa.set_ylim(0.35, ymax * 40)
axa.yaxis.set_major_locator(FixedLocator([FLOOR, 1e1, 1e2, 1e3, 1e4]))
axa.yaxis.set_major_formatter(FixedFormatter(["0", r"$10^1$", r"$10^2$", r"$10^3$", r"$10^4$"]))
axa.yaxis.set_minor_locator(FixedLocator([]))
axa.set_ylabel("Positives\nper week")
axa.text(lo + (hi - lo) / 2, ymax * 2.0, "COVID-19 years excluded", ha="center", va="bottom",
         fontsize=fc.SMALL, color="black")
axa.set_title("Influenza positives in Canada; shaded: the 16-week intervals where the "
              "estimate is averaged", pad=3)
plt.setp(axa.get_xticklabels(), visible=False)

# b: running lambda
axb.plot(d, lam[view], color=fc.GREY, lw=0.5)
lb = np.where(in_block, lam, np.nan)
axb.plot(s.index, lb, color=fc.COL["lam_mean"], lw=1.1)
axb.axhline(1, color="black", ls="--", lw=0.6)
axb.set_ylabel(r"$\hat\lambda_t$")
lv = lam[view][np.isfinite(lam[view])]
axb.set_ylim(0, lv.max() * 1.05)
axb.set_xlim(d[0], d[-1])
axb.xaxis.set_major_locator(mdates.YearLocator(2))
axb.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

# c: one window
axc.scatter(xs, ys_, s=14, color=fc.COL["lam_mean"], zorder=3, edgecolor="white", lw=0.4)
xx = np.array([0, max(xs.max(), ys_.max()) * 1.08])
axc.plot(xx, slope * xx, color=fc.COL["lam_mean"], lw=1.1)
axc.plot(xx, xx, color="black", ls="--", lw=0.6)
axc.set_xlim(0, xx[1]); axc.set_ylim(0, xx[1])
axc.set_xlabel(r"Positives in week $t$, $y_t$")
axc.set_ylabel(r"$y_{t+1}$")
axc.text(0.97, 0.05, rf"fit through origin, $\hat\lambda$ = {slope:.2f}", transform=axc.transAxes,
         ha="right", va="bottom", fontsize=fc.SMALL, color=fc.COL["lam_mean"])
axc.text(0.22, 0.62, r"$y_{t+1}=y_t$", transform=axc.transAxes, ha="center", fontsize=fc.SMALL)
axc.set_title(f"One 12-week window ({SE.season[k_med]})", pad=3)

# d: prediction
yrs = SE.season.to_numpy()
sc = axd.scatter(SE.lam_mean, SE["size"] / 1000, c=yrs, cmap="viridis", s=18, zorder=3,
                 edgecolor="black", lw=0.3)
axd.set_xlabel(r"Season mean $\langle\hat\lambda\rangle$")
axd.set_ylabel("Next-season positives\n(thousands)")
axd.margins(x=0.08)
axd.set_ylim(0, SE["size"].max() / 1000 * 1.22)
axd.text(0.04, 0.96, f"r = {r_d:.2f}, n = {len(SE)} seasons", transform=axd.transAxes,
         ha="left", va="top", fontsize=fc.SMALL)
axd.set_title(r"$\langle\hat\lambda\rangle$ predicts size, but both rise with year", pad=3)
cb = fig.colorbar(sc, ax=axd, pad=0.02, fraction=0.05, aspect=18)
cb.set_label("Season", fontsize=fc.SMALL)
cb.ax.tick_params(labelsize=fc.SMALL)
cb.set_ticks([2008, 2016, 2024])
cb.outline.set_linewidth(0.4)

for ax, L, dx in [(axa, "a", -0.065), (axb, "b", -0.065), (axc, "c", -0.20), (axd, "d", -0.20)]:
    fc.panel_letter(ax, L, dx=dx)
out = os.path.join(IMG, "fig1_estimator.png")
size = fc.check_and_save(fig, out, W, H)
print(f"K4 passed: layout checks; {out} is {size[0]} x {size[1]} px "
      f"({W / fc.MM:.0f} x {H / fc.MM:.0f} mm); {nz} zero weeks drawn at the floor")
