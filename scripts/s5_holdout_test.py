"""
s5_holdout_test.py  --  CONFIRMATORY test on held-out countries (rules fixed in Stage 3b)
=======================================================================================

What this tests
  The Stage 3b trend check (s4b_trend_diagnostic.py, exploratory) found that, once a
  straight-line trend in season year is removed from predictor and outcome, the
  theory's growth term G_hat predicts next-season influenza size across the 15 main
  countries (pooled partial r = 0.33), while the level-based predictors lose their
  skill.  Because that check was chosen after seeing the data, it has to be confirmed
  on countries that were not used.  The rules below were written in the Stage 3b
  report (Section "Next step") BEFORE this script was written or run:

  Hold-out set : FluNet countries that meet the seasonality rule (R^2 >= 0.20) and
                 the count rule (median >= 1 positive per week in the blocks) but were
                 left out of the main set only because they have 7-9 complete seasons.
                 Fifteen countries, listed in HOLDOUT below.
  Test         : per country, the partial correlation of G_hat with next-season size
                 given season year, computed exactly as in s4b (straight-line
                 residuals, effective n = seasons - 1), pooled with DerSimonian-Laird.
  Verdict      : CONFIRMED if the pooled partial correlation is positive and its
                 95 % interval excludes 0; NOT CONFIRMED otherwise.
  Comparison   : the same is reported for <lambda> and <I> (no verdict attached).

  Everything else (season construction, windows, COVID-19 exclusion, G_hat) is the
  main-analysis protocol: 12-pair windows, 16 window ends, 16-week lead, 52-week
  outbreak window, seasons touching 2020-03-01 .. 2022-12-31 dropped.

Extra, descriptive only (no verdict depends on them)
  * the raw (not detrended) pooled Pearson correlations, for comparison with s4;
  * leave-one-country-out pooled values, to show whether one country drives the result;
  * the power the test had if the true partial correlation were the exploratory 0.33,
    or half of it (selection after looking tends to overstate an effect);
  * pooled estimates over all 30 influenza countries (main 15 + hold-out 15), raw and
    partial, as a summary of everything seen (added after the verdict was known).

Checks (stop with a clear error)
  H1 the hold-out set built from s3_flu_usability.csv is exactly the 15 named countries;
  H2 no hold-out country is in the main set;
  H3 the season code below reproduces s4_seasons.csv for every main influenza country
     (same <lambda>, <I>, G_hat and size), so the hold-out is computed the same way;
  H4 residualisation removes the year trend exactly (|corr(residual, year)| < 1e-10);
  H5 a second run reproduces every output.
Outputs: data/derived/s5_holdout_sites.csv, s5_holdout_pooled.csv,
         s5_holdout_seasons.csv, s5_holdout_loo.csv, s5_holdout_power.csv,
         s5_all30_pooled.csv
Run from the project root:  python scripts/s5_holdout_test.py
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_core as dc
import ds_seasons as ss

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
EXCL = ("2020-03-01", "2022-12-31")
PRED = ["G_hat", "lam_mean", "mean_I"]          # G_hat first: it carries the verdict
HOLDOUT = ["Bangladesh", "Cameroon", "Democratic Republic of the Congo", "France",
           "Iceland", "Jordan", "Lao People's Democratic Republic", "Nepal", "Slovenia",
           "South Africa", "Spain", "Togo", "United Kingdom, England",
           "United Kingdom, Northern Ireland", "United Kingdom, Scotland"]
R_EXPLORE = 0.33                                # s4b pooled partial r for G_hat (main set)


# ---------------------------------------------------------------- shared definitions
# g_hat and seasons are copied unchanged from s4_main_analysis.py (check H3 confirms).
def g_hat(block):
    """Growth term estimate: exp(slope of log(y+0.5) on week) - 1."""
    t = np.arange(len(block))
    b = np.polyfit(t, np.log(np.asarray(block, float) + 0.5), 1)[0]
    return float(np.exp(b) - 1)


def seasons(s, onset_woy, exclude=None):
    """Season table with <lambda>, <I>, G_hat and size (main protocol 12/16/16)."""
    tab = ss.seasons_for(s, onset_woy=onset_woy, exclude=exclude)
    if len(tab) == 0:
        return tab
    y = s.to_numpy(float); dates = s.index
    gs = []
    for on in pd.to_datetime(tab["onset"]):
        iD = int(np.where(dates == on)[0][0])
        i_end = iD - ss.LEAD; blk0 = i_end - ss.N_ASSESS + 1 - ss.T_WIN
        gs.append(g_hat(y[blk0:i_end + 1]))
    tab["G_hat"] = gs
    return tab


def resid(v, t):
    """Residual of v after a least-squares straight line in t (copied from s4b)."""
    A = np.vstack([np.ones_like(t), t]).T
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    r = v - A @ coef
    if abs(np.corrcoef(r, t)[0, 1]) > 1e-10 and np.std(r) > 0:
        sys.exit("STOP H4: residual still correlated with year")
    return r


# ---------------------------------------------------------------- data
def load_weekly():
    """Weekly influenza positives per country, as in s3/s4 (duplicates removed,
    site types summed, absent weeks missing)."""
    f = pd.read_csv(os.path.join(ROOT, "data", "raw", "flunet", "VIW_FNT.csv"), low_memory=False)
    f = f.drop_duplicates()
    f["date"] = pd.to_datetime(f["ISO_WEEKSTARTDATE"])
    return (f.groupby(["COUNTRY_AREA_TERRITORY", "date"])
              .agg(inf=("INF_ALL", lambda s: s.sum(min_count=1))).reset_index())


def series_for(wk, country):
    d = wk[wk.COUNTRY_AREA_TERRITORY == country].dropna(subset=["inf"])
    return ss.regular_grid(d["date"], d["inf"].to_numpy(float))


# ---------------------------------------------------------------- statistics
def per_site(tab):
    """Partial r (given year) and raw Pearson r for each predictor at one site."""
    t = tab["season"].to_numpy(float); y = tab["size"].to_numpy(float)
    rec = {"n": len(tab)}
    for p in PRED:
        x = tab[p].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 6 or np.std(x[ok]) == 0:            # same rule as s4b
            rec[f"pr_{p}"] = rec[f"r_{p}"] = np.nan
            continue
        rec[f"pr_{p}"] = float(np.corrcoef(resid(x[ok], t[ok]), resid(y[ok], t[ok]))[0, 1])
        rec[f"r_{p}"] = float(stats.pearsonr(x[ok], y[ok])[0])
        rec["n_eff"] = int(ok.sum()) - 1
    return rec


def pool(S, col, ncol):
    g = S[np.isfinite(S[col])]
    return dc.pooled_correlation(g[col], g[ncol])


def power(r_true, n_eff):
    """Power of the pooled test (fixed-effect approximation, tau^2 = 0):
    z_hat ~ N(atanh(r_true), 1/sum(n_eff-3)); reject when z_hat - 1.96 se > 0."""
    se = 1.0 / np.sqrt(np.sum(np.asarray(n_eff, float) - 3))
    return float(stats.norm.cdf(np.arctanh(r_true) / se - 1.96)), float(se)


def run(wk, use):
    # H3: the season code reproduces the main analysis on the 15 main countries
    s4 = pd.read_csv(os.path.join(DER, "s4_seasons.csv"))
    s4 = s4[(s4.analysis == "main") & (s4.disease == "influenza")]
    for _, u in use[use.usable].iterrows():
        tab = seasons(series_for(wk, u.country), int(u.onset_week), exclude=EXCL)
        ref = s4[s4.site == u.country]
        cols = ["season", "lam_mean", "mean_I", "G_hat", "size"]
        if len(tab) != len(ref) or not np.allclose(tab[cols].to_numpy(float),
                                                   ref[cols].to_numpy(float)):
            sys.exit(f"STOP H3: season code does not reproduce s4 for {u.country}")
    # hold-out countries
    site_rows, season_rows = [], []
    for country in HOLDOUT:
        u = use[use.country == country].iloc[0]
        tab = seasons(series_for(wk, country), int(u.onset_week), exclude=EXCL)
        site_rows.append({"country": country, "hemisphere": u.hemisphere, **per_site(tab)})
        tt = tab.copy(); tt.insert(0, "country", country); season_rows.append(tt)
    S = pd.DataFrame(site_rows)
    SE = pd.concat(season_rows, ignore_index=True)
    # pooled: partial (pre-registered) and raw (descriptive)
    P = []
    for p in PRED:
        for kind, col, ncol in [("partial_given_year", f"pr_{p}", "n_eff"), ("raw_pearson", f"r_{p}", "n")]:
            r, lo, hi, tau2, k = pool(S, col, ncol)
            rec = dict(predictor=p, correlation=kind, pooled=r, lo95=lo, hi95=hi, tau2=tau2, sites=k)
            if p == "G_hat" and kind == "partial_given_year":
                rec["verdict"] = "CONFIRMED" if (r > 0 and lo > 0) else "NOT CONFIRMED"
            P.append(rec)
    P = pd.DataFrame(P)
    # leave-one-country-out (descriptive)
    L = []
    for c in S.country:
        g = S[S.country != c]
        for p in PRED:
            r, lo, hi, tau2, k = pool(g, f"pr_{p}", "n_eff")
            L.append(dict(left_out=c, predictor=p, pooled_partial=r, lo95=lo, hi95=hi, sites=k))
    L = pd.DataFrame(L)
    # power (descriptive)
    neff = S["n_eff"].dropna()
    W = pd.DataFrame([dict(r_true=rt, power=power(rt, neff)[0], se_z=power(rt, neff)[1],
                           sites=len(neff), sum_neff_minus3=float(np.sum(neff - 3)))
                      for rt in [R_EXPLORE, R_EXPLORE / 2]])
    # all 30 countries (main 15 from s4/s4b + hold-out 15), descriptive summary
    ms = pd.read_csv(os.path.join(DER, "s4_site_results.csv"))
    ms = ms[(ms.analysis == "main") & (ms.disease == "influenza")].set_index("site")
    mp = pd.read_csv(os.path.join(DER, "s4b_trend_partial_sites.csv"))
    mp = mp[(mp.analysis == "main") & (mp.disease == "influenza")].set_index("site")
    M = pd.DataFrame({"country": ms.index, "n": ms["n"].to_numpy(),
                      "n_eff": mp.loc[ms.index, "n_eff"].to_numpy(),
                      **{f"r_{p}": ms[f"r_{p}"].to_numpy() for p in PRED},
                      **{f"pr_{p}": mp.loc[ms.index, f"pr_{p}"].to_numpy() for p in PRED}})
    A = pd.concat([M.assign(set="main"), S.assign(set="holdout")], ignore_index=True)
    C = []
    for p in PRED:
        for kind, col, ncol in [("partial_given_year", f"pr_{p}", "n_eff"), ("raw_pearson", f"r_{p}", "n")]:
            r, lo, hi, tau2, k = pool(A, col, ncol)
            C.append(dict(predictor=p, correlation=kind, pooled=r, lo95=lo, hi95=hi, tau2=tau2, sites=k))
    return S, P, SE, L, W, pd.DataFrame(C)


# ---------------------------------------------------------------- main
dc.self_test()
use = pd.read_csv(os.path.join(DER, "s3_flu_usability.csv"))
built = use[use.complete_seasons.between(7, 9) & (use.seasonality_r2 >= 0.20)
            & (use.median_count_in_blocks >= 1)]
if sorted(built.country) != sorted(HOLDOUT):
    sys.exit("STOP H1: hold-out set differs from the pre-registered list")
if set(HOLDOUT) & set(use[use.usable].country):
    sys.exit("STOP H2: a hold-out country is in the main set")
print("H1/H2 passed: hold-out set is the 15 pre-registered countries, none in the main set")
wk = load_weekly()
out1 = run(wk, use)
print("H3/H4 passed: season code reproduces s4 on all 15 main countries; trends removed exactly")
out2 = run(wk, use)
if not all(a.equals(b) for a, b in zip(out1, out2)):
    sys.exit("STOP H5: second run differs")
print("H5 passed: reproducible")
S, P, SE, L, W, C = out1
C.to_csv(os.path.join(DER, "s5_all30_pooled.csv"), index=False)
S.to_csv(os.path.join(DER, "s5_holdout_sites.csv"), index=False)
P.to_csv(os.path.join(DER, "s5_holdout_pooled.csv"), index=False)
SE.to_csv(os.path.join(DER, "s5_holdout_seasons.csv"), index=False)
L.to_csv(os.path.join(DER, "s5_holdout_loo.csv"), index=False)
W.to_csv(os.path.join(DER, "s5_holdout_power.csv"), index=False)

pd.set_option("display.width", 200)
print(S.to_string(index=False))
print(P.to_string(index=False))
g = L[L.predictor == "G_hat"]
print(f"leave-one-out, G_hat partial: pooled from {g.pooled_partial.min():.3f} to "
      f"{g.pooled_partial.max():.3f}; lower bound > 0 in {int((g.lo95 > 0).sum())} of {len(g)}")
print(W.to_string(index=False))
print("all 30 influenza countries (descriptive):")
print(C.to_string(index=False))
v = P[(P.predictor == "G_hat") & (P.correlation == "partial_given_year")].iloc[0]
print(f"VERDICT (pre-registered): {v.verdict}  (pooled partial r = {v.pooled:.3f}, "
      f"95% CI {v.lo95:.3f} to {v.hi95:.3f}, {int(v.sites)} countries)")
