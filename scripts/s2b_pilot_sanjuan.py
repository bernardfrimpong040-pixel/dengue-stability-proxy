"""
s2b_pilot_sanjuan.py  --  pilot test P2: replicate Rypdal & Sugihara (2019), Fig. 3b/3d
======================================================================================

Protocol (written in the Stage 2a report, Section 5, before this script was run)
  data        NOAA San Juan weekly total cases, 1990-04-30 to 2013-04-23
  lambda_t    through-origin multiplier in running 12-week windows (12 pairs)
  assessment  <lambda> = mean of lambda_t over the 16 window-end weeks ending
              16 weeks before the onset date D
  onset D     first week starting on or after 1 September of season year Y
  size        total reported cases in the 52 weeks starting at D
  pass mark   Pearson rho(<lambda>, size) >= 0.60 ; amber 0.40-0.60 ; fail < 0.40

Also reported (descriptive, not part of the pass mark): the same correlation for
  <I>        mean weekly cases over the same weeks used by the assessment
             (the "momentum" predictor of their Supplementary Fig. 33)
  m_c        corrected multiplier (Corollary 1) computed on that same block
  r1, kappa  the two ingredients of identity (3.18) on that block

Checks (stop with a clear error):
  P2a  the weekly series has no gaps once ordered (one row per week);
  P2b  ds_core self-test passes (estimators agree with independent routes);
  P2c  every season used has a complete assessment block and a complete
       52-week outbreak window;
  P2d  a second run reproduces the output table exactly.
Output: data/derived/s2b_sanjuan_seasons.csv, data/derived/s2b_sanjuan_summary.csv
Run from the project root:  python scripts/s2b_pilot_sanjuan.py
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_core as dc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "derived")
T_WIN, N_ASSESS, LEAD, SIZE_WEEKS = 12, 16, 16, 52


def load_sanjuan():
    d = pd.read_csv(os.path.join(ROOT, "data", "raw", "noaa_dengue_challenge",
                                 "combined_sanjuan_testing.csv"))
    d.columns = [c.strip() for c in d.columns]
    d["date"] = pd.to_datetime(d["week_start_date"], format="%m/%d/%Y")
    d = d.sort_values("date").reset_index(drop=True)
    return d[["date", "total_cases"]]


def analyse(d):
    y = d["total_cases"].to_numpy(float)
    lam = dc.rolling_lambda(y, T_WIN)
    rows = []
    for Y in range(d["date"].dt.year.min(), d["date"].dt.year.max() + 1):
        later = np.where(d["date"] >= pd.Timestamp(Y, 9, 1))[0]
        if len(later) == 0:
            continue
        iD = later[0]                                  # index of onset week D
        i_end = iD - LEAD                              # last window-end week
        i_first = i_end - N_ASSESS + 1                 # first window-end week
        blk0 = i_first - T_WIN                         # first week any window uses
        if blk0 < 0 or iD + SIZE_WEEKS > len(y):
            continue                                   # incomplete season: skip
        lam_assess = lam[i_first:i_end + 1]
        block = y[blk0:i_end + 1]                      # all weeks the assessment uses
        if np.isnan(lam_assess).any() or np.isnan(block).any():
            sys.exit(f"STOP P2c: incomplete assessment block in season {Y}")
        r1, kap = dc.decomposition(block)
        rows.append(dict(season=Y, onset=d["date"][iD].date(),
                         lam_mean=float(np.mean(lam_assess)),
                         m_c=dc.corrected_m(block), mean_I=float(block.mean()),
                         r1=r1, kappa=kap, size=float(y[iD:iD + SIZE_WEEKS].sum())))
    return pd.DataFrame(rows)


d = load_sanjuan()
steps = d["date"].diff().dt.days.dropna()
if not steps.between(6, 9).all():                       # P2a
    sys.exit("STOP P2a: the San Juan series has a gap of more than one week")
dc.self_test()                                         # P2b
print("P2a passed: one row per week (steps of 6-9 days only at season boundaries)")
print("P2b passed: estimator self-test")
tab = analyse(d)
if not tab.equals(analyse(d)):                         # P2d
    sys.exit("STOP P2d: second run differs")
print(f"P2c/P2d passed: {len(tab)} complete seasons, reproducible")


def corr(x, yv):
    ok = np.isfinite(x) & np.isfinite(yv)
    r, p = stats.pearsonr(x[ok], yv[ok])
    rs, ps = stats.spearmanr(x[ok], yv[ok])
    return r, p, rs, ps, int(ok.sum())


summ = []
for name in ["lam_mean", "m_c", "mean_I", "r1", "kappa"]:
    r, p, rs, ps, n = corr(tab[name].to_numpy(), tab["size"].to_numpy())
    summ.append(dict(predictor=name, pearson=r, p_pearson=p, spearman=rs,
                     p_spearman=ps, n=n))
summ = pd.DataFrame(summ)
rho = float(summ.loc[summ.predictor == "lam_mean", "pearson"].iloc[0])
verdict = "PASS" if rho >= 0.60 else ("AMBER" if rho >= 0.40 else "FAIL")
summ["P2_verdict"] = verdict
tab.to_csv(os.path.join(OUT, "s2b_sanjuan_seasons.csv"), index=False)
summ.to_csv(os.path.join(OUT, "s2b_sanjuan_summary.csv"), index=False)
print(summ.to_string(index=False))
print(f"P2 verdict: {verdict} (Pearson rho = {rho:.3f}; pass mark 0.60)")
