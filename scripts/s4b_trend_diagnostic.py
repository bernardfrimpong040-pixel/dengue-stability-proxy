"""
s4b_trend_diagnostic.py  --  EXPLORATORY check (not pre-registered): secular trends
==================================================================================

Why this check
  In the main analysis (s4_main_analysis.py) the pre-specified secondary analysis on
  influenza test POSITIVITY showed no generalisation for any predictor, while the
  analysis on positive COUNTS did.  Counts rise over the years with testing volume
  (median 5-fold, Stage 1 audit), and a slow rise can make any predictor computed
  from counts correlate with outbreak size across seasons simply because both grow
  with calendar time.  This script asks whether the count-based correlations
  survive once a linear trend in season year is removed from both the predictor
  and the outcome (partial correlation given season year).

  This was decided AFTER seeing the main results, so it is reported as exploratory
  and does not change the pre-registered verdicts.

Method: per site, regress predictor and size separately on season year (straight
line), correlate the residuals; pool with the same random-effects method.  The
effective sample size for pooling is n - 1 (one extra parameter removed).
Checks: D1 inputs present; D2 residualisation removes the trend exactly (residuals
uncorrelated with year to 1e-10); D3 reproducible (no randomness).
Output: data/derived/s4b_trend_partial.csv
Run from the project root:  python scripts/s4b_trend_diagnostic.py
"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_core as dc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
f = os.path.join(DER, "s4_seasons.csv")
if not os.path.isfile(f):
    sys.exit("STOP D1: run s4_main_analysis.py first")
SE = pd.read_csv(f)
PRED = ["lam_mean", "mean_I", "G_hat"]


def resid(v, t):
    A = np.vstack([np.ones_like(t), t]).T
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    r = v - A @ coef
    if abs(np.corrcoef(r, t)[0, 1]) > 1e-10 and np.std(r) > 0:
        sys.exit("STOP D2: residual still correlated with year")
    return r


def run():
    rows = []
    for (an, dis, site), g in SE.groupby(["analysis", "disease", "site"]):
        t = g["season"].to_numpy(float)
        rec = dict(analysis=an, disease=dis, site=site, n=len(g))
        for p in PRED:
            x = g[p].to_numpy(float); y = g["size"].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 6 or np.std(x[ok]) == 0:
                rec[f"pr_{p}"] = np.nan; continue
            rec[f"pr_{p}"] = float(np.corrcoef(resid(x[ok], t[ok]), resid(y[ok], t[ok]))[0, 1])
            rec["n_eff"] = int(ok.sum()) - 1
        rows.append(rec)
    S = pd.DataFrame(rows)
    P = []
    for (an, dis), g in S.groupby(["analysis", "disease"]):
        for p in PRED:
            gg = g[np.isfinite(g[f"pr_{p}"])]
            pr = dc.pooled_correlation(gg[f"pr_{p}"], gg["n_eff"])
            P.append(dict(analysis=an, disease=dis, predictor=p, pooled_partial=pr[0],
                          lo95=pr[1], hi95=pr[2], tau2=pr[3], sites=pr[4]))
    return S, pd.DataFrame(P)


S, P = run()
S2, P2 = run()
if not (S.equals(S2) and P.equals(P2)):
    sys.exit("STOP D3: not reproducible")
P.to_csv(os.path.join(DER, "s4b_trend_partial.csv"), index=False)
S.to_csv(os.path.join(DER, "s4b_trend_partial_sites.csv"), index=False)
print("D1-D3 passed")
print(P.to_string(index=False))
