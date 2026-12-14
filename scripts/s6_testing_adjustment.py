"""
s6_testing_adjustment.py  --  does adjusting directly for testing volume remove the skill?
=========================================================================================
Why this analysis exists
  The manuscript argues that much of the predictors' skill on raw counts comes from
  rising testing.  The evidence so far was indirect (test positivity, and a straight-line
  trend in season year).  This script adjusts directly for the number of specimens
  tested.  It was added after the main and hold-out results were known, at the review
  stage, and is reported as an additional analysis whatever it shows.

Rules (written before this script was run)
  Countries : the 15 main and 15 held-out FluNet countries.
  Seasons   : exactly the seasons of the main analysis (s4/s5: 12-pair windows,
              16 window ends, 16-week lead, 52-week outcome, 2020-03 to 2022-12 excluded),
              kept only if specimens processed are reported in all 28 assessment weeks
              and in at least 48 of the 52 outcome weeks.  A country enters if at least
              6 seasons remain (the rule of the trend analysis).
  Testing   : B = log(total specimens processed in the 28 assessment weeks),
              T = log(total specimens processed in the 52 outcome weeks, scaled to 52
              weeks if 1-4 weeks are missing, as for the outcome itself).
  (A) mechanism : pooled correlation of log(outcome size) with T, and of log(<I>) with B,
                  and of <lambda> with B.  If testing drives both sides, the first two
                  are large and positive.
  (B) adjusted  : partial correlation of each predictor with outcome size given B and T
                  (both predictor and outcome residualised on 1, B, T; effective sample
                  size n - 2), pooled with DerSimonian-Laird; separately for main,
                  held-out and all 30 countries.  For comparison, the raw Pearson
                  correlation on the same seasons.
  (C) adjusted for testing and year: given B, T and season year (n - 3), for countries
      with at least 7 seasons.
  (D) sensitivity: (B) and (C) repeated for the main countries with the influenza windows
      of Rypdal & Sugihara (30-pair windows, 5 window ends, lead 1 week; B then covers
      the 35 assessment weeks), the protocol closest to the original analysis.
  Reading (fixed here): the testing explanation is SUPPORTED if (A) shows positive pooled
  correlations of size with T and of <I> with B whose intervals exclude 0, and in (B) the
  pooled partial correlations of <lambda> and <I> are below 0.30 with intervals that
  include 0.  It is NOT SUPPORTED if either predictor keeps a pooled partial correlation
  >= 0.30 with an interval excluding 0.  Anything else is reported as UNCLEAR.

Checks (stop with a clear error)
  T1 the season code reproduces the main analysis's seasons (s4_seasons.csv for the main
     set and for the Rypdal-Sugihara windows, s5_holdout_seasons.csv for the held-out
     set): same seasons and values;
  T2 residuals are orthogonal to their covariates (|dot product| < 1e-8 relative);
  T3 each partial correlation equals the one obtained independently from the inverse of
     the correlation matrix of (x, y, covariates);
  T4 a second run reproduces every output.
Outputs: data/derived/s6_testing_seasons.csv, s6_testing_sites.csv, s6_testing_pooled.csv
Run from the project root:  python scripts/s6_testing_adjustment.py
"""
import os
import sys
import numpy as np
import flunet_io as fio
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_core as dc
import ds_seasons as ss

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
EXCL = ("2020-03-01", "2022-12-31")
PRED = ["lam_mean", "mean_I", "G_hat"]
MIN_SEASONS = 6


# ---------------------------------------------------------------- shared definitions
def g_hat(block):
    """Growth term estimate (copied from s4_main_analysis.py)."""
    t = np.arange(len(block))
    b = np.polyfit(t, np.log(np.asarray(block, float) + 0.5), 1)[0]
    return float(np.exp(b) - 1)


def load_weekly():
    """Positives and specimens processed per country-week (as in s4/s5)."""
    f = pd.read_csv(os.path.join(ROOT, "data", "raw", "flunet", "VIW_FNT.csv"), low_memory=False)
    f = f.drop_duplicates()
    f["date"] = pd.to_datetime(f["ISO_WEEKSTARTDATE"])
    w = fio.weekly(f)                      # specimens validated by source (flunet_io.py)
    fio.check(w)
    return w


def series_pair(wk, country):
    """Positives and specimens on the same regular weekly grid as the main analysis."""
    d = wk[wk.COUNTRY_AREA_TERRITORY == country].dropna(subset=["inf"])
    pos = ss.regular_grid(d["date"], d["inf"].to_numpy(float))
    spec = ss.regular_grid(d["date"], d["proc"].to_numpy(float)).reindex(pos.index)
    return pos, spec


def season_table(pos, spec, onset_woy, T_WIN=12, N_ASSESS=16, LEAD=16):
    """Seasons for given window settings with <lambda>, <I>, G_hat, size and testing B, T."""
    old = (ss.T_WIN, ss.N_ASSESS, ss.LEAD)
    ss.T_WIN, ss.N_ASSESS, ss.LEAD = T_WIN, N_ASSESS, LEAD
    try:
        tab = ss.seasons_for(pos, onset_woy=onset_woy, exclude=EXCL)
    finally:
        ss.T_WIN, ss.N_ASSESS, ss.LEAD = old
    if len(tab) == 0:
        return tab
    y, sp, dates = pos.to_numpy(float), spec.to_numpy(float), pos.index
    G, B, T = [], [], []
    for on in pd.to_datetime(tab["onset"]):
        iD = int(np.where(dates == on)[0][0])
        i_end = iD - LEAD
        blk0 = i_end - N_ASSESS + 1 - T_WIN
        G.append(g_hat(y[blk0:i_end + 1]))
        sb = sp[blk0:i_end + 1]
        so = sp[iD:iD + ss.SIZE_WEEKS]
        ok_o = np.isfinite(so) & (so > 0)
        B.append(np.log(sb.sum()) if (np.isfinite(sb).all() and (sb > 0).all()) else np.nan)
        T.append(np.log(so[ok_o].sum() * ss.SIZE_WEEKS / ok_o.sum()) if ok_o.sum() >= 48 else np.nan)
    tab["G_hat"], tab["logB"], tab["logT"] = G, B, T
    return tab


def resid(v, X):
    """Least-squares residual of v on the columns of X (X includes the constant)."""
    coef, *_ = np.linalg.lstsq(X, v, rcond=None)
    r = v - X @ coef
    if np.max(np.abs(X.T @ r)) > 1e-8 * max(1.0, np.max(np.abs(X.T @ v))):
        sys.exit("STOP T2: residual not orthogonal to its covariates")
    return r


def partial(x, y, covs):
    """Partial correlation of x and y given covs, by residuals; checked by matrix inversion."""
    X = np.column_stack([np.ones_like(x)] + covs)
    ex, ey = resid(x, X), resid(y, X)
    r = float(np.sum(ex * ey) / np.sqrt(np.sum(ex ** 2) * np.sum(ey ** 2)))
    P = np.linalg.inv(np.corrcoef(np.vstack([x, y] + covs)))         # T3: independent method
    r2 = -P[0, 1] / np.sqrt(P[0, 0] * P[1, 1])
    if abs(r - r2) > 1e-8:
        sys.exit("STOP T3: residual and matrix partial correlations differ")
    return r


def run(wk, use, ho_countries):
    ref4 = pd.read_csv(os.path.join(DER, "s4_seasons.csv"))
    ref4 = ref4[(ref4.analysis == "main") & (ref4.disease == "influenza")]
    ref5 = pd.read_csv(os.path.join(DER, "s5_holdout_seasons.csv"))
    refRS = pd.read_csv(os.path.join(DER, "s4_seasons.csv"))
    refRS = refRS[(refRS.analysis == "RS_flu_windows") & (refRS.disease == "influenza")]
    sets = ([("main", c) for c in sorted(use[use.usable].country)] + [("holdout", c) for c in sorted(ho_countries)]
            + [("main_RS", c) for c in sorted(use[use.usable].country)])
    S_rows, site_rows = [], []
    for setname, c in sets:
        u = use[use.country == c].iloc[0]
        pos, spec = series_pair(wk, c)
        if setname == "main_RS":
            tab = season_table(pos, spec, int(u.onset_week), 30, 5, 1)
            ref = refRS[refRS.site == c]
        else:
            tab = season_table(pos, spec, int(u.onset_week))
            ref = ref4[ref4.site == c] if setname == "main" else ref5[ref5.country == c]
        cols = ["season", "lam_mean", "mean_I", "G_hat", "size"]
        if len(tab) != len(ref) or not np.allclose(tab[cols].to_numpy(float), ref[cols].to_numpy(float)):
            sys.exit(f"STOP T1: seasons for {c} differ from the main analysis")
        tab.insert(0, "country", c); tab.insert(0, "set", setname)
        S_rows.append(tab)
        g = tab.dropna(subset=["logB", "logT"])
        rec = dict(set=setname, country=c, seasons_all=len(tab), n=len(g))
        if len(g) >= MIN_SEASONS:
            yv = g["size"].to_numpy(float)
            B, T, yr = g.logB.to_numpy(), g.logT.to_numpy(), g.season.to_numpy(float)
            rec["r_logsize_T"] = float(np.corrcoef(np.log(yv), T)[0, 1])
            rec["r_logI_B"] = float(np.corrcoef(np.log(g.mean_I.to_numpy(float) + 0.5), B)[0, 1])
            rec["r_lam_B"] = float(np.corrcoef(g.lam_mean.to_numpy(float), B)[0, 1])
            for p in PRED:
                x = g[p].to_numpy(float)
                rec[f"r_{p}"] = float(np.corrcoef(x, yv)[0, 1])
                rec[f"pt_{p}"] = partial(x, yv, [B, T])
                rec[f"pty_{p}"] = partial(x, yv, [B, T, yr]) if len(g) >= 7 else np.nan
        site_rows.append(rec)
    S = pd.concat(S_rows, ignore_index=True)
    R = pd.DataFrame(site_rows)
    P = []
    for setname in ["main", "holdout", "all", "main_RS"]:
        g = R[R.set.isin(["main", "holdout"])] if setname == "all" else R[R.set == setname]
        g = g[g.n >= MIN_SEASONS]
        specs = [("mechanism", "logsize_vs_T", "r_logsize_T", 0), ("mechanism", "logI_vs_B", "r_logI_B", 0),
                 ("mechanism", "lam_vs_B", "r_lam_B", 0)]
        for p in PRED:
            specs += [("raw_same_seasons", p, f"r_{p}", 0), ("given_testing", p, f"pt_{p}", 2),
                      ("given_testing_and_year", p, f"pty_{p}", 3)]
        for kind, what, col, lost in specs:
            r, lo, hi, tau2, k = dc.pooled_correlation(g[col], g["n"] - lost)
            P.append(dict(set=setname, analysis=kind, quantity=what, pooled=r, lo95=lo, hi95=hi,
                          tau2=tau2, sites=k))
    return S, R, pd.DataFrame(P)


def verdict(P):
    a = P[(P.set == "all")]
    mech = a[a.analysis == "mechanism"].set_index("quantity")
    adj = a[a.analysis == "given_testing"].set_index("quantity")
    mech_ok = all(mech.loc[q, "lo95"] > 0 for q in ["logsize_vs_T", "logI_vs_B"])
    keeps = any(adj.loc[p, "pooled"] >= 0.30 and adj.loc[p, "lo95"] > 0 for p in ["lam_mean", "mean_I"])
    gone = all(adj.loc[p, "pooled"] < 0.30 and adj.loc[p, "lo95"] <= 0 for p in ["lam_mean", "mean_I"])
    if keeps:
        return "NOT SUPPORTED"
    return "SUPPORTED" if (mech_ok and gone) else "UNCLEAR"


dc.self_test()
use = pd.read_csv(os.path.join(DER, "s3_flu_usability.csv"))
ho = pd.read_csv(os.path.join(DER, "s5_holdout_sites.csv")).country.tolist()
wk = load_weekly()
out1 = run(wk, use, ho)
print("T1-T3 passed: seasons reproduce s4/s5; residuals orthogonal; partial correlations agree")
out2 = run(wk, use, ho)
if not all(a.equals(b) for a, b in zip(out1, out2)):
    sys.exit("STOP T4: second run differs")
print("T4 passed: reproducible")
S, R, P = out1
v = verdict(P)
P["verdict_all30"] = v
S.to_csv(os.path.join(DER, "s6_testing_seasons.csv"), index=False)
R.to_csv(os.path.join(DER, "s6_testing_sites.csv"), index=False)
P.to_csv(os.path.join(DER, "s6_testing_pooled.csv"), index=False)
pd.set_option("display.width", 220)
print(R[["set", "country", "seasons_all", "n"]].to_string(index=False))
print(P.drop(columns="verdict_all30").to_string(index=False))
print(f"Testing explanation (rule fixed in the header, all 30 countries): {v}")
