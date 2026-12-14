"""
s11_data_sensitivity.py  --  sensitivity analyses of the data asked for by the third review
==========================================================================================
Why this script exists
  The third review asked whether the near-zero adjusted correlation of the proxy is an
  artefact of (m12) low counts, where by Corollary 2 the proxy mostly measures the count
  level; (m13) correlations over short trending series; and (m13) testing volume itself,
  which test positivity divides out.

Analyses (both fixed-onset protocols; pooled by DerSimonian-Laird on Fisher's scale,
v = 1/(n - p - 3), as in the paper)
  (1) High-count countries: the testing sample (seasons with B and T; countries with at
      least 6 such seasons) restricted to countries whose median assessment-period count is
      at least 10 positives a week.  Proxy and mean incidence: raw, given year, given B, given
      B and year.
  (2) First differences: within each country, consecutive season years only, the change in
      log season size against the change in the predictor; raw, and given the change in B.
  (3) Test positivity: the whole analysis repeated on weekly percentage positive (positives /
      specimens x 100, valid weeks only) in all 30 countries: predictors and outcome are
      computed on positivity, so testing volume is divided out.  Raw and given year.
Checks (stop with a clear error)
  E1 the full testing-sample pooled values recomputed here equal s7_pooled.csv;
  E2 on positivity, the season tables use the same onsets as s7_seasons.csv where both exist;
  E3 the pooled value with interval agrees with the pooling function of s11_matched_sim.py.
Output: data/derived/s11_data_sensitivity.csv
Run from the project root:  python scripts/s11_data_sensitivity.py
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_seasons as ss
import s7_protocols as sp
from s11_matched_sim import partial_r, dl_pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
ADJ = {"none": [], "year": ["season"], "B": ["logB"], "B_year": ["logB", "season"]}


def dl_ci(rs, ns, p):
    """DerSimonian-Laird pooled r with 95 % interval (same estimator as s11_matched_sim.dl_pool)."""
    r, n = np.asarray(rs, float), np.asarray(ns, float)
    ok = np.isfinite(r) & (n - p - 3 > 0)
    z, v = np.arctanh(np.clip(r[ok], -0.999999, 0.999999)), 1 / (n[ok] - p - 3)
    w = 1 / v
    zf = np.sum(w * z) / np.sum(w)
    t2 = max(0.0, (np.sum(w * (z - zf) ** 2) - (len(z) - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w)))
    ws = 1 / (v + t2)
    zb, se = np.sum(ws * z) / np.sum(ws), np.sum(ws) ** -0.5
    return float(np.tanh(zb)), float(np.tanh(zb - 1.96 * se)), float(np.tanh(zb + 1.96 * se)), int(ok.sum())


def pool(d, pred, cols, outcome="size"):
    rs, ns = [], []
    for _, g in d.groupby("country"):
        g = g.dropna(subset=[pred, outcome] + cols)
        if len(g) < len(cols) + 4:
            continue
        rs.append(partial_r(g[pred].to_numpy(float), g[outcome].to_numpy(float), [g[c].to_numpy(float) for c in cols]))
        ns.append(len(g))
    if len(rs) < 3:
        return np.nan, np.nan, np.nan, len(rs)
    r, lo, hi, k = dl_ci(rs, ns, len(cols))
    if abs(r - dl_pool(rs, ns, len(cols))[0]) > 1e-12:
        sys.exit("STOP E3: the two pooling functions disagree")
    return r, lo, hi, k


def main():
    S = pd.read_csv(os.path.join(DER, "s7_seasons.csv"))
    P7 = pd.read_csv(os.path.join(DER, "s7_pooled.csv"))
    out = []
    for proto in ["RS", "main"]:
        d = S[S.protocol == proto].dropna(subset=["logB", "logT"])
        keep = d.groupby("country").size()
        d = d[d.country.isin(keep[keep >= 6].index)]
        # E1
        r, _, _, k = pool(d, "lam_mean", ["logB"])
        ref = P7[(P7.protocol == proto) & (P7.group == "all") & (P7["sample"] == "testing") & (P7.adjust == "B")
                 & (P7.outcome == "size") & (P7.predictor == "lam_mean")].iloc[0]
        if abs(r - ref.r) > 1e-6 or k != int(ref.k):
            sys.exit(f"STOP E1: {proto} {r} vs {ref.r}")
        # (1) high counts
        med = d.groupby("country").mean_I.median()
        hi = d[d.country.isin(med[med >= 10].index)]
        for pred in ["lam_mean", "mean_I"]:
            for adj, cols in ADJ.items():
                r, lo, hi_, k = pool(hi, pred, cols)
                out.append(dict(analysis="high_count", protocol=proto, predictor=pred, adjust=adj, r=r, lo=lo, hi=hi_, k=k))
        # (2) first differences on log size
        rows = []
        for c, g in d.groupby("country"):
            g = g.sort_values("season")
            g = g.assign(ls=np.log(g["size"]))
            dd = g[["season", "ls", "lam_mean", "mean_I", "logB"]].diff()
            dd["country"] = c
            dd = dd[dd.season == 1]                                   # consecutive seasons only
            rows.append(dd)
        D = pd.concat(rows)
        for pred in ["lam_mean", "mean_I"]:
            for adj, cols in [("none", []), ("B", ["logB"])]:
                r, lo, hi_, k = pool(D, pred, cols, outcome="ls")
                out.append(dict(analysis="first_diff", protocol=proto, predictor=pred, adjust=adj, r=r, lo=lo, hi=hi_, k=k))
    # (3) positivity, all 30 countries
    wk = sp.load_weekly()
    use = pd.read_csv(os.path.join(DER, "s3_flu_usability.csv"))
    ho = pd.read_csv(os.path.join(DER, "s5_holdout_sites.csv")).country.tolist()
    countries = sorted(use[use.usable].country) + sorted(ho)
    for proto in ["RS", "main"]:
        tabs = []
        for c in countries:
            onset_week = int(use[use.country == c].onset_week.iloc[0])
            pos, spec = sp.series_pair(wk, c)
            ok = spec.notna() & (spec > 0) & pos.notna()
            perc = pd.Series(np.where(ok, 100 * pos / spec.where(spec > 0), np.nan), index=pos.index)
            T_WIN, N_ASSESS, LEAD = sp.PROTOCOLS[proto]
            old = (ss.T_WIN, ss.N_ASSESS, ss.LEAD)
            ss.T_WIN, ss.N_ASSESS, ss.LEAD = T_WIN, N_ASSESS, LEAD
            try:
                t = ss.seasons_for(perc, onset_woy=onset_week, exclude=sp.EXCL)
            finally:
                ss.T_WIN, ss.N_ASSESS, ss.LEAD = old
            if len(t) == 0:
                continue
            ref = S[(S.protocol == proto) & (S.country == c)]
            both = set(t.season) & set(ref.season)
            m = t.set_index("season").loc[sorted(both), "onset"].astype(str).to_numpy()
            n_ = ref.set_index("season").loc[sorted(both), "onset"].astype(str).to_numpy()
            if not (m == n_).all():
                sys.exit(f"STOP E2: onsets differ for {c}")
            t["country"] = c
            tabs.append(t)
        Pd = pd.concat(tabs)
        keep = Pd.groupby("country").size()
        Pd = Pd[Pd.country.isin(keep[keep >= 6].index)]
        for pred in ["lam_mean", "mean_I"]:
            for adj, cols in [("none", []), ("year", ["season"])]:
                r, lo, hi_, k = pool(Pd, pred, cols)
                out.append(dict(analysis="positivity", protocol=proto, predictor=pred, adjust=adj, r=r, lo=lo, hi=hi_, k=k))
    O = pd.DataFrame(out)
    O.to_csv(os.path.join(DER, "s11_data_sensitivity.csv"), index=False)
    print(O.round(3).to_string(index=False))
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
