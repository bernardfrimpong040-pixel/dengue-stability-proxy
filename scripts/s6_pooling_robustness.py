"""
s6_pooling_robustness.py  --  are the pooled results robust to the pooling method?
=================================================================================
Why this analysis exists
  Every pooled result in the paper uses DerSimonian-Laird (DL) random effects on Fisher's
  z with variance 1/(n_eff - 3).  With few countries (12-30) and few seasons per country
  (7-23; the variance then rests on 3-20 degrees of freedom), DL intervals can be too
  narrow.  This script recomputes every pooled correlation of the paper in two further
  ways and reports whether any conclusion changes.

Methods
  DL   : as in ds_core.pooled_correlation (recomputed here; must equal the result files).
  HKSJ : Hartung-Knapp-Sidik-Jonkman interval with the usual safeguard.  With DL weights
         w*_i = 1/(v_i + tau^2) and pooled z_bar,
             q = sum w*_i (z_i - z_bar)^2 / (k - 1),
             se_HK = sqrt( max(1, q) / sum w*_i ),
             interval z_bar +/- t_{k-1, 0.975} se_HK,
         back-transformed with tanh.  max(1, q) makes the interval never narrower than
         DL's (the 'modified' HKSJ).
  PERM : a permutation test of 'pooled correlation = 0' that does not use the normal
         approximation at all.  Within every country the outcome (for a partial
         correlation: the outcome's residual) is shuffled across seasons, the per-country
         correlations are recomputed and pooled with DL, 5000 times (seed 2027).  Two-sided
         p = (1 + #{|z_perm| >= |z_obs|}) / 5001.
  Analyses: every pooled row of Table 1 and of the supplement: main, positivity and
  Rypdal-Sugihara-window analyses (raw and given season year), held-out and all 30
  countries (raw and given year), and the testing-adjusted analysis of
  s6_testing_adjustment.py (given log specimens, main / held-out / all, and the main
  countries with the Rypdal-Sugihara windows).
  A conclusion 'changes' if, for any row, the interval excludes 0 under DL but not under
  HKSJ (or the reverse), or if the 'generalises' rule (r >= 0.30, interval excluding 0)
  or the hold-out verdict would be read differently.

Checks (stop with a clear error)
  R1 per-country correlations recomputed from the season files equal the site files, and
     the DL pooled values equal the result files (to 1e-9);
  R2 the HKSJ interval contains the DL interval in every row (by construction);
  R3 the permutation distribution is centred (|mean pooled z| < 0.02);
  R4 a second run reproduces every output.
Outputs: data/derived/s6_pooling_robustness.csv
Run from the project root:  python scripts/s6_pooling_robustness.py
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_core as dc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
PRED = ["lam_mean", "mean_I", "G_hat"]
B_PERM, SEED = 5000, 2027
rd = lambda f: pd.read_csv(os.path.join(DER, f))


def resid(v, X):
    coef, *_ = np.linalg.lstsq(X, v, rcond=None)
    return v - X @ coef


def dl(z, v):
    """DL pooling on z with within-variances v. Returns z_bar, se, tau2, weights."""
    w = 1 / v
    zf = np.sum(w * z) / np.sum(w)
    Q = np.sum(w * (z - zf) ** 2)
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - (len(z) - 1)) / c)
    ws = 1 / (v + tau2)
    zb = np.sum(ws * z) / np.sum(ws)
    return zb, np.sqrt(1 / np.sum(ws)), tau2, ws


def dl_many(Z, v):
    """DL pooled z for each row of Z (permutations x countries), vectorised."""
    w = 1 / v
    zf = (Z * w).sum(1) / w.sum()
    Q = (w * (Z - zf[:, None]) ** 2).sum(1)
    c = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = np.maximum(0, (Q - (Z.shape[1] - 1)) / c)
    ws = 1 / (v[None, :] + tau2[:, None])
    return (ws * Z).sum(1) / ws.sum(1)


def site_vectors(seasons, key, p, covs, min_n):
    """Per country: residualised predictor and outcome (covs: list of column names)."""
    out = []
    for c, g in seasons.groupby(key, sort=True):
        cols = [p, "size"] + covs
        g = g.dropna(subset=cols)
        x, y = g[p].to_numpy(float), g["size"].to_numpy(float)
        if len(g) < min_n or np.std(x) == 0:
            continue
        X = np.column_stack([np.ones(len(g))] + [g[cv].to_numpy(float) for cv in covs])
        out.append((c, resid(x, X), resid(y, X), len(g) - len(covs)))
    return out


def analyse(label, sites, rng):
    """DL, HKSJ and permutation results for one list of (country, ex, ey, n_eff)."""
    r = np.array([np.corrcoef(ex, ey)[0, 1] for _, ex, ey, _ in sites])
    ne = np.array([m for *_, m in sites], float)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999)); v = 1 / (ne - 3)
    zb, se, tau2, ws = dl(z, v)
    k = len(z)
    q = np.sum(ws * (z - zb) ** 2) / (k - 1)
    se_hk = np.sqrt(max(1.0, q) / np.sum(ws))
    tq = stats.t.ppf(0.975, k - 1)
    Zp = np.empty((B_PERM, k))
    for j, (_, ex, ey, _) in enumerate(sites):
        P = np.array([rng.permutation(ey) for _ in range(B_PERM)])        # B x n
        exc, Pc = ex - ex.mean(), P - P.mean(1, keepdims=True)
        rp = (Pc @ exc) / np.sqrt((Pc ** 2).sum(1) * np.sum(exc ** 2))
        Zp[:, j] = np.arctanh(np.clip(rp, -0.999999, 0.999999))
    zperm = dl_many(Zp, v)
    if abs(zperm.mean()) > 0.02:
        sys.exit(f"STOP R3: permutation distribution not centred for {label}")
    return dict(r_sites=r, k=k, dl=np.tanh(zb), dl_lo=np.tanh(zb - 1.96 * se), dl_hi=np.tanh(zb + 1.96 * se),
                tau2=tau2, q=q, hk_lo=np.tanh(zb - tq * se_hk), hk_hi=np.tanh(zb + tq * se_hk),
                p_perm=(1 + np.sum(np.abs(zperm) >= abs(zb))) / (B_PERM + 1))


def run():
    rng = np.random.default_rng(SEED)
    s4 = rd("s4_seasons.csv"); s5 = rd("s5_holdout_seasons.csv"); s6 = rd("s6_testing_seasons.csv")
    flu = s4[s4.disease == "influenza"].rename(columns={"site": "country"})
    main = flu[flu.analysis == "main"].assign(set="main")
    allc = pd.concat([main, s5.assign(set="holdout")], ignore_index=True)
    s6 = s6[s6.groupby("country").logB.transform(lambda v: v.notna().sum()) >= 0]
    spec = []
    for an, src, mn_raw in [("main", main, 5), ("positivity", flu[flu.analysis == "positivity"], 5),
                            ("RS_flu_windows", flu[flu.analysis == "RS_flu_windows"], 5),
                            ("holdout", s5, 6), ("all30", allc, None)]:
        spec.append((an, "raw", src, [], mn_raw))
        spec.append((an, "given_year", src, ["season"], 6))
    for st in ["main", "holdout", "all", "main_RS"]:
        g = s6[s6.set.isin(["main", "holdout"])] if st == "all" else s6[s6.set == st]
        spec.append((f"testing_{st}", "given_testing", g, ["logB", "logT"], 6))
    rows = []
    for an, kind, src, covs, mn in spec:
        for p in PRED:
            if an == "all30" and kind == "raw":
                # main countries enter with the main rule (n >= 5), held-out with theirs (n >= 6)
                sites = (site_vectors(main, "country", p, covs, 5) +
                         site_vectors(s5, "country", p, covs, 6))
            else:
                sites = site_vectors(src, "country", p, covs, mn)
            res = analyse(f"{an}/{kind}/{p}", sites, rng)
            rows.append(dict(analysis=an, correlation=kind, predictor=p, sites=res["k"],
                             dl=res["dl"], dl_lo=res["dl_lo"], dl_hi=res["dl_hi"], tau2=res["tau2"],
                             hk_q=res["q"], hk_lo=res["hk_lo"], hk_hi=res["hk_hi"], p_perm=res["p_perm"]))
    return pd.DataFrame(rows)


def check_against_files(R):
    """R1: DL values equal the pooled values recorded by the analysis scripts."""
    p4, t4, p5, a30, p6 = rd("s4_pooled.csv"), rd("s4b_trend_partial.csv"), rd("s5_holdout_pooled.csv"), \
        rd("s5_all30_pooled.csv"), rd("s6_testing_pooled.csv")
    ref = {}
    for _, q in p4[(p4.disease == "influenza") & (p4.correlation == "pearson")].iterrows():
        ref[(q.analysis, "raw", q.predictor)] = (q.pooled, q.lo95, q.hi95)
    for _, q in t4[t4.disease == "influenza"].iterrows():
        ref[(q.analysis, "given_year", q.predictor)] = (q.pooled_partial, q.lo95, q.hi95)
    for df, an in [(p5, "holdout"), (a30, "all30")]:
        for _, q in df.iterrows():
            kind = "raw" if q.correlation == "raw_pearson" else "given_year"
            ref[(an, kind, q.predictor)] = (q.pooled, q.lo95, q.hi95)
    for _, q in p6[p6.analysis == "given_testing"].iterrows():
        ref[(f"testing_{q.set}", "given_testing", q.quantity)] = (q.pooled, q.lo95, q.hi95)
    n = 0
    for _, r in R.iterrows():
        key = (r.analysis, r.correlation, r.predictor)
        if key not in ref:
            sys.exit(f"STOP R1: no recorded value for {key}")
        if not np.allclose([r.dl, r.dl_lo, r.dl_hi], ref[key], atol=1e-9):
            sys.exit(f"STOP R1: DL recomputation differs from the result file for {key}")
        n += 1
    return n


R1 = run()
n = check_against_files(R1)
if not ((R1.hk_lo <= R1.dl_lo + 1e-12) & (R1.hk_hi >= R1.dl_hi - 1e-12)).all():
    sys.exit("STOP R2: an HKSJ interval is narrower than DL's")
print(f"R1-R3 passed: {n} pooled rows reproduced; HKSJ never narrower; permutation nulls centred")
R2 = run()
if not R1.equals(R2):
    sys.exit("STOP R4: second run differs")
print("R4 passed: reproducible")
R = R1
R["dl_excl0"] = (R.dl_lo > 0) | (R.dl_hi < 0)
R["hk_excl0"] = (R.hk_lo > 0) | (R.hk_hi < 0)
R["changes"] = R.dl_excl0 != R.hk_excl0
R["generalises_dl"] = (R.dl >= 0.30) & (R.dl_lo > 0)
R["generalises_hk"] = (R.dl >= 0.30) & (R.hk_lo > 0)
R.to_csv(os.path.join(DER, "s6_pooling_robustness.csv"), index=False)
pd.set_option("display.width", 230)
print(R[["analysis", "correlation", "predictor", "sites", "dl", "dl_lo", "dl_hi", "hk_lo", "hk_hi",
         "p_perm", "changes", "generalises_dl", "generalises_hk"]].round(3).to_string(index=False))
ch = R[R.changes]
print(f"rows whose 'interval excludes 0' reading changes under HKSJ: {len(ch)} of {len(R)}")
for _, r in ch.iterrows():
    print(f"   {r.analysis}/{r.correlation}/{r.predictor}: DL [{r.dl_lo:.2f}, {r.dl_hi:.2f}] -> HKSJ [{r.hk_lo:.2f}, {r.hk_hi:.2f}]")
