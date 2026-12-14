"""
s10_primary.py  --  the primary family with Holm's correction, and a mixed-model sensitivity analysis
=================================================================================================
Why this script exists
  A second independent review found that the paper reports many tests without saying
  which ones carry its claims (multiplicity, M7), and that the pooled correlations should
  be checked against a model that uses every season at once (M8).

Part 1 -- the primary family.  The paper's claims rest on seven tests, fixed here (after the
  results were known, which the paper states; the correction is therefore a conservative
  presentation, not a pre-registration):
    H1  raw within-country correlation of the proxy with next-season size  (main, original)
    H2  proxy minus mean incidence, raw                                      (main, original)
    H3  proxy given pre-season tests B                                       (main, original)
    H4  out-of-sample forecasts: proxy added to the baseline (backtest, M1)
  p-values: H1, H3 from the within-country shuffle null (s7_pooled.csv, p_shuffle);
  H2, H4 from the normal approximation to the bootstrap interval,
      se = (hi - lo) / (2 x 1.96),   z = estimate / se,   p = 2 (1 - Phi(|z|)).
  Holm: sort the m = 7 p-values, p_(1) <= ... <= p_(m); the adjusted value is
      p~_(i) = max_{j <= i} min(1, (m - j + 1) p_(j)).

Part 2 -- mixed model.  For each protocol, log size is regressed on the standardised
  proxy (or log mean incidence), centred within each country and scaled by the SD of the
  centred values (so that, as in the correlations, only within-country variation counts),
  with a centred season year, and optionally log B, with a
  random intercept and a random slope for the predictor by country (statsmodels MixedLM,
  REML).  Reported: the fixed slope (change in log size per pooled SD of the predictor) and
  its 95 % Wald interval.

Checks (stop with a clear error)
  P1 the seven tests are found exactly once in the input files;
  P2 Holm's adjustment reproduces a hand-worked example;
  P3 the mixed model recovers a known slope from simulated data (within 0.05).
Outputs: data/derived/s10_primary.csv, data/derived/s10_mixed.csv
Run from the project root:  python scripts/s10_primary.py
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
import statsmodels.formula.api as smf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
warnings.filterwarnings("ignore")


def holm(p):
    """Holm step-down adjusted p-values, returned in the input order."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        adj[j] = run
    return adj


def p_from_interval(est, lo, hi):
    se = (hi - lo) / (2 * 1.96)
    return float(2 * (1 - norm.cdf(abs(est) / se)))


def primary():
    P = pd.read_csv(os.path.join(DER, "s7_pooled.csv"))
    C = pd.read_csv(os.path.join(DER, "s7_compare.csv"))
    B = pd.read_csv(os.path.join(DER, "s9_backtest_summary.csv"))
    rows = []
    for proto in ["main", "RS"]:
        for hyp, sample, adj in [("H1", "full", "none"), ("H3", "testing", "B")]:
            q = P[(P.protocol == proto) & (P.group == "all") & (P["sample"] == sample) & (P.adjust == adj)
                  & (P.outcome == "size") & (P.predictor == "lam_mean")]
            if len(q) != 1:
                sys.exit(f"STOP P1: {hyp} {proto} found {len(q)} times")
            x = q.iloc[0]
            rows.append(dict(hyp=hyp, protocol=proto, estimate=x.r, lo=x.lo, hi=x.hi, p=x.p_shuffle,
                             p_source="within-country shuffle null"))
        q = C[(C.protocol == proto) & (C.group == "all") & (C.adjust == "none")]
        if len(q) != 1:
            sys.exit(f"STOP P1: H2 {proto} found {len(q)} times")
        x = q.iloc[0]
        rows.append(dict(hyp="H2", protocol=proto, estimate=x["diff"], lo=x.lo, hi=x.hi,
                         p=p_from_interval(x["diff"], x.lo, x.hi), p_source="bootstrap (normal approx.)"))
    q = B[B.model == "M1"]
    if len(q) != 1:
        sys.exit("STOP P1: H4 not found once")
    x = q.iloc[0]
    rows.append(dict(hyp="H4", protocol="main", estimate=x["diff"], lo=x.lo, hi=x.hi,
                     p=p_from_interval(x["diff"], x.lo, x.hi), p_source="bootstrap (normal approx.)"))
    D = pd.DataFrame(rows)
    D["p_holm"] = holm(D.p.to_numpy())
    return D


def mixed():
    S = pd.read_csv(os.path.join(DER, "s7_seasons.csv"))
    out = []
    for proto in ["main", "RS"]:
        d = S[(S.protocol == proto)].copy()
        d["ly"] = np.log(d["size"])
        d["yr"] = d.season - d.groupby("country").season.transform("mean")
        d["li"] = np.log(d.mean_I + 0.5)
        for src, z in [("lam_mean", "lam_z"), ("li", "I_z")]:      # within-country centring, so that
            c = d[src] - d.groupby("country")[src].transform("mean")  # only within-country variation
            d[z] = c / c.std()                                         # enters the fixed slope
        d["logB"] = d.logB - d.groupby("country").logB.transform("mean")
        for pred in ["lam_z", "I_z"]:
            for adj, form, sub in [("year", f"ly ~ {pred} + yr", d),
                                   ("B_year", f"ly ~ {pred} + yr + logB", d.dropna(subset=["logB"]))]:
                try:
                    m = smf.mixedlm(form, sub, groups=sub["country"], re_formula=f"~{pred}").fit(reml=True)
                except Exception:
                    m = smf.mixedlm(form, sub, groups=sub["country"]).fit(reml=True)
                ci = m.conf_int().loc[pred]
                out.append(dict(protocol=proto, predictor=pred, adjust=adj, slope=float(m.params[pred]),
                                lo=float(ci[0]), hi=float(ci[1]), n=len(sub), k=sub.country.nunique(),
                                converged=bool(m.converged)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    # P2: Holm on a hand-worked example: p = (0.01, 0.04, 0.03, 0.20), m = 4
    #   sorted 0.01, 0.03, 0.04, 0.20 -> 0.04, 0.09, 0.09 (max with 0.08), 0.20
    if not np.allclose(holm([0.01, 0.04, 0.03, 0.20]), [0.04, 0.09, 0.09, 0.20]):
        sys.exit("STOP P2: Holm adjustment wrong")
    # P3: mixed model recovers a known slope
    rng = np.random.default_rng(5)
    g = np.repeat(np.arange(20), 10)
    x = rng.normal(size=200)
    yv = 1 + rng.normal(0, 0.5, 20)[g] + (0.4 + rng.normal(0, 0.1, 20)[g]) * x + rng.normal(0, 0.3, 200)
    t = pd.DataFrame(dict(y=yv, x=x, g=g))
    est = smf.mixedlm("y ~ x", t, groups=t["g"], re_formula="~x").fit(reml=True).params["x"]
    if abs(est - 0.4) > 0.05:
        sys.exit(f"STOP P3: mixed model slope {est:.3f}, expected 0.4")
    D = primary()
    D.to_csv(os.path.join(DER, "s10_primary.csv"), index=False)
    M = mixed()
    M.to_csv(os.path.join(DER, "s10_mixed.csv"), index=False)
    print(D.round(4).to_string(index=False))
    print(M.round(3).to_string(index=False))
    print("ALL CHECKS PASSED")
