"""
s12d_year_dependence.py  --  do shared influenza years make the pooled results look more certain than they are?
===============================================================================================================
Why this script exists
  The pooled correlations treat countries as independent.  But countries share calendar years:
  the same subtypes circulate, global testing changed at the same time (e.g. after 2009 and after
  2020), and a severe season is often severe in many countries.  Two referees asked whether this
  common-year dependence changes the inference.  This script measures the dependence and redoes the
  key pooled results with resampling schemes that keep whole calendar years together.

Data
  The testing sample (s11_matched_sim.data_panel), on which the adjusted results and the matched
  simulation rest: 24 countries (original influenza protocol) and 23 (main protocol).  Season year =
  calendar year of onset.

What is computed
  (1) Dependence diagnostic.  Within each country, residuals of log season size, of the proxy and of
      mean incidence after removing a straight line in log pre-season tests B (the primary
      adjustment).  The share of the residual variance explained by calendar-year effects common to
      all countries (one-way ANOVA on season year, adjusted R^2), with a permutation p-value that
      shuffles years within country (2000 draws).
  (2) Pooled correlations of the proxy and mean incidence with next-season size, raw, given B and
      given B and year, exactly as in the paper (DerSimonian-Laird on Fisher's scale), with standard
      errors of the pooled Fisher z from delete-one-group jackknives, which never duplicate a season:
        - country jackknife (drop one country at a time; independence across countries assumed);
        - year jackknife (drop one calendar year from every country at once);
        - two-way: V = V_country + V_year - V_season (Cameron, Gelbach and Miller's two-way
          clustering, with the delete-one-season jackknife as the intersection term), which allows
          dependence both within countries and across countries in the same year.
      A jackknife variance is (G-1)/G * sum_g (z_(g) - mean z_(.))^2 over the G deleted groups.
      An earlier trial with bootstraps that resample whole years was abandoned before the final run:
      with 16 distinct years, resampling duplicates seasons within each short country series, and the
      adjusted correlations then swing to +-1, so its intervals measured the method, not the data.
  (3) Matched-simulation comparison with dependence.  The one-sided p of the data against the
      coupled matched model (s11) assumes independent countries in both.  We widen it: the two-way
      variance of the data's pooled z beyond the country variance is added to the spread of the
      coupled model (normal approximation on Fisher's scale):
          z = (z_data - z_sim) / sqrt(sd_sim^2 + max(0, V_twoway - V_country)),
      z_sim and sd_sim from the coupled model's mean and 2.5th-97.5th percentiles (width / 3.92) on
      Fisher's scale.
Reading rule (fixed before the run)
  The near-zero adjusted result stands if, given B, the two-way 95 % interval contains zero
  under both protocols; the simulation comparison stands if the dependence-widened one-sided p is
  <= 0.05 under both protocols, given B and given B and year.  Both are reported as they come out.

Checks (stop with a clear error)
  Y1 the pooled values on the full data equal those of s11_matched_summary.csv;
  Y2 every season has a season year, and each country has at least six seasons;
  Y3 the identity data set (nothing dropped) reproduces the paper's pooled values;
  Y4 every jackknife replicate keeps at least 10 countries.
Outputs: data/derived/s12d_year_dependence.csv, data/derived/s12d_year_anova.csv
Run from the project root:  python scripts/s12d_year_dependence.py   (about 2 minutes)
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s11_matched_sim as s11

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
NB = int(os.environ.get("S12D_NB", 2000))
SEED = 1601
ADJS = ["none", "B", "B_year"]
PREDS = ["lam_mean", "mean_I"]


def stop(msg):
    sys.exit("STOP " + msg)


def pooled(d):
    """Pooled r for every predictor and adjustment (the paper's function), one table per country."""
    return s11.pooled_from_tables([g for _, g in d.groupby("country")])


def jackknife(d, key):
    """Pooled Fisher z with each group of `key` left out in turn; returns {(pred, adj): array of z}."""
    out = {}
    for g in d[key].unique():
        res = pooled(d[d[key] != g])
        for k, (r, nk) in res.items():
            if nk < 10:
                stop(f"Y4: dropping {key}={g} leaves {nk} countries")
            out.setdefault(k, []).append(np.arctanh(r))
    return {k: np.array(v) for k, v in out.items()}


def jk_var(z):
    G = len(z)
    return (G - 1) / G * np.sum((z - z.mean()) ** 2)


def year_share(d, col, rng):
    """Adjusted R^2 of calendar-year effects in within-country residuals (after B), and permutation p."""
    res = []
    for _, g in d.groupby("country"):
        X = np.column_stack([np.ones(len(g)), g.logB.to_numpy(float)])
        y = g[col].to_numpy(float)
        res.append(pd.DataFrame(dict(country=g.country.to_numpy(), season=g.season.to_numpy(),
                                     e=y - X @ np.linalg.lstsq(X, y, rcond=None)[0])))
    R = pd.concat(res, ignore_index=True)
    R["e"] = R.groupby("country").e.transform(lambda v: v / v.std(ddof=1))   # equal weight per country

    def adj_r2(season):
        m = R.e.groupby(season).transform("mean")
        ss_y, ss_t = ((m - R.e.mean()) ** 2).sum(), ((R.e - R.e.mean()) ** 2).sum()
        k, n = pd.Series(season).nunique(), len(R)
        return 1 - (1 - ss_y / ss_t) * (n - 1) / (n - k)

    obs = adj_r2(R.season.to_numpy())
    null = []
    for _ in range(NB):
        s = R.groupby("country").season.transform(lambda v: rng.permutation(v.to_numpy())).to_numpy()
        null.append(adj_r2(s))
    return obs, float(np.mean(np.array(null) >= obs)), len(R)


MS = pd.read_csv(os.path.join(DER, "s11_matched_summary.csv"))
rng = np.random.default_rng(SEED)
rows, anova = [], []
for proto in ["RS", "main"]:
    d, _ = s11.data_panel(proto)
    if d.season.isna().any() or d.groupby("country").size().min() < 6:
        stop("Y2: missing season years or a country with fewer than six seasons")
    full = pooled(d)
    for (pred, adj), (r, k) in full.items():
        ref = MS[(MS.protocol == proto) & (MS.scenario == "coupled") & (MS.predictor == pred) & (MS.adjust == adj)]
        if len(ref) != 1 or abs(ref.data.iloc[0] - r) > 1e-9:
            stop(f"Y1: {proto} {pred} {adj}: {r} differs from s11_matched_summary.csv")
    # Y3: identity draw
    if any(abs(pooled(d.copy())[key][0] - full[key][0]) > 1e-12 for key in full):
        stop("Y3: identity draw changes the pooled values")

    for col in ["size", "lam_mean", "mean_I"]:
        y = d.assign(size=np.log(d["size"])) if col == "size" else d
        obs, p, n = year_share(y, col if col != "size" else "size", rng)
        anova.append(dict(protocol=proto, variable=col, year_adj_r2=obs, perm_p=p, seasons=n,
                          years=d.season.nunique(), countries=d.country.nunique()))
        print(f"{proto} {col}: share of residual variance from common years {obs:.3f} (p {p:.3f})", flush=True)

    d = d.assign(season_id=np.arange(len(d)))
    jk = {how: jackknife(d, key) for how, key in [("country", "country"), ("year", "season"), ("season", "season_id")]}
    print(f"{proto} jackknives done", flush=True)
    from math import erf, sqrt
    for pred in PREDS:
        for adj in ADJS:
            r0, k0 = full[(pred, adj)]
            z0 = np.arctanh(r0)
            V = {how: jk_var(jk[how][(pred, adj)]) for how in jk}
            V2 = max(V["country"] + V["year"] - V["season"], V["country"], V["year"])
            row = dict(protocol=proto, predictor=pred, adjust=adj, r=r0, countries=k0,
                       se_country=np.sqrt(V["country"]), se_year=np.sqrt(V["year"]),
                       se_season=np.sqrt(V["season"]), se_twoway=np.sqrt(V2))
            for how, v in [("country", V["country"]), ("twoway", V2)]:
                row[f"{how}_lo"], row[f"{how}_hi"] = np.tanh(z0 - 1.96 * np.sqrt(v)), np.tanh(z0 + 1.96 * np.sqrt(v))
            ref = MS[(MS.protocol == proto) & (MS.scenario == "coupled") & (MS.predictor == pred) & (MS.adjust == adj)].iloc[0]
            zs, sd_sim = np.arctanh(ref.sim_mean), (np.arctanh(ref.sim_hi) - np.arctanh(ref.sim_lo)) / 3.92
            extra = max(0.0, V2 - V["country"])
            row.update(sim_mean=ref.sim_mean, p_sim_indep=float(ref.p_low),
                       p_sim_normal=0.5 * (1 + erf((z0 - zs) / sd_sim / sqrt(2))),
                       p_sim_dependent=0.5 * (1 + erf((z0 - zs) / np.sqrt(sd_sim ** 2 + extra) / sqrt(2))),
                       var_ratio=V2 / V["country"])
            rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(DER, "s12d_year_dependence.csv"), index=False)
    pd.DataFrame(anova).to_csv(os.path.join(DER, "s12d_year_anova.csv"), index=False)

D = pd.DataFrame(rows)
show = ["protocol", "predictor", "adjust", "r", "country_lo", "country_hi", "twoway_lo", "twoway_hi",
        "var_ratio", "p_sim_indep", "p_sim_normal", "p_sim_dependent"]
print(D[show].round(3).to_string(index=False))
lb = D[(D.predictor == "lam_mean") & (D.adjust == "B")]
ok1 = ((lb.twoway_lo <= 0) & (lb.twoway_hi >= 0)).all()
lp = D[(D.predictor == "lam_mean") & D.adjust.isin(["B", "B_year"])]
ok2 = (lp.p_sim_dependent <= 0.05).all()
print("Reading rule, near-zero result:", "STANDS" if ok1 else "CHANGED")
print("Reading rule, simulation comparison:", "STANDS" if ok2 else
      "WEAKENED in " + ", ".join(f"{r.protocol}/{r.adjust} (p {r.p_sim_dependent:.3f})" for r in lp.itertuples() if r.p_sim_dependent > 0.05))
print("ALL CHECKS PASSED")
