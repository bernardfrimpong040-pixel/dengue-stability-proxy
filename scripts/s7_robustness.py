"""
s7_robustness.py  --  Stage 9 analyses that answer the referee-level objections
==============================================================================
Written, with its reading rules, before it was first run (13 December 2026).  All
analyses here were added at the review stage and are reported as such.

What it answers
  (1) Over-adjustment.  Stage 8 adjusted for T, the specimens tested in the outcome
      weeks.  Larger epidemics cause more testing, so T is partly a consequence of the
      outcome and adjusting for it can remove real signal.  Here the PRIMARY testing
      adjustment uses only B, the specimens tested in the assessment period, which is
      measured before the outcome.  B + season year and the Stage 8 adjustment (B + T)
      are reported as sensitivity analyses.
  (2) Fair test of the original method.  Every analysis is run for three protocols
      (s7_protocols.py): main (dengue protocol), RS (the original influenza windows) and
      dyn (RS windows with a dynamic onset).  RS is co-primary with main.
  (3) Is the proxy better than mean incidence?  Earlier stages compared the two pooled
      correlations by eye.  Here the difference r(<lambda>) - r(<I>) is given a 95 %
      interval by resampling countries (2000 bootstrap samples), raw and given year,
      previous-season size or pre-season tests.
  (3b) Persistence.  The assessment period of a season lies inside the outcome window of
      the previous season, so both predictors may track the previous season's size.  The
      log size of the previous season is reported as a baseline predictor and used as a
      covariate (added after an independent referee review).
  (4) Outcome scale.  Every raw and adjusted correlation is repeated with log season size.
  (5) Seasons are not independent.  Besides the within-country shuffle (which assumes
      exchangeable seasons), each pooled value gets a circular-shift null: outcomes are
      rotated by a random offset within each country, which keeps their order and
      autocorrelation.  2000 draws each.
  (6) Forward-in-time replication.  Rypdal & Sugihara's influenza data came from the WHO
      database via Deyle et al. (PNAS, published online 31 October 2016).  Seasons whose
      assessment period starts on or after 1 November 2016 therefore cannot have been in
      their data.  For these seasons, within-country correlations are computed by
      removing each country's mean (and, given year, its linear trend) from predictor and
      outcome, scaling the residuals to unit standard deviation within each country (so that
      countries with large counts do not dominate; added after a first run showed that
      unscaled residuals let a few large countries drive the result), and correlating the
      stacked residuals; countries need >= 3 such seasons (more with covariates).  The
      forward test is also run given each country's linear trend and given log
      pre-season tests B, and without the scaling (sensitivity).

Pooling (as in Stage 8): Fisher z per country with variance 1/(n - p - 3), p = number of
covariates; DerSimonian-Laird; HKSJ interval; countries need >= 6 seasons (>= 7 when
p = 3, as before).

Reading rules (fixed before the run)
  R1 For each protocol, over all countries with specimen data: the proxy's association is
     'explained by pre-season testing' if its pooled partial correlation given B has a
     95 % interval including 0; otherwise 'not explained by pre-season testing'.
  R2 For each protocol and all countries: the proxy 'beats mean incidence' if the
     bootstrap interval of r(<lambda>) - r(<I>) (raw, size) lies above 0; 'is beaten' if
     it lies below 0; otherwise 'no detectable difference'.
  R3 For each protocol: the proxy 'replicates forward in time' if the stacked
     within-country correlation with size in the post-2016 seasons is positive with a
     95 % interval excluding 0.

Checks (stop with a clear error)
  Q1 the DerSimonian-Laird routine here reproduces ds_core.pooled_correlation;
  Q2 the main-protocol raw pooled correlations reproduce the Stage 4/5 values
     (main 15 countries and held-out 15) to 1e-9;
  Q3 the main-protocol 'given B + T' values reproduce s6_testing_pooled.csv;
  Q4 the permutation machinery is unbiased: on synthetic countries with normal,
     independent predictor and outcome, the mean pooled z of the shuffle null is within
     0.02 of 0 (real season sizes are skewed and trending, so real nulls need not be
     centred; p-values are therefore two-sided from each null's own distribution, and
     each null's mean is reported);
  Q5 a second run with the same seed reproduces every output.
Outputs: data/derived/s7_pooled.csv, s7_compare.csv, s7_forward.csv, s7_verdicts.csv
Run from the project root:  python scripts/s7_robustness.py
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
PRED = ["lam_mean", "mean_I", "G_hat", "log_prev"]     # log_prev: persistence baseline
N_PERM, N_BOOT, SEED = 2000, 2000, 2029
CUTOFF = pd.Timestamp("2016-11-01")
ADJ = {"none": [], "year": ["season"], "B": ["logB"], "B_year": ["logB", "season"], "B_T": ["logB", "logT"],
       "prev": ["log_prev"], "B_prev": ["logB", "log_prev"]}


# ---------------------------------------------------------------- pooling
def dl(z, v):
    """DerSimonian-Laird pooled z, its se, tau^2 and the random-effects weights."""
    w = 1 / v
    zf = np.sum(w * z) / np.sum(w)
    Q = np.sum(w * (z - zf) ** 2)
    k = len(z)
    t2 = max(0.0, (Q - (k - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w))) if k > 1 else 0.0
    ws = 1 / (v + t2)
    return np.sum(ws * z) / np.sum(ws), np.sum(ws) ** -0.5, t2, ws


def hksj(z, ws, zb):
    k = len(z)
    q = np.sum(ws * (z - zb) ** 2) / (k - 1)
    se = np.sqrt(max(1.0, q) / np.sum(ws))
    t = stats.t.ppf(0.975, k - 1)
    return zb - t * se, zb + t * se


def proj(n, covs):
    """Residual-maker M = I - X (X'X)^-1 X' for a constant plus covariates."""
    X = np.column_stack([np.ones(n)] + covs)
    return np.eye(n) - X @ np.linalg.pinv(X)


# ---------------------------------------------------------------- one pooled analysis
def pooled(sub, pred, adj, log_out, rng, with_null=True):
    """Pooled (partial) correlation of pred with size over countries in sub."""
    p = len(ADJ[adj])
    need = 7 if p == 3 else 6
    cols = ADJ[adj]
    if pred in cols:
        return None
    units = []
    for c, g in sub.groupby("country"):
        g = g.dropna(subset=[pred] + cols)
        if len(g) < need:
            continue
        M = proj(len(g), [g[k].to_numpy(float) for k in cols])
        x = M @ g[pred].to_numpy(float)
        yraw = np.log(g["size"].to_numpy(float)) if log_out else g["size"].to_numpy(float)
        units.append((c, x, yraw, M, len(g)))
    if len(units) < 3:
        return None
    def r_of(x, y_res):
        return float(x @ y_res / np.sqrt((x @ x) * (y_res @ y_res)))
    rs = np.array([r_of(x, M @ y) for _, x, y, M, _ in units])
    ns = np.array([n for *_, n in units])
    z, v = np.arctanh(np.clip(rs, -0.999999, 0.999999)), 1 / (ns - p - 3)
    zb, se, t2, ws = dl(z, v)
    lo_h, hi_h = hksj(z, ws, zb)
    rec = dict(k=len(units), n=int(ns.sum()), r=np.tanh(zb), lo=np.tanh(zb - 1.96 * se),
               hi=np.tanh(zb + 1.96 * se), tau2=t2, hk_lo=np.tanh(lo_h), hk_hi=np.tanh(hi_h))
    if with_null:
        nulls = {}
        for kind in ["shuffle", "shift"]:
            # vectorised over draws: one matrix of permuted (or rotated) outcomes per country
            Z = []
            for _, x, y, M, n in units:
                if kind == "shuffle":
                    idx = np.argsort(rng.random((N_PERM, n)), axis=1)
                else:
                    idx = (np.arange(n)[None, :] - rng.integers(1, n, N_PERM)[:, None]) % n
                R = y[idx] @ M.T
                rr = (R @ x) / np.sqrt((x @ x) * np.sum(R ** 2, axis=1))
                Z.append(np.arctanh(np.clip(rr, -0.999999, 0.999999)))
            Z = np.array(Z).T                                   # draws x countries
            zs = np.array([dl(Z[b], v)[0] for b in range(N_PERM)])
            # two-sided p from each null's own distribution: with skewed season sizes and
            # few seasons, the distribution of r need not be symmetric about 0, and the
            # circular-shift null keeps trends; both nulls' means are reported
            lo_t = (1 + np.sum(zs <= zb)) / (N_PERM + 1)
            hi_t = (1 + np.sum(zs >= zb)) / (N_PERM + 1)
            nulls[kind] = min(1.0, 2 * min(lo_t, hi_t))
            rec[f"{kind}_null_r"] = float(np.tanh(zs.mean()))
        rec["p_shuffle"], rec["p_shift"] = nulls["shuffle"], nulls["shift"]
    rec["_rs"], rec["_ns"] = rs, ns
    return rec


def compare(sub, rng, cols=()):
    """Bootstrap over countries of pooled r(<lambda>) - pooled r(<I>), raw or given covariates."""
    per = []
    need = 6 + (1 if len(cols) == 3 else 0)
    for c, g in sub.groupby("country"):
        g = g.dropna(subset=list(cols))
        if len(g) < need:
            continue
        M = proj(len(g), [g[k].to_numpy(float) for k in cols])
        y = M @ g["size"].to_numpy(float)
        rr = []
        for pred in ("lam_mean", "mean_I"):
            x = M @ g[pred].to_numpy(float)
            rr.append(float(x @ y / np.sqrt((x @ x) * (y @ y))))
        per.append((rr[0], rr[1], len(g) - len(cols)))
    if len(per) < 3:
        return None
    per = np.array(per)
    def diff(rows):
        out = []
        for j in (0, 1):
            zb = dl(np.arctanh(np.clip(rows[:, j], -0.999999, 0.999999)), 1 / (rows[:, 2] - 3))[0]
            out.append(np.tanh(zb))
        return out[0] - out[1]
    d0 = diff(per)
    boots = np.array([diff(per[rng.integers(0, len(per), len(per))]) for _ in range(N_BOOT)])
    return dict(k=len(per), diff=d0, lo=np.quantile(boots, 0.025), hi=np.quantile(boots, 0.975))


def forward(sub, pred, adj, scale, rng):
    """Stacked within-country correlation in post-2016 seasons.

    adj: 'none' (remove country means), 'year' (also each country's linear trend) or
    'B' (also each country's slope on log pre-season tests).  scale=True standardises
    each country's residuals (the primary version); scale=False is the first version,
    reported as a sensitivity analysis because it lets large countries dominate."""
    cols = {"none": [], "year": ["season"], "B": ["logB"]}[adj]
    f = sub[pd.to_datetime(sub.assess_start) >= CUTOFF].dropna(subset=[pred] + cols)
    xs, ys, k = [], [], 0
    for c, g in f.groupby("country"):
        if len(g) < 3 + len(cols):
            continue
        M = proj(len(g), [g[q].to_numpy(float) for q in cols])
        xr, yr = M @ g[pred].to_numpy(float), M @ g["size"].to_numpy(float)
        if xr.std() == 0 or yr.std() == 0:
            continue
        if scale:
            xr, yr = xr / xr.std(), yr / yr.std()
        xs.append(xr); ys.append(yr); k += 1
    if k < 3:
        return None
    x, y = np.concatenate(xs), np.concatenate(ys)
    r = float(x @ y / np.sqrt((x @ x) * (y @ y)))
    removed = k * (1 + len(cols))
    se = 1 / np.sqrt(len(x) - removed - 2)
    perm = []
    for _ in range(N_PERM):
        yp = np.concatenate([rng.permutation(v) for v in ys])
        perm.append(x @ yp / np.sqrt((x @ x) * (yp @ yp)))
    perm = np.array(perm)
    lo_t, hi_t = (1 + np.sum(perm <= r)) / (N_PERM + 1), (1 + np.sum(perm >= r)) / (N_PERM + 1)
    return dict(k=k, n=len(x), r=r, lo=np.tanh(np.arctanh(r) - 1.96 * se), hi=np.tanh(np.arctanh(r) + 1.96 * se),
                p_shuffle=min(1.0, 2 * min(lo_t, hi_t)))


# ---------------------------------------------------------------- run everything
def run():
    rng = np.random.default_rng(SEED)
    S = pd.read_csv(os.path.join(DER, "s7_seasons.csv"))
    P, C, F = [], [], []
    for proto in ["main", "RS", "dyn"]:
        for grp in ["main", "holdout", "all"]:
            sub = S[(S.protocol == proto) & ((S.group == grp) if grp != "all" else True)]
            testing = sub.dropna(subset=["logB", "logT"])
            for sample, data, adjs in [("full", sub, ["none", "year", "prev"]),
                                       ("testing", testing, ["none", "B", "B_year", "B_T", "prev", "B_prev"])]:
                for adj in adjs:
                    for pred in PRED:
                        for log_out in (False, True):
                            rec = pooled(data, pred, adj, log_out, rng)
                            if rec is None:
                                continue
                            rec.update(protocol=proto, group=grp, sample=sample, adjust=adj,
                                       outcome="log size" if log_out else "size", predictor=pred)
                            P.append(rec)
            for adj, cols, data in [("none", (), sub), ("year", ("season",), sub), ("prev", ("log_prev",), sub),
                                    ("B", ("logB",), sub.dropna(subset=["logB", "logT"]))]:
                cmp_ = compare(data, rng, cols)
                if cmp_ is None:
                    continue
                cmp_.update(protocol=proto, group=grp, adjust=adj)
                C.append(cmp_)
            for pred in PRED:
                for adj in ("none", "year", "B"):
                    for scale in (True, False):
                        fr = forward(sub, pred, adj, scale, rng)
                        if fr is not None:
                            fr.update(protocol=proto, group=grp, predictor=pred, adjust=adj,
                                      scaling="standardised" if scale else "unscaled")
                            F.append(fr)
    P = pd.DataFrame(P)
    return P, pd.DataFrame(C), pd.DataFrame(F)


def checks(P):
    # Q1: DL routine against ds_core
    rng = np.random.default_rng(1)
    r, n = rng.uniform(-0.6, 0.8, 12), rng.integers(8, 20, 12)
    ref = dc.pooled_correlation(pd.Series(r), pd.Series(n))
    zb, se, t2, _ = dl(np.arctanh(r), 1 / (n - 3))
    if not np.allclose([np.tanh(zb), np.tanh(zb - 1.96 * se), np.tanh(zb + 1.96 * se), t2], ref[:4]):
        sys.exit("STOP Q1: DerSimonian-Laird routine differs from ds_core")
    # Q2: Stage 4/5 raw values
    s4 = pd.read_csv(os.path.join(DER, "s4_pooled.csv"))
    s5 = pd.read_csv(os.path.join(DER, "s5_holdout_pooled.csv"))
    def mine(grp, pred):
        return P[(P["protocol"] == "main") & (P["group"] == grp) & (P["sample"] == "full") & (P["adjust"] == "none")
                 & (P["outcome"] == "size") & (P["predictor"] == pred)].r.iloc[0]
    for pred in PRED[:3]:
        a = s4[(s4.analysis == "main") & (s4.disease == "influenza") & (s4.predictor == pred)
               & (s4.correlation == "pearson")].pooled.iloc[0]
        if abs(a - mine("main", pred)) > 1e-9:
            sys.exit(f"STOP Q2: main {pred} {mine('main', pred)} vs Stage 4 {a}")
        h = s5[(s5.correlation == "raw_pearson") & (s5.predictor == pred)].pooled.iloc[0]
        if abs(h - mine("holdout", pred)) > 1e-9:
            sys.exit(f"STOP Q2: held-out {pred} {mine('holdout', pred)} vs Stage 4 {h}")
    # Q3: Stage 8 B+T values
    s6 = pd.read_csv(os.path.join(DER, "s6_testing_pooled.csv"))
    for grp, s6set in [("main", "main"), ("holdout", "holdout"), ("all", "all")]:
        for pred in PRED[:3]:
            a = s6[(s6.set == s6set) & (s6.analysis == "given_testing") & (s6.quantity == pred)].pooled.iloc[0]
            b = P[(P["protocol"] == "main") & (P["group"] == grp) & (P["sample"] == "testing") & (P["adjust"] == "B_T")
                  & (P["outcome"] == "size") & (P["predictor"] == pred)].r.iloc[0]
            if abs(a - b) > 1e-9:
                sys.exit(f"STOP Q3: {grp} {pred} given B+T {b} vs Stage 8 {a}")
    # Q4: unbiased machinery on synthetic symmetric data
    rngq = np.random.default_rng(5)
    syn = pd.DataFrame([dict(country=f"c{i}", season=2000 + j, lam_mean=rngq.normal(), size=rngq.normal())
                        for i in range(12) for j in range(12)])
    syn["mean_I"] = syn["G_hat"] = 0.0
    zs = []
    for b in range(300):
        q = syn.copy(); q["size"] = q.groupby("country")["size"].transform(lambda v: rngq.permutation(v.to_numpy()))
        zs.append(np.arctanh(pooled(q, "lam_mean", "none", False, rngq, with_null=False)["r"]))
    if abs(np.mean(zs)) > 0.02:
        sys.exit(f"STOP Q4: permutation machinery biased ({np.mean(zs):.3f})")
    print("Q1-Q4 passed: pooling matches ds_core; Stage 4/5/8 values reproduced; permutation machinery unbiased")


def verdicts(P, C, F):
    rows = []
    for proto in ["main", "RS", "dyn"]:
        b = P[(P["protocol"] == proto) & (P["group"] == "all") & (P["sample"] == "testing") & (P["adjust"] == "B")
              & (P["outcome"] == "size") & (P["predictor"] == "lam_mean")].iloc[0]
        r1 = "explained by pre-season testing" if b.lo <= 0 <= b.hi else "not explained by pre-season testing"
        c = C[(C["protocol"] == proto) & (C["group"] == "all") & (C["adjust"] == "none")].iloc[0]
        r2 = "beats mean incidence" if c.lo > 0 else ("is beaten by mean incidence" if c.hi < 0 else "no detectable difference")
        f = F[(F["protocol"] == proto) & (F["group"] == "all") & (F["predictor"] == "lam_mean") & (F["adjust"] == "none")
              & (F["scaling"] == "standardised")]
        r3 = ("replicates forward in time" if (len(f) and f.r.iloc[0] > 0 and f.lo.iloc[0] > 0)
              else "does not replicate forward in time")
        rows.append(dict(protocol=proto, R1=r1, R2=r2, R3=r3))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    P, C, F = run()
    checks(P)
    P2, C2, F2 = run()
    strip = lambda d: d.drop(columns=[c for c in d.columns if c.startswith("_")])
    if not (strip(P).equals(strip(P2)) and C.equals(C2) and F.equals(F2)):
        sys.exit("STOP Q5: second run differs")
    print("Q5 passed: reproducible")
    V = verdicts(P, C, F)
    strip(P).to_csv(os.path.join(DER, "s7_pooled.csv"), index=False)
    C.to_csv(os.path.join(DER, "s7_compare.csv"), index=False)
    F.to_csv(os.path.join(DER, "s7_forward.csv"), index=False)
    V.to_csv(os.path.join(DER, "s7_verdicts.csv"), index=False)
    show = strip(P)
    show = show[(show["group"] == "all") & (show["outcome"] == "size")]
    print(show[["protocol", "sample", "adjust", "predictor", "k", "r", "lo", "hi", "hk_lo", "hk_hi", "p_shuffle", "p_shift"]]
          .round(3).to_string(index=False))
    print(C.round(3).to_string(index=False))
    print(F[(F["group"] == "all") & (F["predictor"] != "G_hat")].round(3).to_string(index=False))
    print(V.to_string(index=False))
    print("ALL CHECKS PASSED")
