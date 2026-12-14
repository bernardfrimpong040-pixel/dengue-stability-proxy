"""
s7_sim_decline.py  --  does the proxy rank the susceptible pool on FALLING counts?
==================================================================================
Why this script exists
  The ranking simulation of Stage 2b/8 used blocks in the trough and early rise, but in
  the influenza data 96 % of main-protocol assessment windows lie on the decline after
  the previous season.  This script repeats the ranking where the data's windows are:
  28-week blocks that start at the peak of transmission, with counts falling.

Design (fixed before the run)
  beta_k = 2 (1 + 0.3 cos(2 pi k / 52)), k = 0..27 (k = 0 is the peak of transmission);
  susceptible fraction s ~ U[0.25, 0.38] per season, held fixed in the block (no
  depletion: the block is past the peak, so few new infections), m_k = beta_k s < 1;
  imports iota = iota_bar * L_c, with L_c log-normal, mean 1, coefficient of variation
  c in {0, 0.5, 1}; iota_bar set so that the import-sustained level is about 5, 30 or
  250 reported cases per week (rho = 0.5, using m = 0.6);
  starting count x_0 ~ Poisson(F iota / (1 - m_0)), with F log-uniform on [10, 50] and
  drawn independently of s (the size of the previous season);
  x_{k+1} ~ Poisson(m_k x_k + iota), y_k ~ Poisson(rho x_k), rho = 0.5.
  Estimators on the 28 weeks, as in the main protocol: <lambda> = mean of the 12-pair
  estimate over the last 16 window ends; <I> = mean count; G_hat = exp(slope of
  log(y + 0.5)) - 1.  For each of 300 sites x 20 seasons, the Spearman correlation of
  each estimator with s.  Seed 17.

Checks (stop with a clear error)
  S1 the vectorised 12-pair estimator equals ds_core.rolling_lambda on 50 random blocks;
  S2 every m_k < 1;
  S3 the simulator agrees with Theorem 2: for fixed s, F and iota (3 cases, 20 000
     seasons each), the pooled ratio over seasons of every 12-pair window matches
     Lambda_W from the exact moment recursions (mu_0 = V_0 = F iota/(1 - m_0), Poisson
     start) to within 0.01.  (A first version of this check expected <lambda> to rank s
     well at very large counts; it ranked s backwards, which the theory explains - see
     the report - so the check was replaced by this direct test of the simulator.)
  S4 a second run reproduces every output.
Output: data/derived/s7_sim_decline.csv
Run from the project root:  python scripts/s7_sim_decline.py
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
RHO, WEEKS, T_WIN, N_ASSESS, SITES, SEASONS, SEED = 0.5, 28, 12, 16, 300, 20, 17
BETA = 2 * (1 + 0.3 * np.cos(2 * np.pi * np.arange(WEEKS) / 52))


def lam_windows(Y):
    """12-pair estimates ending at each of the last 16 weeks, for every row of Y."""
    out = []
    for e in range(WEEKS - N_ASSESS, WEEKS):
        a, b = Y[:, e - T_WIN:e], Y[:, e - T_WIN + 1:e + 1]
        num, den = np.sum(a * b, axis=1), np.sum(a * a, axis=1)
        out.append(np.where(den > 0, num / np.where(den > 0, den, 1), np.nan))
    return np.array(out).T


def simulate(level, c, rng, n):
    s = rng.uniform(0.25, 0.38, n)
    m = BETA[None, :] * s[:, None]
    if not (m < 1).all():
        sys.exit("STOP S2: multiplier reached 1")
    iota_bar = level * (1 - 0.6) / RHO
    if c > 0:
        sig = np.sqrt(np.log(1 + c ** 2))
        iota = iota_bar * rng.lognormal(-sig ** 2 / 2, sig, n)
    else:
        iota = np.full(n, iota_bar)
    F = np.exp(rng.uniform(np.log(10), np.log(50), n))
    x = np.empty((n, WEEKS))
    x[:, 0] = rng.poisson(F * iota / (1 - m[:, 0]))
    for k in range(WEEKS - 1):
        x[:, k + 1] = rng.poisson(m[:, k] * x[:, k] + iota)
    y = rng.poisson(RHO * x).astype(float)
    lam = np.nanmean(lam_windows(y), axis=1)
    meanI = y.mean(axis=1)
    t = np.arange(WEEKS)
    tc = t - t.mean()
    slope = (np.log(y + 0.5) - np.log(y + 0.5).mean(axis=1, keepdims=True)) @ tc / (tc @ tc)
    return s, lam, meanI, np.exp(slope) - 1, np.median(y, axis=1)


def run(levels=(5, 30, 250), cs=(0.0, 0.5, 1.0)):
    rng = np.random.default_rng(SEED)
    rows = []
    for level in levels:
        for c in cs:
            n = SITES * SEASONS
            s, lam, mi, G, med = simulate(level, c, rng, n)
            res = {"lam_mean": [], "mean_I": [], "G_hat": []}
            for j in range(SITES):
                sl = slice(j * SEASONS, (j + 1) * SEASONS)
                for key, v in (("lam_mean", lam), ("mean_I", mi), ("G_hat", G)):
                    res[key].append(stats.spearmanr(v[sl], s[sl])[0])
            rows.append(dict(level=level, c=c, median_count=float(np.median(med)),
                             rs_lam=np.nanmean(res["lam_mean"]), rs_meanI=np.nanmean(res["mean_I"]),
                             rs_G=np.nanmean(res["G_hat"])))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    Y = rng.poisson(20, (50, WEEKS)).astype(float)
    ref = np.array([dc.rolling_lambda(Y[i], T_WIN)[WEEKS - N_ASSESS:] for i in range(50)])
    if not np.allclose(lam_windows(Y), ref, equal_nan=True):
        sys.exit("STOP S1: vectorised estimator differs from ds_core")
    print("S1 passed")
    rngc = np.random.default_rng(3)
    worst = 0.0
    for s_, F_, lev in [(0.25, 10, 30), (0.32, 30, 30), (0.38, 50, 250)]:
        m = BETA * s_
        iota = lev * (1 - 0.6) / RHO
        n = 20000
        x = np.empty((n, WEEKS)); x[:, 0] = rngc.poisson(F_ * iota / (1 - m[0]), n)
        for k in range(WEEKS - 1):
            x[:, k + 1] = rngc.poisson(m[k] * x[:, k] + iota)
        y = rngc.poisson(RHO * x).astype(float)
        mu = np.empty(WEEKS); V = np.empty(WEEKS); mu[0] = V[0] = F_ * iota / (1 - m[0])
        for k in range(WEEKS - 1):
            mu[k + 1] = m[k] * mu[k] + iota
            V[k + 1] = m[k] * mu[k] + iota + m[k] ** 2 * V[k]
        Eyy = RHO ** 2 * (m * (V + mu ** 2) + iota * mu)
        Ey2 = RHO ** 2 * V + RHO * mu + RHO ** 2 * mu ** 2
        for e in range(WEEKS - N_ASSESS, WEEKS):
            sl = slice(e - T_WIN, e)
            sim = np.sum(y[:, sl] * y[:, e - T_WIN + 1:e + 1]) / np.sum(y[:, sl] ** 2)
            worst = max(worst, abs(sim - Eyy[sl].sum() / Ey2[sl].sum()))
    if worst > 0.01:
        sys.exit(f"STOP S3: simulator differs from Theorem 2 by {worst:.4f}")
    print(f"S2-S3 passed: m < 1 throughout; simulator matches Theorem 2 to within {worst:.4f}")
    R = run()
    if not R.equals(run()):
        sys.exit("STOP S4: second run differs")
    R["adv_lam_minus_I"] = R.rs_lam - R.rs_meanI
    R.to_csv(os.path.join(DER, "s7_sim_decline.csv"), index=False)
    print(R.round(3).to_string(index=False))
    print("ALL CHECKS PASSED")
