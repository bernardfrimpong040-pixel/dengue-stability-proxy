"""
s8_small_counts.py  --  how far is the proxy from the theory at 1-10 reports per week?
=====================================================================================
Why (independent referee, point M2): Theorems 1-2 give the limit of the estimator pooled
over many seasons (a ratio of expected moments).  The proxy is an average of 16 ratios,
each from only 12 pairs, so at low counts it carries ratio-estimator bias, and windows
with no cases make it undefined (those seasons are dropped, as in the data).

Design (fixed before the run): stationary model x_{t+1} ~ Poisson(m x_t + iota),
y_t ~ Poisson(x_t) (rho = 1, b = 0), m in {0.5, 0.7, 0.9}; iota set so that the mean
weekly count mu = iota/(1-m) is 1, 2, 5, 10 or 30.  20 000 independent 28-week blocks
per setting, started from the stationary mean after 200 burn-in weeks; the proxy is
computed exactly as in the main protocol (12-pair windows, 16 window ends).  Reported:
the mean proxy over blocks where it is defined, Theorem 1's value, their difference,
and the share of blocks dropped because a window held no cases.  Seed 43.

Checks: B1 the vectorised estimator equals ds_core.rolling_lambda on 50 blocks;
B2 at mu = 30 the bias is below 0.02 for every m (the theory is accurate at moderate
counts); B3 a second run reproduces the output.
Output: data/derived/s8_small_counts.csv
Run from the project root:  python scripts/s8_small_counts.py
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_core as dc
from s7_sim_decline import lam_windows, WEEKS, T_WIN, N_ASSESS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
BLOCKS, BURN, SEED = 20000, 200, 43


def theory(m, iota):
    return (m + iota * (1 + m)) / (2 - m ** 2 + iota * (1 + m))


def run():
    rng = np.random.default_rng(SEED)
    rows = []
    for m in (0.5, 0.7, 0.9):
        for mu in (1, 2, 5, 10, 30):
            iota = mu * (1 - m)
            x = np.full(BLOCKS, float(round(mu)))
            for _ in range(BURN):
                x = rng.poisson(m * x + iota).astype(float)
            Y = np.empty((BLOCKS, WEEKS))
            for k in range(WEEKS):
                Y[:, k] = rng.poisson(x)
                x = rng.poisson(m * x + iota).astype(float)
            L = lam_windows(Y)
            ok = ~np.isnan(L).any(axis=1)
            prox = L[ok].mean(axis=1)
            th = theory(m, iota)
            rows.append(dict(m=m, mean_count=mu, theory=th, proxy_mean=prox.mean(), bias=prox.mean() - th,
                             proxy_sd=prox.std(), share_dropped=1 - ok.mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    Yt = rng.poisson(3, (50, WEEKS)).astype(float)
    ref = np.array([dc.rolling_lambda(Yt[i], T_WIN)[WEEKS - N_ASSESS:] for i in range(50)])
    if not np.allclose(lam_windows(Yt), ref, equal_nan=True):
        sys.exit("STOP B1: estimator differs from ds_core")
    R = run()
    if (R[R.mean_count == 30].bias.abs() > 0.02).any():
        sys.exit("STOP B2: bias at 30 reports per week exceeds 0.02")
    if not R.equals(run()):
        sys.exit("STOP B3: second run differs")
    R.to_csv(os.path.join(DER, "s8_small_counts.csv"), index=False)
    print("B1-B3 passed")
    print(R.round(3).to_string(index=False))
    print("ALL CHECKS PASSED")
