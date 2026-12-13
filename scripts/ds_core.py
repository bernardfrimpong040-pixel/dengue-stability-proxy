"""
ds_core.py  --  shared functions for the dengue-stability project
=================================================================

Every pilot script imports these functions, so the estimators are defined in
exactly one place.  Equation numbers refer to the Stage 2a report.

Estimators (all work on a 1-D array of weekly reported counts y):

  lambda_window(y)          the Rypdal-Sugihara multiplier, eq. (3.16):
                            least squares of y[t+1] = lambda*y[t] with no
                            intercept, i.e.  sum y_t y_{t+1} / sum y_t^2
  rolling_lambda(y, T)      the same, in a running window holding T pairs
                            (T+1 weeks), value stored at the window's last week
  corrected_m(y)            the moment-corrected estimator of Corollary 1,
                            eq. (3.22):  gamma1 / (gamma0 - mean)
  decomposition(y)          the two ingredients of identity (3.18):
                            lag-1 autocorrelation r1 and squared CV kappa

A value is NaN when it is not defined (all-zero window, missing weeks, or a
non-positive denominator in corrected_m).
"""
import numpy as np


def lambda_window(y):
    """Through-origin least-squares multiplier, eq. (3.16)."""
    y = np.asarray(y, dtype=float)
    if np.isnan(y).any():
        return np.nan
    a, b = y[:-1], y[1:]
    den = np.sum(a * a)
    return np.nan if den == 0 else float(np.sum(a * b) / den)


def rolling_lambda(y, T=12):
    """Running lambda: entry t uses weeks t-T..t (T pairs); first T entries NaN."""
    y = np.asarray(y, dtype=float)
    out = np.full(len(y), np.nan)
    for t in range(T, len(y)):
        out[t] = lambda_window(y[t - T:t + 1])
    return out


def autocov(y):
    """Sample mean, lag-0 and lag-1 autocovariance (divisor n and n-1 pairs)."""
    y = np.asarray(y, dtype=float)
    yb = y.mean()
    g0 = np.mean((y - yb) ** 2)
    g1 = np.mean((y[:-1] - yb) * (y[1:] - yb))
    return yb, g0, g1


def corrected_m(y):
    """Moment-corrected multiplier, eq. (3.22); NaN if gamma0 - mean <= 0."""
    y = np.asarray(y, dtype=float)
    if np.isnan(y).any() or len(y) < 4:
        return np.nan
    yb, g0, g1 = autocov(y)
    den = g0 - yb
    return np.nan if den <= 0 else float(g1 / den)


def decomposition(y):
    """(r1, kappa) of identity (3.18): r1 = gamma1/gamma0, kappa = gamma0/mean^2."""
    y = np.asarray(y, dtype=float)
    if np.isnan(y).any():
        return np.nan, np.nan
    yb, g0, g1 = autocov(y)
    r1 = np.nan if g0 == 0 else g1 / g0
    kap = np.nan if yb == 0 else g0 / yb ** 2
    return float(r1), float(kap)


def pooled_correlation(r, n):
    """DerSimonian-Laird random-effects pooling of correlations on Fisher's z.

    r, n : arrays of per-site correlations and numbers of seasons (n > 3).
    Returns (pooled r, lower 95 %, upper 95 %, tau^2, number of sites).
    """
    r = np.asarray(r, float); n = np.asarray(n, float)
    ok = np.isfinite(r) & (n > 3)
    r, n = np.clip(r[ok], -0.999999, 0.999999), n[ok]
    k = len(r)
    if k < 2:
        return np.nan, np.nan, np.nan, np.nan, k
    z = np.arctanh(r); v = 1.0 / (n - 3); w = 1.0 / v
    zf = np.sum(w * z) / np.sum(w)
    Q = np.sum(w * (z - zf) ** 2)
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - (k - 1)) / c)
    ws = 1.0 / (v + tau2)
    zr = np.sum(ws * z) / np.sum(ws); se = np.sqrt(1.0 / np.sum(ws))
    return (float(np.tanh(zr)), float(np.tanh(zr - 1.96 * se)),
            float(np.tanh(zr + 1.96 * se)), float(tau2), k)


def self_test():
    """Checks the estimators against independent computations (stops on failure)."""
    rng = np.random.default_rng(1)
    y = rng.poisson(5, 40).astype(float)
    # independent route 1: numpy least squares with no intercept
    lam_ls = np.linalg.lstsq(y[:-1, None], y[1:], rcond=None)[0][0]
    assert abs(lam_ls - lambda_window(y)) < 1e-12, "lambda_window disagrees with lstsq"
    # independent route 2: identity (3.18) holds exactly when sums are taken
    # over the same weeks; check it in that exact form
    a, b = y[:-1], y[1:]
    lhs = np.sum(a * b) / np.sum(a * a)
    ma, mb = a.mean(), b.mean()
    num = np.mean((a - ma) * (b - mb)) + ma * mb
    den = np.mean((a - ma) ** 2) + ma * ma
    assert abs(lhs - num / den) < 1e-12, "identity (3.18) failed in its exact form"
    # rolling version equals the window version at a chosen week
    rl = rolling_lambda(y, 12)
    assert abs(rl[20] - lambda_window(y[8:21])) < 1e-12, "rolling_lambda indexing wrong"
    # known limit: a geometric sequence has lambda equal to its ratio, exactly
    g = 10 * 0.8 ** np.arange(15)
    assert abs(lambda_window(g) - 0.8) < 1e-12, "lambda_window fails on geometric data"
    # pooling: identical correlations pool to themselves with tau^2 = 0
    pr = pooled_correlation([0.5] * 5, [20] * 5)
    assert abs(pr[0] - 0.5) < 1e-9 and pr[3] == 0.0, "pooled_correlation failed"
    return True


if __name__ == "__main__":
    self_test()
    print("ds_core self-test passed")
