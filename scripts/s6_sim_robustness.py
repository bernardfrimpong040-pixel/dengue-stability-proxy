"""
s6_sim_robustness.py  --  does the simulated ranking result hold across model settings?
======================================================================================
Why this analysis exists
  The pilot simulation (s2b_pilot_simulation.py) showed, for one seasonal shape and one
  reporting fraction, that <lambda> ranks the susceptible pool better than mean incidence
  <I> when imports vary between seasons, and worse when imports are steady.  This script
  repeats that comparison over a grid of settings, and adds the growth-term estimate
  G_hat as a fourth estimator, to see how reliable G_hat is at the count levels of the
  surveillance data.

Model: exactly the pilot's (one 27-week quiet block per season, susceptible fraction
  s ~ U(0.25, 0.38), beta_k = 2 (1 + a cos(2 pi (k - 32)/52)), x_{k+1} ~ Poisson(beta_k S_k
  x_k / N + iota) with depletion, y_k ~ Poisson(rho x_k), N = 10^6, imports per season
  iota_bar x LogNormal(mean 1, CV c), iota_bar set for the target median count).
Grid (fixed before running):
  seasonal amplitude a      : 0.15, 0.30, 0.40   (0.40 keeps m_k < 1; 0.45 would not)
  reporting fraction rho    : 0.2, 0.5, 1.0
  count level (median/week) : 5, 30, 250
  import variability c      : 0, 0.5, 1
  = 81 scenarios, 300 sites x 20 seasons each, seed 11.
Estimators per season (same definitions as the data analysis):
  <lambda> mean of 12-pair windows over the last window ends of the block (as the pilot);
  m_c      corrected multiplier on the block;  <I> mean count;
  G_hat    exp(slope of log(y + 0.5) on week over the block) - 1.
  Per site: Spearman correlation of each estimator with the true s; per scenario: the
  mean over sites, and the share of sites where <lambda> ranks better than <I>.

Checks (stop with a clear error)
  V1 the vectorised estimators equal ds_core's (rolling lambda, m_c) and s4's G_hat on
     200 random seasons, to 1e-10;
  V2 susceptibles are conserved exactly and m_k < 1 in every block of every scenario;
  V3 at the pilot's settings (a = 0.30, rho = 0.5) the mean rank correlations agree with
     the pilot's (s2b_sim_summary.csv) within 0.05 (independent random numbers);
  V4 a second run reproduces every output.
Outputs: data/derived/s6_sim_grid.csv
Run from the project root:  python scripts/s6_sim_robustness.py
"""
import os
import sys
import itertools
import warnings
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_core as dc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
N, BETA_BAR, K_PEAK, BLOCK, BURN = 1_000_000, 2.0, 32, 27, 20
S_LO, S_HI = 0.25, 0.38
SITES, SEASONS, SEED = 300, 20, 11
T_WIN, N_ASSESS = 12, 16
AMPS, RHOS, LEVELS, CS = [0.15, 0.30, 0.40], [0.2, 0.5, 1.0], [5, 30, 250], [0.0, 0.5, 1.0]


def beta(k, amp):
    return BETA_BAR * (1 + amp * np.cos(2 * np.pi * (k - K_PEAK) / 52))


def iota_for_level(level, amp, rho):
    m_mid = beta(13, amp) * 0.5 * (S_LO + S_HI)
    return level * (1 - m_mid) / rho


def lognormal_factor(c, size, rng):
    if c == 0:
        return np.ones(size)
    sig2 = np.log(1 + c ** 2)
    return rng.lognormal(-sig2 / 2, np.sqrt(sig2), size)


def simulate(s, iota, rng, amp, rho):
    """All seasons at once (columns). Returns y (BLOCK x n); stops on V2 failures."""
    S = s * N; S0 = S.copy(); n = len(s)
    m0 = beta(0, amp) * s
    x = rng.poisson(iota / np.maximum(1 - m0, 0.05)).astype(float)
    for _ in range(BURN):
        x = rng.poisson(beta(0, amp) * S * x / N + iota).astype(float)
    y = np.empty((BLOCK, n)); newinf = np.zeros(n); mmax = np.zeros(n)
    for k in range(BLOCK):
        y[k] = rng.poisson(rho * x)
        m_k = beta(k, amp) * S / N
        mmax = np.maximum(mmax, m_k)
        x = np.minimum(rng.poisson(m_k * x + iota).astype(float), S)
        S = S - x; newinf += x
    if np.max(np.abs((S0 - S) - newinf)) != 0 or mmax.max() >= 1:
        sys.exit("STOP V2: conservation failed or m_k reached 1")
    return y


def estimators(y):
    """Vectorised <lambda>, m_c, <I>, G_hat for every column of y."""
    T = T_WIN
    prod, sq = y[:-1] * y[1:], y[:-1] ** 2                 # pair u = (y_u, y_{u+1})
    cp, cs = np.vstack([np.zeros(y.shape[1]), np.cumsum(prod, 0)]), np.vstack([np.zeros(y.shape[1]), np.cumsum(sq, 0)])
    ends = np.arange(T, BLOCK)                             # window end t uses pairs t-T .. t-1
    num, den = cp[ends] - cp[ends - T], cs[ends] - cs[ends - T]
    lam = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    lam = lam[ends >= BLOCK - N_ASSESS]                    # the assessment window ends
    with warnings.catch_warnings():                        # a block whose windows are all empty gives
        warnings.simplefilter("ignore", RuntimeWarning)   # NaN by design (undefined proxy); no message
        lam_mean = np.nanmean(lam, axis=0)
    yb = y.mean(0); g0 = ((y - yb) ** 2).mean(0); g1 = ((y[:-1] - yb) * (y[1:] - yb)).mean(0)
    den_c = g0 - yb
    mc = np.where(den_c > 0, g1 / np.where(den_c > 0, den_c, 1), np.nan)
    t = np.arange(BLOCK) - (BLOCK - 1) / 2
    ly = np.log(y + 0.5)
    G = np.exp((t[:, None] * (ly - ly.mean(0))).sum(0) / np.sum(t ** 2)) - 1
    return dict(lam=lam_mean, mc=mc, meanI=yb, G=G)


def check_estimators(rng):
    """V1: vectorised estimators equal the reference implementations."""
    y = rng.poisson(rng.uniform(1, 300, 200)[None, :] * np.exp(np.linspace(0, 1, BLOCK))[:, None]).astype(float)
    E = estimators(y)
    for j in range(200):
        ref_l = np.nanmean(dc.rolling_lambda(y[:, j], T_WIN)[BLOCK - N_ASSESS:])
        tt = np.arange(BLOCK)
        ref_g = float(np.exp(np.polyfit(tt, np.log(y[:, j] + 0.5), 1)[0]) - 1)
        ref_m = dc.corrected_m(y[:, j])
        if not (np.isclose(E["lam"][j], ref_l, atol=1e-10) and np.isclose(E["G"][j], ref_g, atol=1e-10)
                and (np.isclose(E["mc"][j], ref_m, atol=1e-10) or (np.isnan(E["mc"][j]) and np.isnan(ref_m)))):
            sys.exit("STOP V1: vectorised estimators differ from the reference code")


def spearman_rows(v, s):
    """Per-site Spearman of v with s (sites x seasons); NaN-aware for m_c."""
    out = np.full(v.shape[0], np.nan)
    full = np.isfinite(v).all(1)
    if full.any():
        rv, rs = stats.rankdata(v[full], axis=1), stats.rankdata(s[full], axis=1)
        rv -= rv.mean(1, keepdims=True); rs -= rs.mean(1, keepdims=True)
        out[full] = (rv * rs).sum(1) / np.sqrt((rv ** 2).sum(1) * (rs ** 2).sum(1))
    for i in np.where(~full)[0]:
        ok = np.isfinite(v[i])
        if ok.sum() >= 5:
            out[i] = stats.spearmanr(v[i, ok], s[i, ok])[0]
    return out


def run(seed):
    rng = np.random.default_rng(seed)
    check_estimators(rng)
    rows = []
    for amp, rho, level, c in itertools.product(AMPS, RHOS, LEVELS, CS):
        s = rng.uniform(S_LO, S_HI, (SITES, SEASONS))
        iota = iota_for_level(level, amp, rho) * lognormal_factor(c, SITES * SEASONS, rng).reshape(SITES, SEASONS)
        y = simulate(s.ravel(), iota.ravel(), rng, amp, rho)
        E = {k: v.reshape(SITES, SEASONS) for k, v in estimators(y).items()}
        rs = {k: spearman_rows(E[k], s) for k in E}
        rows.append(dict(amp=amp, rho=rho, level=level, c=c, median_count=float(np.median(y)),
                         rs_lam=np.nanmean(rs["lam"]), rs_mc=np.nanmean(rs["mc"]),
                         rs_meanI=np.nanmean(rs["meanI"]), rs_G=np.nanmean(rs["G"]),
                         share_lam_beats_I=float(np.mean(rs["lam"] > rs["meanI"]))))
    G = pd.DataFrame(rows)
    G["adv_lam_minus_I"] = G.rs_lam - G.rs_meanI
    G["adv_lam_minus_G"] = G.rs_lam - G.rs_G
    return G


G1 = run(SEED)
print("V1/V2 passed: vectorised estimators match the reference code; conservation exact; m_k < 1")
pil = pd.read_csv(os.path.join(DER, "s2b_sim_summary.csv"))
for _, p in pil.iterrows():
    g = G1[(G1.amp == 0.30) & (G1.rho == 0.5) & (G1.level == p.level) & (G1.c == p.c)].iloc[0]
    if max(abs(g.rs_lam - p.rs_lam), abs(g.rs_meanI - p.rs_meanI), abs(g.rs_mc - p.rs_mc)) > 0.05:
        sys.exit(f"STOP V3: pilot settings not reproduced (level {p.level}, c {p.c})")
print("V3 passed: the pilot's settings are reproduced within 0.05")
G2 = run(SEED)
if not G1.equals(G2):
    sys.exit("STOP V4: second run differs")
print("V4 passed: reproducible")
G1.to_csv(os.path.join(DER, "s6_sim_grid.csv"), index=False)
pd.set_option("display.width", 200)
print(G1.round(3).to_string(index=False))
var = G1[G1.c > 0]; steady = G1[G1.c == 0]
print(f"imports vary (c > 0): <lambda> beats <I> in {int((var.adv_lam_minus_I > 0).sum())} of {len(var)} scenarios; "
      f"advantage from {var.adv_lam_minus_I.min():.2f} to {var.adv_lam_minus_I.max():.2f}")
print(f"steady imports (c = 0): <I> beats <lambda> in {int((steady.adv_lam_minus_I < 0).sum())} of {len(steady)}")
print(f"G_hat ranks worse than <lambda> in {int((G1.adv_lam_minus_G > 0).sum())} of {len(G1)} scenarios; "
      f"mean rs of G_hat by level: {G1.groupby('level').rs_G.mean().round(2).to_dict()}")
