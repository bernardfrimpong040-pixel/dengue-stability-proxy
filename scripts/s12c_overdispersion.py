"""
s12c_overdispersion.py  --  how overdispersed are the FluNet counts in the assessment weeks?
============================================================================================
Why this script exists
  The matched simulation keeps its verdict when reports are Poisson or when ascertainment drifts
  within seasons, but the separation between a real effect of the susceptible pool and no effect
  becomes borderline when reports are strongly overdispersed (negative binomial, size theta = 5;
  s12b_matched_reporting.py).  A referee will ask how overdispersed FluNet counts actually are.
  This script measures it.

What is measured
  In every assessment block of the testing sample (the weeks from which the proxy is computed:
  28 weeks under the main protocol, 35 under the original), a smooth curve is fitted to the weekly
  counts by Poisson regression of y on a quadratic in week (log link).  The excess of the squared
  residuals over the Poisson variance, relative to the squared fitted means, estimates 1/theta:
      phi_c = sum_blocks sum_t [ (y_t - mu_t)^2 * n/(n-3) - mu_t ]  /  sum_blocks sum_t mu_t^2 ,
  pooled over the blocks of country c (n weeks per block, 3 fitted parameters).  phi = 0 is Poisson;
  phi = 0.2 corresponds to theta = 5.
  phi measures ALL extra-Poisson variation around the smooth curve: reporting noise, but also the
  randomness of transmission and any misfit of the quadratic.  It is therefore an upper bound on
  reporting overdispersion, and it cannot be compared with 0.2 directly.  So the same estimator is
  applied to the matched coupled simulation (s11_matched_sim.py, same countries, season years,
  count calibration and testing trajectory) with (a) Poisson reports and (b) negative-binomial
  reports of size 5.  Both contain the same transmission noise and the same smoothing misfit, so
  the data can be placed between them.

Reading rule (fixed before the run)
  Summary: the median of phi_c over countries.  If the data's median lies within the central 95 %
  of the Poisson-report simulations and below the 2.5th percentile of the size-5 simulations, the
  data are less overdispersed than the setting that weakened the simulation argument.  If it lies
  within the size-5 range, they are not.  Anything else is reported as it stands.

Checks (stop with a clear error)
  O1 the quadratic Poisson fit converges in every block (data and simulation);
  O2 the estimator recovers theta on synthetic negative-binomial data around a known smooth curve
     (1/phi within 20 % of 5, and phi within 0.02 of 0 for Poisson data);
  O3 the data blocks have the lengths of the protocol (28 and 35 weeks);
  O4 the simulated replacement with theta = None reproduces s11.simulate exactly;
  O5 the simulated median phi rises steadily as theta falls (40, 20, 10, 5), so the data's value
     can be converted to an equivalent size theta by interpolation in 1/theta.
Outputs: data/derived/s12c_overdispersion_countries.csv (data, per country),
         data/derived/s12c_overdispersion_summary.csv (data and simulation summaries)
Run from the project root:  python scripts/s12c_overdispersion.py   (about 5 minutes)
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s11_matched_sim as s11
import s7_protocols as s7p

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
R_SIM = int(os.environ.get("S12C_R", 40))
SEED = 1401
ORIGINAL_SIMULATE = s11.simulate


def stop(msg):
    sys.exit("STOP " + msg)


def quad_poisson_fit(y):
    """Poisson regression of y on (1, t, t^2) with a log link, by iteratively reweighted least squares."""
    n = len(y)
    if y.sum() == 0:                       # an all-zero block: fitted mean 0, contributes nothing
        return np.zeros(n)
    t = (np.arange(n) - (n - 1) / 2) / n
    X = np.column_stack([np.ones(n), t, t ** 2])
    beta = np.array([np.log(max(y.mean(), 0.1)), 0.0, 0.0])
    for _ in range(100):
        mu = np.exp(np.clip(X @ beta, -30, 30))   # guards the iteration when a block is nearly all zeros
        z = X @ beta + (y - mu) / mu
        W = mu
        new = np.linalg.solve(X.T @ (W[:, None] * X) + 1e-10 * np.eye(3), X.T @ (W * z))
        if np.max(np.abs(new - beta)) < 1e-8:
            return np.exp(X @ new)
        beta = new
    return None


def phi_parts(blocks):
    """Numerator and denominator of the moment estimator of 1/theta, summed over blocks."""
    num = den = 0.0
    for y in blocks:
        y = np.asarray(y, float)
        mu = quad_poisson_fit(y)
        if mu is None:
            stop("O1: the quadratic Poisson fit did not converge")
        n = len(y)
        num += np.sum((y - mu) ** 2 * n / (n - 3) - mu)
        den += np.sum(mu ** 2)
    return num, den


def phi_of(blocks):
    num, den = phi_parts(blocks)
    return num / den if den > 0 else np.nan


# ---------------------------------------------------------------- O2: the estimator on synthetic data
rng0 = np.random.default_rng(7)
nb_blocks, po_blocks = [], []
for _ in range(400):
    t = np.arange(28)
    m = 40 * np.exp(-0.04 * t + 0.0008 * t ** 2)
    nb_blocks.append(rng0.negative_binomial(5, 5 / (5 + m)))
    po_blocks.append(rng0.poisson(m))
phi_nb, phi_po = phi_of(nb_blocks), phi_of(po_blocks)
if not (abs(1 / phi_nb - 5) < 1.0 and abs(phi_po) < 0.02):
    stop(f"O2: estimator gives 1/phi = {1 / phi_nb:.2f} on size-5 data and phi = {phi_po:.3f} on Poisson data")
print(f"O2 passed: synthetic size-5 data give 1/phi = {1 / phi_nb:.2f}; Poisson data give phi = {phi_po:.3f}", flush=True)


# ---------------------------------------------------------------- simulator with optional negative-binomial reports
def make_simulator(theta=None):
    """s11.simulate line for line; only the report line differs when theta is given."""
    def simulate(rho_c, Lmat, n_years, scen, sd_phi, rng):
        sites = len(rho_c)
        dates = pd.date_range(s11.START, periods=(s11.BURN + n_years) * 52 + 26, freq="7D")
        doy, yr, wk = dates.day_of_year.to_numpy(), dates.year.to_numpy(), dates.isocalendar().week.to_numpy()
        y0 = yr[0] + s11.BURN
        S = np.full(sites, 0.5 * s11.N)
        x = np.full(sites, 1000.0)
        rec = yr >= y0
        Y = np.zeros((sites, rec.sum())); SP = np.zeros((sites, rec.sum()))
        phi = np.zeros(sites)
        iota = np.full(sites, s11.IOTA0)
        sig = np.sqrt(np.log(1 + s11.IOTA_CV ** 2))
        last_year, reset_year, k = None, None, 0
        for t in range(len(dates)):
            if yr[t] != last_year:
                last_year = yr[t]
                iota = s11.IOTA0 * rng.lognormal(-sig ** 2 / 2, sig, sites)
            if wk[t] >= 30 and reset_year != yr[t]:
                reset_year = yr[t]
                if scen == "coupled":
                    S = S + rng.uniform(s11.DLO, s11.DHI, sites) * (s11.N - S)
                elif scen == "uncoupled":
                    S = s11.N * rng.uniform(0.45, 0.65, sites)
                else:
                    S = np.full(sites, 0.55 * s11.N)
                phi = rng.normal(0, sd_phi, sites) if sd_phi > 0 else np.zeros(sites)
            beta = s11.BETA0 * (1 + s11.AMP * np.cos(2 * np.pi * (doy[t] / 365.25 - phi / 52.18)))
            xn = np.minimum(rng.poisson(beta * S * x / s11.N + iota), S)
            S = S - xn
            x = xn
            if rec[t]:
                j = min(yr[t] - y0, Lmat.shape[1] - 1)
                tr = np.exp(Lmat[:, j])
                mean = rho_c * tr * x
                if theta is None:
                    Y[:, k] = rng.poisson(mean)
                else:                                             # changed: negative binomial
                    Y[:, k] = rng.negative_binomial(theta, theta / (theta + np.maximum(mean, 1e-12)))
                SP[:, k] = rng.poisson(tr * (300 + 4 * Y[:, k]))
                k += 1
        return Y, SP, dates[rec], y0
    return simulate


d_, pan_ = s11.data_panel("RS")
cs_ = sorted(pan_)[:3]
Lm = np.array([np.r_[pan_[c]["L"], np.full(25 - len(pan_[c]["L"]), pan_[c]["L"][-1])] for c in cs_])
a = ORIGINAL_SIMULATE(np.full(3, 0.03), Lm, 25, "coupled", 4.0, np.random.default_rng(5))
b = make_simulator()(np.full(3, 0.03), Lm, 25, "coupled", 4.0, np.random.default_rng(5))
if not (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])):
    stop("O4: the replacement simulator does not reproduce s11.simulate")
print("O4 passed", flush=True)


def blocks_from(y, dates, onsets, proto):
    """Assessment blocks y[blk0 : iD - LEAD + 1] for the given onset dates (as in ds_seasons.seasons_for)."""
    T_WIN, N_ASSESS, LEAD = s11.PROTOCOLS[proto]
    out = []
    for on in onsets:
        iD = int(np.where(dates == pd.Timestamp(on))[0][0])
        blk0 = iD - LEAD - N_ASSESS + 1 - T_WIN
        out.append(y[blk0:iD - LEAD + 1])
    return out


def sim_country_phis(proto, panel, theta, reps, sdphi, rng, scale):
    """Per replicate panel: median over countries of phi_c, with blocks built exactly as for the data."""
    s11.simulate = make_simulator(theta)
    cs = sorted(panel)
    n_years = max(len(panel[c]["L"]) for c in cs) + 2
    rho_c, Lmat = [], []
    for _ in range(reps):
        for c in cs:
            rho_c.append(scale[c])
            L = panel[c]["L"]
            Lmat.append(np.r_[L, np.full(n_years - len(L), L[-1])])
    Y, SP, dates, y0 = s11.simulate(np.array(rho_c), np.array(Lmat), n_years, "coupled", sdphi, rng)
    meds = []
    for r_ in range(reps):
        ph = []
        for j, c in enumerate(cs):
            i = r_ * len(cs) + j
            tab, _ = s11.site_table(Y[i], SP[i], dates, y0, proto, set(panel[c]["years"]))
            if len(tab) >= 6:
                ph.append(phi_of(blocks_from(Y[i], dates, tab.onset, proto)))
        meds.append(np.nanmedian(ph))
    s11.simulate = ORIGINAL_SIMULATE
    return np.array(meds)


def calibrate(proto, panel, theta, sdphi):
    s11.simulate = make_simulator(theta)
    _, cnt, _ = s11.run_panel(proto, panel, "coupled", 3, 0.0, np.random.default_rng(s11.SEED + 1))
    scale = {c: 0.03 * panel[c]["count"] / cnt[c] for c in panel}
    _, cnt2, _ = s11.run_panel(proto, panel, "coupled", 3, sdphi, np.random.default_rng(s11.SEED + 3), scale)
    ratio = np.median([cnt2[c] / panel[c]["count"] for c in panel if np.isfinite(cnt2[c])])
    if not 0.9 <= ratio <= 1.1:            # one corrective pass when the second pilot misses by > 10 %
        scale = {c: v / ratio for c, v in scale.items()}
        _, cnt2, _ = s11.run_panel(proto, panel, "coupled", 3, sdphi, np.random.default_rng(s11.SEED + 5), scale)
        ratio = np.median([cnt2[c] / panel[c]["count"] for c in panel if np.isfinite(cnt2[c])])
    s11.simulate = ORIGINAL_SIMULATE
    if not 0.75 <= ratio <= 1.25:
        stop(f"calibration for {proto}, theta {theta}: counts off by a factor {ratio:.2f}")
    return scale


# ---------------------------------------------------------------- the data
wk = s7p.load_weekly()
S7 = pd.read_csv(os.path.join(DER, "s7_seasons.csv"))
CAL = pd.read_csv(os.path.join(DER, "s11_matched_calibration.csv")).set_index("protocol")
rows, summ = [], []
rng = np.random.default_rng(SEED)
for proto in ["RS", "main"]:
    T_WIN, N_ASSESS, LEAD = s11.PROTOCOLS[proto]
    d, panel = s11.data_panel(proto)
    for c, g in d.groupby("country"):
        pos, spec = s7p.series_pair(wk, c)
        y, dates = pos.to_numpy(float), pos.index
        blks = blocks_from(y, dates, g.onset, proto)
        if any(len(b_) != T_WIN + N_ASSESS for b_ in blks) or any(np.isnan(b_).any() for b_ in blks):
            stop(f"O3: {c}: assessment blocks of the wrong length or with missing weeks")
        num, den = phi_parts(blks)
        rows.append(dict(protocol=proto, country=c, blocks=len(blks), median_count=float(np.median(np.concatenate(blks))),
                         phi=num / den))
    data_med = float(np.median([r["phi"] for r in rows if r["protocol"] == proto]))
    sdphi = float(CAL.loc[proto, "sd_phi"])
    for theta, lab in [(None, "poisson"), (5.0, "nb5"), (10.0, "nb10"), (20.0, "nb20"), (40.0, "nb40")]:
        scale = calibrate(proto, panel, theta, sdphi)
        meds = sim_country_phis(proto, panel, theta, R_SIM, sdphi, rng, scale)
        summ.append(dict(protocol=proto, source=f"sim_{lab}", median=float(np.median(meds)),
                         lo=float(np.quantile(meds, 0.025)), hi=float(np.quantile(meds, 0.975)), reps=len(meds)))
        print(f"{proto} simulation, {lab} reports: median phi {np.median(meds):.3f} "
              f"[{np.quantile(meds, 0.025):.3f}, {np.quantile(meds, 0.975):.3f}]", flush=True)
    summ.append(dict(protocol=proto, source="data", median=data_med, lo=np.nan, hi=np.nan, reps=np.nan))
    # the size whose simulated median equals the data's median (linear interpolation in 1/theta)
    g = pd.DataFrame([x for x in summ if x["protocol"] == proto and x["source"].startswith("sim_nb")])
    inv = np.array([1 / float(x[6:]) for x in g.source]); med = g["median"].to_numpy()
    o = np.argsort(med)
    if not (np.all(np.diff(med[o]) > 0) and np.all(np.diff(inv[o]) > 0)):
        stop(f"O5: simulated median does not rise with 1/theta under {proto}")
    if med.min() <= data_med <= med.max():
        th_eq = 1 / float(np.interp(data_med, med[o], inv[o]))
    else:
        th_eq = np.inf if data_med < med.min() else 0.0
    summ.append(dict(protocol=proto, source="theta_equivalent", median=th_eq, lo=np.nan, hi=np.nan, reps=np.nan))
    print(f"{proto}: the data match simulated reports of size about {th_eq:.0f}", flush=True)
    print(f"{proto} data: median phi {data_med:.3f} over {sum(r['protocol'] == proto for r in rows)} countries", flush=True)

C = pd.DataFrame(rows)
C.to_csv(os.path.join(DER, "s12c_overdispersion_countries.csv"), index=False)
Sm = pd.DataFrame(summ)
Sm.to_csv(os.path.join(DER, "s12c_overdispersion_summary.csv"), index=False)
for proto in ["RS", "main"]:
    g = Sm[Sm.protocol == proto].set_index("source")
    dm = g.loc["data", "median"]
    if g.loc["sim_poisson", "lo"] <= dm <= g.loc["sim_poisson", "hi"] and dm < g.loc["sim_nb5", "lo"]:
        verdict = "within the Poisson-report range and below the size-5 range"
    elif g.loc["sim_nb5", "lo"] <= dm <= g.loc["sim_nb5", "hi"]:
        verdict = "within the size-5 range"
    else:
        verdict = "outside both ranges"
    print(f"Reading rule, {proto}: data {verdict}")
print("ALL CHECKS PASSED")
