"""
s12d_matched_theta.py  --  the matched simulation at the overdispersion measured in the data
==========================================================================================
Why this script exists
  s12b_matched_reporting.py ran the coupled matched model with negative-binomial reports of size 5,
  and there the data sat at the lower edge of the coupled range (one-sided p 0.015-0.075).
  s12c_overdispersion.py then measured how overdispersed the FluNet counts are, with the same
  estimator in data and model: they match reports of size about 10 (original influenza protocol)
  and about 26 (main protocol).  Referees asked for the matched simulation at those sizes, and over
  the plausible range rather than at the single size 5.

Design (rules fixed before the run)
  Everything as in s12b (countries, season years, timing spread, testing trajectory, pooling,
  count calibration redone for each size) except the size theta of the negative-binomial reports:
    measured size (read from data/derived/s12c_overdispersion_summary.csv, rounded to an integer):
        scenarios coupled, uncoupled and artefact;
    range 10, 20, 40 (and the measured size if not among them): scenario coupled only.
  200 replicate panels each.
  Reading rule: at the measured size, the simulation argument holds if the data's proxy given B,
  and given B and year, lies at or below the 5th percentile of the coupled model (one-sided
  p <= 0.05) under both protocols.  The range is reported as it comes out.

Checks (stop with a clear error)
  D1 with theta = None the replacement simulator reproduces s11.simulate exactly;
  D2 the data's pooled values equal those of s11_matched_summary.csv;
  D3 the count calibration of each size is within 25 % of the data's (median country), after one
     corrective pass when the second pilot misses by more than 10 % (as in s12c_overdispersion.py);
  D4 susceptibles stay in [0, N].
Output: data/derived/s12d_matched_theta.csv (saved after each run)
Run from the project root:  python scripts/s12d_matched_theta.py   (about 30 minutes)
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s11_matched_sim as s11

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
R_FINAL = int(os.environ.get("S12D_R", 200))
SEED = 1501
AR = 0.9                      # unused here (no drift), kept so the copied simulator is unchanged
ORIGINAL_SIMULATE = s11.simulate


def make_simulator(theta=None, sd_eta=0.0):
    """s11.simulate with negative-binomial reports (size theta) or AR(1) ascertainment drift.

    The code is s11.simulate line for line; only the marked report lines differ."""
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
        eta = np.zeros(sites)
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
            if (S < 0).any() or (S > s11.N).any():
                sys.exit("STOP D4: susceptibles left [0, N]")
            if rec[t]:
                j = min(yr[t] - y0, Lmat.shape[1] - 1)
                tr = np.exp(Lmat[:, j])
                mean = rho_c * tr * x
                if sd_eta > 0:                                            # changed: AR(1) drift
                    eta = AR * eta + np.sqrt(1 - AR ** 2) * rng.normal(0, sd_eta, sites)
                    mean = mean * np.exp(eta - sd_eta ** 2 / 2)
                if theta is None:
                    Y[:, k] = rng.poisson(mean)
                else:                                                     # changed: negative binomial
                    Y[:, k] = rng.negative_binomial(theta, theta / (theta + np.maximum(mean, 1e-12)))
                SP[:, k] = rng.poisson(tr * (300 + 4 * Y[:, k]))
                k += 1
        return Y, SP, dates[rec], y0
    return simulate


def calibrate(proto, panel, sdphi):
    _, cnt, _ = s11.run_panel(proto, panel, "coupled", 3, 0.0, np.random.default_rng(s11.SEED + 1))
    scale = {c: 0.03 * panel[c]["count"] / cnt[c] for c in panel}
    _, cnt2, _ = s11.run_panel(proto, panel, "coupled", 3, sdphi, np.random.default_rng(s11.SEED + 3), scale)
    ratio = np.median([cnt2[c] / panel[c]["count"] for c in panel if np.isfinite(cnt2[c])])
    if not 0.9 <= ratio <= 1.1:            # one corrective pass when the second pilot misses by > 10 % (as s12c)
        scale = {c: v / ratio for c, v in scale.items()}
        _, cnt2, _ = s11.run_panel(proto, panel, "coupled", 3, sdphi, np.random.default_rng(s11.SEED + 5), scale)
        ratio = np.median([cnt2[c] / panel[c]["count"] for c in panel if np.isfinite(cnt2[c])])
    if not 0.75 <= ratio <= 1.25:
        sys.exit(f"STOP D3: {proto}: calibrated counts off by a factor {ratio:.2f}")
    return scale, float(ratio)


# D1: exact reproduction of s11 when the change is switched off
d, panel = s11.data_panel("RS")
cs = sorted(panel)[:3]
Lm = np.array([np.r_[panel[c]["L"], np.full(25 - len(panel[c]["L"]), panel[c]["L"][-1])] for c in cs])
a = ORIGINAL_SIMULATE(np.full(3, 0.03), Lm, 25, "coupled", 4.0, np.random.default_rng(5))
b = make_simulator()(np.full(3, 0.03), Lm, 25, "coupled", 4.0, np.random.default_rng(5))
if not (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])):
    sys.exit("STOP D1: the replacement simulator does not reproduce s11.simulate")
print("D1 passed", flush=True)

CAL = pd.read_csv(os.path.join(DER, "s11_matched_calibration.csv")).set_index("protocol")
MS = pd.read_csv(os.path.join(DER, "s11_matched_summary.csv"))
OD = pd.read_csv(os.path.join(DER, "s12c_overdispersion_summary.csv"))
rng = np.random.default_rng(SEED)
out = []
for proto in ["RS", "main"]:
    th_meas = int(round(float(OD[(OD.protocol == proto) & (OD.source == "theta_equivalent")]["median"].iloc[0])))
    runs = [(th_meas, ["coupled", "uncoupled", "artefact"])] + [(t, ["coupled"]) for t in (10, 20, 40) if t != th_meas]
    sdphi = float(CAL.loc[proto, "sd_phi"])
    d, panel = s11.data_panel(proto)
    dat = s11.pooled_from_tables([g for _, g in d.groupby("country")])
    for (pred, adj), (r, k) in dat.items():
        ref = MS[(MS.protocol == proto) & (MS.scenario == "coupled") & (MS.predictor == pred) & (MS.adjust == adj)]
        if len(ref) != 1 or abs(ref.data.iloc[0] - r) > 1e-9:
            sys.exit(f"STOP D2: {proto} {pred} {adj}")
    for theta, scens in runs:
        s11.simulate = make_simulator(theta=float(theta))
        scale, ratio = calibrate(proto, panel, sdphi)
        for scen in scens:
            rows, _, _ = s11.run_panel(proto, panel, scen, R_FINAL, sdphi, rng, scale)
            Rr = pd.DataFrame([dict(predictor=p_, adjust=a_, r=res[(p_, a_)][0]) for res in rows for (p_, a_) in res])
            for (pred, adj), g in Rr.groupby(["predictor", "adjust"]):
                dv = dat[(pred, adj)][0]
                out.append(dict(protocol=proto, theta=theta, measured=(theta == th_meas), scenario=scen,
                                count_ratio=ratio, predictor=pred, adjust=adj, data=dv, sim_mean=g.r.mean(),
                                sim_lo=g.r.quantile(0.025), sim_hi=g.r.quantile(0.975),
                                p_low=float(np.mean(g.r <= dv))))
            pd.DataFrame(out).to_csv(os.path.join(DER, "s12d_matched_theta.csv"), index=False)
            print(f"{proto} size {theta} {scen} done", flush=True)
s11.simulate = ORIGINAL_SIMULATE
F = pd.DataFrame(out)
L = F[(F.predictor == "lam_mean") & F.adjust.isin(["B", "B_year"])]
print(L.round(3).to_string(index=False))
cp = L[(L.scenario == "coupled") & L.measured]
print("Reading rule at the measured sizes:", "HOLDS" if (cp.p_low <= 0.05).all() else
      "BROKEN in " + ", ".join(f"{r.protocol}/{r.adjust} (p {r.p_low:.3f})" for r in cp.itertuples() if r.p_low > 0.05))
print("ALL CHECKS PASSED")
