"""
s11_matched_sim.py  --  simulation matched to the data, country by country, pooled exactly as the data
=====================================================================================================
Why this script exists (third independent review, M1-M3)
  The coupled model of s8_sim_fullseason.py averages per-site correlations over 200
  identical sites with about 23 seasons each and 20-45 reports a week.  The data pool 23-24
  very different countries with about 8 seasons each (6-16), at a median of about 10 reports a
  week, with a gap in 2020-22 and testing that changes in steps.  So "the data interval
  excludes the model value" is not a valid test.  This script asks the right question: if the
  model were true, what would the DerSimonian-Laird pooled correlation of THESE data look
  like?  It also adds the alternative the review asked for, a model in which the pre-season
  counts carry no information about the pool at all (a testing artefact).

Design
  1. The data panel.  For each protocol (original influenza "RS", main), the countries and
     seasons of the testing analysis: seasons of s7_seasons.csv with B and T, countries with
     at least 6 such seasons.  For each country we record its season years, its median
     assessment-period count, and its testing trajectory: log B over its seasons, smoothed by
     a running median of 3 and interpolated across missing years (this keeps the steps).
  2. The simulated site for country c.  The weekly model of s8_sim_fullseason.py, but
     (a) transmission is periodic in CALENDAR time, beta_t = 1.6 {1 + 0.35 cos(2 pi (d_t/365.25 -
         phi_y/52.18))}, with d_t the day of the year and a year-specific phase phi_y ~
         N(0, sd_phi) weeks, so that epidemic timing varies between years; sd_phi is chosen
         (pilot grid 0, 2, 4, 6 weeks) so that the spread of the peak week within sites
         matches the data;
     (b) the reporting fraction follows the country's testing trajectory,
         rho_t = rho_c exp(L_c(year)), with rho_c chosen (pilot) so that the median
         assessment count matches the country's;
     (c) weekly specimens ~ Poisson(exp(L_c(year)) (300 + 4 y_t)), from which B is computed
         exactly as in the data;
     (d) only the country's own season years are kept (so the 2020-22 gap and missing seasons
         are reproduced), and the season year enters the adjustments as in the data.
  3. Scenarios.  coupled: depletion plus partial yearly reset (as s8); uncoupled: the
     susceptible fraction at the reset week is drawn afresh from U[0.45, 0.65]; artefact: the
     susceptible fraction is reset to 0.55 every year, so the pool carries no information and
     season size varies only with imports, timing and chance, while testing varies as in the
     data.
  4. For each of R = 200 replicate panels, every country is simulated, the per-country
     (partial) correlations are computed as in the data, and pooled by DerSimonian-Laird on
     Fisher's scale with v = 1/(n - p - 3).  The output is the sampling distribution of the
     pooled estimate under each scenario, and the share of replicates at or below the data
     value (a one-sided p-value for "the data are as low as this model allows").

Checks (stop with a clear error)
  M1 the data pooled values recomputed here equal those of s7_pooled.csv (testing sample);
  M2 the calibrated median counts are within 25 % of the data's in the median country;
  M3 the simulator's susceptibles stay in [0, N];
  M4 a second run of two replicates reproduces the first two exactly.
Outputs: data/derived/s11_matched_reps.csv (one row per scenario, protocol, replicate,
         predictor, adjustment), s11_matched_summary.csv, s11_matched_calibration.csv
Run from the project root:  python scripts/s11_matched_sim.py
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_seasons as ss
import s7_protocols as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
N, BURN, SEED = 1e6, 30, 61
R = int(os.environ.get("S11_R", 200))
BETA0, AMP, DLO, DHI, IOTA0, IOTA_CV = 1.6, 0.35, 0.15, 0.35, 200.0, 0.5
PROTOCOLS = {"main": (12, 16, 16), "RS": (30, 5, 1)}
SCEN = ["coupled", "uncoupled", "artefact"]
ADJ = {"none": [], "year": ["season"], "B": ["logB"], "B_year": ["logB", "season"]}
PRED = {"lam_mean": "proxy", "mean_I": "mean incidence"}
START = pd.Timestamp("1970-01-05")           # a Monday; burn-in years precede the recorded years


# ---------------------------------------------------------------- data panel
def data_panel(proto):
    S = pd.read_csv(os.path.join(DER, "s7_seasons.csv"))
    d = S[(S.protocol == proto)].dropna(subset=["logB", "logT"])
    keep = d.groupby("country").size()
    d = d[d.country.isin(keep[keep >= 6].index)].copy()
    panel = {}
    for c, g in d.groupby("country"):
        g = g.sort_values("season")
        yrs = g.season.to_numpy(int)
        lb = pd.Series(g.logB.to_numpy(), index=yrs).rolling(3, center=True, min_periods=1).median()
        full = np.arange(yrs.min(), yrs.max() + 2)
        L = np.interp(full, yrs, lb.to_numpy())
        panel[c] = dict(years=yrs - yrs.min(), L=L - L.mean(), count=float(g.mean_I.median()))
    return d, panel


def partial_r(x, y, covs):
    X = np.column_stack([np.ones(len(x))] + covs) if covs else np.ones((len(x), 1))
    rx = x - X @ np.linalg.lstsq(X, x, rcond=None)[0]
    ry = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    den = np.sqrt((rx @ rx) * (ry @ ry))
    return float(rx @ ry / den) if den > 0 else np.nan


def dl_pool(rs, ns, p):
    """DerSimonian-Laird on Fisher's scale, v = 1/(n - p - 3) (as in the paper)."""
    r, n = np.asarray(rs, float), np.asarray(ns, float)
    ok = np.isfinite(r) & (n - p - 3 > 0)
    z, v = np.arctanh(np.clip(r[ok], -0.999999, 0.999999)), 1 / (n[ok] - p - 3)
    w = 1 / v
    zf = np.sum(w * z) / np.sum(w)
    Q = np.sum(w * (z - zf) ** 2)
    t2 = max(0.0, (Q - (len(z) - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w)))
    ws = 1 / (v + t2)
    return float(np.tanh(np.sum(ws * z) / np.sum(ws))), int(ok.sum())


def pooled_from_tables(tabs):
    out = {}
    for pred in PRED:
        for adj, cols in ADJ.items():
            rs, ns = [], []
            for t in tabs:
                rs.append(partial_r(t[pred].to_numpy(float), t["size"].to_numpy(float),
                                    [t[c].to_numpy(float) for c in cols]))
                ns.append(len(t))
            out[(pred, adj)] = dl_pool(rs, ns, len(cols))
    return out


# ---------------------------------------------------------------- simulator
def simulate(rho_c, Lmat, n_years, scen, sd_phi, rng):
    """Weekly infections, reports and specimens for len(rho_c) sites over BURN + n_years years.

    rho_c: (sites,) baseline reporting fractions; Lmat: (sites, n_years) log testing trend."""
    sites = len(rho_c)
    dates = pd.date_range(START, periods=(BURN + n_years) * 52 + 26, freq="7D")
    doy, yr, wk = dates.day_of_year.to_numpy(), dates.year.to_numpy(), dates.isocalendar().week.to_numpy()
    y0 = yr[0] + BURN
    S = np.full(sites, 0.5 * N)
    x = np.full(sites, 1000.0)
    T = len(dates)
    rec = yr >= y0
    nrec = rec.sum()
    Y = np.zeros((sites, nrec)); SP = np.zeros((sites, nrec))
    phi = np.zeros(sites)
    iota = np.full(sites, IOTA0)
    sig = np.sqrt(np.log(1 + IOTA_CV ** 2))
    last_year, reset_year = None, None
    k = 0
    for t in range(T):
        if yr[t] != last_year:                                    # new calendar year: imports
            last_year = yr[t]
            iota = IOTA0 * rng.lognormal(-sig ** 2 / 2, sig, sites)
        if wk[t] >= 30 and reset_year != yr[t]:                   # reset week (as s8: week 30)
            reset_year = yr[t]
            if scen == "coupled":
                S = S + rng.uniform(DLO, DHI, sites) * (N - S)
            elif scen == "uncoupled":
                S = N * rng.uniform(0.45, 0.65, sites)
            else:
                S = np.full(sites, 0.55 * N)
            phi = rng.normal(0, sd_phi, sites) if sd_phi > 0 else np.zeros(sites)
        beta = BETA0 * (1 + AMP * np.cos(2 * np.pi * (doy[t] / 365.25 - phi / 52.18)))
        xn = np.minimum(rng.poisson(beta * S * x / N + iota), S)
        S = S - xn
        x = xn
        if (S < 0).any() or (S > N).any():
            sys.exit("STOP M3: susceptibles left [0, N]")
        if rec[t]:
            j = min(yr[t] - y0, Lmat.shape[1] - 1)
            tr = np.exp(Lmat[:, j])
            Y[:, k] = rng.poisson(rho_c * tr * x)
            SP[:, k] = rng.poisson(tr * (300 + 4 * Y[:, k]))
            k += 1
    return Y, SP, dates[rec], y0


def site_table(y, spc, dates, y0, proto, keep_years):
    T_WIN, N_ASSESS, LEAD = PROTOCOLS[proto]
    s = pd.Series(y, index=dates)
    onset_woy = ss.onset_week_of_year(s)[0]
    old = (ss.T_WIN, ss.N_ASSESS, ss.LEAD)
    ss.T_WIN, ss.N_ASSESS, ss.LEAD = T_WIN, N_ASSESS, LEAD
    try:
        tab = ss.seasons_for(s, onset_woy=onset_woy)
    finally:
        ss.T_WIN, ss.N_ASSESS, ss.LEAD = old
    if len(tab) == 0:
        return tab, np.nan
    first = tab.season.min()
    tab = tab[(tab.season - first).isin(keep_years)].copy()
    idx = [int(np.where(dates == pd.Timestamp(o))[0][0]) for o in tab.onset]
    tab["logB"] = [np.log(spc[i - LEAD - N_ASSESS + 1 - T_WIN:i - LEAD + 1].sum()) for i in idx]
    peaks = [int(np.argmax(y[i:i + 52])) for i in idx]
    return tab, (float(np.std(peaks, ddof=1)) if len(peaks) > 2 else np.nan)


def run_panel(proto, panel, scen, reps, sd_phi, rng, rho_scale=None):
    """Simulate `reps` replicate panels; return pooled values, median counts and timing spread."""
    cs = sorted(panel)
    n_years = max(len(panel[c]["L"]) for c in cs) + 2
    rho_c, Lmat, owner = [], [], []
    for _ in range(reps):
        for c in cs:
            base = 0.03 if rho_scale is None else rho_scale[c]
            rho_c.append(base)
            L = panel[c]["L"]
            Lmat.append(np.r_[L, np.full(n_years - len(L), L[-1])])
            owner.append(c)
    Y, SP, dates, y0 = simulate(np.array(rho_c), np.array(Lmat), n_years, scen, sd_phi, rng)
    rows, counts, spreads = [], {c: [] for c in cs}, []
    for r_ in range(reps):
        tabs = []
        for j, c in enumerate(cs):
            i = r_ * len(cs) + j
            tab, spread = site_table(Y[i], SP[i], dates, y0, proto, set(panel[c]["years"]))
            spreads.append(spread)
            if len(tab) >= 6:
                tabs.append(tab)
                counts[c].append(float(tab.mean_I.median()))
        rows.append(pooled_from_tables(tabs))
    return rows, {c: np.median(v) if v else np.nan for c, v in counts.items()}, float(np.nanmedian(spreads))


def data_timing(proto, d):
    wk = sp.load_weekly()
    out = []
    for c, g in d.groupby("country"):
        pos, _ = sp.series_pair(wk, c)
        y, dates = pos.to_numpy(float), pos.index
        pk = []
        for on in g.onset:
            i = int(np.where(dates == pd.Timestamp(on))[0][0])
            blk = y[i:i + 52]
            if np.isfinite(blk).sum() >= 48:
                pk.append(int(np.nanargmax(blk)))
        if len(pk) > 2:
            out.append(np.std(pk, ddof=1))
    return float(np.median(out))


def main():
    rng = np.random.default_rng(SEED)
    P7 = pd.read_csv(os.path.join(DER, "s7_pooled.csv"))
    reps_rows, summ, calib = [], [], []
    for proto in ["RS", "main"]:
        d, panel = data_panel(proto)
        tabs = [g for _, g in d.groupby("country")]
        dat = pooled_from_tables(tabs)
        for (pred, adj), (r, k) in dat.items():
            ref = P7[(P7.protocol == proto) & (P7.group == "all") & (P7["sample"] == "testing")
                     & (P7.adjust == adj) & (P7.outcome == "size") & (P7.predictor == pred)]
            if adj == "year" and len(ref) == 0:
                continue                      # s7 has no year-only adjustment in the testing sample
            if len(ref) != 1 or abs(ref.r.iloc[0] - r) > 1e-6 or int(ref.k.iloc[0]) != k:
                sys.exit(f"STOP M1: {proto} {pred} {adj}: {r:.4f} (k {k}) vs s7_pooled")
        t_data = data_timing(proto, d)
        # pilot 1: counts per unit rho (coupled, no phase noise), per country
        _, cnt, _ = run_panel(proto, panel, "coupled", 3, 0.0, np.random.default_rng(SEED + 1))
        scale = {c: 0.03 * panel[c]["count"] / cnt[c] for c in panel}
        # pilot 2: timing spread for a grid of phase SDs
        grid = {}
        for sdp in [0.0, 2.0, 4.0, 6.0]:
            _, cnt2, spread = run_panel(proto, panel, "coupled", 3, sdp, np.random.default_rng(SEED + 2), scale)
            grid[sdp] = spread
        sd_phi = min(grid, key=lambda g: abs(grid[g] - t_data))
        _, cnt3, _ = run_panel(proto, panel, "coupled", 3, sd_phi, np.random.default_rng(SEED + 3), scale)
        ratio = np.median([cnt3[c] / panel[c]["count"] for c in panel if np.isfinite(cnt3[c])])
        if not 0.75 <= ratio <= 1.25:
            sys.exit(f"STOP M2: calibrated counts off by a factor {ratio:.2f}")
        calib.append(dict(protocol=proto, countries=len(panel), seasons_median=float(np.median([len(panel[c]["years"]) for c in panel])),
                          data_count_median=float(np.median([panel[c]["count"] for c in panel])),
                          model_count_ratio=float(ratio), data_peak_sd=t_data, sd_phi=sd_phi,
                          **{f"model_peak_sd_{g:g}": v for g, v in grid.items()}))
        # M4: reproducibility on two replicates
        a, _, _ = run_panel(proto, panel, "coupled", 2, sd_phi, np.random.default_rng(SEED + 9), scale)
        b, _, _ = run_panel(proto, panel, "coupled", 2, sd_phi, np.random.default_rng(SEED + 9), scale)
        if a != b:
            sys.exit("STOP M4: second run differs")
        for scen in SCEN:
            rows, _, _ = run_panel(proto, panel, scen, R, sd_phi, rng, scale)
            for i, res in enumerate(rows):
                for (pred, adj), (r, k) in res.items():
                    reps_rows.append(dict(protocol=proto, scenario=scen, rep=i, predictor=pred, adjust=adj, r=r, k=k))
            Rr = pd.DataFrame([dict(predictor=p_, adjust=a_, r=res[(p_, a_)][0]) for res in rows for (p_, a_) in res])
            for (pred, adj), g in Rr.groupby(["predictor", "adjust"]):
                dv = dat[(pred, adj)][0]
                summ.append(dict(protocol=proto, scenario=scen, predictor=pred, adjust=adj, data=dv,
                                 k=dat[(pred, adj)][1], sim_mean=g.r.mean(), sim_lo=g.r.quantile(0.025),
                                 sim_hi=g.r.quantile(0.975), p_low=float(np.mean(g.r <= dv)),
                                 p_high=float(np.mean(g.r >= dv))))
            print(f"{proto} {scen} done")
    pd.DataFrame(reps_rows).to_csv(os.path.join(DER, "s11_matched_reps.csv"), index=False)
    pd.DataFrame(summ).to_csv(os.path.join(DER, "s11_matched_summary.csv"), index=False)
    pd.DataFrame(calib).to_csv(os.path.join(DER, "s11_matched_calibration.csv"), index=False)
    print(pd.DataFrame(calib).round(3).to_string(index=False))
    print(pd.DataFrame(summ).round(3).to_string(index=False))
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
