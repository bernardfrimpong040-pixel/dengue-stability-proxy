"""
s4_main_analysis.py  --  main test: does the proxy predict next-season size across places?
=========================================================================================

Rules (fixed in the Stage 3a report, Section 4, before this script was written)
  Sites      : the 15 usable FluNet countries (P3-flu) and the 4 usable dengue series (P3).
  Predictors : <lambda>  the published proxy (12-pair windows, 16 window ends, 16-week lead)
               <I>       mean weekly count over the same weeks
               G_hat     the theory's growth term, estimated as exp(b) - 1, where b is the
                         least-squares slope of log(y + 0.5) on week over the same weeks
                         (definition fixed when this script was written, before any result)
  Outcome    : reported cases in the 52 weeks from the onset date.
  Per site   : Pearson (main) and Spearman correlation with outcome; permutation null:
               outcome sizes shuffled across seasons within the site (2000 shuffles),
               which keeps each season's own shape and breaks only the pairing.
  Pooled     : DerSimonian-Laird random-effects on Fisher's z, separately for influenza
               and dengue; a pooled permutation p-value from the same shuffles.
  Reading    : a predictor GENERALISES if its pooled Pearson >= 0.30 with a 95 % interval
               excluding 0; otherwise it does not (as fixed in advance).
  Analyses   : (1) main: dengue protocol on influenza positives and dengue cases;
               (2) influenza sensitivity: Rypdal & Sugihara's influenza windows
                   (30-pair regressions, 5 window ends, lead 1 week -- their text gives
                   "incidence values beginning 35 weeks prior to an outbreak");
               (3) influenza secondary: test positivity (positives / specimens processed);
               (4) influenza without the two low-count countries (Germany, Niger).

Checks (stop with a clear error)
  A1 estimator self-test (ds_core);
  A2 on the 4 dengue series, the <lambda> correlations equal the pilot's (s2b) exactly;
  A3 G_hat recovers the known rate of a noise-free exponential series;
  A4 the permutation null has mean close to 0 (|mean| < 0.05 at every site);
  A5 a second run (same seed) reproduces every output.
Outputs: data/derived/s4_site_results.csv, s4_pooled.csv, s4_seasons.csv
Run from the project root:  python scripts/s4_main_analysis.py
"""
import os
import sys
import numpy as np
import flunet_io as fio
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_core as dc
import ds_seasons as ss

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
EXCL = ("2020-03-01", "2022-12-31")
N_PERM, SEED = 2000, 2026
PRED = ["lam_mean", "mean_I", "G_hat"]
LOW_COUNT = ["Germany", "Niger"]


def g_hat(block):
    """Growth term estimate: exp(slope of log(y+0.5) on week) - 1."""
    t = np.arange(len(block))
    b = np.polyfit(t, np.log(np.asarray(block, float) + 0.5), 1)[0]
    return float(np.exp(b) - 1)


def seasons(s, onset_woy, T_WIN, N_ASSESS, LEAD, exclude=None):
    """Season table with <lambda>, <I>, G_hat and size, for given window settings."""
    old = (ss.T_WIN, ss.N_ASSESS, ss.LEAD)
    ss.T_WIN, ss.N_ASSESS, ss.LEAD = T_WIN, N_ASSESS, LEAD
    try:
        tab = ss.seasons_for(s, onset_woy=onset_woy, exclude=exclude)
    finally:
        ss.T_WIN, ss.N_ASSESS, ss.LEAD = old
    if len(tab) == 0:
        return tab
    y = s.to_numpy(float); dates = s.index
    gs = []
    for on in pd.to_datetime(tab["onset"]):
        iD = int(np.where(dates == on)[0][0])
        i_end = iD - LEAD; blk0 = i_end - N_ASSESS + 1 - T_WIN
        gs.append(g_hat(y[blk0:i_end + 1]))
    tab["G_hat"] = gs
    return tab


def site_stats(tab, rng):
    out = {"n": len(tab)}
    yv = tab["size"].to_numpy(float)
    for p in PRED:
        x = tab[p].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(yv)
        if ok.sum() < 5 or np.std(x[ok]) == 0:
            out[f"r_{p}"] = out[f"rs_{p}"] = out[f"pperm_{p}"] = np.nan
            continue
        r = stats.pearsonr(x[ok], yv[ok])[0]
        out[f"r_{p}"], out[f"rs_{p}"] = r, stats.spearmanr(x[ok], yv[ok])[0]
        null = np.array([np.corrcoef(x[ok], rng.permutation(yv[ok]))[0, 1] for _ in range(N_PERM)])
        if abs(null.mean()) > 0.05:
            sys.exit(f"STOP A4: permutation null mean {null.mean():.3f}")
        out[f"pperm_{p}"] = float((1 + np.sum(null >= r)) / (N_PERM + 1))   # one-sided: positive
        out[f"null_{p}"] = null
    return out


def load_flu(positivity=False):
    f = pd.read_csv(os.path.join(ROOT, "data", "raw", "flunet", "VIW_FNT.csv"), low_memory=False)
    f = f.drop_duplicates()
    f["date"] = pd.to_datetime(f["ISO_WEEKSTARTDATE"])
    wk = fio.weekly(f)                     # specimens validated by source (flunet_io.py)
    fio.check(wk)
    use = pd.read_csv(os.path.join(DER, "s3_flu_usability.csv"))
    use = use[use.usable]
    out = {}
    for _, u in use.iterrows():
        d = wk[wk.COUNTRY_AREA_TERRITORY == u.country].dropna(subset=["inf"])
        val = d["inf"].to_numpy(float)
        if positivity:
            proc = d["proc"].to_numpy(float)
            with np.errstate(divide="ignore", invalid="ignore"):    # weeks with 0 specimens -> NaN, silently
                val = np.where(proc > 0, 100 * val / proc, np.nan)   # percent positive
        out[u.country] = (ss.regular_grid(d["date"], val), int(u.onset_week))
    return out


def load_dengue():
    # reuse the pilot's loader for exactly the same four series
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "s2b_pilot_multisite.py")).read()
    ns = {"__file__": os.path.join(os.path.dirname(os.path.abspath(__file__)), "s2b_pilot_multisite.py")}
    exec(src.split("dc.self_test()\nprint(\"M1")[0], ns)
    allser = ns["load_all"]()
    ms = pd.read_csv(os.path.join(DER, "s2b_multisite_series.csv"))
    return {r.series: (allser[r.series][0], int(r.onset_week)) for _, r in ms[ms.usable].iterrows()}, ms


def run(seed):
    rng = np.random.default_rng(seed)
    site_rows, season_rows, nulls = [], [], {}
    dengue, ms = load_dengue()
    flu = load_flu()
    flu_pos = load_flu(positivity=True)
    configs = [("main", "dengue", dengue, (12, 16, 16), None),
               ("main", "influenza", flu, (12, 16, 16), EXCL),
               ("RS_flu_windows", "influenza", flu, (30, 5, 1), EXCL),
               ("positivity", "influenza", flu_pos, (12, 16, 16), EXCL)]
    for analysis, disease, data, (T, NA, L), ex in configs:
        for name, (s, onset) in sorted(data.items()):
            tab = seasons(s, onset, T, NA, L, exclude=ex)
            st = site_stats(tab, rng) if len(tab) >= 5 else {"n": len(tab)}
            row = {"analysis": analysis, "disease": disease, "site": name}
            for k, v in st.items():
                if k.startswith("null_"):
                    nulls[(analysis, disease, name, k[5:])] = v
                else:
                    row[k] = v
            site_rows.append(row)
            if len(tab):
                tt = tab.copy(); tt.insert(0, "site", name); tt.insert(0, "disease", disease)
                tt.insert(0, "analysis", analysis); season_rows.append(tt)
    S = pd.DataFrame(site_rows)
    # A2: dengue <lambda> correlations equal the pilot's
    dm = S[(S.analysis == "main") & (S.disease == "dengue")].set_index("site")
    pil = ms.set_index("series")
    for site in dm.index:
        if not np.isclose(dm.loc[site, "r_lam_mean"], pil.loc[site, "r_lam_mean"]):
            sys.exit(f"STOP A2: {site} differs from the pilot")
    # pooled estimates
    groups = [("main", "dengue", None), ("main", "influenza", None),
              ("main", "influenza", LOW_COUNT), ("RS_flu_windows", "influenza", None),
              ("positivity", "influenza", None)]
    P = []
    for analysis, disease, drop in groups:
        g = S[(S.analysis == analysis) & (S.disease == disease)]
        if drop:
            g = g[~g.site.isin(drop)]
        label = analysis + ("_without_low_count" if drop else "")
        for p in PRED:
            for kind in ["r", "rs"]:
                gg = g[np.isfinite(g[f"{kind}_{p}"]) & (g["n"] >= 5)]
                pr = dc.pooled_correlation(gg[f"{kind}_{p}"], gg["n"])
                rec = dict(analysis=label, disease=disease, predictor=p,
                           correlation="pearson" if kind == "r" else "spearman",
                           pooled=pr[0], lo95=pr[1], hi95=pr[2], tau2=pr[3], sites=pr[4])
                if kind == "r":
                    # pooled permutation p: mean Fisher z of observed vs of the shuffles
                    zs_obs = np.mean(np.arctanh(np.clip(gg[f"r_{p}"], -.999999, .999999)))
                    nul = np.mean([np.arctanh(np.clip(nulls[(analysis, disease, s_, p)], -.999999, .999999))
                                   for s_ in gg.site], axis=0)
                    rec["pperm_pooled"] = float((1 + np.sum(nul >= zs_obs)) / (N_PERM + 1))
                    rec["generalises"] = bool(pr[0] >= 0.30 and pr[1] > 0)
                P.append(rec)
    return S, pd.DataFrame(P), pd.concat(season_rows, ignore_index=True)


dc.self_test()
print("A1 passed")
g_true = 0.05
if abs(g_hat(100 * (1 + g_true) ** np.arange(40) - 0.5) - g_true) > 1e-9:
    sys.exit("STOP A3: G_hat does not recover a known growth rate")
print("A3 passed: G_hat recovers a known growth rate")
S, P, SE = run(SEED)
S2, P2, SE2 = run(SEED)
if not (S.equals(S2) and P.equals(P2) and SE.equals(SE2)):
    sys.exit("STOP A5: second run differs")
print("A2/A4/A5 passed: dengue matches the pilot; permutation nulls centred; reproducible")
S.to_csv(os.path.join(DER, "s4_site_results.csv"), index=False)
P.to_csv(os.path.join(DER, "s4_pooled.csv"), index=False)
SE.to_csv(os.path.join(DER, "s4_seasons.csv"), index=False)
pd.set_option("display.width", 220)
print(S[["analysis", "disease", "site", "n", "r_lam_mean", "r_mean_I", "r_G_hat", "pperm_lam_mean"]].to_string(index=False))
print(P[P.correlation == "pearson"].drop(columns=["correlation"]).to_string(index=False))
