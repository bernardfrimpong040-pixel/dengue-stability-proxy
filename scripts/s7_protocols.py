"""
s7_protocols.py  --  season tables for three protocols in all 30 countries (Stage 9)
===================================================================================
Why this script exists
  A referee can fairly ask whether we tested the proxy as its authors intended.  The
  paper's main protocol is Rypdal & Sugihara's dengue protocol transferred to
  influenza; their own influenza protocol (30-pair windows, 5 window ends, the last
  ending one week before onset) was only a sensitivity analysis; and they defined
  onset dynamically (when a smoothed local multiplier crosses 1), not by our
  half-way rule.  Stage 9 makes the original influenza protocol co-primary and adds a
  dynamic-onset version.  This script builds the season tables for all three
  protocols, in all 30 countries (15 main + 15 held-out), with the testing
  covariates B and T and the date on which each assessment period starts (needed for
  the forward-in-time test in s7_robustness.py).

Protocols (all with a 52-week outcome and the COVID-19 exclusion 2020-03 to 2022-12)
  main : 12-pair windows, 16 window ends, last 16 weeks before onset; half-way onset
         (the paper's main protocol; reproduces s4/s5/s6 exactly).
  RS   : 30-pair windows, 5 window ends, last 1 week before onset; half-way onset
         (the influenza windows of Rypdal & Sugihara; reproduces s4/s6 'RS' seasons).
  dyn  : RS windows with a dynamic onset, written here before the run:
         lam30_t = 30-pair estimate ending at week t; sm_t = mean of lam30 over weeks
         t-4..t (trailing, so it uses no future data); in each year the onset is the
         first week within 13 weeks either side of the country's typical onset week at
         which sm crosses from below 1 to 1 or above; consecutive onsets must be at
         least 52 weeks apart, so that 52-week outcome windows never overlap (a first
         version used 40 weeks, which let outcome windows overlap by up to 12 weeks).  Rypdal & Sugihara define onset as the week a 10-week moving average of the
         local multiplier crosses 1; this run used 5 weeks (see s12f_protocol_sensitivity.py).

Covariates (as in s6_testing_adjustment.py)
  B = log(specimens processed in the assessment period), only if every week reports;
  T = log(specimens processed in the 52 outcome weeks, scaled to 52), if >= 48 report.
  assess_start = first week whose count enters the assessment period.
  log_prev = log size of the previous season (season year minus one), where it exists:
  the persistence baseline asked for at the review stage.

Checks (stop with a clear error)
  P1 main-protocol seasons reproduce data/derived/s6_testing_seasons.csv (main and
     held-out) in season, <lambda>, <I>, G_hat, size, logB and logT;
  P2 RS seasons reproduce the s6 'main_RS' seasons for the 15 main countries;
  P3 dyn onsets: every onset has sm below 1 the week before and at least 1 that week,
     lies within 13 weeks of the typical onset, and onsets are >= 52 weeks apart;
  P4 a second run reproduces the output exactly.
Output: data/derived/s7_seasons.csv
Run from the project root:  python scripts/s7_protocols.py
"""
import os
import sys
import numpy as np
import flunet_io as fio
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_core as dc
import ds_seasons as ss

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
EXCL = ("2020-03-01", "2022-12-31")
PROTOCOLS = {"main": (12, 16, 16), "RS": (30, 5, 1)}     # (pairs per window, window ends, lead)
SEARCH, MIN_GAP, SMOOTH = 13, 52, 5     # 52: consecutive 52-week outcome windows cannot overlap


# ---------------------------------------------------------------- copied from s6_testing_adjustment.py
def g_hat(block):
    """Growth term: exp(slope of log(y + 0.5) on week) - 1."""
    t = np.arange(len(block))
    return float(np.exp(np.polyfit(t, np.log(np.asarray(block, float) + 0.5), 1)[0]) - 1)


def load_weekly():
    """Positives and specimens processed per country-week, duplicates removed."""
    f = pd.read_csv(os.path.join(ROOT, "data", "raw", "flunet", "VIW_FNT.csv"), low_memory=False)
    f = f.drop_duplicates()
    f["date"] = pd.to_datetime(f["ISO_WEEKSTARTDATE"])
    w = fio.weekly(f)                      # specimens validated by source (flunet_io.py)
    fio.check(w)
    return w


def series_pair(wk, country):
    """Positives and specimens on the regular weekly grid of the main analysis."""
    d = wk[wk.COUNTRY_AREA_TERRITORY == country].dropna(subset=["inf"])
    pos = ss.regular_grid(d["date"], d["inf"].to_numpy(float))
    spec = ss.regular_grid(d["date"], d["proc"].to_numpy(float)).reindex(pos.index)
    return pos, spec


def covariates(y, sp, iD, T_WIN, N_ASSESS, LEAD):
    """G_hat, log B, log T for the season whose onset index is iD."""
    i_end = iD - LEAD
    blk0 = i_end - N_ASSESS + 1 - T_WIN
    sb, so = sp[blk0:i_end + 1], sp[iD:iD + ss.SIZE_WEEKS]
    ok_o = np.isfinite(so) & (so > 0)
    B = np.log(sb.sum()) if (np.isfinite(sb).all() and (sb > 0).all()) else np.nan
    T = np.log(so[ok_o].sum() * ss.SIZE_WEEKS / ok_o.sum()) if ok_o.sum() >= 48 else np.nan
    return g_hat(y[blk0:i_end + 1]), B, T, blk0


# ---------------------------------------------------------------- fixed-onset protocols
def fixed_onset_table(pos, spec, onset_woy, proto):
    T_WIN, N_ASSESS, LEAD = PROTOCOLS[proto]
    old = (ss.T_WIN, ss.N_ASSESS, ss.LEAD)
    ss.T_WIN, ss.N_ASSESS, ss.LEAD = T_WIN, N_ASSESS, LEAD
    try:
        tab = ss.seasons_for(pos, onset_woy=onset_woy, exclude=EXCL)
    finally:
        ss.T_WIN, ss.N_ASSESS, ss.LEAD = old
    if len(tab) == 0:
        return tab
    y, sp, dates = pos.to_numpy(float), spec.to_numpy(float), pos.index
    extra = []
    for on in pd.to_datetime(tab["onset"]):
        iD = int(np.where(dates == on)[0][0])
        G, B, T, blk0 = covariates(y, sp, iD, T_WIN, N_ASSESS, LEAD)
        extra.append((G, B, T, dates[blk0].date()))
    tab["G_hat"], tab["logB"], tab["logT"], tab["assess_start"] = zip(*extra)
    return tab


# ---------------------------------------------------------------- dynamic onset
def dynamic_onsets(y, dates, onset_woy):
    """Onset indices by the rule in the header; also returns the smoothed multiplier."""
    lam30 = dc.rolling_lambda(y, 30)
    sm = pd.Series(lam30).rolling(SMOOTH, min_periods=SMOOTH).mean().to_numpy()
    onsets = []
    for Y in range(dates.year.min(), dates.year.max() + 1):
        target = pd.Timestamp.fromisocalendar(Y, int(onset_woy), 1) - pd.Timedelta(days=1)
        later = np.where(dates >= target)[0]
        if len(later) == 0:
            continue
        i0 = later[0]
        for i in range(max(1, i0 - SEARCH), min(len(y), i0 + SEARCH + 1)):
            if np.isfinite(sm[i - 1]) and np.isfinite(sm[i]) and sm[i - 1] < 1 <= sm[i]:
                if not onsets or i - onsets[-1] >= MIN_GAP:
                    onsets.append(i)
                break
    return onsets, sm


def dynamic_table(pos, spec, onset_woy):
    T_WIN, N_ASSESS, LEAD = PROTOCOLS["RS"]
    y, sp, dates = pos.to_numpy(float), spec.to_numpy(float), pos.index
    onsets, sm = dynamic_onsets(y, dates, onset_woy)
    lam = dc.rolling_lambda(y, T_WIN)
    lo, hi = pd.Timestamp(EXCL[0]), pd.Timestamp(EXCL[1])
    rows, checked = [], []
    for iD in onsets:
        i_end = iD - LEAD
        i_first = i_end - N_ASSESS + 1
        blk0 = i_first - T_WIN
        if blk0 < 0 or iD + ss.SIZE_WEEKS > len(y):
            continue
        if dates[blk0] <= hi and dates[iD + ss.SIZE_WEEKS - 1] >= lo:
            continue
        block, outb = y[blk0:i_end + 1], y[iD:iD + ss.SIZE_WEEKS]
        if np.isnan(block).any() or np.isfinite(outb).sum() < 48:
            continue
        lam_a = lam[i_first:i_end + 1]
        if np.isnan(lam_a).any():
            continue
        G, B, T, _ = covariates(y, sp, iD, T_WIN, N_ASSESS, LEAD)
        rows.append(dict(season=dates[iD].year, onset=dates[iD].date(), lam_mean=float(lam_a.mean()),
                         mean_I=float(block.mean()), G_hat=G,
                         size=float(np.nansum(outb) * ss.SIZE_WEEKS / np.isfinite(outb).sum()),
                         logB=B, logT=T, assess_start=dates[blk0].date()))
        checked.append(iD)
    # P3: the onset rule holds for every onset used
    typical = [pd.Timestamp.fromisocalendar(dates[i].year, int(onset_woy), 1) for i in checked]
    for i, tgt in zip(checked, typical):
        near = min(abs((dates[i] - tgt.replace(year=y_)).days) for y_ in (tgt.year - 1, tgt.year, tgt.year + 1))
        if not (sm[i - 1] < 1 <= sm[i]) or near > (SEARCH + 1) * 7:
            sys.exit("STOP P3: a dynamic onset does not satisfy the rule")
    if any(b - a < MIN_GAP for a, b in zip(checked, checked[1:])):
        sys.exit("STOP P3: dynamic onsets closer than 52 weeks")
    return pd.DataFrame(rows)


def build(wk, use, ho):
    countries = [("main", c) for c in sorted(use[use.usable].country)] + [("holdout", c) for c in sorted(ho)]
    out = []
    for grp, c in countries:
        u = use[use.country == c].iloc[0]
        pos, spec = series_pair(wk, c)
        for proto in ["main", "RS", "dyn"]:
            tab = (dynamic_table(pos, spec, int(u.onset_week)) if proto == "dyn"
                   else fixed_onset_table(pos, spec, int(u.onset_week), proto))
            if len(tab) == 0:
                continue
            tab = tab[["season", "onset", "lam_mean", "mean_I", "G_hat", "size", "logB", "logT", "assess_start"]].copy()
            prev = None
            # log size of the previous season, when it is the immediately preceding season year
            prev = dict(zip(tab.season, tab["size"]))
            tab["log_prev"] = [np.log(prev[y - 1]) if (y - 1) in prev and prev[y - 1] > 0 else np.nan for y in tab.season]
            tab.insert(0, "country", c); tab.insert(0, "group", grp); tab.insert(0, "protocol", proto)
            out.append(tab)
    return pd.concat(out, ignore_index=True)


def check_against_s6(S):
    ref = pd.read_csv(os.path.join(DER, "s6_testing_seasons.csv"))
    cols = ["season", "lam_mean", "mean_I", "G_hat", "size", "logB", "logT"]
    for proto, refset, label in [("main", ["main", "holdout"], "P1"), ("RS", ["main_RS"], "P2")]:
        r = ref[ref.set.isin(refset)].sort_values(["country", "season"]).reset_index(drop=True)
        s = S[(S.protocol == proto) & S.country.isin(r.country.unique())].sort_values(["country", "season"]).reset_index(drop=True)
        if len(r) != len(s) or not np.allclose(r[cols].to_numpy(float), s[cols].to_numpy(float), equal_nan=True):
            sys.exit(f"STOP {label}: {proto} seasons differ from s6_testing_seasons.csv")


if __name__ == "__main__":
    use = pd.read_csv(os.path.join(DER, "s3_flu_usability.csv"))
    ho = pd.read_csv(os.path.join(DER, "s5_holdout_sites.csv")).country.tolist()
    wk = load_weekly()
    S = build(wk, use, ho)
    check_against_s6(S)
    print("P1-P3 passed: main and RS seasons reproduce Stage 8; dynamic onsets satisfy the rule")
    if not S.equals(build(wk, use, ho)):
        sys.exit("STOP P4: second run differs")
    print("P4 passed: reproducible")
    S.to_csv(os.path.join(DER, "s7_seasons.csv"), index=False)
    print(S.groupby(["protocol", "group"]).agg(countries=("country", "nunique"), seasons=("season", "size")))
    print("ALL CHECKS PASSED")
