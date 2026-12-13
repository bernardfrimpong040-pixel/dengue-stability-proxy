"""
s2b_pilot_multisite.py  --  pilot test P3 and the pre-registered first look across sites
=======================================================================================

P3 (written in the Stage 2a report before this script was run)
  A series is USABLE if
   (i)   it has at least 10 complete seasons,
   (ii)  the average seasonal profile explains at least 20 % of the variance of
         log(1 + y_t)   [R^2 of log(1+y) on week-of-year means], and
   (iii) the median weekly count inside its assessment blocks is at least 1.
  Pass mark: at least 15 usable dengue series among the 54 OpenDengue + 2 NOAA series.

How the San Juan protocol is carried to other places (pilot choices, stated here
and in the pilot report because the original paper defines them for San Juan only)
  * Weeks are put on a regular 7-day grid; weeks absent from the record are
    MISSING (not zero).
  * Typical onset week: from the mean of log(1+y) by week of year, smoothed by a
    centred 5-week moving average (circular), take the trough week and the peak
    week; the onset week is the first week after the trough at which the profile
    passes half-way between trough and peak.  (For San Juan this gives a week
    close to 1 September; the script prints it as a check.)
  * Each season year Y: onset date D = first grid week on/after that week of
    year in year Y; assessment as in P2 (16 window-end weeks of 12-pair windows,
    ending 16 weeks before D); size = cases in the 52 weeks from D.
  * A season is complete if its whole assessment block (27 weeks) is present and
    at least 48 of its 52 outbreak weeks are present (size is then scaled to 52
    weeks).

First look (not part of go/no-go; reading fixed in the Stage 2a report)
  Per usable series: Pearson and Spearman correlation of next-season size with
  <lambda>, m_c, <I>, r1 and kappa.  Pooled (Fisher-z, DerSimonian-Laird) across
  usable dengue series.  "Generalises" = pooled Pearson >= 0.30 with 95 % CI
  excluding 0; "does not generalise" = CI includes 0.

Checks (stop with a clear error): M1 ds_core self-test; M2 on San Juan, the
generic pipeline with the onset fixed at 1 September reproduces P2's table
exactly (an independent route to the same numbers); M3 inside a complete assessment block,
lambda is undefined only where a window holds no cases (such seasons are dropped); M4 a second run reproduces the outputs.
Outputs: data/derived/s2b_multisite_series.csv, s2b_multisite_seasons.csv,
         s2b_multisite_pooled.csv
Run from the project root:  python scripts/s2b_pilot_multisite.py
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
T_WIN, N_ASSESS, LEAD, SIZE_WEEKS = 12, 16, 16, 52
PREDICTORS = ["lam_mean", "m_c", "mean_I", "r1", "kappa"]


def regular_grid(dates, values):
    """Put a weekly series on a regular 7-day grid; absent weeks become NaN."""
    s = pd.Series(values, index=pd.DatetimeIndex(dates)).sort_index()
    s = s[~s.index.duplicated()]
    grid = pd.date_range(s.index.min(), s.index.max(), freq="7D")
    # snap each record to the nearest grid week (records can drift by 1-2 days)
    pos = np.clip(np.round((s.index - grid[0]).days / 7).astype(int), 0, len(grid) - 1)
    out = pd.Series(np.nan, index=grid)
    out.iloc[pos] = s.to_numpy()
    return out


def onset_week_of_year(s):
    """Typical onset week of year (1..52) from the mean log(1+y) profile."""
    woy = np.minimum(s.index.isocalendar().week.to_numpy(), 52)
    prof = pd.Series(np.log1p(s.to_numpy())).groupby(woy).mean().reindex(range(1, 53))
    prof = prof.interpolate(limit_direction="both").to_numpy()
    sm = np.array([np.mean(np.take(prof, range(i - 2, i + 3), mode="wrap")) for i in range(52)])
    trough, peak = int(np.argmin(sm)), int(np.argmax(sm))
    half = sm[trough] + 0.5 * (sm[peak] - sm[trough])
    k = trough
    for step in range(52):
        k = (trough + step) % 52
        if sm[k] >= half:
            break
    return k + 1, trough + 1, peak + 1


def seasonality_r2(s):
    """R^2 of log(1+y) explained by week-of-year means."""
    v = np.log1p(s.dropna())
    woy = np.minimum(v.index.isocalendar().week.to_numpy(), 52)
    fitted = v.groupby(woy).transform("mean")
    ss_tot = np.sum((v - v.mean()) ** 2)
    return float(1 - np.sum((v - fitted) ** 2) / ss_tot) if ss_tot > 0 else np.nan


def seasons_for(s, onset_woy=None, fixed_date=None):
    """Season table for one series (fixed_date=(month, day) overrides onset_woy)."""
    y = s.to_numpy(float)
    dates = s.index
    lam = dc.rolling_lambda(y, T_WIN)
    rows = []
    for Y in range(dates.year.min(), dates.year.max() + 1):
        if fixed_date is not None:
            target = pd.Timestamp(Y, *fixed_date)
        else:
            target = pd.Timestamp.fromisocalendar(Y, int(onset_woy), 1) - pd.Timedelta(days=1)
        later = np.where(dates >= target)[0]
        if len(later) == 0:
            continue
        iD = later[0]
        i_end = iD - LEAD
        i_first = i_end - N_ASSESS + 1
        blk0 = i_first - T_WIN
        if blk0 < 0 or iD + SIZE_WEEKS > len(y):
            continue
        block = y[blk0:i_end + 1]
        outb = y[iD:iD + SIZE_WEEKS]
        if np.isnan(block).any() or np.isfinite(outb).sum() < 48:
            continue
        lam_a = lam[i_first:i_end + 1]
        if np.isnan(lam_a).any():
            # M3: with a complete block, lambda can be undefined only where a
            # 12-pair window holds no cases at all (0/0); anything else is a bug
            for j in np.where(np.isnan(lam_a))[0]:
                t = i_first + j
                if np.nansum(y[t - T_WIN:t] ** 2) != 0:
                    sys.exit("STOP M3: lambda undefined in a window that has cases")
            continue                                    # season not usable (too few cases)
        r1, kap = dc.decomposition(block)
        rows.append(dict(season=Y, onset=dates[iD].date(), lam_mean=float(lam_a.mean()),
                         m_c=dc.corrected_m(block), mean_I=float(block.mean()),
                         median_block=float(np.median(block)), r1=r1, kappa=kap,
                         size=float(np.nansum(outb) * SIZE_WEEKS / np.isfinite(outb).sum())))
    return pd.DataFrame(rows)


def load_all():
    """Return dict name -> (regular weekly series, source label)."""
    series = {}
    od = pd.read_csv(os.path.join(DER, "s1_opendengue_long_weekly_subset.csv"))
    for name, d in od.groupby("full_name"):
        series[name] = (regular_grid(pd.to_datetime(d["calendar_start_date"]),
                                     d["dengue_total"].to_numpy(float)), "OpenDengue")
    for city, fn in [("SAN JUAN (NOAA)", "combined_sanjuan_testing.csv"),
                     ("IQUITOS (NOAA)", "combined_iquitos_testing.csv")]:
        d = pd.read_csv(os.path.join(ROOT, "data", "raw", "noaa_dengue_challenge", fn))
        d.columns = [c.strip() for c in d.columns]
        dc_ = d.loc[:, [c for c in d.columns if c.startswith("week_start_date")][0]]
        dc_ = dc_.iloc[:, 0] if isinstance(dc_, pd.DataFrame) else dc_
        # NOAA files restart their week dates on 1 January each year, so a step of
        # 8-9 days appears at each new year although no week is missing (each row
        # is one week, Stage 1 audit).  Rows are therefore kept as consecutive
        # weeks with their own dates (no re-gridding), exactly as in P2.
        dts = pd.to_datetime(dc_, format="%m/%d/%Y")
        order = np.argsort(dts.to_numpy())
        series[city] = (pd.Series(d["total_cases"].to_numpy(float)[order],
                                  index=pd.DatetimeIndex(dts.to_numpy()[order])), "NOAA")
    return series


def run():
    series = load_all()
    srows, allseas = [], []
    for name, (s, src) in sorted(series.items()):
        onset, trough, peak = onset_week_of_year(s)
        tab = seasons_for(s, onset_woy=onset)
        r2 = seasonality_r2(s)
        med = float(np.median(tab["median_block"])) if len(tab) else np.nan
        usable = (len(tab) >= 10) and (r2 >= 0.20) and (med >= 1)
        row = dict(series=name, source=src, onset_week=onset, trough_week=trough,
                   peak_week=peak, seasonality_r2=r2, complete_seasons=len(tab),
                   median_count_in_blocks=med, usable=usable)
        for p in PREDICTORS:
            if len(tab) >= 4:
                ok = np.isfinite(tab[p]) & np.isfinite(tab["size"])
                n = int(ok.sum())
                if n >= 4 and tab.loc[ok, p].std() > 0:
                    row[f"r_{p}"] = stats.pearsonr(tab.loc[ok, p], tab.loc[ok, "size"])[0]
                    row[f"rs_{p}"] = stats.spearmanr(tab.loc[ok, p], tab.loc[ok, "size"])[0]
                    row[f"n_{p}"] = n
        srows.append(row)
        tab.insert(0, "series", name)
        allseas.append(tab)
    S = pd.DataFrame(srows)
    seas = pd.concat(allseas, ignore_index=True)
    pooled = []
    use = S[S.usable]
    for p in PREDICTORS:
        for kind in ["r", "rs"]:
            pr = dc.pooled_correlation(use[f"{kind}_{p}"], use[f"n_{p}"])
            pooled.append(dict(predictor=p, correlation=("pearson" if kind == "r" else "spearman"),
                               pooled=pr[0], lo95=pr[1], hi95=pr[2], tau2=pr[3], sites=pr[4]))
    return S, seas, pd.DataFrame(pooled)


dc.self_test()
print("M1 passed: estimator self-test")
# M2: generic pipeline, onset fixed at 1 September, must reproduce P2 exactly
sj = load_all()["SAN JUAN (NOAA)"][0]
gen = seasons_for(sj, fixed_date=(9, 1))
p2 = pd.read_csv(os.path.join(DER, "s2b_sanjuan_seasons.csv"))
cols = ["lam_mean", "m_c", "mean_I", "size"]
if len(gen) != len(p2) or not np.allclose(gen[cols].to_numpy(), p2[cols].to_numpy(), equal_nan=True):
    sys.exit("STOP M2: generic pipeline does not reproduce the P2 San Juan table")
print("M2 passed: generic pipeline reproduces P2 on San Juan")

S, seas, pooled = run()
S2, _, pooled2 = run()
if not (S.equals(S2) and pooled.equals(pooled2)):     # M4
    sys.exit("STOP M4: second run differs")
print("M3/M4 passed: no missing weeks in blocks; reproducible")
S.to_csv(os.path.join(DER, "s2b_multisite_series.csv"), index=False)
seas.to_csv(os.path.join(DER, "s2b_multisite_seasons.csv"), index=False)
pooled.to_csv(os.path.join(DER, "s2b_multisite_pooled.csv"), index=False)
n_use = int(S.usable.sum())
print(f"San Juan onset week from profile: {int(S.loc[S.series=='SAN JUAN (NOAA)','onset_week'].iloc[0])}"
      " (1 September is ISO week 35-36)")
print(f"P3: {n_use} usable series of {len(S)}  ->  {'PASS' if n_use >= 15 else 'FAIL'} (mark 15)")
print(S[["series", "complete_seasons", "seasonality_r2", "median_count_in_blocks", "usable"]].to_string(index=False))
print(pooled.to_string(index=False))
