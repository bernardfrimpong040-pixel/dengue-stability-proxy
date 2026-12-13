"""
ds_seasons.py  --  season construction shared by the multi-site analyses
=======================================================================
The functions below are copied unchanged from s2b_pilot_multisite.py (the dengue
pilot), with one addition: seasons_for() takes an optional 'exclude' period so
that seasons touching the COVID-19 years can be dropped for influenza.
s3_flu_usability.py checks that this copy reproduces the pilot's San Juan table.
"""
import sys
import numpy as np
import pandas as pd
import ds_core as dc

T_WIN, N_ASSESS, LEAD, SIZE_WEEKS = 12, 16, 16, 52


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


def seasons_for(s, onset_woy=None, fixed_date=None, exclude=None):
    """Season table for one series (fixed_date=(month, day) overrides onset_woy).

    exclude = (first_date, last_date): drop any season whose assessment block or
    outbreak window touches this period (used for the COVID-19 years in FluNet).
    """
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
        if exclude is not None:
            lo, hi = pd.Timestamp(exclude[0]), pd.Timestamp(exclude[1])
            if dates[blk0] <= hi and dates[min(iD + SIZE_WEEKS - 1, len(y) - 1)] >= lo:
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


