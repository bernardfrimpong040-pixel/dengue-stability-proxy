"""
flunet_io.py  --  validated weekly positives and specimens from the FluNet export
================================================================================
Why this module exists (independent referee, second round)
  FluNet reports each country-week separately by surveillance source (SENTINEL,
  NONSENTINEL, NOTDEFINED).  Some sources report influenza positives but no specimens
  processed (missing or 0).  Summing specimens over sources then counts fewer specimens than
  positives, which is impossible.  This affected the Netherlands from 2021 and England in
  several years, and through them every analysis that used specimens.

Rule (applied wherever specimens are used)
  Within a country-week, a source row is VALID for specimens if its specimens processed are
  reported and are at least its positives (a row with no positives and reported specimens is
  valid too).  The week's specimen count is the sum over sources only if every source that
  reports positives is valid; otherwise the week's specimen count is missing.  Positives
  (INF_ALL) are summed over all sources as before, so case counts are unchanged.

weekly(f) returns one row per country-week with columns inf (positives, summed) and proc
(specimens, by the rule).  check(w) stops if any week has proc < inf.
"""
import sys
import numpy as np
import pandas as pd


def weekly(f):
    f = f.copy()
    if "date" not in f:
        f["date"] = pd.to_datetime(f["ISO_WEEKSTARTDATE"])
    inf = f["INF_ALL"]
    proc = f["SPEC_PROCESSED_NB"]
    row_has_pos = inf.fillna(0) > 0
    row_valid = proc.notna() & (proc >= inf.fillna(0))
    # a row with no positives is never what makes a week invalid
    f["_bad"] = (row_has_pos & ~row_valid).astype(int)
    g = f.groupby(["COUNTRY_AREA_TERRITORY", "date"])
    out = g.agg(inf=("INF_ALL", lambda s: s.sum(min_count=1)),
                proc=("SPEC_PROCESSED_NB", lambda s: s.sum(min_count=1)),
                bad=("_bad", "sum")).reset_index()
    out.loc[out.bad > 0, "proc"] = np.nan
    out.loc[(out.proc.notna()) & (out.inf.notna()) & (out.proc < out.inf), "proc"] = np.nan
    return out.drop(columns="bad")


def check(w):
    ok = w.dropna(subset=["inf", "proc"])
    if (ok.proc < ok.inf).any():
        sys.exit("STOP: a week has fewer specimens than positives after validation")
    return int(w.proc.isna().sum())
