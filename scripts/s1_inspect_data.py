"""
s1_inspect_data.py  --  Stage 1 data audit (no modelling, no simulation)
=======================================================================

What this script does
---------------------
Gate (b) of the project rules says a data set only counts once the actual file
is in our data/ folder and we have opened it and reported its source, licence,
time span, resolution, gaps and size.  This script does exactly that, and
nothing more, for the two candidate data sources:

  1. OpenDengue V1.4 (Clarke et al. 2024, Sci Data; CC BY-SA per the paper),
     temporal extract, read straight from the release zip.
     -> finds every WEEKLY series that is long (>= 12 years) and nearly complete
        (>= 90 % of expected weeks present), and audits each one:
        span, weeks, missing weeks, duplicates, longest gap, share of zero weeks,
        median / maximum weekly count, total cases, case definition, and how many
        records the OpenDengue team imputed or zero-filled.
  2. NOAA Dengue Forecasting Project data for San Juan (Puerto Rico) and
     Iquitos (Peru), as redistributed in the vbdcast repository
     (Johnson et al. 2018, Ann. Appl. Stat.).  These are the series used by
     Rypdal & Sugihara (2019) and Nova et al. (2021).
     -> span, weeks, gaps, zero share, serotype totals.

Outputs (all written by this script; every number in the Stage 1 report
comes from these files):
  data/derived/s1_opendengue_long_weekly_summary.csv
  data/derived/s1_opendengue_long_weekly_subset.csv
  data/derived/s1_noaa_summary.csv
  data/derived/s1_flunet_country_summary.csv
  data/derived/s1_checks_log.txt

  3. WHO FluNet export (VIW_FNT.csv, sent by Bernard 2026-12-12): weekly
     laboratory-confirmed influenza counts by country, 1995-2026.
     -> one weekly series per country; years with >= 40 reported weeks,
        zero share, testing-volume growth, and whether the country was one of
        the 27 analysed by Rypdal & Sugihara (2019).

Built-in checks (the script stops with a clear message if any fails)
  C1  input files exist and their SHA-256 match the values recorded when we
      downloaded them (so we know we are reading the same bytes);
  C2  the temporal extract has the expected number of rows and columns;
  C3  no duplicated (series, week) pairs in the audited series;
  C4  weekly counts are non-negative where present;
  C5  the summary is reproduced exactly on a second independent pass
      (same input -> same output; there is no randomness here, so the two
      passes must agree byte for byte);
  C6  an independent count: the number of weeks per series computed by a
      different route (date arithmetic) agrees with the row count;
  C7  the FluNet table has the expected number of rows;
  C8  after removing exact duplicate rows, no country-week-site type appears twice;
  C9  all 27 influenza countries of Rypdal & Sugihara (2019) are found in FluNet.

Run from the project root:   python scripts/s1_inspect_data.py
"""

import hashlib
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths (relative to the project root, so the script works on Windows too)
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_OD = os.path.join(ROOT, "data", "raw", "opendengue_v1_4")
RAW_NOAA = os.path.join(ROOT, "data", "raw", "noaa_dengue_challenge")
OUT = os.path.join(ROOT, "data", "derived")
os.makedirs(OUT, exist_ok=True)

# SHA-256 of the files as downloaded on 2026-12-12 (check C1)
EXPECTED_SHA = {
    os.path.join(RAW_OD, "Temporal_extract_V1_4.zip"):
        "4849a7e7256a5d021dc38e89b60cc2a2e4af02786bbf8f0e7045dd831feca32f",
    os.path.join(RAW_OD, "National_extract_V1_4.zip"):
        "adf714230b682c41e20b68bf431072cf27c6db0cbf0480ff522759c80d672ff8",
    os.path.join(RAW_NOAA, "combined_sanjuan_testing.csv"):
        "183d6e0b30c6c517580c89cd9d48e1fc2ee4ce59e91313b4be223e199dd29f3a",
    os.path.join(RAW_NOAA, "combined_iquitos_testing.csv"):
        "4fcbccc06eb8d2849e7f8a0222690e63e40807712ae34329e31c51f4b73c7615",
}
# WHO FluNet export sent by Bernard on 2026-12-12 (Direction F)
RAW_FLU = os.path.join(ROOT, "data", "raw", "flunet")
EXPECTED_SHA[os.path.join(RAW_FLU, "VIW_FNT.csv")] = \
    "de997ee822b1135b35af7d10f0f37a6bb7e23391271b81198fa2076190456e92"
EXPECTED_ROWS_FLUNET = 195_392        # data rows in VIW_FNT.csv
# the 27 countries analysed by Rypdal & Sugihara (2019, Fig. 4), as FluNet names them
RS2019_FLU = ["Germany", "Portugal", "Greece", "Finland",
              # FluNet reports the UK by nation only; England stands in for it here
              "United Kingdom, England", "Croatia",
              "Chile", "Japan", "Romania", "China", "Argentina", "Spain", "Canada",
              "Belgium", "Australia", "Norway", "Italy", "Sweden", "Switzerland",
              "France", "Latvia", "New Zealand", "Denmark", "Israel", "Slovenia",
              "South Africa", "Czechia"]
EXPECTED_ROWS_TEMPORAL = 2_941_773   # rows in Temporal_extract_V1_4.csv
MIN_YEARS, MIN_COVERAGE = 12.0, 0.90  # what we call a "long, nearly complete" series

LOG = []


def log(msg):
    """Print a message and keep it for the checks log file."""
    print(msg)
    LOG.append(msg)


def fail(msg):
    """Stop the script with a clear error (used by every check)."""
    log("CHECK FAILED: " + msg)
    with open(os.path.join(OUT, "s1_checks_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    sys.exit("STOP: " + msg)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# C1: files present and unchanged
# ---------------------------------------------------------------------------
for path, sha in EXPECTED_SHA.items():
    if not os.path.isfile(path):
        fail(f"missing input file {path}")
    got = sha256(path)
    if got != sha:
        fail(f"{os.path.basename(path)} has SHA-256 {got}, expected {sha}")
log("C1 passed: all input files present with the recorded SHA-256.")

# ---------------------------------------------------------------------------
# 1. OpenDengue temporal extract
# ---------------------------------------------------------------------------
COLS = ["full_name", "calendar_start_date", "dengue_total",
        "case_definition_standardised", "S_res", "T_res", "UUID"]
with zipfile.ZipFile(os.path.join(RAW_OD, "Temporal_extract_V1_4.zip")) as z:
    name = [n for n in z.namelist() if n.endswith(".csv")][0]
    with z.open(name) as fh:
        od = pd.read_csv(io.TextIOWrapper(fh, encoding="utf-8"),
                         usecols=COLS, low_memory=False)

# C2: size of the table
if len(od) != EXPECTED_ROWS_TEMPORAL:
    fail(f"temporal extract has {len(od)} rows, expected {EXPECTED_ROWS_TEMPORAL}")
log(f"C2 passed: temporal extract has {len(od):,} rows.")
log("Temporal resolution counts: " + od["T_res"].value_counts().to_dict().__repr__())


def audit_opendengue(od):
    """Return (summary table, subset of rows) for the long weekly series."""
    w = od[od["T_res"] == "Week"].copy()
    w["start"] = pd.to_datetime(w["calendar_start_date"])
    # first pass: span and coverage of every weekly series
    g = w.groupby(["S_res", "full_name"]).agg(
        n=("dengue_total", "size"), first=("start", "min"), last=("start", "max"))
    g["years"] = (g["last"] - g["first"]).dt.days / 365.25
    g["coverage"] = g["n"] / (g["years"] * 52.18 + 1)
    keep = g[(g["years"] >= MIN_YEARS) & (g["coverage"] >= MIN_COVERAGE)]
    names = set(keep.index.get_level_values(1))
    sub = w[w["full_name"].isin(names)].sort_values(["full_name", "start"])

    rows = []
    for (s, nm), d in sub.groupby(["S_res", "full_name"]):
        n_dup = int(d.duplicated("start").sum())
        d = d.drop_duplicates("start")
        expected = pd.date_range(d["start"].min(), d["start"].max(), freq="7D")
        missing = len(expected.difference(d["start"]))
        x = d["dengue_total"].to_numpy(dtype=float)
        rows.append(dict(
            level=s, series=nm,
            start=d["start"].min().date(), end=d["start"].max().date(),
            years=round((d["start"].max() - d["start"].min()).days / 365.25, 2),
            weeks=len(d), expected_weeks=len(expected), missing_weeks=missing,
            dup_rows=n_dup,
            max_gap_days=int(d["start"].diff().dt.days.max()),
            na_counts=int(np.isnan(x).sum()),
            zero_frac=round(float(np.nanmean(x == 0)), 3),
            median_weekly=float(np.nanmedian(x)), max_weekly=float(np.nanmax(x)),
            total_cases=float(np.nansum(x)),
            case_def=";".join(sorted(d["case_definition_standardised"].dropna().unique())),
            imputed_rows=int(d["UUID"].str.contains("Imputed", na=False).sum()),
            zerofilled_rows=int(d["UUID"].str.contains("Zero filling", na=False).sum()),
            source_types=";".join(sorted(d["UUID"].str.split("-").str[0].dropna().unique())),
            n_source_files=int(d["UUID"].nunique()),
        ))
    summ = pd.DataFrame(rows).sort_values(["level", "series"]).reset_index(drop=True)
    return summ, sub.drop(columns=["start"])


summ, sub = audit_opendengue(od)

# C3: no duplicated weeks
if summ["dup_rows"].sum() != 0:
    fail("duplicated (series, week) rows found: " +
         summ.loc[summ.dup_rows > 0, "series"].tolist().__repr__())
log("C3 passed: no duplicated (series, week) rows.")

# C4: non-negative counts
if (sub["dengue_total"].dropna() < 0).any():
    fail("negative weekly counts found")
log("C4 passed: all weekly counts are non-negative.")

# C5: a second independent pass must give an identical table
summ2, _ = audit_opendengue(od)
if not summ.equals(summ2):
    fail("second pass gave a different summary table")
log("C5 passed: the audit is reproduced exactly on a second pass.")

# C6: independent route to the number of weeks
chk = (pd.to_datetime(summ["end"]) - pd.to_datetime(summ["start"])).dt.days // 7 + 1
if not (chk == summ["expected_weeks"]).all() or \
        not ((summ["expected_weeks"] - summ["missing_weeks"]) == summ["weeks"]).all():
    fail("week counts disagree between row count and date arithmetic")
log("C6 passed: week counts agree between row count and date arithmetic.")

summ.to_csv(os.path.join(OUT, "s1_opendengue_long_weekly_summary.csv"), index=False)
sub.to_csv(os.path.join(OUT, "s1_opendengue_long_weekly_subset.csv"), index=False)
log(f"OpenDengue: {len(summ)} long weekly series "
    f"(>= {MIN_YEARS:g} y, >= {MIN_COVERAGE:.0%} complete); "
    + summ["level"].value_counts().to_dict().__repr__())

# ---------------------------------------------------------------------------
# 2. NOAA San Juan and Iquitos series (vbdcast copy)
# ---------------------------------------------------------------------------
noaa_rows = []
for city, fn in [("San Juan, Puerto Rico", "combined_sanjuan_testing.csv"),
                 ("Iquitos, Peru", "combined_iquitos_testing.csv")]:
    d = pd.read_csv(os.path.join(RAW_NOAA, fn))
    d.columns = [c.strip() for c in d.columns]
    date_col = d.loc[:, [c for c in d.columns if c.startswith("week_start_date")][0]]
    if isinstance(date_col, pd.DataFrame):
        date_col = date_col.iloc[:, 0]
    dt = pd.to_datetime(date_col, format="%m/%d/%Y")
    steps = dt.diff().dt.days.dropna()
    y = d["total_cases"].to_numpy(dtype=float)
    if (y < 0).any():
        fail(f"{city}: negative counts")
    sero = d[["denv1_cases", "denv2_cases", "denv3_cases", "denv4_cases"]].sum()
    noaa_rows.append(dict(
        series=city, start=dt.min().date(), end=dt.max().date(),
        weeks=len(d), seasons=d["season"].nunique(),
        steps_not_7_days=int((steps != 7).sum()),
        step_values_not_7=";".join(str(int(v)) for v in sorted(steps[steps != 7].unique())),
        zero_frac=round(float((y == 0).mean()), 3),
        median_weekly=float(np.median(y)), max_weekly=float(y.max()),
        total_cases=float(y.sum()),
        denv1=int(sero.iloc[0]), denv2=int(sero.iloc[1]),
        denv3=int(sero.iloc[2]), denv4=int(sero.iloc[3]),
        serotyped_share=round(float(sero.sum() / y.sum()), 3),
    ))
noaa = pd.DataFrame(noaa_rows)
noaa.to_csv(os.path.join(OUT, "s1_noaa_summary.csv"), index=False)
log("NOAA series audited: " + noaa[["series", "start", "end", "weeks"]].to_string(index=False))

# ---------------------------------------------------------------------------
# 3. WHO FluNet export (influenza, Direction F)
# ---------------------------------------------------------------------------
# FluNet gives, per country and ISO week, laboratory counts of influenza-positive
# specimens (INF_ALL) and specimens processed (SPEC_PROCESSED_NB), separately for
# each surveillance-site type (ORIGIN_SOURCE: SENTINEL / NONSENTINEL / NOTDEFINED).
# To get one weekly series per country we
#   (i) drop rows that are exact copies of another row (these exist), then
#   (ii) add the site types together for each country-week.
flu = pd.read_csv(os.path.join(RAW_FLU, "VIW_FNT.csv"), low_memory=False)
if len(flu) != EXPECTED_ROWS_FLUNET:      # C7: size of the FluNet table
    fail(f"FluNet export has {len(flu)} rows, expected {EXPECTED_ROWS_FLUNET}")
n_exact_dup = int(flu.duplicated().sum())
flu = flu.drop_duplicates()
key = ["COUNTRY_CODE", "ISOYW", "ORIGIN_SOURCE"]
if flu.duplicated(key).any():              # C8: after removing exact copies,
    fail("FluNet has conflicting rows for the same country-week-site type")  # none may remain
log(f"C7/C8 passed: FluNet has {EXPECTED_ROWS_FLUNET:,} rows; "
    f"{n_exact_dup} exact duplicate rows removed; no conflicting rows remain.")
flu["date"] = pd.to_datetime(flu["ISO_WEEKSTARTDATE"])
wk = (flu.groupby(["COUNTRY_CODE", "COUNTRY_AREA_TERRITORY", "date"])
         .agg(inf=("INF_ALL", lambda s: s.sum(min_count=1)),
              proc=("SPEC_PROCESSED_NB", lambda s: s.sum(min_count=1)),
              hemisphere=("HEMISPHERE", "first"), season=("FLUSEASON", "first"))
         .reset_index())
flu_rows = []
for (cc, name), d in wk.groupby(["COUNTRY_CODE", "COUNTRY_AREA_TERRITORY"]):
    d = d.dropna(subset=["inf"]).sort_values("date")
    if len(d) == 0:
        continue
    per_year = d.groupby(d["date"].dt.isocalendar().year).size()
    good = per_year[per_year >= 40]          # a "reported year" has >= 40 weeks
    pre = d[d["date"] < "2020-01-01"]
    flu_rows.append(dict(
        code=cc, country=name, hemisphere=d["hemisphere"].iloc[0],
        reporting_season=d["season"].mode().iloc[0],
        first=d["date"].min().date(), last=d["date"].max().date(),
        weeks_reported=len(d), years_with_40wk=len(good),
        years_with_40wk_before_2020=int((good.index < 2020).sum()),
        zero_frac=round(float((d["inf"] == 0).mean()), 3),
        median_weekly_pos=float(d["inf"].median()), total_pos=float(d["inf"].sum()),
        tested_missing_frac=round(float(d["proc"].isna().mean()), 3),
        # testing volume growth: median weekly specimens 2023-25 / 2010-12
        testing_ratio_2324_vs_1012=round(float(
            d.loc[d["date"].dt.year.isin([2023, 2024, 2025]), "proc"].median() /
            d.loc[d["date"].dt.year.isin([2010, 2011, 2012]), "proc"].median()), 2)
        if d.loc[d["date"].dt.year.isin([2010, 2011, 2012]), "proc"].median() > 0 else np.nan,
        in_rypdal_sugihara_2019=name in RS2019_FLU,
    ))
flu_sum = pd.DataFrame(flu_rows).sort_values("years_with_40wk", ascending=False).reset_index(drop=True)
missing_rs = sorted(set(RS2019_FLU) - set(flu_sum["country"]))
if missing_rs:                              # C9: every R&S country must be found by name
    fail("these Rypdal-Sugihara countries are not found in FluNet: " + repr(missing_rs))
log("C9 passed: all 27 countries of Rypdal & Sugihara (2019) are present in FluNet.")
flu_sum.to_csv(os.path.join(OUT, "s1_flunet_country_summary.csv"), index=False)
pd.DataFrame([dict(rows=EXPECTED_ROWS_FLUNET, exact_duplicate_rows_removed=n_exact_dup,
                   first_week=flu["date"].min().date(), last_week=flu["date"].max().date(),
                   n_countries=len(flu_sum))]).to_csv(
    os.path.join(OUT, "s1_flunet_meta.csv"), index=False)
log(f"FluNet: {len(flu_sum)} countries; {int((flu_sum.years_with_40wk >= 10).sum())} with >= 10 "
    f"reported years, {int((flu_sum.years_with_40wk >= 15).sum())} with >= 15; span "
    f"{flu['date'].min().date()} to {flu['date'].max().date()}.")

with open(os.path.join(OUT, "s1_checks_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG) + "\nALL CHECKS PASSED\n")
print("ALL CHECKS PASSED")
