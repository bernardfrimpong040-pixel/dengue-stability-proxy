"""
s1_make_tables.py  --  turn the Stage 1 audit files into LaTeX tables
=====================================================================

Why this script exists
----------------------
Rule 11 of the project: every number in a report must trace back to a data
file written by a script.  The Stage 1 report therefore does not contain any
typed-in data numbers: its data tables are \\input from the .tex files that
this script writes, and this script reads only the CSV files written by
s1_inspect_data.py (plus the PubMed count log).

Inputs : data/derived/s1_opendengue_long_weekly_summary.csv
         data/derived/s1_noaa_summary.csv
         data/derived/s1_pubmed_topic_counts.csv
Outputs: papers/tables/s1_opendengue_table.tex
         papers/tables/s1_noaa_table.tex
         papers/tables/s1_pubmed_table.tex
         papers/tables/s1_flunet_table.tex
         papers/tables/s1_numbers.tex   (\\newcommand macros for numbers
                                          quoted in the running text)

Checks (stop with a clear error):
  K1  input files exist and are not empty;
  K2  the OpenDengue summary has one row per series and no missing values in
      the columns we print;
  K3  macro values written to s1_numbers.tex are recomputed a second way and
      must agree (e.g. number of series by level must sum to the total);
  K4  all 27 influenza countries of Rypdal & Sugihara (2019) are in the
      FluNet summary.

Run from the project root:   python scripts/s1_make_tables.py
"""

import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
TAB = os.path.join(ROOT, "papers", "tables")
os.makedirs(TAB, exist_ok=True)


def fail(msg):
    sys.exit("STOP: " + msg)


def tex_escape(s):
    """Escape the few LaTeX special characters that occur in place names."""
    return (str(s).replace("&", r"\&").replace("%", r"\%")
            .replace("_", r"\_").replace("#", r"\#"))


# K1 ---------------------------------------------------------------------
files = {k: os.path.join(DER, v) for k, v in {
    "od": "s1_opendengue_long_weekly_summary.csv",
    "noaa": "s1_noaa_summary.csv",
    "pm": "s1_pubmed_topic_counts.csv"}.items()}
for k, f in files.items():
    if not os.path.isfile(f) or os.path.getsize(f) == 0:
        fail(f"missing or empty input {f}; run s1_inspect_data.py first")
od = pd.read_csv(files["od"])
noaa = pd.read_csv(files["noaa"])
pm = pd.read_csv(files["pm"])

# K2 ---------------------------------------------------------------------
cols = ["series", "start", "end", "years", "weeks", "missing_weeks",
        "max_gap_days", "zero_frac", "median_weekly", "max_weekly",
        "case_def", "imputed_rows", "zerofilled_rows"]
if od["series"].duplicated().any():
    fail("duplicate series names in OpenDengue summary")
if od[cols].isna().any().any():
    fail("missing values in printed columns of OpenDengue summary")

# ---- OpenDengue long table ------------------------------------------------
short_def = {"Total": "T", "Confirmed": "C", "Probable and confirmed": "P+C"}
lines = [r"\begin{longtable}{@{}p{5.6cm} l r r r r r r l@{}}",
         r"\caption{OpenDengue V1.4 weekly series that are at least 12 years long and at least 90\,\% complete "
         r"(file \texttt{data/derived/s1\_opendengue\_long\_weekly\_summary.csv}). "
         r"Miss = weeks absent from the record; Gap = longest step between records (days); "
         r"Zero = share of weeks with 0 cases; Med/Max = median/maximum weekly count; "
         r"Def = case definition (T total, C confirmed, P+C probable and confirmed); "
         r"Imp = rows imputed or zero-filled by the OpenDengue team.}"
         r"\label{tab:od}\\",
         r"\toprule",
         r"Series & Span & Years & Miss & Gap & Zero & Med & Max & Def/Imp\\",
         r"\midrule\endfirsthead",
         r"\toprule Series & Span & Years & Miss & Gap & Zero & Med & Max & Def/Imp\\ \midrule\endhead",
         r"\bottomrule\endlastfoot"]
for _, r in od.iterrows():
    span = f"{str(r['start'])[:4]}--{str(r['end'])[:4]}"
    imp = int(r["imputed_rows"]) + int(r["zerofilled_rows"])
    lines.append(
        f"{tex_escape(r['series'].title())} & {span} & {r['years']:.1f} & {int(r['missing_weeks'])} & "
        f"{int(r['max_gap_days'])} & {r['zero_frac']:.2f} & {r['median_weekly']:g} & "
        f"{r['max_weekly']:g} & {short_def.get(r['case_def'], r['case_def'])}/{imp}\\\\")
lines.append(r"\end{longtable}")
open(os.path.join(TAB, "s1_opendengue_table.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

# ---- NOAA table -------------------------------------------------------------
lines = [r"\begin{tabular}{@{}l l r r r r r r@{}}", r"\toprule",
         r"Series & Span & Weeks & Seasons & Zero & Med & Max & Serotyped share\\", r"\midrule"]
for _, r in noaa.iterrows():
    lines.append(f"{tex_escape(r['series'])} & {r['start']} to {r['end']} & {int(r['weeks'])} & "
                 f"{int(r['seasons'])} & {r['zero_frac']:.3f} & {r['median_weekly']:g} & "
                 f"{r['max_weekly']:g} & {r['serotyped_share']:.2f}\\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s1_noaa_table.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

# ---- PubMed table -----------------------------------------------------------
lines = [r"\begin{tabular}{@{}p{6.2cm} r@{}}", r"\toprule",
         r"Topic (2024--2026, five journals) & PubMed hits\\", r"\midrule"]
for _, r in pm.iterrows():
    mark = r"$^\dagger$" if isinstance(r["note"], str) and "UNRELIABLE" in r["note"] else ""
    lines.append(f"{tex_escape(r['topic'])}{mark} & {int(r['pubmed_hits_2024_2026'])}\\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s1_pubmed_table.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

# ---- FluNet: the 27 Rypdal-Sugihara countries -------------------------------
flu_f = os.path.join(DER, "s1_flunet_country_summary.csv")
flu_m = os.path.join(DER, "s1_flunet_meta.csv")
for f in (flu_f, flu_m):
    if not os.path.isfile(f):
        fail(f"missing {f}; run s1_inspect_data.py first")
flu = pd.read_csv(flu_f)
fmeta = pd.read_csv(flu_m).iloc[0]
rs = flu[flu["in_rypdal_sugihara_2019"]].sort_values("years_with_40wk", ascending=False)
if len(rs) != 27:                                   # K4: all 27 countries present
    fail(f"expected 27 Rypdal-Sugihara countries in FluNet summary, found {len(rs)}")
lines = [r"\begin{longtable}{@{}l r r r r r@{}}",
         r"\caption{The 27 countries of \citet{Rypdal2019} (their Fig.~4) in our FluNet export "
         r"(file \texttt{data/derived/s1\_flunet\_country\_summary.csv}). Years = calendar years with "
         r"at least 40 reported weeks (all years / before 2020); Zero = share of reported weeks with no "
         r"positive specimen; Med = median weekly positives; Test ratio = median weekly specimens "
         r"tested in 2023--25 divided by 2010--12 (-- where not computable). The UK appears in FluNet "
         r"by nation; England is shown.}\label{tab:flu}\\",
         r"\toprule Country & First week & Years & Before 2020 & Zero & Med\,/\,Test ratio\\ \midrule\endfirsthead",
         r"\toprule Country & First week & Years & Before 2020 & Zero & Med\,/\,Test ratio\\ \midrule\endhead",
         r"\bottomrule\endlastfoot"]
for _, r in rs.iterrows():
    tr = "--" if pd.isna(r["testing_ratio_2324_vs_1012"]) else f"{r['testing_ratio_2324_vs_1012']:g}"
    lines.append(f"{tex_escape(r['country'])} & {r['first']} & {int(r['years_with_40wk'])} & "
                 f"{int(r['years_with_40wk_before_2020'])} & {r['zero_frac']:.2f} & "
                 f"{r['median_weekly_pos']:g}\\,/\\,{tr}\\\\")
lines.append(r"\end{longtable}")
open(os.path.join(TAB, "s1_flunet_table.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

# ---- numbers quoted in the text, as macros ---------------------------------
n_total = len(od)
by_level = od["level"].value_counts()
n_a0, n_a1, n_a2 = (int(by_level.get(k, 0)) for k in ("Admin0", "Admin1", "Admin2"))
# K3: two routes to the same totals
if n_a0 + n_a1 + n_a2 != n_total:
    fail("series counts by level do not sum to the total")
n_col = int(od["series"].str.startswith("COLOMBIA").sum())
n_nic = int(od["series"].str.startswith("NICARAGUA").sum())
if n_col + n_nic > n_total:
    fail("country counts exceed total")
yrs_min, yrs_med, yrs_max = od["years"].min(), od["years"].median(), od["years"].max()
seasons_total = int(noaa["seasons"].sum())
macros = {
    "NODseries": n_total, "NODadminZero": n_a0, "NODadminOne": n_a1, "NODadminTwo": n_a2,
    "NODcolombia": n_col, "NODnicaragua": n_nic,
    "ODyearsMin": f"{yrs_min:.1f}", "ODyearsMed": f"{yrs_med:.1f}", "ODyearsMax": f"{yrs_max:.1f}",
    "NODimputedSeries": int(((od["imputed_rows"] + od["zerofilled_rows"]) > 0).sum()),
    "SJweeks": int(noaa.loc[noaa.series.str.startswith("San Juan"), "weeks"].iloc[0]),
    "SJseasons": int(noaa.loc[noaa.series.str.startswith("San Juan"), "seasons"].iloc[0]),
    "IQweeks": int(noaa.loc[noaa.series.str.startswith("Iquitos"), "weeks"].iloc[0]),
    "IQseasons": int(noaa.loc[noaa.series.str.startswith("Iquitos"), "seasons"].iloc[0]),
    "SJserotyped": f"{noaa.loc[noaa.series.str.startswith('San Juan'), 'serotyped_share'].iloc[0]:.2f}",
    "PMall": int(pm.loc[pm.topic.str.startswith("all"), "pubmed_hits_2024_2026"].iloc[0]),
    "PMcovid": int(pm.loc[pm.topic.str.startswith("COVID"), "pubmed_hits_2024_2026"].iloc[0]),
    "NOAAseasons": seasons_total,
    "SJmax": int(noaa.loc[noaa.series.str.startswith("San Juan"), "max_weekly"].iloc[0]),
    "NFLUcountries": int(fmeta["n_countries"]),
    "NFLUdup": int(fmeta["exact_duplicate_rows_removed"]),
    "FLUfirst": str(fmeta["first_week"]), "FLUlast": str(fmeta["last_week"]),
    "NFLUten": int((flu["years_with_40wk"] >= 10).sum()),
    "NFLUfifteen": int((flu["years_with_40wk"] >= 15).sum()),
    "NFLUtenPre": int((flu["years_with_40wk_before_2020"] >= 10).sum()),
    "NRSflu": int((rs["years_with_40wk"] >= 10).sum()),
    "NRSfluShort": int((rs["years_with_40wk"] < 10).sum()),
    "FLUtestMedian": f"{flu['testing_ratio_2324_vs_1012'].median():.1f}",
    "NFLUtestRatio": int(flu["testing_ratio_2324_vs_1012"].notna().sum()),
}
# K3 (continued): the long/short split of the 27 countries must add up
if macros["NRSflu"] + macros["NRSfluShort"] != 27:
    fail("Rypdal-Sugihara country split does not sum to 27")
with open(os.path.join(TAB, "s1_numbers.tex"), "w", encoding="utf-8") as f:
    f.write("% written by scripts/s1_make_tables.py -- do not edit by hand\n")
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print("macros:", macros)
print("ALL CHECKS PASSED (tables written to papers/tables/)")
