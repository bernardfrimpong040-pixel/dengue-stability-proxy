"""
s8_make_tables.py  --  tables and number macros for the Stage 10 analyses
=======================================================================
Reads s8_sim_fullseason.csv, s8_subtype.csv, s8_equivalence.csv, s8_mc.csv,
s8_zero_windows.csv, s8_small_counts.csv, s9_backtest_summary.csv,
s9_backtest_percountry.csv, s9_frozen_predictions_*.csv, s9_frozen_hash_log.csv (and s7_pooled.csv for the data
columns of the fingerprint table), and writes
  papers/tables/s8_fingerprint_table.tex  manuscript Table 2: coupled model vs data
  papers/tables/s8_fullseason_table.tex   ESM: every full-season simulation value
  papers/tables/s8_checks_table.tex       ESM: subtype, equivalence, m_c
  papers/tables/s8_small_table.tex        ESM: small-count bias
  papers/tables/s8_backtest_table.tex     ESM: out-of-sample forecasts
  papers/tables/s8_numbers.tex            macros (prefix Y)
Checks: N1 macro names letters only and values finite; N2 the fingerprint table's data
column equals s7_pooled.csv.
Run from the project root:  python scripts/s8_make_tables.py
"""
import os
import re
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER, TAB = os.path.join(ROOT, "data", "derived"), os.path.join(ROOT, "papers", "tables")
R = pd.read_csv(os.path.join(DER, "s8_sim_fullseason.csv"))
P = pd.read_csv(os.path.join(DER, "s7_pooled.csv"))
SUB = pd.read_csv(os.path.join(DER, "s8_subtype.csv"))
EQ = pd.read_csv(os.path.join(DER, "s8_equivalence.csv"))
MC = pd.read_csv(os.path.join(DER, "s8_mc.csv"))
ZW = pd.read_csv(os.path.join(DER, "s8_zero_windows.csv"))
SC = pd.read_csv(os.path.join(DER, "s8_small_counts.csv"))
BT = pd.read_csv(os.path.join(DER, "s9_backtest_summary.csv"))
BTc = pd.read_csv(os.path.join(DER, "s9_backtest_percountry.csv"))
LB = pd.read_csv(os.path.join(DER, "s8_lagbias.csv"))
GSE = pd.read_csv(os.path.join(DER, "s8_ghat_se.csv"))
PW = pd.read_csv(os.path.join(DER, "s9_power.csv"))
import glob
FR = pd.concat([pd.read_csv(x) for x in sorted(glob.glob(os.path.join(DER, "s9_frozen_predictions_*.csv")))], ignore_index=True)
HLOG = pd.read_csv(os.path.join(DER, "s9_frozen_hash_log.csv"))
PRIM = pd.read_csv(os.path.join(DER, "s10_primary.csv"))
MIX = pd.read_csv(os.path.join(DER, "s10_mixed.csv"))
AUD = pd.read_csv(os.path.join(DER, "s10_specimen_audit.csv")).iloc[0]
HASH, SHASH = HLOG.sha256_file.iloc[-1], HLOG.sha256_script.iloc[-1]


def f2(x):
    s = f"{x:.2f}"
    s = "0.00" if s == "-0.00" else s
    return s.replace("-", r"\ensuremath{-}")


def f3(x):
    s = f"{x:.3f}"
    s = "0.000" if s == "-0.000" else s
    return s.replace("-", r"\ensuremath{-}")


def sim(scen, proto, q):
    q = {"lam_size": "lam_size|none", "I_size": "I_size|none", "G_size": "G_size|none",
         "prev_size": "prev_size|none"}.get(q, q)
    return R[(R.scenario == scen) & (R.protocol == proto) & (R.quantity == q)].iloc[0]


def dat(proto, sample, adj, pred):
    return P[(P.protocol == proto) & (P.group == "all") & (P["sample"] == sample) & (P.adjust == adj)
             & (P.outcome == "size") & (P.predictor == pred)].iloc[0]


mac = {}
SC_ = {"base": "Base", "steady": "Steady", "lowcount": "Low", "testing": "Test", "strain": "Strain",
       "endotest": "Endo", "nocoupling": "Null", "nocoupling_endotest": "NullEndo",
       "endotest_strong": "EndoStr", "nocoupling_endotest_strong": "NullEndoStr"}
PR_ = {"main": "Main", "RS": "RS"}
ADJ_ = {"none": "", "year": "Yr", "B": "B", "B_year": "BY", "rho": "Rho"}
PRED_ = {"lam": "Lam", "I": "I", "G": "G", "prev": "Prev", "size": "Size"}


def qname(q):
    if "|" in q:
        pred, adj = q.split("|")
        return PRED_[pred.split("_")[0]] + "Size" + ADJ_[adj]
    a, b = q.split("_")
    return PRED_[a] + b


for _, x in R.iterrows():
    b = f"Y{SC_[x.scenario]}{PR_[x.protocol]}{qname(x.quantity)}"
    mac[b], mac[b + "Lo"], mac[b + "Hi"] = f2(x["mean"]), f2(x.p05), f2(x.p95)
for sc_, g in R.groupby("scenario"):
    for pr_, gg in g.groupby("protocol"):
        mac[f"Y{SC_[sc_]}{PR_[pr_]}MedCount"] = f"{gg.median_assess_count.iloc[0]:.0f}"
for _, x in SUB.iterrows():
    b = f"YSub{PR_[x.protocol]}{ {'size': 'Tot', 'sizeA': 'A', 'sizeB': 'B'}[x.outcome] }{ {'none': '', 'comp': 'Comp'}[x.adjust] }{ {'lam_mean': 'Lam', 'mean_I': 'I'}[x.predictor] }"
    b = b.replace(" ", "")
    mac[b], mac[b + "Lo"], mac[b + "Hi"] = f2(x.r), f2(x.lo), f2(x.hi)
for _, x in EQ.iterrows():
    b = f"YEq{PR_[x.protocol]}"
    mac[b + "Lo"], mac[b + "Hi"] = f2(x.lo90), f2(x.hi90)
    mac[b + "Ch"], mac[b + "ChLo"], mac[b + "ChHi"] = f2(x.change), f2(x.change_lo), f2(x.change_hi)
    mac[b + "Verdict"] = "equivalent to no association" if x.equivalent_0p2 else "not equivalent to no association"
for _, x in MC.iterrows():
    b = f"YMc{ {'main': 'Mn', 'holdout': 'Ho', 'all': 'All'}[x.group] }"
    mac[b], mac[b + "Lo"], mac[b + "Hi"], mac[b + "Med"] = f2(x.r), f2(x.lo), f2(x.hi), f2(x.median_mc)
for _, x in ZW.iterrows():
    mac[f"YZero{PR_[x.protocol]}"] = str(int(x.seasons_lost_zero_window))
low = SC[SC.mean_count <= 2]
mac["YSmallBiasMin"], mac["YSmallBiasMax"] = f2(low.bias.max()), f2(low.bias.min())
mac["YSmallDropMax"] = f"{100 * low.share_dropped.max():.0f}"
mac["YSmallBiasTen"] = f2(SC[SC.mean_count == 10].bias.min())
mac["YSmallBiasFiveMax"] = f2(SC[SC.mean_count == 5].bias.min())
for _, x in BT.iterrows():
    b = "YBt" + {"M1": "Lam", "M2": "I", "M3": "G"}[x.model]
    mac[b], mac[b + "Lo"], mac[b + "Hi"] = f3(x["diff"]), f3(x.lo), f3(x.hi)
    mac[b + "Share"] = f"{100 * x.share_countries_better:.0f}"
    mac[b + "Verdict"] = x.verdict
mac["YBtK"], mac["YBtN"], mac["YBtMse"] = str(int(BT.countries.iloc[0])), str(int(BT.country_seasons.iloc[0])), f2(BT.mean_se_M0.iloc[0])
for _, x in BTc.iterrows():
    mac["YBtc" + {"M1": "Lam", "M2": "I", "M3": "G"}[x.model]] = f2(x["diff"])
mac["YBtcK"], mac["YBtcN"] = str(int(BTc.countries.iloc[0])), str(int(BTc.country_seasons.iloc[0]))
for _, x in LB.iterrows():
    b = f"YLag{PR_[x.protocol]}{ {'none': 'Raw', 'year': 'Yr', 'B_year': 'BY'}[x.adjust] }"
    mac[b + "Obs"], mac[b + "Null"], mac[b + "Corr"], mac[b + "P"], mac[b + "K"] = (
        f2(x.observed), f2(x.null_mean), f2(x.corrected), f"{x.p_two:.2f}", str(int(x.k)))
mac["YGseMed"], mac["YGseQ"], mac["YGsd"] = f3(GSE.median_resid_se.iloc[0]), f3(GSE.q90_resid_se.iloc[0]), f3(GSE.between_season_sd.iloc[0])
KN = {15: "Fifteen", 20: "Twenty", 25: "TwentyFive", 30: "Thirty"}
EN = {"0.02": "Two", "0.04": "Four", "model r=0.22": "RMain", "model r=0.45": "RRS"}
for _, x in PW.iterrows():
    mac[f"YPow{KN[int(x.countries)]}S{ {2: 'Two', 3: 'Three'}[int(x.seasons)] }{EN[x.effect_label]}"] = f"{x.power:.2f}"
for lab in ["model r=0.22", "model r=0.45"]:
    mac["YPowEff" + EN[lab]] = f3(abs(PW[PW.effect_label == lab].effect.iloc[0]))
mac["YPowSeThirtyThree"] = f3(PW[(PW.countries == 30) & (PW.seasons == 3)].se.iloc[0])
mac["YFrozenFile"] = HLOG.file.iloc[-1].replace("_", "\\_")
mac["YScriptHashShort"] = SHASH[:16]
mac["YScriptHash"] = SHASH
mac["YFrozenN"] = str(len(FR))
mac["YFrozenCountries"] = ", ".join(FR.country)
_S7 = pd.read_csv(os.path.join(DER, "s7_seasons.csv"))
for pr_, nm in [("RS", "RS"), ("main", "Main")]:        # share of assessment periods on falling counts, 30 countries
    mac[f"YFall{nm}"] = f"{100 * np.mean(_S7[_S7.protocol == pr_].G_hat < 0):.0f}"
    mac[f"YSeasMin{nm}"] = str(int(_S7[_S7.protocol == pr_].groupby("country").size().min()))
    mac[f"YSeasMax{nm}"] = str(int(_S7[_S7.protocol == pr_].groupby("country").size().max()))
mac["YAuditPos"], mac["YAuditImp"], mac["YAuditMiss"], mac["YAuditK"] = (
    f"{AUD.weeks_with_positives:,}".replace(",", "\\,"), str(AUD.weeks_impossible_naive),
    f"{AUD.weeks_set_missing:,}".replace(",", "\\,"), str(AUD.countries_with_impossible))
for _, x in PRIM.iterrows():
    b = f"YPr{x.hyp.replace('H', 'H')}{PR_[x.protocol]}".replace("1", "One").replace("2", "Two").replace("3", "Three").replace("4", "Four")
    mac[b + "P"], mac[b + "Holm"] = f"{x.p:.3f}", f"{x.p_holm:.3f}"
for _, x in MIX.iterrows():
    b = f"YMx{PR_[x.protocol]}{ {'lam_z': 'Lam', 'I_z': 'I'}[x.predictor] }{ {'year': 'Yr', 'B_year': 'BY'}[x.adjust] }"
    mac[b], mac[b + "Lo"], mac[b + "Hi"] = f2(x.slope), f2(x.lo), f2(x.hi)
mac["YFrozenHashShort"] = HASH[:16]
mac["YFrozenHash"] = HASH
for k, v in mac.items():
    if not re.fullmatch(r"[A-Za-z]+", k):
        sys.exit(f"STOP N1: macro name {k}")
    if "nan" in str(v).lower():
        sys.exit(f"STOP N1: macro {k} not finite")
with open(os.path.join(TAB, "s8_numbers.tex"), "w") as h:
    h.write("% written by scripts/s8_make_tables.py -- do not edit by hand\n")
    for k, v in mac.items():
        h.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# ---------------------------------------------------------------- Table 2: depletion signature
LBL = {"lam_mean": r"Proxy $\langle\hat\lambda\rangle$", "mean_I": r"Mean incidence $\langle I\rangle$",
       "G_hat": r"Growth term $\hat G$", "log_prev": "Previous season's size"}
QP = {"lam_mean": "lam", "mean_I": "I", "G_hat": "G", "log_prev": "prev"}


def mrow(scen, proto, pred, adj):
    q = R[(R.scenario == scen) & (R.protocol == proto) & (R.quantity == f"{QP[pred]}_size|{adj}")]
    return f2(q["mean"].iloc[0]) if len(q) else "--"


def drow(proto, pred, adj):
    if pred == "log_prev" and adj != "none":   # bias-corrected for the lag bias of short detrended series
        x = LB[(LB.protocol == proto) & (LB.adjust == {"none": "none", "B_year": "B_year"}[adj])].iloc[0]
        return f"{f2(x.corrected)}$^*$ ({int(x.k)})"
    sample = "full" if adj == "none" else "testing"
    q = P[(P.protocol == proto) & (P.group == "all") & (P["sample"] == sample) & (P.adjust == adj)
          & (P.outcome == "size") & (P.predictor == pred)]
    x = q.iloc[0]
    return (f"{f2(x.r)} ({int(x.k)})" if adj == "none" else f"{f2(x.r)} [{f2(x.lo)}, {f2(x.hi)}] ({int(x.k)})")


L = [r"\begin{tabular}{@{}l l l l l l l@{}}", r"\toprule",
     r" & \multicolumn{3}{c}{Raw} & \multicolumn{3}{c}{Given pre-season tests $B$ and year}\\",
     r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
     r"Predictor & Coupled & Uncoupled & Data & Coupled & Uncoupled & Data\\", r"\midrule"]
for proto, title in [("main", "Main protocol"), ("RS", "Original influenza protocol")]:
    L.append(r"\multicolumn{7}{@{}l}{\emph{" + title + r"}}\\")
    for pred in ["lam_mean", "mean_I", "G_hat", "log_prev"]:
        L.append(f"{LBL[pred]} & {mrow('endotest', proto, pred, 'none')} & {mrow('nocoupling_endotest', proto, pred, 'none')} & "
                 f"{drow(proto, pred, 'none')} & {mrow('endotest', proto, pred, 'B_year')} & "
                 f"{mrow('nocoupling_endotest', proto, pred, 'B_year')} & {drow(proto, pred, 'B_year')}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s8_fingerprint_table.tex"), "w").write("\n".join(L) + "\n")
x0 = P[(P.protocol == "main") & (P.group == "all") & (P["sample"] == "full") & (P.adjust == "none")
       & (P.outcome == "size") & (P.predictor == "lam_mean")].iloc[0]
if f2(x0.r) not in "\n".join(L):
    sys.exit("STOP N2: signature table differs from s7_pooled.csv")

# ---------------------------------------------------------------- ESM tables
SCN = ["base", "steady", "lowcount", "testing", "strain", "endotest", "endotest_strong", "nocoupling",
       "nocoupling_endotest", "nocoupling_endotest_strong"]
SCL = ["Base", "Steady imp.", "Low count", "Rising rep.", "Strain", "Endog. test", "Strong test", "Uncoupled", "Uncoupl.+e.", "Uncoupl.+s."]
L = [r"\begin{longtable}{@{}l l " + "r " * len(SCN) + r"@{}}",
     r"\caption{Coupled and uncoupled simulations: mean over 200 sites of the per-site correlation (5th and 95th percentiles in \texttt{data/derived/s8\_sim\_fullseason.csv}). Rows: a predictor with the true susceptible fraction at onset $S$, or with next-season size raw or given the stated covariates; $\rho$: the true reporting fraction (model only). Columns: Base: reporting fraction 0.03, imports varying between years (coefficient of variation 0.5); Steady imp.: imports constant between years; Low count: reporting fraction 0.01; Rising rep.: reporting rising four-fold, no specimen data; Strain: transmission varies between years; Endog.\ test: reporting and specimens rising four-fold, specimens responding to incidence; Strong test: specimens trend $\times(30+20y)$ instead of $\times(300+4y)$, a response to positives 5 times steeper and, relative to the baseline, 50 times stronger; Uncoupled: pool drawn afresh each year; Uncoupl.+e.: with endogenous testing; Uncoupl.+s.: with the strong response. The bottom row gives the correlation of log mean incidence with $B$. Reports per simulated infection: 0.03 in the base scenario.}\label{tab:s-fullseason}\\",
     r"\toprule", "Quantity & Protocol & " + " & ".join(SCL) + r"\\", r"\midrule", r"\endfirsthead",
     r"\toprule", "Quantity & Protocol & " + " & ".join(SCL) + r"\\", r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
QPN = {"lam": r"$\langle\hat\lambda\rangle$", "I": r"$\langle I\rangle$", "G": r"$\hat G$", "prev": "Previous size",
       "size": "Season size"}
QAD = {"none": "raw", "year": "given year", "B": "given $B$", "B_year": "given $B$, year", "rho": r"given $\rho$"}


def qlabel(q):
    """Readable row label for a simulation quantity such as 'lam_size|B_year' (fourth review)."""
    if q == "I_B":
        return r"$\log\langle I\rangle$ with $B$"
    left, adj = (q.split("|") + ["none"])[:2]
    pred, target = left.split("_")
    if target == "S":
        return f"{QPN[pred]} with $S$"
    return f"{QPN[pred]} with size, {QAD[adj]}"


QORDER = sorted([q for q in R.quantity.unique() if q != "I_B"], key=lambda q: (q.split("_")[0] != "size", q)) + ["I_B"]
for q in QORDER:
    for proto in ["main", "RS"]:
        cells = []
        for sc_ in SCN:
            x = R[(R.scenario == sc_) & (R.protocol == proto) & (R.quantity == q)]
            cells.append(f2(x["mean"].iloc[0]) if len(x) else "--")
        L.append(qlabel(q) + f" & {'Main' if proto == 'main' else 'Original'} & " + " & ".join(cells) + r"\\")
L.append(r"\end{longtable}")
open(os.path.join(TAB, "s8_fullseason_table.tex"), "w").write("\n".join(L) + "\n")

L = [r"\begin{tabular}{@{}l l l l@{}}", r"\toprule", r"Analysis & Protocol & Predictor & $r$ [95\,\% interval] ($k$)\\", r"\midrule"]
ON = {"size": "Total size", "sizeA": "Influenza A size", "sizeB": "Influenza B size"}
for _, x in SUB.iterrows():
    an = ON[x.outcome] + (", given type and subtype shares" if x.adjust == "comp" else "")
    L.append(f"{an} & {'Main' if x.protocol == 'main' else 'Original'} & {LBL[x.predictor]} & {f2(x.r)} [{f2(x.lo)}, {f2(x.hi)}] ({int(x.k)})\\\\")
L.append(r"\midrule")
for _, x in MC.iterrows():
    L.append(f"Corrected multiplier $\\hat m_c$, {x.group} & Main & $\\hat m_c$ & {f2(x.r)} [{f2(x.lo)}, {f2(x.hi)}] ({int(x.k)})\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s8_checks_table.tex"), "w").write("\n".join(L) + "\n")

L = [r"\begin{tabular}{@{}r r r r r r@{}}", r"\toprule", r"$m$ & Mean count & Theorem~1 & Mean proxy & Bias & Blocks dropped (\%)\\", r"\midrule"]
for _, x in SC.iterrows():
    L.append(f"{x.m:g} & {x.mean_count:g} & {x.theory:.3f} & {x.proxy_mean:.3f} & {f3(x.bias)} & {100 * x.share_dropped:.1f}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s8_small_table.tex"), "w").write("\n".join(L) + "\n")

L = [r"\begin{tabular}{@{}l l l l l@{}}", r"\toprule",
     r"Added to baseline & Shared slopes: $\Delta$MSE [95\,\%] & Countries better & Verdict & " +
     f"Per-country fits ({int(BTc.countries.iloc[0])} countries, {int(BTc.country_seasons.iloc[0])} seasons): " + r"$\Delta$MSE\\", r"\midrule"]
NM = {"M1": LBL["lam_mean"], "M2": r"$\log(\langle I\rangle+0.5)$", "M3": LBL["G_hat"]}
for _, x in BT.iterrows():
    c = BTc[BTc.model == x.model].iloc[0]
    L.append(f"{NM[x.model]} & {f3(x['diff'])} [{f3(x.lo)}, {f3(x.hi)}] & {100 * x.share_countries_better:.0f}\\,\\% & {x.verdict} & {f2(c['diff'])}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s8_backtest_table.tex"), "w").write("\n".join(L) + "\n")
HN = {"H1": "Raw correlation", "H2": "Minus mean incidence", "H3": "Given $B$", "H4": "Forecast $\\Delta$MSE"}
L = [r"\begin{tabular}{@{}l l l l l@{}}", r"\toprule",
     r"Test & Protocol & Estimate [95\,\%] & $p$ & Holm $p$\\", r"\midrule"]
PR2 = PRIM.assign(o=PRIM.protocol.map({"RS": 0, "main": 1})).sort_values(["o", "hyp"])
for _, x in PR2.iterrows():
    fm = f3 if x.hyp == "H4" else f2
    L.append(f"{x.hyp} {HN[x.hyp]} & {'Original' if x.protocol == 'RS' else 'Main'} & {fm(x.estimate)} [{fm(x.lo)}, {fm(x.hi)}] & {x.p:.3f} & {x.p_holm:.3f}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s10_primary_table.tex"), "w").write("\n".join(L) + "\n")
L = [r"\begin{tabular}{@{}l l l l@{}}", r"\toprule", r"Protocol & Predictor & Given year & Given year and $B$\\", r"\midrule"]
for proto in ["main", "RS"]:
    for pred, nm in [("lam_z", LBL["lam_mean"]), ("I_z", r"$\log(\langle I\rangle+0.5)$")]:
        cells = []
        for adj in ["year", "B_year"]:
            x = MIX[(MIX.protocol == proto) & (MIX.predictor == pred) & (MIX.adjust == adj)].iloc[0]
            cells.append(f"{f2(x.slope)} [{f2(x.lo)}, {f2(x.hi)}]" + ("" if x.converged else "$^\\dagger$"))
        L.append(f"{'Main' if proto == 'main' else 'Original'} & {nm} & " + " & ".join(cells) + r"\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s10_mixed_table.tex"), "w").write("\n".join(L) + "\n")
# ---------------------------------------------------------------- Stage 11: matched simulation, data sensitivity
MS = pd.read_csv(os.path.join(DER, "s11_matched_summary.csv"))
MC = pd.read_csv(os.path.join(DER, "s11_matched_calibration.csv"))
SE11 = pd.read_csv(os.path.join(DER, "s11_data_sensitivity.csv"))
SCN11 = {"coupled": "Cpl", "uncoupled": "Unc", "artefact": "Art"}
AD11 = {"none": "", "year": "Yr", "B": "B", "B_year": "BY"}
PD11 = {"lam_mean": "Lam", "mean_I": "I"}
mac11 = {}
for _, x in MS.iterrows():
    b = f"YMs{SCN11[x.scenario]}{PR_[x.protocol]}{PD11[x.predictor]}{AD11[x.adjust]}"
    mac11[b], mac11[b + "Lo"], mac11[b + "Hi"] = f2(x.sim_mean), f2(x.sim_lo), f2(x.sim_hi)
    mac11[b + "P"] = "$<$0.005" if x.p_low < 0.005 else f"{x.p_low:.3f}"
    mac11[f"YMsData{PR_[x.protocol]}{PD11[x.predictor]}{AD11[x.adjust]}"] = f2(x.data)
for _, x in MC.iterrows():
    b = f"YMsCal{PR_[x.protocol]}"
    mac11[b + "Seas"], mac11[b + "Count"] = f"{x.seasons_median:g}", f"{x.data_count_median:.0f}"
    mac11[b + "Ratio"], mac11[b + "PeakSd"], mac11[b + "SdPhi"] = f2(x.model_count_ratio), f"{x.data_peak_sd:.1f}", f"{x.sd_phi:g}"
    mac11[b + "K"] = str(int(x.countries))
AN11 = {"high_count": "Hc", "first_diff": "Fd", "positivity": "Pos"}
for _, x in SE11.iterrows():
    b = f"YSe{AN11[x.analysis]}{PR_[x.protocol]}{PD11[x.predictor]}{AD11[x.adjust]}"
    mac11[b], mac11[b + "Lo"], mac11[b + "Hi"], mac11[b + "K"] = f2(x.r), f2(x.lo), f2(x.hi), str(int(x.k))
for k, v in mac11.items():
    if not re.fullmatch(r"[A-Za-z]+", k) or "nan" in str(v).lower():
        sys.exit(f"STOP N1: macro {k} = {v}")
with open(os.path.join(TAB, "s8_numbers.tex"), "a") as h:
    for k, v in mac11.items():
        h.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
mac.update(mac11)

# Table: matched simulation against the data
def cellm(sc, proto, pred, adj, ci):
    x = MS[(MS.scenario == sc) & (MS.protocol == proto) & (MS.predictor == pred) & (MS.adjust == adj)].iloc[0]
    return f"{f2(x.sim_mean)} [{f2(x.sim_lo)}, {f2(x.sim_hi)}]" if ci else f2(x.sim_mean)
# fourth review: rows by adjustment (raw, given B = the primary test H3, given B and year),
# columns data / coupled / uncoupled / artefact with the 2.5th-97.5th percentiles of the replicates
ADJ_ROWS = [("none", "Raw"), ("B", "Given $B$"), ("B_year", "Given $B$ and year")]


def matched_table(preds):
    L = [r"\begin{tabular}{@{}l l l l l l l@{}}", r"\toprule",
         r"Protocol & Predictor & Analysis & Data & Coupled & Uncoupled & Artefact\\", r"\midrule"]
    for proto in ["RS", "main"]:
        for pred in preds:
            d0 = MS[(MS.scenario == "coupled") & (MS.protocol == proto) & (MS.predictor == pred)]
            for i, (adj, an) in enumerate(ADJ_ROWS):
                lead = f"{'Original' if proto == 'RS' else 'Main'} & {LBL[pred]}" if i == 0 else " & "
                cells = []
                for sc in SCN11:
                    c_ = cellm(sc, proto, pred, adj, True)
                    if adj != "none" and sc != "artefact":          # one-sided p for the adjusted rows (fourth review)
                        pl = MS[(MS.scenario == sc) & (MS.protocol == proto) & (MS.predictor == pred) & (MS.adjust == adj)].p_low.iloc[0]
                        c_ += "; " + ("$<$0.005" if pl < 0.005 else f"{pl:.3f}")
                    cells.append(c_)
                L.append(f"{lead} & {an} & {f2(d0[d0.adjust == adj].data.iloc[0])} & " + " & ".join(cells) + r"\\")
            L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return L


open(os.path.join(TAB, "s11_matched_table.tex"), "w").write("\n".join(matched_table(["lam_mean", "mean_I"])) + "\n")
open(os.path.join(TAB, "s11_matched_table_proxy.tex"), "w").write("\n".join(matched_table(["lam_mean"])) + "\n")
print(f"{len(mac)} macros written")
print("ALL CHECKS PASSED")
