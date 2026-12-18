"""
s12_make_tables.py  --  number macros and supplementary tables for the fourth-review revision
=============================================================================================
Reads only files written by other scripts and writes
  papers/tables/s12_numbers.tex          every number the revised text quotes for the first time
  papers/tables/s12_logsize_table.tex    the proxy with log season size as outcome (s7_pooled.csv)
  papers/tables/s12_sens_table.tex       high-count, first-difference and positivity analyses with
                                         95 % intervals (s11_data_sensitivity.csv)
  papers/tables/s12_matched_sens_table.tex  the matched simulation with a looser link between
                                         testing and counts (s12_matched_sensitivity.csv)
  papers/tables/s12_power_table.tex      power of the prospective test (s12_power.csv)
Every macro name is letters only and no value may be NaN (check N1).  Values that the text
already quoted are cross-checked against the earlier macro files (check N2).
Run from the project root:  python scripts/s12_make_tables.py
"""
import os
import re
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
TAB = os.path.join(ROOT, "papers", "tables")
mac = {}


def f2(x):
    s = f"{x:.2f}"
    s = "0.00" if s == "-0.00" else s
    return s.replace("-", r"\ensuremath{-}")


def f3(x):
    s = f"{x:.3f}"
    return s.replace("-", r"\ensuremath{-}")


def cell(r, lo, hi):
    return f"{f2(r)} [{f2(lo)}, {f2(hi)}]"


def old_macro(name):
    for fn in os.listdir(TAB):
        if fn.endswith("_numbers.tex") and fn != "s12_numbers.tex":
            m = re.search(r"^\\newcommand\{\\" + name + r"\}\{(.*)\}\s*$", open(os.path.join(TAB, fn)).read(), re.M)
            if m:
                return m.group(1)
    sys.exit(f"STOP N2: macro {name} not found")


# ---------------------------------------------------------------- theory checks (s12_checks.csv)
RV = pd.read_csv(os.path.join(DER, "s12_checks.csv")).set_index("name").value
mac["RvIdExact"] = f2(RV.A3_lam_exact)
mac["RvIdOld"] = f2(RV.A3_lam_old_approx)
mac["RvIdG"] = f2(RV.A3_ghat)
mac["RvGExact"] = f"{RV.B2_G_exact:.3f}"
mac["RvGApprox"] = f2(RV.B2_G_approx)
mac["RvNbLamPred"], mac["RvNbLamSim"] = f"{RV.C2_lam_pred:.3f}", f"{RV.C2_lam_sim:.3f}"
mac["RvNbLamPois"] = f"{RV.C2_lam_poisson:.3f}"
mac["RvNbMcPred"], mac["RvNbMcSim"] = f"{RV.C2_mc_pred:.3f}", f"{RV.C2_mc_sim:.3f}"
mac["RvNbLimit"] = f"{RV.C2_limit:.3f}"
mac["RvRhoLamLo"], mac["RvRhoLamMax"] = f"{RV.D2_lam_rho005:.4f}", f"{RV.D2_lam_max:.4f}"
mac["RvRhoLamOne"], mac["RvRhoAtMax"] = f"{RV.D2_lam_rho1:.4f}", f2(RV.D2_rho_at_max)
mac["RvRhoMaxRS"], mac["RvRhoMaxMain"] = f"{RV.F_rho_max_RS:.1f}", f"{RV.F_rho_max_main:.1f}"
mac["RvRhoOverRS"], mac["RvRhoOverMain"] = str(int(RV.F_countries_over1_RS)), str(int(RV.F_countries_over1_main))
mac["RvRhoOverCountRS"], mac["RvRhoOverCountMain"] = f"{RV.F_count_min_over1_RS:.0f}", f"{RV.F_count_min_over1_main:.0f}"
mac["RvRhoUnderCountMax"] = f"{max(RV.F_count_max_under1_RS, RV.F_count_max_under1_main):.0f}"
# country groups after adjustment (Part G)
for pr, Pn in (("RS", "RS"), ("main", "Main")):
    for adj, An in (("none", "Raw"), ("B", "B"), ("B_year", "BY"), ("B_T", "BT")):
        for grp, Gn in (("main", "Mn"), ("holdout", "Ho"), ("all", "All")):
            b = f"RvGrp{Pn}{Gn}{An}"
            mac[b], mac[b + "Lo"], mac[b + "Hi"] = f2(RV[f"G_{pr}_{grp}_{adj}_r"]), f2(RV[f"G_{pr}_{grp}_{adj}_lo"]), f2(RV[f"G_{pr}_{grp}_{adj}_hi"])
            mac[b + "K"] = str(int(RV[f"G_{pr}_{grp}_{adj}_k"]))
            pv = RV[f"G_{pr}_{grp}_{adj}_p"]
            mac[b + "P"] = "$<$0.001" if pv < 0.001 else f"{pv:.2f}" if pv >= 0.01 else f"{pv:.3f}"
        mac[f"RvGrp{Pn}{An}DiffP"] = f"{RV[f'G_{pr}_{adj}_diff_p']:.2f}" if RV[f'G_{pr}_{adj}_diff_p'] >= 0.01 else f"{RV[f'G_{pr}_{adj}_diff_p']:.3f}"
if mac["RvGrpRSMnBT"] != old_macro("TTAdjLamRS") or mac["RvGrpRSAllB"] != old_macro("ZRSAllBLam"):
    sys.exit("STOP N2: group values differ from the earlier macro files")
# power re-anchored
mac["RvPowRRSBY"], mac["RvPowRRSB"] = f2(RV.E_r_rs_Byear), f2(RV.E_r_rs_B)
mac["RvPowRMainBY"], mac["RvPowRMainB"] = f2(RV.E_r_main_Byear), f2(RV.E_r_main_B)
lab = f"{round(RV.E_r_rs_Byear, 2):.2f}"
mac["RvPowFifteenRRSBY"], mac["RvPowThirtyRRSBY"] = f2(RV[f"E_pow_K15_r{lab}"]), f2(RV[f"E_pow_K30_r{lab}"])
mac["RvRminFifteen"], mac["RvRminThirty"] = f2(RV.E_rmin80_K15), f2(RV.E_rmin80_K30)
for name in ["YPowFifteenSThreeRMain", "YPowThirtySThreeRMain"]:
    mac["Rv" + name[1:]] = old_macro(name)                    # repeated here for a single source in the text

# ---------------------------------------------------------------- power table
PW = pd.read_csv(os.path.join(DER, "s12_power.csv"))
PW = PW[PW.seasons == 3]
labs = [l for l in PW.effect_label.unique()]
L = [r"\begin{tabular}{@{}l" + " r" * 4 + r"@{}}", r"\toprule",
     r"Effect (reduction in mean squared error) & 15 & 20 & 25 & 30\\", r"\midrule"]
for l in labs:
    sub = PW[PW.effect_label == l].set_index("countries")
    e = abs(float(sub.effect.iloc[0]))
    name = (f"$r={l.split('=')[1]}$" if l.startswith("model") else "fixed") + f" ({e:.3f})"
    L.append(name + " & " + " & ".join(f2(sub.loc[K, "power"]) for K in (15, 20, 25, 30)) + r"\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s12_power_table.tex"), "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- San Juan, main protocol (s4_site_results.csv)
SR = pd.read_csv(os.path.join(DER, "s4_site_results.csv"))
sj = SR[(SR.disease == "dengue") & SR.site.str.contains("SAN JUAN")].iloc[0]
TP = pd.read_csv(os.path.join(DER, "s4b_trend_partial_sites.csv"))
sjt = TP[(TP.disease == "dengue") & TP.site.str.contains("SAN JUAN")].iloc[0]
mac["RvSJLam"], mac["RvSJI"], mac["RvSJN"] = f2(sj.r_lam_mean), f2(sj.r_mean_I), str(int(sj.n))
mac["RvSJP"] = "$<$0.001" if sj.pperm_lam_mean < 0.001 else f"{sj.pperm_lam_mean:.3f}"
mac["RvSJLamYr"], mac["RvSJIYr"] = f2(sjt.pr_lam_mean), f2(sjt.pr_mean_I)

# ---------------------------------------------------------------- the falls from raw to given B (unsigned)
mac["RvFallRS"] = old_macro("YEqRSCh").replace(r"\ensuremath{-}", "")
mac["RvFallMain"] = old_macro("YEqMainCh").replace(r"\ensuremath{-}", "")

# ---------------------------------------------------------------- testing-sample composition
S7 = pd.read_csv(os.path.join(DER, "s7_seasons.csv"))
for pr, Pn in (("RS", "RS"), ("main", "Main")):
    t = S7[S7.protocol == pr].dropna(subset=["logB", "logT"])
    n = t.groupby("country").size()
    keep = n[n >= 6]
    grp = t[t.country.isin(keep.index)].groupby("group").country.nunique()
    mac[f"RvTest{Pn}Main"], mac[f"RvTest{Pn}Hold"] = str(int(grp["main"])), str(int(grp["holdout"]))
    for c, short in (("Germany", "Ger"), ("Niger", "Nig"), ("France", "Fra"), ("Cameroon", "Cam"), ("Togo", "Tog")):
        mac[f"RvSeas{short}{Pn}"] = str(int(n.get(c, 0)))
    raw = S7[S7.protocol == pr].dropna(subset=["lam_mean", "size"]).groupby("country").size()
    mac[f"RvRawMin{Pn}"], mac[f"RvRawMax{Pn}"] = str(int(raw.min())), str(int(raw.max()))
    mac[f"RvTestMin{Pn}"], mac[f"RvTestMax{Pn}"] = str(int(keep.min())), str(int(keep.max()))
    mac[f"RvDf{Pn}"] = f"{float(keep.median()) - 5:g}"                  # n - p - 3 with p = 2 (B, year), the pooling convention
if mac["RvTestMainMain"] != old_macro("TTnMain") or mac["RvTestMainHold"] != old_macro("TTnHold"):
    sys.exit("STOP N2: testing-sample counts differ from s6_numbers.tex")
BT = pd.read_csv(os.path.join(DER, "s9_backtest.csv"))
mac["RvBtK"] = str(BT.country.nunique())
if mac["RvBtK"] != old_macro("YBtK"):
    sys.exit("STOP N2: backtest countries differ")
tm = S7[S7.protocol == "main"].dropna(subset=["logB", "logT"]).groupby("country").size()
extra = sorted(set(BT.country) - set(tm[tm >= 6].index))
mac["RvBtExtra"] = ", ".join(extra[:-1]) + " and " + extra[-1] if len(extra) > 1 else (extra[0] if extra else "none")
mac["RvBtExtraN"] = str(len(extra))
mac["RvBtMinSeas"], mac["RvBtMaxSeas"] = str(int(BT.groupby("country").size().min())), str(int(BT.groupby("country").size().max()))

# ---------------------------------------------------------------- heterogeneity (s12_heterogeneity.csv)
HT = pd.read_csv(os.path.join(DER, "s12_heterogeneity.csv"))
ADH = {"none": "Raw", "year": "Given year", "B": "Given $B$", "B_year": "Given $B$, year"}
L = [r"\begin{tabular}{@{}l l l r r r r r@{}}", r"\toprule",
     r"Protocol & Predictor & Analysis & $k$ & $Q$ & $p_Q$ & $I^2$ (\%) & $\hat\tau^2$\\", r"\midrule"]
for pr in ["RS", "main"]:
    for pred in ["lam_mean", "mean_I"]:
        for adj in ["none", "year", "B", "B_year"]:
            x = HT[(HT.protocol == pr) & (HT.predictor == pred) & (HT.adjust == adj)].iloc[0]
            L.append(f"{'Original' if pr == 'RS' else 'Main'} & {'$\\langle\\hat\\lambda\\rangle$' if pred == 'lam_mean' else '$\\langle I\\rangle$'} & {ADH[adj]} & {int(x.k)} & {x.Q:.1f} & {('$<$0.001' if x.p_Q < 0.0005 else f'{x.p_Q:.3f}')} & {100 * x.I2:.0f} & {x.tau2:.3f}\\\\")
    L.append(r"\addlinespace")
L[-1] = r"\bottomrule"
L.append(r"\end{tabular}")
open(os.path.join(TAB, "s12_het_table.tex"), "w").write("\n".join(L) + "\n")
for pr, Pn in (("RS", "RS"), ("main", "Main")):
    for adj, An in (("none", "Raw"), ("B", "B"), ("B_year", "BY")):
        x = HT[(HT.protocol == pr) & (HT.predictor == "lam_mean") & (HT.adjust == adj)].iloc[0]
        mac[f"RvHet{Pn}Lam{An}Isq"] = f"{100 * x.I2:.0f}\\,\\%"
        mac[f"RvHet{Pn}Lam{An}Q"] = f"{x.Q:.1f}"
        mac[f"RvHet{Pn}Lam{An}PQ"] = f"{x.p_Q:.2f}" if x.p_Q >= 0.01 else f"{x.p_Q:.3f}"
mac["RvSpecK"] = str(pd.read_csv(os.path.join(DER, "f5_testing_volume.csv")).country.nunique())

# ---------------------------------------------------------------- log season size (s7_pooled.csv)
P7 = pd.read_csv(os.path.join(DER, "s7_pooled.csv"))
ROWS = [("full", "none", "Raw, all seasons"), ("full", "year", "Given year"), ("testing", "none", "Raw, specimen sample"),
        ("testing", "B", "Given $B$"), ("testing", "B_year", "Given $B$ and year"), ("testing", "B_T", "Given $B$ and $T$")]
L = [r"\begin{tabular}{@{}l l l@{}}", r"\toprule",
     r"Analysis & Original influenza protocol & Main protocol\\", r"\midrule"]
for sample, adj, name in ROWS:
    cells = []
    for pr in ["RS", "main"]:
        for out in ["size", "log size"]:
            x = P7[(P7.protocol == pr) & (P7.group == "all") & (P7["sample"] == sample) & (P7.adjust == adj)
                   & (P7.outcome == out) & (P7.predictor == "lam_mean")]
            if len(x) != 1:
                sys.exit(f"STOP N3: {pr} {sample} {adj} {out}")
        x = P7[(P7.protocol == pr) & (P7.group == "all") & (P7["sample"] == sample) & (P7.adjust == adj)
               & (P7.outcome == "log size") & (P7.predictor == "lam_mean")].iloc[0]
        cells.append(f"{cell(x.r, x.lo, x.hi)} ({int(x.k)})")
    L.append(f"{name} & " + " & ".join(cells) + r"\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s12_logsize_table.tex"), "w").write("\n".join(L) + "\n")
for pr, Pn in (("RS", "RS"), ("main", "Main")):
    x = P7[(P7.protocol == pr) & (P7.group == "all") & (P7["sample"] == "testing") & (P7.adjust == "B")
           & (P7.outcome == "log size") & (P7.predictor == "lam_mean")].iloc[0]
    mac[f"RvLog{Pn}B"] = f2(x.r)

# ---------------------------------------------------------------- data sensitivity with intervals
SE = pd.read_csv(os.path.join(DER, "s11_data_sensitivity.csv"))
AN = [("high_count", "none", "Countries with $\\ge$10 positives a week, raw"),
      ("high_count", "B", "\\quad given $B$"), ("high_count", "B_year", "\\quad given $B$ and year"),
      ("first_diff", "none", "Year-to-year differences of log size, raw"), ("first_diff", "B", "\\quad given the change in $B$"),
      ("positivity", "none", "Test positivity, all countries, raw"), ("positivity", "year", "\\quad given year")]
L = [r"\begin{tabular}{@{}l l l l l@{}}", r"\toprule",
     r" & \multicolumn{2}{c}{Original influenza protocol} & \multicolumn{2}{c}{Main protocol}\\",
     r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
     r"Analysis & $\langle\hat\lambda\rangle$ & $\langle I\rangle$ & $\langle\hat\lambda\rangle$ & $\langle I\rangle$\\", r"\midrule"]
for an, adj, name in AN:
    cells = []
    for pr in ["RS", "main"]:
        for pred in ["lam_mean", "mean_I"]:
            x = SE[(SE.analysis == an) & (SE.protocol == pr) & (SE.adjust == adj) & (SE.predictor == pred)].iloc[0]
            cells.append(f"{cell(x.r, x.lo, x.hi)} ({int(x.k)})")
    L.append(name + " & " + " & ".join(cells) + r"\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s12_sens_table.tex"), "w").write("\n".join(L) + "\n")
for pr, Pn in (("RS", "RS"), ("main", "Main")):
    x = SE[(SE.analysis == "positivity") & (SE.protocol == pr) & (SE.adjust == "none") & (SE.predictor == "mean_I")].iloc[0]
    mac[f"RvPosI{Pn}"], mac[f"RvPosI{Pn}Lo"], mac[f"RvPosI{Pn}Hi"] = f2(x.r), f2(x.lo), f2(x.hi)

# ---------------------------------------------------------------- matched simulation, looser link
MS = pd.read_csv(os.path.join(DER, "s12_matched_sensitivity.csv"))
PIL = pd.read_csv(os.path.join(DER, "s12_matched_pilot.csv"))
if set(MS.protocol) != {"RS", "main"}:
    sys.exit("STOP N4: s12_matched_sensitivity.csv does not yet hold both protocols; run s12_matched_sensitivity.py to the end")
VN = {"tuned_artefact": "Ta", "tuned_coupled": "Tc", "weak_testing": "Wt"}
VL = {"tuned_artefact": "Pass-through tuned to the artefact model",
      "tuned_coupled": "Pass-through tuned to the coupled model",
      "weak_testing": "Weaker incidence-driven testing"}
SCN = {"coupled": "Cpl", "uncoupled": "Unc", "artefact": "Art"}
ADN = {"none": "", "year": "Yr", "B": "B", "B_year": "BY"}
PRN = {"RS": "RS", "main": "Main"}
for _, x in MS.iterrows():
    b = f"RvMs{VN[x.variant]}{PRN[x.protocol]}{SCN[x.scenario]}{'Lam' if x.predictor == 'lam_mean' else 'I'}{ADN[x.adjust]}"
    mac[b], mac[b + "Lo"], mac[b + "Hi"] = f2(x.sim_mean), f2(x.sim_lo), f2(x.sim_hi)
    mac[b + "P"] = "$<$0.005" if x.p_low < 0.005 else f"{x.p_low:.3f}"
for (v, pr), g in MS.groupby(["variant", "protocol"]):
    mac[f"RvMs{VN[v]}{PRN[pr]}Alpha"] = f"{g.alpha.iloc[0]:g}"
src = open(os.path.join(ROOT, "scripts", "s12_matched_sensitivity.py")).read()      # replicate counts as set in that script
mac["RvMsRPilot"] = re.search(r'S12_RPILOT", (\d+)', src).group(1)
mac["RvMsRFinal"] = re.search(r'"S12_R", (\d+)', src).group(1)
cp = MS[(MS.scenario == "coupled") & (MS.predictor == "lam_mean") & MS.adjust.isin(["B", "B_year"])]
mac["RvMsMaxP"] = f"{cp.p_low.max():.3f}"
mac["RvMsVerdict"] = "survives" if (cp.p_low <= 0.05).all() else "does not survive"
un = MS[(MS.scenario == "uncoupled") & (MS.protocol == "main") & (MS.predictor == "lam_mean") & MS.adjust.isin(["B", "B_year"])]
mac["RvMsUncMainPMin"], mac["RvMsUncMainPMax"] = f"{un.p_low.min():.2f}", f"{un.p_low.max():.2f}"
# table: per variant and protocol, raw <I> (data / coupled / artefact) and the proxy given B and given B, year
L = [r"\begin{tabular}{@{}l l l l l l l@{}}", r"\toprule",
     r"Variant & Protocol & $\alpha$ & Raw $\langle I\rangle$: coupled / artefact & Scenario & Proxy given $B$ & Proxy given $B$, year\\",
     r"\midrule"]
for v in [v for v in VN if v in MS.variant.unique()]:
    for pr in ["RS", "main"]:
        g = MS[(MS.variant == v) & (MS.protocol == pr)]
        if len(g) == 0:
            continue
        ri = g[(g.predictor == "mean_I") & (g.adjust == "none")].set_index("scenario").sim_mean
        first = True
        for sc in ["coupled", "uncoupled", "artefact"]:
            gb = g[(g.scenario == sc) & (g.predictor == "lam_mean")].set_index("adjust")
            if len(gb) == 0:
                continue
            lead = (f"{VL[v]} & {'Original' if pr == 'RS' else 'Main'} & {g.alpha.iloc[0]:g} & "
                    f"{f2(ri['coupled'])} / {f2(ri['artefact'])} (data {f2(g.data_mean_I_raw.iloc[0])})") if first else " & & & "
            first = False
            pb = "$p<0.005$" if gb.loc["B", "p_low"] < 0.005 else f"$p={gb.loc['B', 'p_low']:.3f}$"
            pby = "$p<0.005$" if gb.loc["B_year", "p_low"] < 0.005 else f"$p={gb.loc['B_year', 'p_low']:.3f}$"
            L.append(f"{lead} & {sc.capitalize()} & {cell(gb.loc['B', 'sim_mean'], gb.loc['B', 'sim_lo'], gb.loc['B', 'sim_hi'])}, {pb}"
                     f" & {cell(gb.loc['B_year', 'sim_mean'], gb.loc['B_year', 'sim_lo'], gb.loc['B_year', 'sim_hi'])}, {pby}\\\\")
        L.append(r"\addlinespace")
L[-1] = r"\bottomrule"
L.append(r"\end{tabular}")
open(os.path.join(TAB, "s12_matched_sens_table.tex"), "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- matched simulation with noisier reporting (s12b)
MR = pd.read_csv(os.path.join(DER, "s12b_matched_reporting.csv"))
if set(MR.protocol) != {"RS", "main"}:
    sys.exit("STOP N4: s12b_matched_reporting.csv does not yet hold both protocols; run s12b_matched_reporting.py to the end")
VR = {"overdispersed": "Od", "drifting": "Dr"}
VRL = {"overdispersed": "Overdispersed reports ($\\theta=5$)", "drifting": "Ascertainment drifting within seasons"}
for _, x in MR[MR.predictor == "lam_mean"].iterrows():
    b = f"RvMr{VR[x.variant]}{PRN[x.protocol]}{SCN[x.scenario]}Lam{ADN[x.adjust]}"
    mac[b], mac[b + "Lo"], mac[b + "Hi"] = f2(x.sim_mean), f2(x.sim_lo), f2(x.sim_hi)
    mac[b + "P"] = "$<$0.005" if x.p_low < 0.005 else f"{x.p_low:.3f}"
L = [r"\begin{tabular}{@{}l l l l l@{}}", r"\toprule",
     r"Variant & Protocol & Scenario & Proxy given $B$ & Proxy given $B$, year\\", r"\midrule"]
for v in ["overdispersed", "drifting"]:
    for pr in ["RS", "main"]:
        first = True
        for sc in ["coupled", "uncoupled", "artefact"]:
            g = MR[(MR.variant == v) & (MR.protocol == pr) & (MR.scenario == sc) & (MR.predictor == "lam_mean")].set_index("adjust")
            def pc(a_):
                pv = g.loc[a_, "p_low"]
                return f"{cell(g.loc[a_, 'sim_mean'], g.loc[a_, 'sim_lo'], g.loc[a_, 'sim_hi'])}, " + ("$p<0.005$" if pv < 0.005 else f"$p={pv:.3f}$")
            lead = f"{VRL[v]} & {'Original' if pr == 'RS' else 'Main'} (data {f2(g.loc['B', 'data'])}, {f2(g.loc['B_year', 'data'])})" if first else " & "
            first = False
            L.append(f"{lead} & {sc.capitalize()} & {pc('B')} & {pc('B_year')}" + r"\\")
        L.append(r"\addlinespace")
L[-1] = r"\bottomrule"
L.append(r"\end{tabular}")
open(os.path.join(TAB, "s12_mrep_table.tex"), "w").write("\n".join(L) + "\n")
cr = MR[(MR.scenario == "coupled") & (MR.predictor == "lam_mean") & MR.adjust.isin(["B", "B_year"])]
mac["RvMrMaxP"] = f"{cr.p_low.max():.3f}"
mac["RvMrNBroken"] = str(int((cr.p_low > 0.05).sum()))
allc = pd.concat([cp.p_low, cr.p_low])
mac["RvAllMaxP"] = f"{allc.max():.3f}"
mac["RvMsMaxPOnly"] = f"{cp.p_low.max():.3f}"
od = cr.merge(MR[["variant"]], left_index=True, right_index=True) if False else MR[(MR.variant == "overdispersed") & (MR.scenario == "coupled") & (MR.predictor == "lam_mean") & MR.adjust.isin(["B", "B_year"])]
dr = MR[(MR.variant == "drifting") & (MR.scenario == "coupled") & (MR.predictor == "lam_mean") & MR.adjust.isin(["B", "B_year"])]
mac["RvMrOdPMin"], mac["RvMrOdPMax"] = f"{od.p_low.min():.3f}", f"{od.p_low.max():.3f}"
mac["RvMrOdMeanMin"], mac["RvMrOdMeanMax"] = f2(od.sim_mean.min()), f2(od.sim_mean.max())
mac["RvMrDrPMax"] = f"{dr.p_low.max():.3f}"
mac["RvLooseMaxP"] = f"{max(cp.p_low.max(), dr.p_low.max()):.3f}"

# ---------------------------------------------------------------- Table 1 with the missing difference row (Part I)
T1 = open(os.path.join(TAB, "s7_main_table.tex")).read()
row = ("  & Difference & " + f"{f2(RV.I_RS_diff)} [{f2(RV.I_RS_lo)}, {f2(RV.I_RS_hi)}] & "
       f"{f2(RV.I_main_diff)} [{f2(RV.I_main_lo)}, {f2(RV.I_main_hi)}]" + r"\\" + "\n")
if T1.count(r"\bottomrule") != 1:
    sys.exit("STOP N5: unexpected layout of s7_main_table.tex")
open(os.path.join(TAB, "s12_main_table.tex"), "w").write(T1.replace(r"\bottomrule", row + r"\bottomrule"))
mac["RvDiffRSBY"], mac["RvDiffMainBY"] = f2(RV.I_RS_diff), f2(RV.I_main_diff)

# ---------------------------------------------------------------- San Juan under the two protocols
SJ2 = pd.read_csv(os.path.join(DER, "s2b_sanjuan_summary.csv")).set_index("predictor")
L = [r"\begin{tabular}{@{}l r l l l l@{}}", r"\toprule",
     r"Protocol & Seasons & $\langle\hat\lambda\rangle$, raw & $\langle I\rangle$, raw & $\langle\hat\lambda\rangle$, given year & $\langle I\rangle$, given year\\", r"\midrule",
     f"Fixed calendar date (published protocol rebuilt) & {int(SJ2.loc['lam_mean', 'n'])} & {f2(SJ2.loc['lam_mean', 'pearson'])} & {f2(SJ2.loc['mean_I', 'pearson'])} & -- & --" + r"\\",
     f"Onset-anchored (main protocol) & {int(sj.n)} & {f2(sj.r_lam_mean)} & {f2(sj.r_mean_I)} & {f2(sjt.pr_lam_mean)} & {f2(sjt.pr_mean_I)}" + r"\\",
     r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s12_sanjuan_table.tex"), "w").write("\n".join(L) + "\n")
if f2(SJ2.loc["lam_mean", "pearson"]) != old_macro("PtwoRho"):
    sys.exit("STOP N2: San Juan fixed-date value differs from s2b_numbers.tex")

# ---------------------------------------------------------------- write
for k, v in mac.items():
    if not re.fullmatch(r"[A-Za-z]+", k) or "nan" in str(v).lower():
        sys.exit(f"STOP N1: macro {k} = {v}")
with open(os.path.join(TAB, "s12_numbers.tex"), "w") as h:
    h.write("% written by scripts/s12_make_tables.py -- do not edit\n")
    for k, v in sorted(mac.items()):
        h.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"{len(mac)} macros written")
print("ALL CHECKS PASSED")
