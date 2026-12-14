# Referee report (Referee 3)

**Manuscript:** "What does the inter-outbreak multiplier measure? Theory and a thirty-country test on influenza surveillance" (B. Frimpong), submitted to *Journal of the Royal Society Interface*.

**Materials examined:** `ms_manuscript.tex/.pdf`, `ms_supplement.tex/.pdf`, `ds_prospective_protocol.pdf`, `ms_cover_letter.pdf`, `tables/*_numbers.tex`, the scripts named in the brief (`s7_protocols.py`, `s7_robustness.py`, `s8_sim_fullseason.py`, `s8_data_checks.py`, `s9_prospective.py`, `s10_primary.py`, `flunet_io.py`, `f5_trends.py`, `s6_make_tables.py`) and the CSVs in `data/derived/`. I re-ran nothing from the pipeline. All of my checks were computed independently from the derived CSVs, and the algebra was checked in SymPy.

---

## 1. Summary of the submission

The paper examines the "inter-outbreak stability" proxy of Rypdal & Sugihara (2019), ⟨λ̂⟩: the average of through-origin AR(1) slopes over windows before each season. It makes four contributions:

- **Theory.** Under a Poisson branching process with immigration and Poisson reporting, the estimator converges to a closed-form limit (Theorem 1, stationary case) and, pooled over seasons, to λ_t = A_t m_t + I_t (Theorem 2, Corollary 2). A_t < 1 is a reporting-noise attenuation and I_t is an import term.
- **Simulation.** In a coupled multi-year SIR-type model with rising, incidence-responsive testing, the proxy keeps a correlation of about 0.45 with next-season size after adjustment for pre-season tests (B) and year, under the original influenza protocol.
- **Data.** In WHO FluNet data for 30 countries, the raw association replicates (0.45 original protocol, 0.35 main protocol) but is no better than mean incidence. After adjustment for B and year it is about zero (−0.04 [−0.25, 0.18]), and it does not improve rolling-origin forecasts (ΔMSE −0.001 [−0.046, 0.041]).
- **Prospective test.** A prospective forecast test has been frozen (one forecast so far).

The theory is correct and clearly presented, and the empirical work is unusually transparent: analysis status table, Holm family, permutation and HKSJ checks, hashes. A careful negative or replication paper on a widely cited proxy would suit the journal. My concerns are about the step from the data to the headline interpretation: "its raw skill appears to reflect the growth of testing, not the susceptible pool." That step rests on a model-versus-data comparison which, as built, does not isolate the susceptible-pool channel and is not matched to the data's design. The conclusion is also stated more firmly than a largely post hoc analysis supports.

---

## 2. Verification of numbers (my own computation from the CSVs)

I recomputed every DerSimonian–Laird pooled value below directly from `s7_seasons.csv`. For each country I took the within-country (partial) Pearson r, used Fisher z with v = 1/(n − p − 3), applied DL τ², and back-transformed with tanh. The testing subset rule I used was: valid B and T, and at least 6 seasons per country. Other values were read from the CSVs and checked against the macros and the rendered PDF.

| # | Quantity (location) | Paper | My value / source | Match |
|---|---|---|---|---|
| 1 | Raw proxy, original protocol, 30 countries (Abstract, Table 2, Table 3 H1) | 0.45 [0.30, 0.57] | 0.449 [0.305, 0.573], k=30 (recomputed) | yes |
| 2 | Raw proxy, main protocol (Abstract, Table 2) | 0.35 [0.21, 0.47] | 0.349 [0.213, 0.471] (recomputed) | yes |
| 3 | Raw mean incidence, original / main (Table 2) | 0.49 / 0.54 | 0.486 [0.323, 0.621] / 0.537 [0.342, 0.688] | yes |
| 4 | Proxy given year, original / main (§4.4, Table 2) | 0.21 [0.07, 0.35] / 0.15 [0.01, 0.29] | 0.215 [0.067, 0.353] / 0.154 [0.012, 0.290] | yes |
| 5 | Proxy given B and year, original (Abstract, Table 1, Table 2) | −0.04 [−0.25, 0.18] (24) | −0.038 [−0.252, 0.179], k=24 (recomputed) | yes |
| 6 | Proxy given B and year, main (Table 1, Table 2) | −0.02 [−0.23, 0.19] (23) | −0.024 [−0.233, 0.188], k=23 | yes |
| 7 | Proxy given B, original / main (H3) | 0.04 [−0.22, 0.28] / 0.00 [−0.22, 0.23] | 0.036 [−0.217, 0.285] / 0.003 [−0.221, 0.227] | yes |
| 8 | Mean incidence given B and year, original / main (Table 1) | −0.29 / −0.21 | −0.287 / −0.210 | yes |
| 9 | Ĝ given B and year, main / original (Table 1) | 0.38 [0.13, 0.58] / 0.24 [−0.01, 0.46] | 0.376 [0.132, 0.577] / 0.239 [−0.007, 0.459] | yes |
| 10 | Model, proxy given B and year, original protocol, coupled / null (Abstract, Table 1) | 0.45 / 0.45 | `s8_sim_fullseason.csv` endotest 0.45, nocoupling_endotest 0.45 | yes |
| 11 | Model raw, original protocol, coupled / null; main protocol given B and year (Table 1) | 0.60 / 0.51; 0.22 / 0.09 | 0.60 / 0.51; 0.22 / 0.09 | yes |
| 12 | Backtest ΔMSE for the proxy, mean incidence and Ĝ; 84 seasons, 26 countries (H4, Table S21) | −0.001 [−0.046, 0.041]; 0.011 [−0.080, 0.117]; 0.027 [−0.004, 0.058] | Recomputed from `s9_backtest.csv` with seed 47: identical | yes |
| 13 | Holm-adjusted p (Table 3) | 0.007, 0.121, 1.000 | Recomputed from raw p: 0.007, 0.121, 1.000 | yes |
| 14 | Prospective power 0.90 for an effect of 0.04 (§4.6, protocol) | 0.90 | `s9_power.csv` 0.898 (but see M5: the computation is wrong) | arithmetic yes, substance no |
| 15 | Equivalence 90 % intervals (§4.5) | (−0.19, 0.19); (−0.18, 0.25) | `s8_equivalence.csv` (−0.186, 0.192); (−0.177, 0.247) | yes |
| 16 | Falls in r given B: −0.30 [−0.47, −0.12]; −0.25 [−0.44, −0.05] | as stated | `s8_equivalence.csv` | yes |
| 17 | Lag-bias-corrected previous-season size given year: 0.10, 0.06; given B and year: 0.11, −0.09 | as stated | `s8_lagbias.csv` 0.101, 0.059; 0.107, −0.095 | yes |
| 18 | Mixed model, original protocol given year: mean incidence 0.23 [0.11, 0.35]; proxy 0.15 [0.03, 0.27] | as stated | `s10_mixed.csv` 0.233 [0.114, 0.351]; 0.150 [0.032, 0.268] | yes |
| 19 | Testing growth 2.1-fold and 4.4-fold, 24 countries (§4.5) | as stated | `f5_fold_change.csv` medians 2.10 and 4.38, n=24 | yes |
| 20 | Canada r = 0.51, 13 seasons, 12k → 133k (§4.1) | as stated | 0.507, 13 seasons, 12 401 → 132 247 | yes |
| 21 | Persistence: proxy given previous size 0.34 [0.16, 0.50] / 0.34 [0.07, 0.57]; given B and previous size 0.31 (15) / 0.23 (10) | as stated | `s7_pooled.csv` | yes |
| 22 | Hashes of the frozen file and script (protocol, §4.6) | 9fbcd197…, 596223da… | `sha256sum` of the current files: identical | yes |
| 23 | Ĝ < 0 in "80 % and 96 % of seasons" (§4.4, 30 countries) | 80 %, 96 % | From `s7_seasons.csv` (30 countries): **74.9 % (original) and 92.2 % (main)**. The macros `\FallRS` and `\FallMain` come from the stage-4 15-country file `s4_seasons.csv` | **no (stale)** |
| 24 | Held-out Ĝ test, "permutation p 0.99" (§4.4) | 0.99 | Stage-9 file gives `ZMainHoYrGPs` = 0.94; 0.99 is the older stage-5 macro | **inconsistent** |
| 25 | Subtype: "B seasons less well than A (0.26 against 0.35)" (§4.4) | 0.26 vs 0.35 | `s8_subtype.csv`: original protocol B 0.26 vs A 0.44; main protocol B 0.21 vs A 0.35. **The text pairs values from different protocols** | **no** |

Overall: the 22 core numbers I checked reproduce exactly from the CSVs, and the macros match the CSVs. Items 23–25 are stale or mismatched values in the text.

---

## 3. Theory: algebra check

I checked every algebraic step by hand and in SymPy:

- **Moments (2.4), Theorem 1 limit (2.5):** correct, including b > 0. Var(y) = μ_y + ρ²s² and Cov = ρ²ms².
- **Drift condition:** the threshold C = 1 + 2ι/(1 − m) is correct. The V₂ argument is fine.
- **Proposition 1:** numerator minus denominator = −(1 − m)q − 1/μ_y < 0, and λ∞ = m ⇔ μ_y = m/(1 − m). Correct.
- **Equation (2.6), and λ∞ = m at ι = m:** correct.
- **Proposition 2:** ∂λ∞/∂ι has numerator (1 − m)(1 + m)(2 + m) > 0. ∂λ∞/∂m has numerator ι(m² + 2m + 3) + m² + 2 > 0. The limits m/(2 − m²) and 1 are correct. Minor point: at ι = 0 the chain is absorbed, so "at ι = 0" should read "as ι → 0⁺".
- **Corollary 1:** correct.
- **Theorem 2, per-week form (2.8):** correct, given conditional independence of y_t and y_{t+1} given x_t.
- **Corollary 2:** λ_t = A_t m_t + I_t holds identically.
- **Proposition 3:** linear recursions with initial mean and variance ∝ ι give μ_t, V_t ∝ ι. Correct.
- **Proposition 4:** the exact recursion and the small-lag approximation are both correct.
- **Discussion claim that λ_t rises with ρ:** correct. The numerator of (2.8) does not depend on ρ and the denominator decreases in ρ.

There are no errors in the theory. Minor presentation issues:

- (i) §2.1 mixes mass-action βSI with the frequency-dependent m_t = β_t S_t/N.
- (ii) Theorem 2 is about a ratio pooled across seasons, whereas the statistic analysed is a single-season average of 12- or 30-pair ratios. The authors say so, but the abstract's "pooled over seasons, this multiplier estimates…" could be misread as describing ⟨λ̂⟩ itself.
- (iii) The cover letter's "so it rises with imports at fixed transmission" is proved only for the stationary case (Proposition 2). In the non-stationary case (Proposition 3) λ_t → 1 + G_t, which is below 1 on a decline.

The theory is, as the authors acknowledge, an application of classical moment calculations. On its own it would not carry a JRSI paper. Its value lies in how it is used to interpret the data, which makes the issues below decisive.

---

## 4. MAJOR issues

### M1. The model-versus-data contrast that carries the headline does not test the susceptible-pool channel
*(Abstract lines 18–22; §4.3; §4.6 "If the proxy carried the information that the model gives it, our adjustment would not have removed it"; Conclusion)*

The headline contrast is under the original influenza protocol: model 0.45 after B and year, versus data −0.04 [−0.25, 0.18]. But the paper's own simulation shows that this model association is **not pool information**:

- Under this protocol the proxy tracks the true pool only weakly: lam_S = 0.24 coupled and 0.22 null.
- It keeps the same 0.45 after adjustment **with or without** coupling.
- In §4.3 the authors say it predicts size "through the early growth of the epidemic", because the last window ends one week before onset.

So the contrast establishes that, in the data, ⟨λ̂⟩ does not carry the early-rise signal that a model with highly regular epidemic timing gives it. It does not establish that the data's raw skill "reflects the growth of testing, not the susceptible pool". The early-rise channel depends on how regular onset timing is relative to a fixed country-specific "typical onset" week. The model has fixed sinusoidal forcing; real influenza onset varies by several weeks between years. Timing regularity was never calibrated, and the dynamic-onset data analysis gives a raw 0.08.

Under the pre-specified main protocol, the only protocol in which the model signal comes from the pool (through coupling), the contrast is 0.22 against −0.02 [−0.23, 0.19]. The upper limit only just excludes 0.22, and the null-model value of 0.09 is well inside the interval.

**Fix (analysis and writing):**
- (a) Present the main-protocol contrast as the pool-relevant test, and state that the original-protocol contrast concerns the early-growth channel.
- (b) Calibrate year-to-year onset variability in the model to the data, for example with a year-specific phase shift of forcing whose SD matches the observed SD of onset weeks, and report how the original-protocol model value changes.
- (c) Rephrase the abstract and conclusion. Suggested wording: "after adjustment, the proxy retains none of the association that a model attributes to early epidemic growth or to depletion".

### M2. The model's per-site mean is not on the same design as the data's pooled estimate, so "an interval that excludes the model value" is not a valid test
*(§4.6; Table 1; Abstract)*

The comparison sets a DL random-effects pooled correlation across 23–24 heterogeneous countries against an unweighted mean of per-site r over 200 identical sites. The two estimands are similar in principle (both average within-unit correlations), and the difference between mean r and tanh(mean z) is small. The designs, however, differ in ways that bias the data towards zero and make its interval the wrong reference:

1. **Seasons per unit.** The model uses about 23 seasons per site, with no 2020–2022 exclusion and no missing weeks. In the testing subset the data have a median of about 8 seasons (range 6–16), and the partial correlations use 2 covariates. With n = 6–7, residual degrees of freedom are 1–2 and per-country r ranges from −0.86 to +0.87 (my recomputation). Small-n partial correlations are biased towards zero and extremely noisy.
2. **Count level.** Model assessment weeks have a median of 20 (original) and 45 (main) reports per week. In the data, the median over countries of each country's median ⟨I⟩ is **9.8** under the original protocol, and a quarter of countries are below 3.9 per week (my computation from `s7_seasons.csv`). The paper's own Table S18 shows bias and undefined blocks at 1–2 per week. By Corollary 2 (the 1/(ρμ_t) term in A_t), at these counts ⟨λ̂⟩ is largely a measure of count level. Adjusting for B, which correlates 0.78 with log mean incidence, will then remove most of the proxy's variance in low-count countries even if a pool signal exists.
3. **Heterogeneity.** All model sites share one parameter set: one seasonality and temperate-like forcing. The data include tropical, weakly seasonal countries (Cambodia, Lao PDR, DR Congo, Togo, Cameroon, Bangladesh, Nepal), which also contribute some of the most extreme country-level values.
4. **Structural uncertainty.** The model value is treated as a known constant. It is one arbitrary parameterisation, not fitted.

**Fix (analysis):** run a design-matched simulation. Generate 24 sites matching the data country by country in number of usable seasons, assessment-week count levels (via ρ), missing seasons and the 2020–2022 gap. Ideally drive specimens with each country's observed specimen trajectory. Then apply the identical DL pipeline and report the **sampling distribution of the pooled estimate** (for example 500 replicate panels). The relevant statement is whether −0.04 (or −0.02) is in the lower tail of that distribution. With about 8 seasons, 2 covariates and about 10 reports per week, I would not be surprised if the model's pooled estimate fell to 0.2–0.3 with an interval reaching zero. That would materially weaken the conclusion.

### M3. The model's B adjustment does not mimic the data's, and there is no "testing-artefact" alternative model showing that the proposed explanation reproduces the data
*(§3.4; §4.3; §4.6; Limitations bullet 2)*

In `s8_sim_fullseason.py` the reporting fraction rises **linearly** in time, and specimens are Poisson(trend × (300 + 4y)) with negligible Poisson noise at these counts. Consequences:

- A linear year term removes essentially all of the testing trend. In the model, the proxy given year (0.45) equals the proxy given B and year (0.45). B adds nothing.
- In the data, year alone leaves 0.21 [0.07, 0.35], which **already excludes 0.45**, and B removes the rest.

So the model's testing process lacks the very feature that makes B matter in the data: non-linear, country-specific, step-like changes in testing (multiplex panels, post-2020 integration of influenza with SARS-CoV-2 testing) that move B, T and positive counts together. Positives are also not constrained by specimens in the model.

There is no simulation in which the pool does **not** inform size (or is fixed) while testing grows and responds as in the data. Such a run would show that the alternative explanation yields raw ≈ 0.35–0.45, given year ≈ 0.2, given B ≈ 0, and mean incidence given B < 0. The "null" scenario is only a null for depletion coupling: the pool is redrawn U[0.45, 0.65] each year and still drives size (r = 0.75). Calling it a "null" invites misreading.

**Fix (analysis and writing):**
- (a) Add a testing-artefact scenario with a non-informative pool (constant S at onset, or size driven by a strain factor) plus country-like testing trajectories, and show which of the data's patterns it reproduces.
- (b) Add a scenario where testing has non-linear country-specific steps, to show how much real pool signal survives B adjustment when B carries such shocks.
- (c) Rename "Null" to "Uncoupled", or similar.

Until this is done, "reflects the growth of testing" is inference by elimination. The Limitations sentence "the model shows how much for its own testing process, but not for the data's" directly undercuts §4.6's "our adjustment would not have removed it".

### M4. The headline rests on post hoc analyses, the protocol order changed after results, and the abstract does not say so
*(Abstract; §3.2 last sentences; §3.3 "Primary claims"; Table 3; Table S22)*

- The original protocol was promoted to co-primary **after** the main results were known, and is now reported first. The headline −0.04 vs 0.45 is under this promoted protocol.
- The B adjustment, the model comparison, the coupled simulation, the forecasts and the Holm family are all post hoc. The Holm family was itself defined after the results, partly in response to reviews, so its multiplicity control is nominal.
- The only pre-specified confirmatory test (held-out Ĝ given year) failed.
- Under the pre-specified protocol and its pre-specified comparison (H2, main), the proxy is significantly **worse** than mean incidence: −0.19 [−0.33, −0.01], unadjusted p = 0.024. "No better than" understates this.

The disclosure in the methods and ESM is honest and commendable. But the abstract and conclusion present the B-and-year contrast as a finding, with no qualifier.

**Fix (writing):**
- State in the abstract that the testing adjustment, the model comparison and the forecasts were added after the main results.
- Lead the abstract with the pre-specified main protocol, or give both protocols' adjusted contrasts.
- Report that the proxy given B and year is equivalent to zero within ±0.2 under the main protocol but **not** under the original protocol (90 % interval −0.18 to 0.25). The abstract's "≈0" is under the protocol where equivalence fails.

### M5. The prospective test is mis-powered and the freezing procedure is not coherent as written
*(§4.6; §3.3; protocol "Power" and "Frozen forecasts"; `s9_prospective.py` `power()` and `freeze()`)*

1. **Power is overstated about twofold.** `power()` uses the SD of single-season differences (0.117) divided by √(3 × 30). That treats 90 seasons as i.i.d. and equally weighted. The primary statistic is a country-mean of country-means, bootstrapped over countries. The backtest's own country-bootstrap SE for M1 is **0.022** with 84 seasons in 26 countries (my recomputation). Scaled to 30 countries × 3 seasons this gives an SE of about 0.021 and **power ≈ 0.47** against an improvement of 0.04, not 0.90. With 20 or 15 countries, power is about 0.33 and 0.26.
2. **The number of seasons and countries is optimistic.** Only 1 forecast (Germany) could be frozen for 2026–27, because most onsets had passed. The backtest averaged about 17 forecastable seasons per year, and the B requirement restricts the testing sample to about 24 countries. In practice the decision will rest on about 2 seasons × 15–25 countries.
3. **The effect size is not anchored.** No effect size is derived from the model. What ΔMSE would a partial correlation of 0.45 (or 0.22) imply, given a baseline MSE of 0.49? Computing this from the model would turn the backtest into a test of the model's prediction rather than an underpowered null.
4. **Freezing mechanics.**
   - `freeze()` always writes `s9_frozen_predictions.csv` and overwrites `s9_frozen_hash.txt`. Re-running "the same unchanged code" for each country would overwrite the earlier frozen file unless it is renamed by hand, yet `evaluate()` globs `s9_frozen_predictions*.csv`.
   - The protocol is titled "registered protocol" and "Frozen 13 December 2026". The manuscript and ESM say "to be registered", and the cover letter says "[to be registered publicly before submission]". The hashes are not yet externally time-stamped. Germany's onset is 21 December 2026, so registration must precede it.
   - Germany's forecast is described as made "at the end of its assessment period" (31 August), but it was frozen in December with data to 7 December. This is harmless for the outcome but inaccurate.

**Fix:**
- Compute power from the country-bootstrap SE, or by simulation from the backtest's country-level differences, with realistic K and seasons.
- Anchor the effect size to the model.
- Make `freeze()` write dated, uniquely named files and append to a hash log.
- Register the protocol (OSF or similar) before 21 December 2026, and make the documents consistent.
- If power stays below 0.8, say that the prospective test can only detect large effects.

---

## 5. Other substantive points (MINOR)

**m1. Backtest: no parameter look-ahead, but design-level look-ahead.** I read `s9_prospective.py` line by line.
- Training is restricted to seasons with onset + 52 weeks ≤ forecast time.
- P_known uses positives only to the end of the assessment period.
- No training or target season has an incomplete outcome window (checked).

The backtest is therefore free of *parameter* look-ahead. However:
- (i) the typical onset week, the usability rules, the protocol choice, the shared-slope specification, log⟨I⟩ and P_known were all fixed with the full data or after seeing backtest results (disclosed);
- (ii) the FluNet export is a revised vintage, so B and positives are not real-time values;
- (iii) check X2 is tautological: it filters on a condition and then checks the same condition, so it can never fail.

Call it "pseudo-out-of-sample", and replace X2 with a meaningful check, for example on the maximum data date used per forecast.

**m2. Table 2 mixes samples.** Raw rows use 30 countries; the B rows use 24 and 23. Within the testing subset the raw proxy is already 0.33 (original) and 0.25 (main) (macros `ZRSAllTRawLam`, `ZMainAllTRawLam`). The visual drop 0.45 → 0.04 overstates the adjustment's effect; the same-sample drop is −0.30, which the text reports correctly. Add a "Raw, testing subset" row to Table 2 and Table 1.

**m3. Lag-bias correction is applied to the data but not to the model** (Table 1, "Previous season's size"; §4.6). The data's −0.09* and 0.11* are corrected (observed −0.34 and −0.17). The model's −0.25 and −0.47 are uncorrected per-site partial correlations, which carry the same small-sample lag bias (smaller with about 23 seasons, but not zero). Either apply the same null to the model or drop the comparison. In addition, "the model's negative association … was not seen once the lag bias was removed (−0.09)" is awkward because −0.09 is itself negative. Say "was much weaker (−0.09, 7 countries)".

**m4. Model B adjustment is fragile.** In the coupled model under the main protocol, the proxy is 0.18 raw, 0.44 given B and 0.22 given B and year: B acts as a suppressor. Report and explain this; it shows that the "same adjustment" behaves very differently in model and data.

**m5. "Pre-season tests tracked pre-season counts at least as closely as in the data (r = 0.84 … against 0.78)"** (§4.3). This holds under the main protocol only. Under the original protocol, which carries the headline, the endotest scenario gives I_B = 0.74, below 0.78. State both.

**m6. "About as large as the model predicts"** (Discussion, ¶2). True under the original protocol (0.45 vs 0.60/0.51). Under the main protocol the data's raw 0.35 is about twice the coupled model (0.18) and far above the null (0.03). This is itself evidence of an extra (testing or level) channel and should be said.

**m7. Selective reporting of the mixed model** (§4.4). Only the original protocol is quoted (proxy 0.15 [0.03, 0.27]). Under the main protocol the proxy's mixed-model slope given year is 0.03 [−0.08, 0.15], with mean incidence 0.21. Report both. Note also that the mixed model uses 27 countries with B where the correlations use 23–24.

**m8. "Countries that were not in their data"** (Discussion). The held-out countries were defined by having 7–9 complete seasons, not by being absent from the 27 countries of Rypdal & Sugihara and Deyle et al. (2016). List the overlap, or rephrase as "countries outside the main set".

**m9. Equivalence margin.** ±0.2 is described as "the smallest correlation that would rank seasons usefully", but it was chosen post hoc. Justify it, for example by its implied ΔMSE, or mark it as post hoc.

**m10. Abstract wording.**
- "A model of the weeks between outbreaks … predicts 0.45": the coupled model is a full multi-year SIR-type model, not model (2.1).
- "a dengue-style protocol (0.35), as originally reported": the original paper did not report influenza under the dengue protocol.
- The protocol of "−0.04 [−0.25, 0.18]" is not named.

**m11. Missing literature.** The discussion of within-country trends and testing would benefit from:
- the critical-slowing-down literature behind lag-1 autocorrelation indicators (e.g. Scheffer et al. 2009, *Nature*);
- influenza season-size and seasonal forecasting work (e.g. Shaman & Karspeck 2012, *PNAS*; Reich et al. 2019, *PNAS*);
- the relation between growth rate and reproduction number for the "weekly growth factor is not R" remark (Wallinga & Lipsitch 2007, *Proc. R. Soc. B*);
- work on changing test volume and positivity in sentinel or laboratory influenza surveillance, as context for B.

Reference [10] (Ecology Letters 2026, e70499) should be checked against its DOI before submission.

**m12. Low-count seasons are lost non-randomly.** Windows with zero positives drop 4 (original) and 20 (main) seasons, and these are the low-count seasons. Together with M2(2), consider a sensitivity analysis restricted to countries with median ≥ 10 reports per week in assessment weeks. If the B-adjusted proxy stays at zero in high-count countries, the conclusion is much stronger. If it rises, the count-level explanation in M2 applies.

**m13. Within-country correlation over trending series with 6–16 seasons and a linear year term.** As a further robustness check, consider first-differencing (Δsize vs Δproxy) or a log-positivity outcome with a B-adjusted proxy. The positivity analysis (11 countries, main group only, from the stage-4 analysis) should be extended to all countries with valid specimens.

---

## 6. INCONSISTENCIES, STALE CLAIMS AND TYPOS

1. **§4.4, first sentence.** "Ĝ < 0 in 80 % and 96 % of seasons" comes from the stage-4, 15-country file (`s6_make_tables.py` reads `s4_seasons.csv`, analyses `RS_flu_windows`/`main`). For the 30 countries of §4.4 the values are **75 % and 92 %**. Recompute the macros from `s7_seasons.csv`. §2.4 cites §4.4 for this.
2. **§4.4 "Type and subtype".** "0.26 against 0.35" pairs the original-protocol B value with the main-protocol A value. Use 0.26 vs 0.44 (original) or 0.21 vs 0.35 (main).
3. **§4.4, held-out test.** "permutation p 0.99" uses the stage-5 macro `\PRHoldGPerm`; the stage-9 `s7_pooled` value for the same quantity is 0.94. Use one, and say which null.
4. **Figure 3b vs text.** §4.5 cites "(H3; table 2, figure 3b)" for the 23-country value 0.00 [−0.22, 0.23]. But `f5_trends.py` plots the **15 main countries** (stage-4 `s4_pooled`, `s4b_trend_partial`), with the given-B panel restricted to group = "main" (11 countries). The figure therefore does not show the H3 numbers. Either redraw panel b for all countries with both protocols, or reword the citation.
5. **§4.4 "Both held with HKSJ intervals, both permutation nulls and log size (ESM section S7)".** S7 is the earlier 15-country robustness section. The 30-country checks are in S12 and Table S16.
6. **Limitations.** "Countries contribute 7–23 seasons", but under the original protocol the minimum is **6** (`s7_seasons.csv`), and the testing subset includes countries with 6 seasons.
7. **Registration status.**
   - Protocol PDF: "registered protocol", "Frozen 13 December 2026".
   - ESM S15: "to be registered on a public registry before the first onset".
   - Table S22: "Prospective (to be registered)".
   - Cover letter: "[to be registered publicly before submission]".

   Harmonise these.
8. **Cover letter.** "Seven primary tests are reported with Holm's adjustment" omits that the family was fixed after results; add this. "Forecasts … are being frozen" is reasonable. "It rises with imports at fixed transmission" is proved only in the stationary case.
9. **ESM table order.** Table S16 (p. ~17) appears before Tables S14 and S15 (pp. ~22–23). Fix float placement.
10. **ESM internal jargon.** "Every Stage 9 pooled correlation…" (Table S16 caption) and "the Stage 8 adjustment" are project-internal stage labels. Remove them.
11. **§2.1 notation.** βSI (mass action) is followed by m_t = β_t S_t/N (frequency-dependent). Pick one.
12. **Proposition 2.** "from m/(2 − m²) at ι = 0" should be "as ι → 0⁺": the theorem assumes ι > 0, and at ι = 0 the chain is absorbed.
13. **Placeholders still in the text.** Data accessibility ("[to be made public and archived with a DOI before submission]"), Declaration of AI use ("[To be completed by the author…]"), Authors' contributions ("[To be updated if co-authors are added]"), and the cover letter ("[date of submission]", "[Suggested reviewers…]"). These must be resolved before submission; JRSI requires an AI-use statement.
14. **Table 1 caption.** "mean over 200 sites" for the model and "pooled r (countries)" for the data should explicitly say that the estimators differ (unweighted mean r vs DL tanh(z̄)), and give the model's per-site p05–p95.
15. **§4.6.** "Forecasts frozen with the same code at the end of each country's next assessment period": Germany's assessment ended 31 August 2026, but it was frozen in December. Say "after the end of its assessment period and before onset".
16. **Theorem 2 vs the statistic used.** Consider adding a sentence to the abstract or §2.4 that the limit is of the across-season pooled ratio, not of ⟨λ̂⟩ for one season.

---

## 7. Fixable vs. inherent

**Fixable by further analysis or writing**
- M1: reframe; calibrate onset variability; present the main-protocol contrast as the pool test.
- M2: design-matched simulation with DL pooling and a sampling distribution.
- M3: testing-artefact and step-testing scenarios; rename "Null".
- M4: rewrite the abstract and conclusion to flag post hoc status and protocol order.
- M5: recompute power; anchor the effect size; fix freeze file handling; register now.
- m1–m13 and all items in §6.

**Inherent (can only be disclosed)**
- Most analyses supporting claim (3) are post hoc, and the original protocol's promotion to co-primary happened after the results. Pre-registration cannot be restored.
- Few seasons per country (6–16 with specimen data), low counts in many countries, and the overlap with the original data before 2016.
- FluNet is a revised vintage; true real-time B and positives are unavailable for the backtest.
- The coupled model is one illustrative parameterisation, not fitted. Any model–data contrast is conditional on it.
- The prospective test will have modest power with at most about 2 usable seasons in the 3-season window.

---

## 8. Recommendation

**Major revision.**

The theory is correct and useful. The replication of the raw association, the finding that mean incidence does as well, and the failure to improve forecasts are solid: I reproduced the key numbers exactly. The empirical transparency is exemplary.

The central interpretive claim, that the proxy's skill "reflects the growth of testing, not the susceptible pool", is not yet supported:

- the decisive model contrast is made under a protocol where the model's signal is early growth, not the pool;
- the model is not matched to the data's design (seasons per country, count levels, heterogeneity);
- the model's testing process makes the B adjustment equivalent to a linear trend, unlike in the data;
- the alternative (testing-artefact) model is never shown to reproduce the data;
- the prospective test is about half as powerful as claimed.

All of these are addressable. If the design-matched simulation (M2) still places the data's adjusted estimate in the far lower tail, and a testing-artefact scenario (M3) reproduces the data's pattern, the paper would be a valuable and publishable correction to a widely used proxy. If not, the conclusion should be weakened to: "in these data the proxy adds nothing beyond mean incidence, testing and trend, and does not improve forecasts". That statement is already well supported and still worth publishing.

**Likelihood of being sent out for review at J R Soc Interface:** moderate, about **50–60 %**.
- *For:* it critically examines a high-profile Nature Communications method that others have adopted as a susceptibility measure; it combines probability theory with surveillance data, squarely in the journal's interface remit; it is rigorous and reproducible, with open code and frozen forecasts.
- *Against:*
  - the theory is self-described as an application of classical results;
  - the paper is long and dense, with many post hoc layers that an editor may see as a negative-results replication better suited to a statistics or epidemiology methods journal (e.g. *Epidemics*, *PLoS Comput. Biol.*, *Stat. Med.*);
  - the placeholders (AI declaration, data DOI, protocol registration) must be resolved or the submission may be returned without review;
  - it is single-authored, with no field affiliation, which matters less than content but can affect triage.

Tightening the abstract around the pre-specified protocol, and adding the design-matched simulation before submission, would materially improve the odds.
