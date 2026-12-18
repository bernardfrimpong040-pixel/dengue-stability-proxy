# Licences for data and documents

**Code** (everything in `scripts/` and `build_all.ps1`): MIT licence, see `LICENSE`.

**Derived files** (`data/derived/`, `papers/tables/`, `images/`) are licensed according to the data
they come from. This repository adds no restriction of its own and claims no rights beyond those
the source terms allow.

## 1. Files from simulation and theory only: CC BY 4.0

These files are produced by the scripts alone, with no surveillance data as input, and are released
under Creative Commons Attribution 4.0 International (https://creativecommons.org/licenses/by/4.0/):

`data/derived/s2_theorem_check.csv`, `s2b_sim_sites.csv`, `s2b_sim_summary.csv`,
`s3_theory_grid.csv`, `s3_theory_ranking.csv`, `s3_theory_verdict.csv`, `s6_sim_grid.csv`,
`s6_theory_decline.csv`, `s6_theory_decline_weeks.csv`, `s7_sim_decline.csv`, `s8_small_counts.csv`.

## 2. Files derived from WHO FluNet: WHO dataset terms

All other influenza files (season tables, pooled correlations, matched simulations calibrated to the
FluNet countries, forecasts, and the tables and figures built from them) are derived from WHO FluNet.
Their use remains subject to WHO's terms for datasets
(https://www.who.int/about/policies/publishing/data-policy/terms-and-conditions): use for public
health purposes; do not use them to promote a commercial enterprise; do not state or imply WHO
endorsement; do not misrepresent the data. The raw export (`VIW_FNT.csv`) is not redistributed.
Attribution: WHO, FluNet, 2026, accessed 12 December 2026, with acknowledgement of the countries and
laboratories of the Global Influenza Surveillance and Response System that provide the data.

## 3. Files derived from OpenDengue: CC BY-SA 4.0

`data/derived/s1_opendengue_*`, `data/derived/s2b_multisite_*` and the dengue rows of
`data/derived/s4_*`. The OpenDengue data paper states that the data are available under CC BY-SA and
that adaptations must be released under the same terms (Clarke et al., Sci Data 11:296, 2024,
doi:10.1038/s41597-024-03120-7, Usage Notes). The figshare release of version 1.4 and the
OpenDengue website state CC BY 4.0. CC BY 4.0 allows adaptations to be shared under CC BY-SA 4.0, so
releasing the derived files under CC BY-SA 4.0 meets both statements. Data: OpenDengue version 1.4,
figshare, 2026, doi:10.6084/m9.figshare.24259573 (files dated 10 December 2026, downloaded
12 December 2026). The two raw extracts are included unchanged in `data/raw/opendengue_v1_4/` and
remain under the source licence (CC BY 4.0 as stated by figshare), with attribution to Clarke et al.

## 3a. List of citing works from OpenAlex

`data/raw/openalex/rs2019_citing_2026-12-13.csv` is a download from OpenAlex, whose metadata are
released under CC0; it is included unchanged.

## 4. Files derived from the NOAA Dengue Forecasting Project series

`data/derived/s2b_sanjuan_*` and the San Juan and Iquitos rows of `data/derived/s4_*`. The licence of
the underlying series is not confirmed. These summaries are provided only so that the results can be
checked; the raw series are not redistributed.

## How to cite this software

Frimpong B. 2026 Code and derived data for "Inter-outbreak stability as a proxy for the susceptible
pool: in WHO influenza surveillance its predictive skill could not be separated from growth in
testing". Zenodo. doi:10.5281/zenodo.25385342
