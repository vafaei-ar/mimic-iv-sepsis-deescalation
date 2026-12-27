# Reproduce the structural-coupling manuscript

## What this branch contains

The methodological manuscript is a post hoc extension of the historical MIMIC-IV v5.7 landmark study, not a new target trial or a causal treatment-effect claim. The Penn State comparison is an external clinical assessment using adapted calendar-date definitions, not replication of hour-level structural coupling. See the original [MIMIC walkthrough](mimic_analysis_walkthrough.md) and [Penn State walkthrough](psu_analysis_walkthrough.md) for the historical analyses.

The [dated temporal analysis plan](plans/MIMIC_IV_Deescalation_Temporal_Analysis_Plan_2026-12-22.md), [benchmark amendment](plans/temporal_alignment_wp6_amendment.md), and [execution log](plans/temporal_alignment_execution_log.md) document the sequence, decisions, complete runs, checksums and limitations. The history is retained intentionally.

## Access and environment

Use credentialed MIMIC-IV 3.1 data from [PhysioNet](https://physionet.org/content/mimiciv/3.1/) under its data-use agreement. Penn State inputs require institutional authorization; consult the Penn State walkthrough and institutional data access process. Never transfer patient-level data, restricted checkpoints or source extracts through git or publication artifacts.

From the repository root, use Python >=3.10 and install the project and development dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
python -m ruff check .
```

The completed publication figure jobs used Matplotlib 3.11.1, NumPy 2.5.2 and pandas 2.3.3. This is not a complete frozen environment for every historical analysis. Retain your environment report (`python -m pip freeze`) locally. Paths below are relative to the repository root.

## Historical inputs

Follow the MIMIC walkthrough to run the complete v5.7 source pipeline, repair vital features, and rerun inference. Historical results were generated from the following accepted source directories:

- Base run: `outputs/mimic/mimic_iv_v5_7_final_20260820T003506Z`.
- Corrected vital cohort: base run + `/audits/vital_repair/analysis_cohort_vital_corrected.csv`.
- Corrected inference: base run + `/inference_reruns/final_vital_corrected_final_20260825T010041Z`.
- Source-dependent strict culture, eventual culture-negative and near-discharge sensitivities: base run + `/tables/mortality_sensitivity_analyses.csv`. They use the original model and admission bootstrap, not the newer six-cell ridge model.

The original scripts deliberately pin historical paths. A new run uses timestamped directories. To attempt exact reproduction on an authorized system, map your new base and corrected-inference directories to those expected paths **in a separate local working tree** (without overwriting existing accepted outputs). Compare the cohort, exposure and model parity targets before proceeding.

## Temporal and coupling analyses

Run in dependency order (the numbered steps correspond to the dated plan). Each script uses local data, saves aggregate outputs beneath `outputs/publication_integration/temporal_alignment/`, and checks required upstream parity.

| Step | Entry point | Role |
| --- | --- | --- |
| 1 | `python scripts/audit_temporal_alignment_wp1.py` | Timing, exposure heterogeneity, ICU and measurement audit |
| 2a | `python scripts/validate_temporal_wp2_covariates.py` | Rebuild cutoff-specific covariates and verify historical reference |
| 2b | `python scripts/run_temporal_alignment_wp2b.py` | Six-model grid, historical support and shared cluster bootstrap |
| 3 | `python scripts/run_temporal_alignment_wp3.py` | Coverage, restart and vasopressor risk sets |
| 4 | `python scripts/audit_temporal_alignment_wp4.py` | Hour-48 feasibility |
| 5 | `python scripts/verify_temporal_alignment_results.py` | Hash checks, separate diagnostic calculation and interval verification |
| 6a | `python scripts/run_temporal_alignment_wp6a.py` | 200 joint permutations and 200 interval simulations |
| 6b | `python scripts/run_temporal_alignment_wp6b.py` | Alternative B and D support populations |
| Figures | `python scripts/plot_coupling_manuscript_figures.py` | 600 dpi PNG/TIFF and vector PDF from verified aggregates |
| Historical sensitivities | `python scripts/export_historical_culture_discharge_sensitivities.py` | Read only the three existing base-run aggregate estimates |

The exact historical WP2a checkpoint is private at `wp2a/local_only/covariates_BA1517ND.csv` (relative to the temporal output root), SHA-256 `eb8ec10be2dad2067fbedf48608d69025a8e250759b335839e3ae896ea0cd2df`. The reconstruction script writes a local job-specific filename. For exact replay, verify the regenerated checkpoint digest and use the canonical filename locally only if the digest matches. Do not redistribute the checkpoint. WP2b, WP5, WP6 and the figure generator retain hard-coded integrity gates; a fresh environment may yield different byte representations. If a digest differs, stop and compare scientific parity and provenance in a separately documented reproduction branch. Do not bypass a gate or silently substitute hashes. Exact external reproduction from fresh source data has not yet been demonstrated. The execution log identifies the original canonical runs, not a claim of independent source reconstruction.

## Main output mapping

- Figure 1: WP1 timing and coverage.
- Table 2 and Figure 2: WP2b full-cohort six-cell diagnostics and historical M4 support.
- Figure 3: WP6a benchmark contrasts and WP2b observed contrasts (bootstrap intervals versus Monte Carlo percentiles).
- Alternative support tables and Figure S3: WP6b and WP2b.
- Supplemental historical endpoints and Penn State: the original publication paths, with distinct estimators and cohort definitions.

The figure generator validates all 12 pinned aggregate digests and the WP5/WP6 gates before plotting. It creates `manuscript_figures_v4/` and its provenance JSON. The figures are not AI-generated images.

## Submission version and repository hygiene

Use a stable exact commit URL in the manuscript after author review. A GitHub archive DOI is not required by the investigator. Do not merge or tag before verifying public-data-free tests and the final revision. The default branch contains the historical workflow until the submission branch is reviewed and deliberately consolidated. All source data and outputs remain local. Public code and approved non-sensitive aggregate results support reproducibility; the legal data restrictions remain in force.

For the original source-dependent sensitivity outputs, if the historical file is missing, report that limitation rather than inventing estimates or treating a new fit as the original.
