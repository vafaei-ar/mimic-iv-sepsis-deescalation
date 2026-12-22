# MIMIC-IV antibiotic de-escalation: temporal alignment and methodological revision

**Date:** 2026-12-22  
**Status:** Draft post hoc analysis specification for investigator approval. No new analyses have been run under this specification.  
**Project:** `vafaei-ar/mimic-iv-sepsis-deescalation`  
**Scope:** One bounded methodological investigation, followed by a publication decision.  
**Reference implementation:** commit `b4dbe7fa575bc16557d35c6f79c5cb565fefe20b` (recorded-start sensitivity). Verify the current branch and exact analysis inputs before implementation.

## 1. Scientific objective and rationale

The primary objective of this revision is to determine how the temporal construction of clinical covariates, antibiotic history, and antibiotic exposure classification influences measured treatment overlap, weight stability, and observational mortality estimates.

The intended contribution is methodological, using antibiotic de-escalation as an important clinical application. We do not aim to establish that de-escalation is safe, noninferior, or causally beneficial from the existing landmark comparison.

The original analysis required any qualifying broad-spectrum coverage in hours 48–72 and classified absence of broad-spectrum overlap in hours 72–96 as de-escalation or stopping. Any overlap in the latter window indicated continuation. Follow-up began at hour 96 among patients alive and hospitalized at that time. This definition can classify an admission that stopped at hour 60 as de-escalation and an admission that stopped at hour 73 as continuation. Consequently, a portion of the clinical and antibiotic information described as pre-decision may follow an actual change in therapy. The comparison does not necessarily represent a new treatment decision made at hour 72.

Three mechanisms require separate consideration:

1. Clinical confounding: illness severity, recovery, and prior treatment may influence both prescribing and outcomes.
2. Retrospective measurement: recorded prescription stop times and hospital-wide diagnosis or procedure codes may incorporate information unavailable at the intended decision time.
3. Structural coupling: the same prescription intervals contribute to duration covariates and define treatment classification. This relationship can exist even with accurate timestamps.

The new work evaluates empirical sensitivity to these design choices. It does not identify the magnitude of each bias or establish which specification recovers the true causal effect. AUC changes alone cannot identify instruments or demonstrate bias amplification.

### Existing evidence to preserve

These are previously reported results, not new findings from this plan. RDs are percentage points (absence of broad coverage minus continuation).

| Reference result | Value |
|---|---|
| Original MIMIC-IV cohort | 9,589 admissions, 8,452 unique patients |
| Treatment counts | 1,863 de-escalation/stopping, 7,726 continuation |
| Recorded broad interval spanning hour 72 | 7,254 admissions, equivalent to 93.9% of the continuation group under the implemented overlap rule |
| Original progressive mortality RD, M1 to M4 | −4.14 to +0.84 (M4 95% CI −4.39 to +5.67) |
| Full-cohort ridge interval-history RD | +0.94 (−2.98 to +5.61) |
| Interval-defined common-support cohort | 7,826 admissions: 1,818 de-escalation/stopping, 6,008 continuation |
| Common-support ridge interval-history RD | −1.08 (−3.05 to +1.45) |
| Full versus restricted ridge diagnostics | Max absolute SMD 0.137 vs 0.052, treated ESS 572 vs 1,127, max weight 37.70 vs 4.92 |
| Recorded-start minus interval-history paired RD change | Full: −2.79 (−5.92 to −0.24); restricted: −0.98 (−2.24 to +0.12) |
| Recorded-start max SMD across original M4 terms | Full: 0.557; restricted: 0.480 |
| Penn State contextual comparison | 19,841 encounters, RD −2.56 (−3.61 to −1.55) |

Sources: existing manuscript and Supplementary Tables 2, 4, 13–16; prior aggregate jobs `996X0RVF` and `FFRW4TG4`. Reconcile against the saved full-precision outputs before reporting. Do not overwrite these analyses or reinterpret their original status as prospective.

## 2. Governance and scope freeze

- Obtain investigator approval of this dated post hoc specification and commit it before examining any newly generated results. Record changes with date, rationale, and whether outcomes had already been inspected.
- Work in a dedicated branch and separate output directories. Preserve the submitted manuscript, historical code, and all prior aggregate results.
- Separate the outcome-blinded audit from outcome modeling. Audit code must not read mortality or other outcome columns except the already-established eligibility membership. The historic 96-hour survival/hospitalization criterion remains embedded in that membership. This is not blinding to historical results.
- Use the restricted-data workstation and authorized RunRelay named tasks. Only non-sensitive aggregate tables, diagnostic summaries, figures, and provenance may leave the workstation. Apply site-specific small-cell disclosure rules and complementary suppression where needed.
- Do not choose specifications, subgroup definitions, figure placement, or manuscript inclusion according to the direction or significance of mortality estimates.
- Ask Weiwei to independently verify cohort/exposure parity and the Penn State definitions against the actual executed code, not merely the public documentation. Agreement among AI reviews does not constitute independent validation.

## 3. Work package 1: Outcome-blinded temporal audit (first execution)

### 3.1 Fixed reference and interval rules

Load the existing 9,589-admission analysis cohort. Independently reconstruct qualifying systemic IV broad-spectrum and systemic non-broad prescription intervals using the original medication mapping, route rules, missing-stop assumptions, and boundary conventions. Use hours relative to the original first qualifying broad-spectrum exposure (hour 0). Use half-open coverage intervals [start, stop) and positive-duration intersection with [48,72) and [72,96). Confirm exact consistency with the original code, including imputed stops and treatment allocation.

Do not change `decision_hours` or the eligibility and treatment classification functions to implement an earlier covariate cutoff.

### 3.2 Audit outputs

| Domain | Aggregate output by original treatment group and overall |
|---|---|
| Coverage timing | Coverage at hours 48, 72, 96 under the interval boundary rule; broad intervals crossing each cutoff; exact-boundary stops and starts; imputed-stop fraction; distributions of last broad coverage end before/within 48–96 h and first loss of coverage after 48 h. Distinguish no observed gap, later restart, and no recorded coverage. |
| Continuation heterogeneity | Union hours of broad coverage in [72,96), not summed agent-hours; additionally report agent-hours separately. Mutually exclusive bins: 0, >0–<6, 6–<12, 12–<24, and 24 h (with numerical tolerance for full-window coverage). Report gaps and restarts within the window. |
| Clinical observation | ICU stay overlap at 48, 72, 96 h; ward/non-ICU status when observable; no inferred physiologic stability from absent ICU records. Use all ICU stays in an admission. |
| Covariate timing | For each timed clinical variable, report measurement availability before 48 and 72 h, and the proportion of observed measurements in [48,72) occurring after first loss of broad coverage when observable. Separate missing values from absence of records. |
| Drug classes | Counts and proportions with anti-MRSA, antipseudomonal, other broad, and systemic non-broad coverage in [24,48), [48,72), [72,96). Report class-specific losses and gains, including stopping anti-MRSA while retaining antipseudomonal coverage and vice versa. Do not interpret a prescription gap as clinician intent. Categories may overlap; define denominators. |
| Retrospective fields | Inventory interval ends, hospital-wide code proxies, GCS/FiO2 handling, and data sources lacking order-entry or revision timestamps. Report what can and cannot be temporally verified. |

The first loss of coverage is an operational event, not necessarily a clinical decision. Construct merged union intervals before calculating gaps. If a qualifying order has an assumed stop, flag its contribution and report that timing is uncertain.

### 3.3 Acceptance gate

- Exact reference parity: 9,589 admissions, 8,452 patients, 1,863/7,726 treatment allocation. Compare per-admission classifications locally without exporting identifiers.
- Verify the 7,254 crossing count and that all qualifying crossing admissions are classified as continuation. Investigate any discrepancy before fitting models.
- Validate mutually exclusive coverage-duration bins, nonnegative union durations bounded by 24 h, and correct handling of exact boundary events, multiple simultaneous agents, interruptions, and missing stops using synthetic unit tests.
- Save an aggregate audit, code/definition inventory, and discrepancy report. Review these outputs before proceeding to the six-cell analysis. Amend the specification only for a documented implementation issue, not because of outcome results.

## 4. Work package 2: Six-cell temporal sensitivity (central analysis)

### 4.1 Fixed cohort, outcome, and comparison

Use exactly the original 9,589 admissions, original treatment indicator, and original 30-day mortality outcome starting at hour 96. All six models use the same patients, exposure definition, outcome and ridge-weighted estimation procedure. No changes in eligibility or outcome windows are permitted for this analysis.

| Clinical information cutoff | No antibiotic history | Antibiotic history to 48 h | Antibiotic history to 72 h |
|---|---|---|---|
| Hour 48 | A | B | C |
| Hour 72 | D | E | F (original full interval-based M4 covariate specification, refitted with consistent ridge) |

The six cells isolate changes in information sets as far as the available data allow. They do not isolate causal effects of covariates, and the hour-48 cutoff does not guarantee pretreatment measurement. The original cohort still uses later eligibility and landmark survival information.

### 4.2 Covariate construction and implementation rules

Create a separate `covariate_cutoff_hours` parameter that does not change the original decision, exposure, landmark, microbiology eligibility, or outcome time anchors.

- Keep demographic and other fixed terms identical in all six cells. Inventory retrospective hospital-wide codes explicitly. Retain the same code-proxy policy across the cells for comparability, and report their temporal limitations. Do not relabel them as confirmed pre-decision events.
- Use the existing M4 clinical/diagnostic variable definitions at hour 72. Reconstruct the hour-48 versions from source events, not by renaming the existing hour-72 columns. Preserve the original early window [0,24). Replace the late 24-hour window [48,72) with [24,48), and truncate cumulative windows at 48. Recalculate trajectories, missingness indicators, diagnostic sampling, steroid exposures, and derived severity components with the corresponding cutoff. Include only information available within the specified record-time window. For microbiology covariates, distinguish specimen collection from result availability; retain the original sampling lookback relative to hour 0.
- If a derived term cannot be reconstructed equivalently, mark it and specify a common compatible replacement or omit it in both rows. Do not silently substitute a variable. Model F must reproduce the known ridge M4 result if the full reference specification is retained. If equivalence cannot be achieved, keep F as a separate benchmark and label the harmonized grid as a distinct sensitivity.
- Antibiotic history is the same eight interval-derived variables used in the existing M4 model: systemic and broad agent-hours, distinct drug counts, and anti-MRSA, antipseudomonal, carbapenem and anaerobic coverage indicators. Reconstruct them with intervals clipped to [0,48) or [0,72) using the same definitions as the reference. Verify the exact original start window and medication rules in code before implementation. No-history cells omit these eight terms only, not steroids or other clinical terms.
- Retain recorded-start analyses as separate existing sensitivity comparisons. Do not label recorded starts as verified prescribing decisions or administrations. Do not mix start-only and interval covariates within the six-cell design.
- Produce a machine-readable variable mapping before examining new mortality results. Include source table, time field, original variable name, cutoff-specific counterpart, missingness rule, and temporal-provenance limitation.

### 4.3 Estimation and uncertainty

Use the existing uniform ridge method for all six models, with the exact scaling, missing-value handling, probability bounds, and penalty confirmed from the validated implementation. The prior method minimized mean binomial negative log likelihood plus (0.001/2) times squared nonintercept coefficients, standardized continuous terms, clipped standardized values at ±8, excluded constant terms, and bounded propensity scores at 0.001 and 0.999. Use stabilized inverse probability weights and normalized weighted outcome risks within treatment groups.

Use 1,000 shared patient-cluster bootstrap draws, sampling patients with replacement and retaining all eligible admissions per sampled patient. Refit preprocessing, propensity models and weights in each draw. Record seeds, identical resample membership across cells, convergence, nonfinite values and failures. Require at least 950 jointly complete draws before reporting paired intervals. Do not discard draws because balance or weights are unfavorable. If the success threshold is not met, report the failure and diagnose implementation rather than silently changing the estimator.

Treatment AUC must use shared patient-disjoint folds with fold-specific scaling and imputation. Use the same folds across cells and keep all admissions and repeated bootstrap copies of a patient together. Point-estimate diagnostics should distinguish cross-fitted prediction metrics from full-sample propensity weights. Do not claim that higher treatment AUC is better causal adjustment.

### 4.4 Primary methodological readouts and secondary mortality readout

Primary readouts: treatment assignment AUC, propensity distributions by treatment group, proportions outside [0.05,0.95], ESS in both groups (absolute and relative to group size), weight median/99th percentile/maximum, and balance on included terms and a common reference set (the original full M4 covariates, plus cutoff-specific balance where relevant). Report individual covariates driving imbalance. Reference-set imbalance is descriptive and does not imply every variable is a valid confounder.

Secondary readouts: weighted 30-day mortality in each group, RD and percentile 95% CI, and paired differences in RD between models. Report all six cells regardless of result direction. Where feasible, report paired bootstrap uncertainty for ESS, overlap and weight diagnostics as well as RD. Use diagnostic thresholds as descriptive, not proof of exchangeability or absence of bias.

| Prespecified-for-this-extension contrast | Interpretation |
|---|---|
| B − A; E − D | Contribution of earlier antibiotic history under each clinical cutoff |
| C − B; F − E | Sensitivity to extending antibiotic history from 48 to 72 h with clinical information held fixed |
| D − A; E − B; F − C | Sensitivity to adding later clinical information with antibiotic information held fixed |
| (F − E) − (C − B) | Interaction of clinical and antibiotic information windows on the chosen metric |

These are paired differences between model outputs. They are not treatment effects or isolated effects of confounding, and their intervals are exploratory without multiplicity adjustment. Emphasize weighting diagnostics over a binary test of statistical significance.

### 4.5 Common support and unified progressive adjustment

The full-cohort six-cell grid is the main comparison. If reporting a restricted grid, select membership once per resample using the original full interval-history ridge model F with propensity [0.05,0.95], then refit all six models in that common subset. This preserves the same comparison population across cells within each draw. The known point-estimate reference is 7,826 admissions. Label the restricted population as a different target population from the full cohort. Do not use model-specific restriction for the principal comparisons.

Unify the principal M1–M4 and block-decomposition analyses under the same ridge and patient-cluster bootstrap procedure. Reuse validated aggregate results only after confirming exact model, population, resampling and inference parity. Otherwise refit with shared draws. Preserve the original designated M4 result and historical analysis in the supplement rather than retroactively calling the new analysis prespecified.

### 4.6 Acceptance gate

- Exact full-cohort parity and identical outcome/treatment values across models.
- Reference F reproduces full-cohort ridge RD +0.94 pp, max SMD 0.137 and ESS 572 to reported rounding, and D reproduces the no-antibiotic-history comparison (RD −1.28 pp), if the original specifications and data are unchanged. Restricted F should reproduce n=7,826 and RD −1.08 pp. Investigate differences using full precision; do not force parity by modifying results.
- Tests confirm no timed clinical event after cutoff contributes to a cutoff-specific variable, and no post-cutoff exposure duration is counted. Document that recorded ends and code proxies may still be retrospective.
- Common variable dictionary, all six estimates, balance/weight summaries, paired contrasts, resample diagnostics and data/code provenance exported as aggregate artifacts.

## 5. Work package 3: Exposure and clinical endpoint clarification

Use the outcome-blinded audit to verify feasibility before modeling. Keep these analyses exploratory and bounded.

### Exposure sensitivity

Use the predeclared [72,96) union-duration categories from WP1. Report partial continuation (positive coverage but less than the full window) separately rather than deleting these admissions. The original binary comparison remains the reference. A secondary descriptive comparison may distinguish no overlap, partial coverage and continuous coverage using only this window. Do not classify exposure using survival or treatment after hour 96. Do not fit a three-strategy causal contrast without a separate approved support assessment. Drug-class changes remain descriptive, not new class-specific causal studies.

### Vasopressors

Report ongoing recorded support at hour 96 as clinical status, not a subsequent event. Define new recorded vasopressor initiation after hour 96 among admissions without active support at that landmark. Use the same vasopressor list and interval cleaning as the existing seven-day analyses, with live discharge and inpatient death as competing events. Report eligibility denominators, observation window, events and competing events by treatment group. If weighting this conditional population, document selection and refit the same chosen ridge specification within it, assess overlap and use patient-cluster inference. Do not present this as a causal safety estimate. Conditioning on no ongoing support may select on post-treatment status, and missing ICU records can conceal support.

### Restart

Preserve the original overall restart and descriptive conditional-after-gap proportions. Among admissions reaching a qualifying gap, define entry to the restart risk set at completion of the 24-hour gap and count first restart thereafter until restart, live discharge, inpatient death or day seven. Report time from landmark to risk-set entry, available observation time after entry, restart events and observed person-days at risk, with a descriptive rate per 100 person-days. State that these comparisons condition on post-treatment events and may differ in competing discharge/death and observation. Do not infer equivalent recurrence risks.

Move documented creatinine rise, missing-pair extreme-case bounds, and their measurement caveats to the supplement. Preserve those results. No new kidney endpoint analysis.

## 6. Work package 4: Realigned cohort feasibility only

A longitudinal target trial beginning at hour 48 would answer a different question from the fixed landmark analysis. Do not automatically run one or imply that the six-cell grid produces a corrected causal estimate.

Reconstruct a candidate population using only eligibility information available at hour 48. Verify active qualifying broad coverage at hour 48, feasible hour-48 microbiology and clinical stability rules, and whether ICU location should be required at that time. Do not require later culture status, later vasopressor status, or survival and hospitalization at 96 h. Recover eligible admissions omitted from the original cohort because of events before hour 96. Determine whether early deaths and discharge can be observed and handled without future eligibility conditions.

Before any outcome-effect estimation, specify the target trial protocol: eligibility, time zero, clinically defensible strategies and allowable grace period, treatment deviations, longitudinal time scale, outcome follow-up, discharge/death handling, time-varying confounder definitions and censoring/weighting procedure. Consider clone-censor-weighting or sequential trials only if the data support the required treatment and time-varying histories. Use recorded coverage as a proxy, not a verified clinician decision.

Feasibility deliverables: counts, strategy compatibility and adherence patterns, observation availability, time-varying covariate completeness, early-event ascertainment feasibility, support/weight diagnostics from a clearly defined candidate design, and an explicit limitations report. Numerical thresholds for this new estimand must be approved before its outcome models run. Existing descriptive criteria (maximum absolute SMD ≤0.10 and ESS ≥200 per group) can inform, but cannot by themselves establish adequacy of a longitudinal design.

**Gate:** investigator and independent methods review must explicitly approve a separate longitudinal protocol and its feasibility before any causal-effect run. If the candidate design lacks reliable timestamps, meaningful strategy separation, adequate support, or sufficient confounder information, stop. The methodological paper may proceed with an appropriately limited claim based on the fixed-cohort results. Do not extend the project merely to obtain a favorable estimate.

## 7. Penn State and publication integrity

Retain Penn State as a secondary contextual comparison in the supplement, with its principal mortality result reported briefly in the main text regardless of agreement with MIMIC-IV. It is not an external replication of the ICU decision-time cohort. The model omits all antibiotic-history covariates. Its eligibility, ICU context, coverage and vasopressor requirements, route ascertainment, culture linkage, and calendar-date exposure rule differ from MIMIC-IV. Weiwei should verify these differences against the code that generated the published-intended cohort. Correct the supplementary definitions after verification. A matched reduced-covariate comparison is deferred and is not required for this plan, because covariate harmonization cannot resolve the more fundamental population and exposure differences.

After the analyses, audit public code availability for the exact methods reported. Prepare a stable, accessible release or commit link containing all necessary scripts and documentation without restricted data. Check historical sensitivity analyses and explain their disposition rather than selectively omit inconvenient results. Verify data-use rules and death ascertainment descriptions. Correct stale journal metadata and nonessential tracking parameters. Reconnect Zotero fields to the investigator's actual library and retain accurate AI-use disclosure. Do not alter provenance to conceal AI assistance. Recheck Gupta's correction and the interpretation of Leone's primary endpoint, plus other relevant citations.

## 8. Manuscript reconstruction and decision rules

Do not rewrite the abstract or select the final title until WP1–3 results are available and WP4 feasibility has been reviewed.

The manuscript should present the original analysis as a historical reference, the outcome-blinded temporal audit as the design diagnosis, the six-cell grid as the central post hoc methodological experiment, and the common-support and recorded-start analyses as complementary sensitivity comparisons. Clinical outcomes remain exploratory. Report all planned results even when inconclusive.

| Observed pattern | Warranted interpretation |
|---|---|
| Extending antibiotic history increases treatment discrimination, reduces overlap or destabilizes weights | Evidence that the added recorded history changes measured comparability under this exposure definition. Structural coupling and true clinical confounding remain competing explanations. |
| Extending clinical windows produces a similar pattern | Clinical measurement timing contributes to the observed sensitivity; removal of genuine recovery information is an alternative explanation to post-treatment measurement. |
| Both changes have little effect | The proposed temporal-window mechanism is not strongly supported by these contrasts. Retain and discuss the earlier representation sensitivity without overstating the new findings. |
| Mortality shifts are imprecise despite large diagnostic changes | Emphasize instability and information loss, not demonstrated differences in true mortality effects. |
| Realigned longitudinal cohort is feasible | Decide separately whether a new clinical study is justified. Do not automatically incorporate it into this paper. |
| Realigned cohort is infeasible | Report the feasibility limits and retain the narrower methodological question. |

Provisional scientific question: How do the construction of antibiotic history, the timing of clinical information, and the definition of treatment influence observational comparisons of mortality after early broad-spectrum antibiotic exposure?

Potential working title (conditional on results): *Temporal construction of treatment history and limited overlap in observational mortality comparisons after antibiotic de-escalation in critical illness*. Avoid a finding-oriented temporal claim if the new evidence does not support it.

Main figures should be generated by repository code from validated aggregate data. Prefer a concise temporal design schematic, coverage/classification audit, six-cell diagnostic and mortality comparison, and a focused clinical trajectory display if it adds value. Move historical and secondary details to the supplement. Include a conceptual causal diagram with alternative plausible directions, not a claim that any particular variable is a proven instrument. Preserve all source figures and analyses. Rewrite the abstract last.

## 9. Execution sequence and stop rule

| Stage | Deliverable | Release condition |
|---|---|---|
| 0 | Approved dated specification and variable mapping | Investigator approval; commit before new results |
| 1 | Outcome-blinded temporal audit | Cohort/exposure parity, boundary tests, reviewed aggregate outputs |
| 2 | Six-cell grid and unified principal mortality inference | Reference parity, shared draws, ≥950 joint successes, full diagnostic export |
| 3 | Endpoint and exposure clarification | Denominators and observation-time checks; no causal overclaim |
| 4 | Realigned cohort feasibility report | Separate investigator decision; no automatic effect estimation |
| 5 | Integrated scientific review and independent verification | Reconcile all material values, clarify limitations and public code availability |
| 6 | One manuscript/supplement revision and journal decision | Evidence supports the final claim; all planned outcomes reported |

No multiple imputation program, E-value analysis, full Zhang reproduction, additional drug-class causal studies, or automatic longitudinal trial in this scope. Any proposed change requires a documented scientific reason and investigator approval. Unexpected or nonsignificant mortality results are not a reason to extend the analysis.

The repeated journal rejections did not establish their causes. This plan responds to independently identifiable design concerns, not an assumed editorial explanation.

### Methodological reference anchors for the later manuscript

- Matthews AA, Danaei G, Islam N, Kurth T. Target trial emulation: applying principles of randomised trials to observational studies. BMJ. 2022;378:e071108. doi:10.1136/bmj-2022-071108.
- Cashin AG, Hansford HJ, Hernán MA, et al. Transparent reporting of observational studies emulating a target trial: the TARGET Statement. BMJ. 2025;390:e087179. doi:10.1136/bmj-2025-087179.
- Zhou Y, Matsouaka RA, Thomas L. Propensity score weighting under limited overlap and model misspecification. Stat Methods Med Res. 2020;29:3721–3756. doi:10.1177/0962280220940334.

These references are already present in the manuscript. Verify appropriate primary sources on instrument-related bias amplification and longitudinal grace-period designs before the final revision. The present plan does not constitute a new literature review or a registered protocol.
