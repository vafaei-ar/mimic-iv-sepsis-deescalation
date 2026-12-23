# Independent review before manuscript reconstruction

Date: 2026-12-23. Status: computational verification requested; independent collaborator sign-off pending.

## Central scientific claim

In the fixed historical MIMIC-IV cohort, extending recorded antibiotic history from 48 to 72 hours reduced the effective sample size of the absence-of-broad-coverage group by approximately 39–52% under both clinical cutoffs. Paired uncertainty supports the overlap deterioration, whereas the paired mortality changes remain imprecise. The temporal audit supports this interpretation, but neither proves causal bias nor identifies an unbiased specification. The investigation is post hoc. Do not label it prespecified or claim that an hour-48 trial has been emulated.

## Computational verification

The separate verification script checks SHA256 digests of all 23 aggregate artifacts published by BQTQHT2C, BA1517ND, 807550HA, 3M6GG3CA and N9XP2B6K. It verifies the private WP2a checkpoint and historical admission-level alignment. Independently implemented ridge objective/preprocessing, standardized differences, weighted risks, effective sample sizes, propensity quantiles, weight quantiles, and patient-disjoint AUC are compared against all 32 model-target combinations and every variable-level balance row. Replay the original 1000 cluster bootstrap seeds and compare all original model and paired interval summaries against fixed numerical tolerances. No additional specifications, outcomes, seeds, causal estimands or patient-level outputs. Separate implementation uses the same SciPy optimizer and constructed features. It is computational cross-checking, not independent human review. Digest checks for WP1/WP2a/WP3/WP4 do not independently reconstruct those raw-data calculations. Review any discrepancies before changing the manuscript.

## PSU source-code review (not collaborator confirmation)

Reviewed `scripts/audit_psu_ps_balance.py` (blob 4d978a1ccc83a98a7fd8e05c89ee38714eacfaa5), `scripts/audit_psu_final_outcome_freeze.py` (e2fdbcef78595141faa390d8e265adcbcbd37eda), `scripts/run_psu_point_estimates.py` (e57060f3a47b925145f31bc3aa0647e448ebd6d3), and `scripts/check_psu_publication_parity.py` (c4bc373b2c0da4b6af4daae28c2da14e28259d64).

| Domain | Observed PSU code | Independent collaborator check |
|---|---|---|
| Population | Distinct sepsis encounter patient/encounter pairs; source table supplies inclusion | Confirm sepsis phenotype, adult inclusion, calendar period, source table grain and repeat encounters; no assumption of identical MIMIC eligibility |
| Anchor | First qualifying broad prescription timestamp within first 24h from admission date midnight | Confirm actual time precision, route and broad drug code mapping |
| Landmark | Discharge and death dates strictly after date(anchor+96h), or null | Confirm null discharge/death handling and completeness; date-level boundary differs from MIMIC |
| Exposure | Inclusive date-span overlap: prescription start date <= date(anchor+96h) and end date >= date(anchor+72h); missing end treated same-day | Confirm this is intended, not half-open hour-level overlap or verified administrations; assess same-day and route limitations |
| Stability / microbiology / ICU | Shown eligibility SQL contains no MIMIC-like ICU, culture-availability, active pressor-free or 48–72 broad-coverage filters | Confirm no equivalent upstream restriction in source phenotype; if present document it |
| Covariates | Age, sex/race, comorbidities, HF/CKD, timed lab/vital summaries and date-span pressor proxies; no analogous eight interval-history covariates | Confirm complete model dictionary and measurement/missingness rules; cannot independently replicate six-cell timing question |
| Mortality | DEATH date within date(anchor+96h) through +30d inclusive, after excluding deaths through landmark date | Confirm ascertainment and follow-up completeness, including deaths outside index admission |
| Secondary endpoints | Date-based ordered antibiotic burden and discharge proxies; death-to-zero conventions | Confirm observation scope; avoid implying all-setting medication ascertainment |
| Numerical parity | Existing parity script checks 19841 encounters, 5346 absence/14495 presence, 2381 deaths and accepted RD/RR and robustness results | Collaborator independently reruns existing parity check or verifies signed aggregate outputs, including patient count, uncertainty and MED_ADMIN sensitivity |

PSU is a contextual comparison in a different cohort with a different exposure measurement and covariate set, not external validation or a faithful replication of the temporal findings. Do not pool estimates. Do not claim a human has approved this checklist until actual confirmation is received.

## Human verification request

An independent methods collaborator should review the timing diagram, complete six-cell variable dictionary and signed/absolute balance, paired resampling construction, fixed historical support definition, feature imputation, and the selection/observation caveats. A PSU data collaborator (Weiwei, if available) should confirm the definition table against the source extraction and accepted output. Both should identify corrections explicitly and sign/date their review. No external communication has been sent. Keep unresolved items in the manuscript limitations or block the corresponding claim. Do not reopen the empirical plan merely because mortality contrasts are imprecise.
