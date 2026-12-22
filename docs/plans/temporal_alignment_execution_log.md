# Temporal alignment execution log

## 2026-12-22: WP1 authorization and implementation

The investigator requested that the dated post hoc plan be documented in the repository, then authorized continuation in the project conversation. The exact original plan is preserved at commit `d3592631c2208d9932a3f343e63c8887aefd7860`. This authorization covers the outcome-blinded audit, not a new longitudinal effect analysis.

WP1 reads only the reference cohort identifiers, historical treatment labels and time anchors via an explicit column allowlist. It reconstructs medication intervals and checks exact historical membership counts and admission-level exposure agreement without invoking the legacy mortality-based cohort validator. Historical eligibility includes survival and hospitalization to 96 hours. No new mortality outcomes are read or modeled. The audit examines raw clinical record availability and numeric presence, not the equivalence of corrected/derived M4 features. Exact cutoff-specific covariate mapping and reconstruction parity are required before WP2. The first loss is an observed end of a merged coverage interval after 48 hours; for admissions not covered at 48 it follows a later observed start. It is not a verified treatment decision. Small cells and complementary counts are suppressed; review related releases before publication. The audit does not change eligibility, treatment classification, previous results, or the plan's scientific stop rule.

No outcome-model execution is authorized until the WP1 results and parity checks are reviewed. A separate investigator decision is required for any longitudinal treatment-effect analysis.
