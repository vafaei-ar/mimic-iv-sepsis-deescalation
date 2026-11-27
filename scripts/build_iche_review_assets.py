#!/usr/bin/env python3
"""ICHE reporting audit and figure regeneration; no new treatment-effect fits."""
from pathlib import Path
import json
import hashlib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sepsis_deescalation.config import load_config
import build_nature_figures as base
import build_submission_figures as submission
from publication_figure_common import prepare_progressive_mortality

OUT = Path("outputs/publication_integration/iche_review/assets")
SOURCE = base.BASE_RUN / "inference_reruns/final_vital_corrected_final_20260825T010041Z"
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mort = pd.read_csv(base.HARM / "harmonized_mortality_results.csv")
    prog = pd.read_csv(base.HARM / "mimic_progressive_adjustment.csv")
    m = mort.loc[mort.dataset_analysis.str.startswith("MIMIC-IV primary")].iloc[0]
    ci = pd.read_csv(SOURCE / "tables/ci_death_by_horizon.csv")
    rd = ci.loc[ci.estimand.eq("risk_difference")].iloc[0]
    original = pd.read_csv(SOURCE / "tables/progressive_adjustment.csv")
    for k, v in [("lower_95", m.rd_ci95_low), ("upper_95", m.rd_ci95_high)]:
        if abs(float(rd[k]) - float(v)) > 1e-10:
            raise RuntimeError("Primary interval parity failure")
    reconciled = prepare_progressive_mortality(mort, prog)
    reconciled.to_csv(OUT / "progressive_adjustment_publication.csv", index=False)
    cfg = load_config("config/mimic.yaml")["bootstrap"]
    # Verify the empirical interval directly from saved bootstrap statistics.
    diagnostic_paths = {"primary": SOURCE / "diagnostics/bootstrap_death_by_horizon.csv",
                        "progressive_M4": SOURCE / "diagnostics/progressive_bootstrap_M4.csv"}
    checks = {}
    for key, p in diagnostic_paths.items():
        if not p.exists():
            checks[key] = {"status":"saved replicates unavailable"}
            continue
        d = pd.read_csv(p)
        v = pd.to_numeric(d["risk_difference"], errors="coerce").dropna()
        q = [float(v.quantile(.025)), float(v.quantile(.975))]
        checks[key] = {"n_finite":len(v), "percentile_interval":q,
                       "aggregate_bootstrap_sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
        if key == "primary" and not np.allclose(q, [m.rd_ci95_low,m.rd_ci95_high], atol=1e-10, rtol=0):
            raise RuntimeError("Saved primary bootstrap does not reproduce the designated CI")
    audit = {"purpose":"Harmonize M4 reporting without replacing the primary analysis.",
             "configured_primary_seed":int(cfg["seed"]),
             "configured_progressive_M4_seed":int(cfg["seed"])+103,
             "configured_weighting_seed":int(cfg["seed"])+700,
             "configured_primary_reps":int(cfg["primary_reps"]),
             "seed_note":"Seeds are derived from current committed config and inference code, not claimed to be independently recovered from an original run log.",
             "primary_rd":float(m.mortality_rd),
             "designated_ci":[float(m.rd_ci95_low),float(m.rd_ci95_high)],
             "raw_progressive_M4":original.iloc[-1].to_dict(),
             "saved_bootstrap_checks":checks}
    (OUT/"bootstrap_reporting_audit.json").write_text(json.dumps(audit,indent=2,default=str))
    # Regenerate from original plotting code and approved derived inputs.
    base.OUT = OUT
    submission.OUT = OUT
    base.fs.use_nature_style()
    def save(fig, out_dir, stem):
        out_dir.mkdir(parents=True,exist_ok=True)
        fig.savefig(out_dir / (stem+".pdf"))
        fig.savefig(out_dir / (stem+".png"),dpi=600)
        fig.savefig(out_dir / (stem+".tiff"),dpi=1200,
                    pil_kwargs={"compression":"tiff_lzw"})
        plt.close(fig)
    base.fs.savefig = save
    base.build_fig1()
    base.build_fig2()
    submission.build_fig3()
    print("ICHE reporting audit and three corrected figures complete")
if __name__ == "__main__":
    main()
