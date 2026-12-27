#!/usr/bin/env python3
"""Export exactly three existing aggregate sensitivity rows; no fits or patient data."""
from pathlib import Path
import csv
import hashlib
import json
import math

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"outputs/mimic/mimic_iv_v5_7_final_20260820T003506Z/tables/mortality_sensitivity_analyses.csv"
OUT=ROOT/"outputs/publication_integration/temporal_alignment/historical_sensitivities"
LABELS=("Strict test-name culture-only",
        "Eventual culture-negative from specimens collected by 72 h",
        "Exclude ICU/hospital discharge within 24 h after landmark")
COLS=("analysis","n","treated","control","risk_treated","risk_control","risk_difference",
      "risk_ratio","status","rd_lower_95","rd_upper_95","rr_lower_95","rr_upper_95")

def main():
    with SOURCE.open(newline="") as f:
        reader=csv.DictReader(f)
        if not set(COLS)<=set(reader.fieldnames or []):
            raise ValueError("Missing required aggregate columns")
        rows=[{k:r[k] for k in COLS} for r in reader if r["analysis"] in LABELS]
    if len(rows)!=3 or {r["analysis"] for r in rows}!=set(LABELS):
        raise ValueError("Expected exactly three designated historical aggregate rows")
    for r in rows:
        for key in ("n","treated","control"):
            val=float(r[key])
            if not val.is_integer() or val<0:
                raise ValueError("Invalid count")
            r[key]=str(int(val))
        if r["status"]!="ok" or min(int(r["treated"]),int(r["control"]))<11:
            raise ValueError("Incomplete or small-cell historical result")
        if int(r["n"])!=int(r["treated"])+int(r["control"]):
            raise ValueError("Cohort totals disagree")
        for k in COLS[4:8]+COLS[9:]:
            if not math.isfinite(float(r[k])):
                raise ValueError("Non-finite published result")
        if not math.isclose(float(r["risk_treated"])-float(r["risk_control"]),
                            float(r["risk_difference"]),abs_tol=1e-9):
            raise ValueError("RD parity failed")
        if float(r["rd_lower_95"])>float(r["rd_upper_95"]):
            raise ValueError("RD CI order")
    OUT.mkdir(parents=True,exist_ok=True)
    dest=OUT/"historical_sensitivities.csv"
    rows.sort(key=lambda r:LABELS.index(r["analysis"]))
    with dest.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=COLS)
        writer.writeheader()
        writer.writerows(rows)
    report={"source":str(SOURCE.relative_to(ROOT)),
            "source_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            "export_sha256":hashlib.sha256(dest.read_bytes()).hexdigest(),
            "source_model":"Historical v5.7 source-dependent base run, before vital covariate repair; original stabilized IPTW and admission bootstrap, not rebuilt six-cell ridge analysis.",
            "definitions":"Subsets of the base cohort; eventual-negative uses later culture information.",
            "rows":3,"minimum_group_size":11,"new_estimates":False,"patient_rows_read":False}
    (OUT/"provenance.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Exported three existing aggregate rows from historical base run.")
if __name__=="__main__":
    main()
