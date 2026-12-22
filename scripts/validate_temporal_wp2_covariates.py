#!/usr/bin/env python3
"""WP2a: validate fixed-cohort feature reconstruction at 48 and 72 hours.

No mortality/outcome fields are read. The local checkpoint is NOT an artifact.
This is not a replacement cohort, nor a new target trial.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import audit_temporal_alignment_wp1 as audit
import repair_v57_vital_covariates as repair
import run_post_iche_extension as ridge
from sepsis_deescalation import features as f, mimic_io as io
from sepsis_deescalation.antibiotics import prepare_coverage, systemic_antibiotic_mask
from sepsis_deescalation.config import load_config, resolve_mimic_source
from sepsis_deescalation.microbiology import classify_microbiology
from sepsis_deescalation.mimic_pipeline import _add_antibiotic_intensity, _add_diagnostic_intensity
from sepsis_deescalation.specification import CANDIDATE_PS_VARS, PROGRESSIVE_MODELS

OUT = Path("outputs/publication_integration/temporal_alignment/wp2a")
FULL = list(CANDIDATE_PS_VARS)
FIXED = list(PROGRESSIVE_MODELS[0]["vars"]) + ["vent_proc"]
HISTORY = ["systemic_abx_hours_pre72","systemic_abx_agents_pre72",
           "broad_abx_hours_pre72","broad_abx_agents_pre72","anti_mrsa_pre72",
           "antipseudomonal_pre72","carbapenem_pre72","anaerobic_coverage_pre72"]
KEYS = ["hadm_id","subject_id","stay_id","intime","first_broad_time","decision_time","analysis_time0","A"]
CLINICAL = [v for v in FULL if v not in FIXED+HISTORY]
MIN = 11
ATOL, RTOL = 1e-8, 1e-8
TOTAL = 8

def require(ok, message):
    if not bool(ok):
        raise RuntimeError(message)

def progress(n, message):
    name = os.environ.get("RUNRELAY_PROGRESS_FILE")
    if name:
        p=Path(name); tmp=p.with_name(p.name+".tmp")
        tmp.write_text(json.dumps(dict(schema_version=1,current=n,total=TOTAL,
            fraction=n/TOTAL,phase="WP2a feature validation",message=message,
            unit="completed stages",updated_at_epoch=time.time())))
        tmp.replace(p)

def write_json(name,obj):
    p=OUT/name; tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def reference():
    cols=list(dict.fromkeys(KEYS+FULL))
    require(len(FULL)==len(set(FULL)) and set(FIXED+HISTORY)<=set(FULL),"Specification mismatch")
    require(not(set(FIXED)&set(HISTORY)) and len(HISTORY)==8,"History mapping mismatch")
    d=pd.read_csv(audit.COHORT,usecols=cols,low_memory=False)
    require(len(d)==9589 and d.hadm_id.is_unique and d.hadm_id.notna().all(),"Cohort count mismatch")
    require(d.subject_id.notna().all() and d.subject_id.nunique()==8452,"Patient count mismatch")
    require(d.A.value_counts().to_dict()=={0:7726,1:1863},"Treatment count mismatch")
    require(d.stay_id.is_unique and d.stay_id.notna().all(),"Index stay mismatch")
    for c in ["intime","first_broad_time","decision_time","analysis_time0"]:
        d[c]=pd.to_datetime(d[c],errors="coerce",format="mixed")
    require(d[["intime","first_broad_time","decision_time","analysis_time0"]].notna().all().all(),"Time anchors missing")
    require((d.decision_time-d.first_broad_time).eq(pd.Timedelta(hours=72)).all(),"Decision clock mismatch")
    require((d.analysis_time0-d.first_broad_time).eq(pd.Timedelta(hours=96)).all(),"Landmark clock mismatch")
    return d

def variable_mapping(v):
    if v in FIXED:
        return {"block":"fixed","source":"historical corrected cohort",
                "clock":"unchanged across cells","window48":"same","window72":"same",
                "missingness":"historical stored value","caveat":"Hospital-wide diagnoses/procedures and first ICU type are retrospective proxies, not verified pre-cutoff information."}
    if v in HISTORY:
        return {"block":"antibiotic_history","source":"hosp/prescriptions.csv.gz",
                "clock":"starttime/stoptime, prepared coverage interval","window48":"[0,48)","window72":"[0,72)",
                "missingness":"24h fill missing stop; 1h repair nonpositive duration; absent qualifying overlap=0",
                "caveat":"Summed order-agent hours, distinct normalized drug strings, or class flag; stop times may be retrospective."}
    if v.startswith(("micro_","clinical_micro_","strict_culture_","distinct_specimen_","repeat_micro_","blood_culture_","respiratory_culture_","urine_culture_","sterile_fluid_")):
        return {"block":"clinical","source":"hosp/microbiologyevents.csv.gz",
                "clock":"specimen charttime, fallback chartdate","window48":"[-24,48] or [24,48] for repeat flag",
                "window72":"[-24,72] or [48,72] for repeat flag",
                "missingness":"no qualifying clinical row=0","caveat":"Specimen-time row counts, not verified availability of final culture information; retrospective result rows may multiply counts."}
    if v.startswith(("steroid_","hydrocortisone_")):
        return {"block":"clinical","source":"hosp/prescriptions.csv.gz","clock":"prepared coverage start/stop",
                "window48":"[0,48)","window72":"[0,72)","missingness":"no qualifying overlap=0",
                "caveat":"Historical route exclusions and retrospective recorded ends retained."}
    if v=="bmi_pre72":
        return {"block":"clinical","source":"icu/chartevents.csv.gz","clock":"charttime",
                "window48":"index ICU admission through 48","window72":"index ICU admission through 72",
                "missingness":"first valid height and weight; median fill, default 30",
                "caveat":"Retain historical item patterns and unit conversion."}
    if v.startswith("vasopressor_"):
        return {"block":"clinical","source":"icu/inputevents.csv.gz","clock":"starttime/endtime",
                "window48":"ICU admission to 48; [0,24), [24,48)","window72":"ICU admission to 72; [0,24), [48,72)",
                "missingness":"1h repair missing/nonpositive end; absent recorded overlap=0; duration clipped as historical",
                "caveat":"Original index-stay prescription/event mapping and no new eligibility filtering."}
    if v.startswith(("lactate_","creatinine_","white_blood_cells_","wbc_","platelet_","bilirubin_")):
        return {"block":"clinical","source":"hosp/labevents.csv.gz","clock":"charttime",
                "window48":"ICU admission to 48 for baseline; [0,24] and [24,48] for trajectories",
                "window72":"ICU admission to 72 for baseline; [0,24] and [48,72] for trajectories",
                "missingness":"legacy plausibility/last/worst/change logic, median fill and flags; baseline change absent=0",
                "caveat":"Baseline imputation population may differ from historical pre-coverage-gate cohort."}
    if v.startswith(("urine_output_","low_urine_")):
        return {"block":"clinical","source":"icu/outputevents.csv.gz","clock":"charttime",
                "window48":"[0,24] and [24,48]","window72":"[0,24] and [48,72]",
                "missingness":"legacy valid-value filter, sum, median fill, change/threshold",
                "caveat":"Index stay only."}
    if v=="severity_pre72" or v.startswith("sofa_like_"):
        return {"block":"clinical","source":"derived from labs, chart, outputevents, inputevents and fixed code proxies",
                "clock":"component-specific clocks","window48":"derived using 48h clinical data",
                "window72":"derived using 72h clinical data",
                "missingness":"legacy component fills and score construction; severity standardization in fixed cohort",
                "caveat":"Severity score historically used larger pre-coverage-gate population; SOFA-like not full SOFA. Hospital-wide ventilation proxy retained."}
    if v.startswith(("hr_","rr_","spo2_","map_","temp_","temperature_","heart_rate_","resp_rate_","fever_")):
        return {"block":"clinical","source":"icu/chartevents.csv.gz","clock":"charttime",
                "window48":"ICU admission to 48; [0,24], [24,48], last 12h as applicable",
                "window72":"ICU admission to 72; [0,24], [48,72], last 12h as applicable",
                "missingness":"historical numeric ranges and aggregation; median fill/flags; fever absent=0",
                "caveat":"Final repair corrects cumulative temperature and GCS/FiO2 components; original trajectory temperature algorithm retained for parity. Baseline imputation population may differ."}
    raise ValueError("unmapped M4 variable")

def make_mapping():
    return [dict(variable=v,reference_column=v,cutoff48_column=v+"__c48",
                 cutoff72_column=v+"__c72",**variable_mapping(v)) for v in FULL]

def load_point_events(source,d):
    """Single scan per large table, retain original row order and source columns."""
    stays=set(d.stay_id.astype(int)); admissions=set(d.hadm_id.astype(int))
    selected,_=repair._select_items(source)
    chartids=set(f.select_d_items(source,audit.VITALS).itemid)|set(selected.itemid)
    labids=set(f.lab_items(source,audit.LABS).itemid)
    urineids=set(f.select_d_items(source,{"urine":r"urine|foley|void|urinary"}).itemid)
    specs=[
        ("hosp/labevents.csv.gz",["subject_id","hadm_id","itemid","charttime","valuenum"],"hadm_id",admissions,labids,300000),
        ("icu/chartevents.csv.gz",["subject_id","hadm_id","stay_id","charttime","itemid","valuenum"],"stay_id",stays,chartids,500000),
        ("icu/outputevents.csv.gz",["subject_id","hadm_id","stay_id","charttime","itemid","value"],"stay_id",stays,urineids,300000)]
    cache={}
    for i,(path,cols,key,ids,itemids,chunksize) in enumerate(specs,2):
        raw=io.read_csv_filtered(source,path,usecols=cols,parse_dates=["charttime"],
              filter_func=lambda c,k=key,ii=ids,jj=itemids:c[k].isin(ii)&c.itemid.isin(jj),chunksize=chunksize)
        cutoff=raw[key].map(d.set_index(key).decision_time)
        raw=raw.loc[raw.charttime.notna()&cutoff.notna()&raw.charttime.le(cutoff)].copy()
        cache[path]=(raw,key)
        progress(i,"Cached "+path.split("/")[-1])
    return cache,selected

@contextmanager
def cutoff_cache(cache,d):
    """Reuse original feature routines against explicit cutoff-limited point events.

    No eligibility/exposure code is invoked. All legacy read requests must use
    one of these declared tables. Any unexpected request fails the run.
    """
    old_f,old_r=f.read_csv_filtered,repair.read_csv_filtered
    keys={k:d.set_index(k).decision_time for k in ("stay_id","hadm_id")}
    def reader(source,rel_path,usecols=None,parse_dates=None,filter_func=None,chunksize=300000):
        if rel_path not in cache:
            raise RuntimeError("Unexpected source read")
        raw,key=cache[rel_path]
        cutoff=raw[key].map(keys[key])
        sub=raw.loc[cutoff.notna()&raw.charttime.le(cutoff),usecols].copy()
        require(sub.charttime.le(sub[key].map(keys[key])).all(),"Post-cutoff point event")
        if filter_func is not None:
            sub=sub.loc[filter_func(sub)].copy()
        return sub.reset_index(drop=True)
    # repair._load_events asks only for stay_id, charttime, itemid, valuenum.
    f.read_csv_filtered=reader
    repair.read_csv_filtered=reader
    try:
        yield
    finally:
        f.read_csv_filtered=old_f
        repair.read_csv_filtered=old_r

def reconstruct(reference,cutoff_hours,source,cache,selected,inp,rx,systemic,broad,micro):
    # decision_time alias lives ONLY in this scratch feature frame. Original
    # membership, exposure, and landmark are never reconstructed or shifted.
    d=reference[KEYS+FIXED].copy()
    d["decision_time"]=d.first_broad_time+pd.to_timedelta(cutoff_hours,unit="h")
    vcut=inp.stay_id.map(d.set_index("stay_id").decision_time)
    input_pre=inp.loc[inp.starttime.lt(vcut)].copy()
    d,vaso=f.prepare_vasopressors(d,input_pre)
    with cutoff_cache(cache,d):
        d=f.add_baseline_labs(d,source)
        d=f.add_baseline_vitals(d,source)
        d=f.add_severity_score(d)
        d=f.add_lab_trajectories(d,source)
        d=f.add_vasopressor_windows(d,vaso)
        d=f.add_vital_trajectories(d,source)
        d=f.add_urine_output(d,source)
        d=f.add_steroid_bmi(d,rx,source)
        # Historical repair is applied after original feature construction.
        events=repair._load_events(source,d,selected,500000)
        repair._repair_temperature(d,events)
        repair._repair_gcs(d,events)
        repair._repair_fio2(d,events)
    d=f.add_sofa_like(d)
    d=_add_antibiotic_intensity(d,systemic,broad)
    m=micro.merge(d[["hadm_id","first_broad_time","decision_time"]],on="hadm_id",validate="many_to_one")
    mw=m.loc[m.specimen_time.notna()&m.specimen_time.ge(m.first_broad_time-pd.Timedelta(hours=24))&
             m.specimen_time.le(m.decision_time)&m.clinical_micro.eq(1)].copy()
    d=_add_diagnostic_intensity(d,mw)
    require(d.hadm_id.equals(reference.hadm_id) and d.A.equals(reference.A) and
            d.subject_id.equals(reference.subject_id) and d.analysis_time0.equals(reference.analysis_time0),
            "Frozen cohort or exposure changed")
    require(set(FULL)<=set(d),"Missing reconstructed M4 columns")
    for v in FULL:
        require(pd.to_numeric(d[v],errors="coerce").notna().all() and
                np.isfinite(pd.to_numeric(d[v],errors="coerce")).all(),"Nonfinite reconstructed covariate")
    return d[["hadm_id","subject_id","A"]+FULL].copy()

def parity(reference,rebuild,early):
    rows=[]; exact=True
    for v in FULL:
        x=pd.to_numeric(reference[v],errors="coerce").to_numpy(float)
        y=pd.to_numeric(rebuild[v],errors="coerce").to_numpy(float)
        z=pd.to_numeric(early[v],errors="coerce").to_numpy(float)
        mismatch=int((~np.isclose(x,y,atol=ATOL,rtol=RTOL,equal_nan=True)).sum())
        changed=int((~np.isclose(y,z,atol=ATOL,rtol=RTOL,equal_nan=True)).sum())
        def screened(n):
            return None if 0<n<MIN or 0<len(x)-n<MIN else n
        exact=exact and mismatch==0
        rows.append({"variable":v,"block":variable_mapping(v)["block"],
                     "reference_vs_rebuilt72_exact":mismatch==0,
                     "reference_vs_rebuilt72_mismatch_n":screened(mismatch),
                     "rebuilt48_vs_rebuilt72_changed_n":screened(changed),
                     "reference_missing_n":screened(int(np.isnan(x).sum()))})
    return rows,exact

def diagnostics(d):
    w=ridge.uniform_ridge_weights(d,FULL)
    g=ridge.fit_diagnostics(w,FULL,"uniform_ridge")
    sub=ridge.fixed_target(d,w,(.05,.95))
    g["support_n"]=int(len(sub)); g["support_treated"]=int(sub.A.sum())
    return g

def smoke_tests():
    t=pd.Timestamp("2000-01-01")
    d=pd.DataFrame({"stay_id":[1],"hadm_id":[2],"decision_time":[t+pd.Timedelta(hours=48)]})
    raw=pd.DataFrame({"stay_id":[1,1,1],"charttime":[t+pd.Timedelta(hours=h) for h in (47,48,49)],"itemid":[10,10,10],"valuenum":[1.,2.,3.]})
    with cutoff_cache({"icu/chartevents.csv.gz":(raw,"stay_id")},d):
        x=f.read_csv_filtered(None,"icu/chartevents.csv.gz",usecols=["stay_id","charttime","itemid","valuenum"])
        require(x.valuenum.tolist()==[1.,2.],"Exact-cutoff cache test failed")
    require(len(make_mapping())==len(FULL),"Incomplete mapping")
    require(f.read_csv_filtered is io.read_csv_filtered and repair.read_csv_filtered is io.read_csv_filtered,"Reader restoration failed")

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    stage="reference"
    try:
        smoke_tests()
        mapping=make_mapping()
        write_json("variable_mapping.json",mapping)
        d=reference()
        cfg=load_config("config/mimic.yaml")
        require(cfg["medications"]["missing_stop_fill_hours"]==24,"Stop assumption changed")
        source=resolve_mimic_source(cfg)
        progress(1,"Reference cohort and variable mapping")
        stage="source_cache"
        cache,selected=load_point_events(source,d)
        stage="interval_sources"
        ids=d.hadm_id.astype(int).unique()
        raw=io.prescriptions(source,ids)
        rx=prepare_coverage(raw,24)
        systemic=rx.loc[systemic_antibiotic_mask(rx,broad=False)&rx.coverage_start.notna()].copy()
        broad=rx.loc[systemic_antibiotic_mask(rx,broad=True)&rx.coverage_start.notna()].copy()
        inp=io.inputevents(source,d.stay_id.astype(int).unique())
        micro=classify_microbiology(io.microbiology(source,ids))
        progress(5,"Interval and microbiology sources loaded")
        stage="rebuild72"
        r72=reconstruct(d,72,source,cache,selected,inp,rx,systemic,broad,micro)
        progress(6,"Reconstructed hour-72 features")
        stage="rebuild48"
        r48=reconstruct(d,48,source,cache,selected,inp,rx,systemic,broad,micro)
        progress(7,"Reconstructed hour-48 features")
        stage="parity"
        rows,exact=parity(d,r72,r48)
        write_json("feature_parity.json",rows)
        with threadpool_limits(limits=1):
            refdiag=diagnostics(d[["hadm_id","subject_id","A"]+FULL])
            newdiag=diagnostics(r72)
        historic_ok=(refdiag["n"]==9589 and refdiag["n_treated"]==1863 and
                     refdiag["support_n"]==7826 and refdiag["support_treated"]==1818 and
                     abs(refdiag["ess_treated"]-571.995)<0.5 and
                     abs(refdiag["max_smd_full"]-.137177)<.0005 and
                     abs(refdiag["max_weight"]-37.695888)<.05)
        write_json("reference_weight_diagnostics.json",{"historical_reference":refdiag,
                  "rebuilt72":newdiag,"historical_reference_gate":bool(historic_ok)})
        require(historic_ok,"Historical ridge diagnostics failed")
        stage="local_checkpoint"
        # Keep both reconstructions and the historical reference locally, with
        # restrictive file permissions. No mortality or source dates saved.
        job=os.environ.get("RUNRELAY_JOB_ID","local")
        require(re.fullmatch(r"[A-Za-z0-9_-]{1,64}",job) is not None,"Invalid job identifier")
        local=OUT/"local_only"; local.mkdir(mode=0o700,exist_ok=True)
        target=local/("covariates_"+job+".csv")
        combined=pd.concat([d[["hadm_id","subject_id","A"]],
                    d[FULL].add_suffix("__ref72"),r48[FULL].add_suffix("__c48"),
                    r72[FULL].add_suffix("__c72")],axis=1)
        with os.fdopen(os.open(target,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w") as stream:
            combined.to_csv(stream,index=False,float_format="%.17g")
        result={"status":"ready_for_review","admissions":len(d),"patients":int(d.subject_id.nunique()),
                "absence":1863,"presence":7726,"n_m4_terms":len(FULL),
                "all_72_features_equal_historical":bool(exact),
                "mismatched_variables":[r["variable"] for r in rows if not r["reference_vs_rebuilt72_exact"]],
                "historical_reference_gate":bool(historic_ok),"mortality_read":False,
                "outcome_models_fitted":False,"treatment_only_ridge_diagnostics":True,"synthetic_tests_passed":True,
                "wp2b_authorized":False,"plan_sha256":digest(audit.PLAN),
                "checkpoint_sha256":digest(target),"checkpoint_local_basename":target.name,
                "notes":["Both cutoff rows use the same fixed cohort and legacy feature algorithms. Point windows are inclusive at exact cutoff, as in historical M4; interval overlaps remain half-open. This implementation clarification is documented before new outcome estimates.",
                         "Original baseline medians and severity standardization may have used a larger pre-coverage-gate population. Fresh 48 and 72 calculations use the fixed 9589 admissions; historical corrected F remains a separate benchmark if parity fails.",
                         "The legacy medians are feature-construction operations, not a new missing-data method; later PS preprocessing must be refitted per bootstrap, and limitations of legacy pre-imputation disclosed.",
                         "Recorded end times and retrospective diagnosis/procedure codes may reflect later information. Specimen-time microbiology row counts do not establish result availability.",
                         "Hour-48 reconstruction is not verified pretreatment. Original 96h survivor eligibility is retained. No causal claim.",
                         "Do not start mortality inference until the variable parity and any harmonized-grid specification are reviewed. Local checkpoint is excluded from declared artifacts."]}
        write_json("validation.json",result)
        progress(8,"Validation and local checkpoint saved")
        print("WP2a validation completed. Review feature parity before mortality analysis.")
    except Exception as exc:
        write_json("validation.json",{"status":"failed","stage":stage,"failure_type":type(exc).__name__,
                   "mortality_read":False,"outcome_models_fitted":False,"wp2b_authorized":False})
        raise SystemExit("WP2a failed at "+stage+" ("+type(exc).__name__+")") from None

if __name__=="__main__":
    main()
