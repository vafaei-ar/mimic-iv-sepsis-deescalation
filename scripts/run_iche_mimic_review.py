#!/usr/bin/env python3
"""Post hoc MIMIC sensitivity analyses for ICHE; original cohort/estimand unchanged."""
from __future__ import annotations
import json
import os
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sepsis_deescalation import stats, fast_bootstrap as fb
from sepsis_deescalation.specification import CANDIDATE_PS_VARS, PROGRESSIVE_MODELS, CONTINUOUS_VARS
from build_reviewer_support_package import COHORT, HARM, validate_primary
from publication_figure_common import prepare_progressive_mortality

OUT=Path("outputs/publication_integration/iche_review/mimic")
REPS=1000
SEED=20261127
JOBS=4
_ORIGINAL=stats.prepare_ps_covariates
_D=None
_V=None
_METHOD=None

def progress(current,total,message):
    p=os.getenv("RUNRELAY_PROGRESS_FILE")
    if not p:
        return
    path=Path(p)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps({"schema_version":1,"current":current,"total":total,
          "fraction":current/total,"phase":"MIMIC post hoc analyses",
          "message":message,"unit":"model/bootstrap fits","updated_at_epoch":time.time()}))
    tmp.replace(path)

def median_prepare(df,candidate_vars):
    """Change only residual continuous fill value, not the MIMIC scaling rule."""
    d=df.copy()
    ps_vars=[]
    rows=[]
    for var in candidate_vars:
        if var not in d.columns:
            continue
        x=pd.to_numeric(d[var],errors="coerce")
        if x.isna().all() or x.nunique(dropna=True)<2:
            continue
        if stats._is_binary_01(x):
            d[var]=x.fillna(0).astype(float)
            ps_vars.append(var)
            rows.append({"original_variable":var,"ps_variable":var,"type":"binary","mean":np.nan,"sd":np.nan})
        else:
            mu=float(x.mean())
            sd=float(x.std(ddof=0))
            if not np.isfinite(sd) or sd==0:
                continue
            zname=var+"_z"
            d[zname]=((x.fillna(x.median())-mu)/sd).clip(-8,8)
            ps_vars.append(zname)
            rows.append({"original_variable":var,"ps_variable":zname,"type":"continuous_standardized_median_fill","mean":mu,"sd":sd})
    return d,ps_vars,pd.DataFrame(rows)

def set_method(method):
    prepare=median_prepare if method=="median" else _ORIGINAL
    stats.prepare_ps_covariates=prepare
    fb.prepare_ps_covariates=prepare

def init_worker(d,variables,method):
    global _D,_V,_METHOD
    _D,_V,_METHOD=d,variables,method
    set_method(method)

def one_boot(task):
    i,idx=task
    try:
        sample=_D.iloc[idx].copy()
        with threadpool_limits(limits=1):
            w,diag=fb.fit_stabilized_iptw_fast(sample,_V)
        rt,rc,rd,rr=stats.risks(w,"death_by_horizon","SW_A")
        if not all(np.isfinite([rt,rc,rd,rr])):
            return i,None,"nonfinite_estimate"
        return i,(rd,rr),diag["den_method"]
    except Exception as exc:
        return i,None,type(exc).__name__

def fit_row(d,variables,method,label,kind,known_ci=None):
    set_method(method)
    try:
        with threadpool_limits(limits=1):
            w,_,diag=stats.fit_stabilized_iptw(d,variables)
        rt,rc,rd,rr=stats.risks(w,"death_by_horizon","SW_A")
        # Assess both covariates included in each model and the common M4 set.
        # For median sensitivity, use median-filled values for balance.
        eval_w=w.copy()
        if method=="median":
            for v in CANDIDATE_PS_VARS:
                if v in eval_w and not stats._is_binary_01(eval_w[v]):
                    x=pd.to_numeric(eval_w[v],errors="coerce")
                    eval_w[v]=x.fillna(x.median())
        inc=stats.balance_table(eval_w,variables)
        common=stats.balance_table(eval_w,CANDIDATE_PS_VARS)
        row={"analysis":label,"kind":kind,"n":len(w),"treated_n":int(w.A.sum()),
             "n_candidate_terms":len(variables),"n_fitted_terms":len(diag["used_vars"]),
             "imputation":method,"risk_treated":rt,"risk_control":rc,"risk_difference":rd,"risk_ratio":rr,
             "max_smd_included":float(inc.after.max()),"max_smd_common_M4":float(common.after.max()),
             "worst_common_M4":str(common.loc[common.after.idxmax(),"variable"]),
             "propensity_fit":diag["den_method"],
             "ess_treated":stats.effective_sample_size(w.loc[w.A==1,"SW_A"]),
             "ess_control":stats.effective_sample_size(w.loc[w.A==0,"SW_A"]),
             "weight_p95":float(w.SW_A.quantile(.95)),"weight_p99":float(w.SW_A.quantile(.99)),
             "max_weight":float(w.SW_A.max())}
        if known_ci is not None:
            row.update(rd_lower_95=known_ci[0],rd_upper_95=known_ci[1],
                       ci_source="designated existing publication interval")
        return row
    finally:
        set_method("mean")

def bootstrap(d,variables,method,label,completed,total):
    rng=np.random.default_rng(SEED)
    tasks=((i,rng.integers(0,len(d),size=len(d),dtype=np.int32)) for i in range(REPS))
    values=[]
    failures={}
    methods={}
    with ProcessPoolExecutor(max_workers=JOBS,mp_context=get_context("fork"),
           initializer=init_worker,initargs=(d,variables,method)) as ex:
        for j,(_,val,status) in enumerate(ex.map(one_boot,tasks,chunksize=1),1):
            if val is None:
                failures[status]=failures.get(status,0)+1
            else:
                values.append(val)
                methods[status]=methods.get(status,0)+1
            if j%25==0 or j==REPS:
                progress(completed+j,total,label)
    a=np.asarray(values)
    if len(a)<950:
        raise RuntimeError(f"{label}: fewer than 950 successful bootstrap replicates")
    q=np.quantile(a,[.025,.975],axis=0)
    return {"rd_lower_95":float(q[0,0]),"rd_upper_95":float(q[1,0]),
            "rr_lower_95":float(q[0,1]),"rr_upper_95":float(q[1,1]),
            "ci_source":"post hoc matched-seed admission bootstrap","bootstrap_seed":SEED,
            "bootstrap_requested":REPS,"bootstrap_successful":len(a)},{"failures":failures,"methods":methods}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(COHORT,low_memory=False)
    validate_primary(d)
    full=list(CANDIDATE_PS_VARS)
    m3=list(PROGRESSIVE_MODELS[2]["vars"])
    assert set(m3)<=set(full)
    extra=[v for v in full if v not in m3]
    recovery=[v for v in extra if any(x in v for x in ("change","rising","falling","improved","stopped_before","early_last_0_24h","any_0_24h")) or v in ("sofa_like_0_24h","fever_last12h_pre72","vasopressor_any_48_72h")]
    diagnostic=[v for v in extra if any(x in v for x in ("micro_","culture","specimen","missing")) and v not in recovery]
    treatment=[v for v in extra if any(x in v for x in ("abx_","anti_mrsa","antipseudomonal","carbapenem","anaerobic","steroid","hydrocortisone")) and v not in recovery+diagnostic]
    other=[v for v in extra if v not in recovery+diagnostic+treatment]
    assert len(set(m3+other+recovery+diagnostic+treatment))==len(full)
    assert all([recovery,diagnostic,treatment,other])
    mort=pd.read_csv(HARM/"harmonized_mortality_results.csv")
    prog=prepare_progressive_mortality(mort,pd.read_csv(HARM/"mimic_progressive_adjustment.csv"))
    m3row=prog.iloc[2]; m4row=prog.iloc[3]
    # Keep all existing M3/M4 CIs untouched, but use a separate matched seed for new models.
    rows=[]
    diag={}
    def add_existing(variables,label,ref):
        row=fit_row(d,variables,"mean",label,"existing",known_ci=(float(ref.rd_lower_95),float(ref.rd_upper_95)))
        if abs(row["risk_difference"]-float(ref.risk_difference))>1e-4:
            raise RuntimeError(label+" point estimate parity failed")
        rows.append(row)
    add_existing(m3,"M3",m3row)
    b=m3+other
    # Report the remaining clinical/status terms separately, so recovery is not credited for them.
    specs=[("M3 + other clinical terms",b,"mean",d,"block"),
           ("M3 + other + recovery",b+recovery,"mean",d,"block"),
           ("M3 + other + recovery + diagnostic",b+recovery+diagnostic,"mean",d,"block"),
           ("M3 + other + diagnostic + treatment",b+diagnostic+treatment,"mean",d,"recovery-added-last")]
    # An isolated check of residual PS-stage median fill, then a separate sensitivity
    # recovering original missingness from explicit stored flags wherever possible.
    actual_residual=[v for v in full if v in d and not stats._is_binary_01(d[v]) and d[v].isna().any()]
    restored=d.copy()
    recovered=[]
    for v in full:
        flag=v+"_missing"
        if v not in CONTINUOUS_VARS or v not in restored or flag not in restored:
            continue
        z=pd.to_numeric(restored[flag],errors="coerce")
        if not set(z.dropna().unique()).issubset({0,1}):
            raise RuntimeError("Unexpected missingness indicator values for "+v)
        if (z==1).any():
            restored.loc[z==1,v]=np.nan
            recovered.append(v)
    if actual_residual:
        specs.append(("M4 median fill of residual missing values",full,"median",d,"imputation"))
    else:
        row=fit_row(d,full,"median","M4 median fill of residual missing values","imputation_no_residual_missing")
        row.update(rd_lower_95=float(m4row.rd_lower_95),rd_upper_95=float(m4row.rd_upper_95),
                   ci_source="same complete prepared variables; unchanged designated interval")
        rows.append(row)
    if recovered:
        specs.append(("M4 median fill after restoring recoverable missingness",full,"median",restored,"imputation"))
    total=len(specs)*REPS
    meta={"post_hoc":True,"original_primary_unchanged":True,"bootstrap_unit":"admission","seed_new_models":SEED,
          "reps":REPS,"block_variables":{"M3":m3,"other_clinical":other,"recovery":recovery,
          "diagnostic_or_measurement":diagnostic,"treatment_intensity":treatment},
          "residual_missing_continuous_terms":actual_residual,"restored_missingness_indicator_terms":recovered,
          "imputation_scope":"Only residual missing values and explicitly recoverable flags. Cannot reconstruct all original missingness or undo imputation in derived scores.",
          "interpretation":"Sequential changes are order-dependent descriptive model comparisons, not causal decompositions."}
    (OUT/"mimic_review_design.json").write_text(json.dumps(meta,indent=2))
    for k,(label,variables,method,data,kind) in enumerate(specs):
        # preserve original variable order to avoid irrelevant numerical solver differences
        variables=[v for v in full if v in variables]
        row=fit_row(data,variables,method,label,kind)
        ci,info=bootstrap(data,variables,method,label,k*REPS,total)
        row.update(ci); rows.append(row); diag[label]=info
        pd.DataFrame(rows).to_csv(OUT/"mimic_posthoc_results.csv",index=False)
        (OUT/"mimic_posthoc_bootstrap_diagnostics.json").write_text(json.dumps(diag,indent=2))
    add_existing(full,"M4",m4row)
    pd.DataFrame(rows).to_csv(OUT/"mimic_posthoc_results.csv",index=False)
    print("MIMIC post hoc analyses completed; original primary results unchanged")
if __name__=="__main__":
    main()
