#!/usr/bin/env python3
"""Post hoc PSU mean-imputation sensitivity within the frozen cohort and outcome definition."""
from __future__ import annotations
import json
import os
import time
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from threadpoolctl import threadpool_limits
from audit_psu_ps_balance import smd, ess
from check_psu_publication_parity import EXPECTED, POINT_ATOL

REPS=1000
SEED=20260826  # matched to the original PSU bootstrap seed
JOBS=4
_D=None
_B=None
_C=None

def prepare(d,binary,continuous,method):
    X=d[binary+continuous].copy()
    for col in binary:
        X[col]=pd.to_numeric(X[col],errors="coerce").fillna(0).clip(0,1)
    for col in continuous:
        v=pd.to_numeric(X[col],errors="coerce")
        fill=float(v.mean() if method=="mean" else v.median()) if v.notna().any() else 0.
        v=v.fillna(fill)
        mu=float(v.mean()); sd=float(v.std(ddof=0))
        X[col]=((v-mu)/(sd if sd>0 else 1.)).clip(-8,8)
    return X

def fit(d,binary,continuous,method,maxiter):
    X=prepare(d,binary,continuous,method)
    y=d.A.astype(int).to_numpy()
    Xc=sm.add_constant(X,has_constant="add").to_numpy(float)
    model=sm.GLM(y,Xc,family=sm.families.Binomial())
    kind="glm"
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=RuntimeWarning)
        try:
            fit=model.fit(maxiter=maxiter,disp=0)
            if not getattr(fit,"converged",True):
                raise ValueError("nonconvergence")
        except Exception:
            fit=model.fit_regularized(alpha=.001,L1_wt=0.,maxiter=200)
            kind="regularized"
    p=np.clip(expit(np.clip(Xc@np.asarray(fit.params,float),-35,35)),.001,.999)
    pa=float(y.mean())
    w=np.where(y==1,pa/p,(1-pa)/(1-p))
    return w,X,kind

def outcome(d,w):
    a=d.A.to_numpy()==1
    z=d.death_30d.to_numpy(float)
    r1=float(np.average(z[a],weights=w[a])); r0=float(np.average(z[~a],weights=w[~a]))
    return r1,r0,r1-r0,r1/r0

def init(d,b,c):
    global _D,_B,_C
    _D,_B,_C=d,b,c

def worker(item):
    i,idx=item
    try:
        s=_D.iloc[idx]
        w,_,kind=fit(s,_B,_C,"mean",150)
        val=outcome(s,w)
        if not all(np.isfinite(val)):
            return None,"nonfinite"
        return val,kind
    except Exception as e:
        return None,type(e).__name__

def progress(k):
    p=os.getenv("RUNRELAY_PROGRESS_FILE")
    if p:
        path=Path(p); tmp=path.with_name(path.name+".tmp")
        tmp.write_text(json.dumps({"schema_version":1,"current":k,"total":REPS,"fraction":k/REPS,
            "phase":"Penn State mean imputation","message":"Refitting propensity model",
            "unit":"bootstrap replicates","updated_at_epoch":time.time()}))
        tmp.replace(path)

def run_sensitivity(df,binary,continuous,original_weights,outdir):
    if len(df)!=EXPECTED["strict_cohort_n"] or int(df.A.sum())!=EXPECTED["deescalated_n"] or int(df.death_30d.sum())!=EXPECTED["death_30d_events"]:
        raise RuntimeError("PSU cohort or outcome parity failure")
    baseline=outcome(df,original_weights)
    if abs(baseline[2]-EXPECTED["primary_rd"])>POINT_ATOL:
        raise RuntimeError("Frozen PSU primary RD parity failure")
    median_w,median_x,_=fit(df,binary,continuous,"median",200)
    if abs(outcome(df,median_w)[2]-baseline[2])>POINT_ATOL:
        raise RuntimeError("PSU standalone median preparation/fitting parity failure")
    w,X,method=fit(df,binary,continuous,"mean",200)
    a=df.A.to_numpy()==1; y=df.A.to_numpy()
    def row(label,weights,mat,ci):
        r1,r0,rd,rr=outcome(df,weights)
        balance=[abs(smd(mat[col].to_numpy(float),y,weights)) for col in binary+continuous]
        return {"analysis":label,"n":len(df),"risk_treated":r1,"risk_control":r0,"risk_difference":rd,
                "risk_ratio":rr,"max_post_smd":float(np.nanmax(balance)),
                "ess_treated":ess(weights[a]),"ess_control":ess(weights[~a]),
                "weight_p95":float(np.quantile(weights,.95)),"weight_p99":float(np.quantile(weights,.99)),
                "max_weight":float(np.max(weights)),**ci}
    orig=row("Original PSU median imputation",original_weights,median_x,
             {"rd_lower_95":EXPECTED["primary_rd_ci_low"],"rd_upper_95":EXPECTED["primary_rd_ci_high"],
              "rr_lower_95":EXPECTED["primary_rr_ci_low"],"rr_upper_95":EXPECTED["primary_rr_ci_high"],
              "ci_source":"designated publication interval"})
    rng=np.random.default_rng(SEED)
    tasks=((i,rng.integers(0,len(df),size=len(df),dtype=np.int32)) for i in range(REPS))
    vals=[]; failures={}; methods={}
    # Preserve only needed columns in worker input; no IDs leave the local process.
    d=df[["A","death_30d"]+binary+continuous].copy()
    with ProcessPoolExecutor(max_workers=JOBS,mp_context=get_context("fork"),initializer=init,initargs=(d,binary,continuous)) as ex:
        for i,(v,kind) in enumerate(ex.map(worker,tasks,chunksize=1),1):
            if v is None: failures[kind]=failures.get(kind,0)+1
            else: vals.append(v); methods[kind]=methods.get(kind,0)+1
            if i%25==0 or i==REPS: progress(i)
    if len(vals)<950: raise RuntimeError("Fewer than 950 successful PSU bootstrap replicates")
    q=np.quantile(np.asarray(vals),[.025,.975],axis=0)
    alt=row("Post hoc PSU mean imputation",w,X,{"rd_lower_95":q[0,2],"rd_upper_95":q[1,2],
        "rr_lower_95":q[0,3],"rr_upper_95":q[1,3],"bootstrap_successful":len(vals),
        "ci_source":"post hoc encounter bootstrap"})
    pd.DataFrame([orig,alt]).to_csv(outdir/"psu_imputation_results.csv",index=False)
    (outdir/"psu_imputation_diagnostics.json").write_text(json.dumps({
        "post_hoc":True,"seed":SEED,"reps":REPS,"failures":failures,"fit_methods":methods,
        "point_fit_mean":method,"cohort_outcome_parity":True,
        "scope":"Mean replaces median fill for continuous PSU variables only. Original PSU standardization after filling, exposure, outcome, binary coding and ATE remain unchanged."},indent=2))
    print("PSU imputation sensitivity complete")

def main():
    # Reuse the exact frozen cohort/covariate construction. The mortality-only
    # query is the same date-level definition as run_psu_point_estimates.py.
    source_path=Path(__file__).resolve().parent/"audit_psu_ps_balance.py"
    src=source_path.read_text(encoding="utf-8")
    marker="    max_pre=float(bdf.abs_pre_smd.max()); max_post=float(bdf.abs_post_smd.max()); worst=str(bdf.iloc[0].variable)\n"
    if src.count(marker)!=1: raise RuntimeError("Frozen PS marker missing or ambiguous")
    injection = """    mortality=con.execute(\"\"\"select c.patid,c.encounterid,
        case when c.death_date is not null
        and c.death_date>=cast(c.anchor_ts+interval 96 hour as date)
        and c.death_date<=cast(c.anchor_ts+interval 96 hour as date)+30
        then 1 else 0 end death_30d from cohort c\"\"\").fetchdf()
    review_df=df.merge(mortality,on=['patid','encounterid'],how='left',validate='one_to_one',sort=False)
    if review_df.death_30d.isna().any(): raise RuntimeError('Mortality merge failure')
    run_sensitivity(review_df,binary,continuous,sw,args.output_dir)
"""
    src=src.replace(marker,injection+marker,1)
    ns={"__name__":"__main__","__file__":str(source_path),"run_sensitivity":run_sensitivity}
    exec(compile(src,str(source_path),"exec"),ns,ns)
if __name__=="__main__":
    main()
