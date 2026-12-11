#!/usr/bin/env python3
"""Post-ICHE exploratory inference, patient-cluster bootstrap; aggregate outputs only."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

import audit_post_iche_extension_feasibility as audit
from sepsis_deescalation import stats, fast_bootstrap
from sepsis_deescalation.specification import CANDIDATE_PS_VARS

OUT = Path("outputs/publication_integration/post_iche_extension/inference")
FULL = list(CANDIDATE_PS_VARS)
REPS = 1000
SEED = 20261211
FOLD_SEED = 20261212
JOBS = 4
# Match the original formula-model iteration cap, rather than the historic speed cap.
fast_bootstrap.BOOTSTRAP_GLM_MAXITER = 200
ALPHA = .001
FOLDS = 3
MODELS, BLOCKS = audit.block_specs()
MODELS["M4_without_code_proxies"] = [v for v in FULL if v not in
    {"comorb","heart_failure","chronic_kidney","vent_proc"}]
SHIFTS = {"other_clinical":"M3_other|M3", "recovery":"M3_other_recovery|M3_other",
          "diagnostic":"M4_without_treatment|M3_other_recovery",
          "treatment":"M4|M4_without_treatment",
          "antibiotic_history":"M4|M4_without_antibiotic_history",
          "recovery_added_last":"M4|M4_without_recovery",
          "code_proxy_sensitivity":"M4_without_code_proxies|M4"}
KEYS = ["subject_id","A","death_by_horizon"] + FULL
_DATA = None
_PACKAGE = None
_SPECS = None
_GROUPS = None

def progress(n,total,message):
    name=os.environ.get("RUNRELAY_PROGRESS_FILE")
    if name:
        p=Path(name)
        tmp=p.with_name(p.name+".tmp")
        tmp.write_text(json.dumps(dict(schema_version=1,current=n,total=total,
            fraction=n/total,phase="Post-ICHE inference",message=message,
            unit="patient-cluster resamples",updated_at_epoch=time.time())))
        tmp.replace(p)

def save_json(obj,name):
    target=OUT/name
    tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(target)

def fit_ps(d,vs,fast=False):
    if fast:
        w,diag=fast_bootstrap.fit_stabilized_iptw_fast(d,vs)
    else:
        w,_,diag=stats.fit_stabilized_iptw(d,vs)
    if not np.isfinite(w[["ps_den","SW_A"]].to_numpy()).all():
        raise ValueError("nonfinite PS")
    return w,diag["den_method"]

def fixed_target(d,reference,threshold):
    lo,hi=threshold
    return d.loc[reference.ps_den.between(lo,hi).to_numpy()].copy()

def fit_diagnostics(w,vs,method):
    x=audit.summarize_fit(w,vs,method)
    return {"n":len(w),"n_treated":int(w.A.sum()),"max_smd_full":x["max_smd_full"],
        "max_smd_included":x["max_smd_included"],"worst_full_covariate":x["worst_full_covariate"],
        "ess_treated":x["1"]["ess"],"ess_control":x["0"]["ess"],
        "max_weight":float(w.SW_A.max()),"weight_p99":float(w.SW_A.quantile(.99)),
        "ps_fit":method,"balance_gate":x["operational_gate"],
        "treatment_auc_in_sample":x["treatment_auc_in_sample"]}

def diagnostics_fast(w):
    return {"ess_treated":stats.effective_sample_size(w.loc[w.A==1,"SW_A"]),
        "ess_control":stats.effective_sample_size(w.loc[w.A==0,"SW_A"]),
        "max_weight":float(w.SW_A.max())}

def risk(w,values,mask=None):
    y=np.asarray(values,float)
    a=w.A.to_numpy()==1
    wt=w.SW_A.to_numpy(float)
    mask=np.ones(len(w),bool) if mask is None else np.asarray(mask,bool)
    rt,rc=stats.weighted_mean(y[a&mask],wt[a&mask]),stats.weighted_mean(y[~a&mask],wt[~a&mask])
    return np.array([rt,rc,rt-rc],float)

def safe_endpoint(d,y,mask=None,min_pooled=50):
    y=np.asarray(y,bool)
    a=d.A.to_numpy()==1
    mask=np.ones(len(d),bool) if mask is None else np.asarray(mask,bool)
    if (y&mask).sum()<min_pooled:
        return False
    for g in [a&mask,~a&mask]:
        if (y&g).sum()<11 or ((~y)&g).sum()<11:
            return False
    return True

def ridge_fit(x,y):
    x=np.asarray(x,float)
    y=np.asarray(y,float)
    if len(y)==0 or np.unique(y).size<2 or not np.isfinite(x).all():
        raise ValueError("invalid ridge data")
    def objective(beta):
        z=x@beta
        penalty=ALPHA/2*float(np.sum(beta[1:]**2))
        grad=x.T@(expit(z)-y)/len(y)
        grad[1:]+=ALPHA*beta[1:]
        return float(np.mean(np.logaddexp(0,z)-y*z))+penalty,grad
    start=np.zeros(x.shape[1])
    m=np.clip(y.mean(),.001,.999)
    start[0]=np.log(m/(1-m))
    res=minimize(objective,start,jac=True,method="L-BFGS-B",
        options={"maxiter":500,"gtol":1e-7,"ftol":1e-11})
    if not res.success or not np.isfinite(res.x).all():
        raise RuntimeError("ridge_nonconvergence")
    return res.x

def design(train,test,vs):
    # Learn all scaling on training data only; identical transforms in test.
    xx,zz=[],[]
    for v in vs:
        t=pd.to_numeric(train[v],errors="coerce").to_numpy(float)
        z=pd.to_numeric(test[v],errors="coerce").to_numpy(float)
        finite=np.isfinite(t)
        if not finite.any() or np.unique(t[finite]).size<2:
            continue
        if np.isin(t[finite],[0.,1.]).all():
            xx.append(np.where(finite,t,0.))
            zz.append(np.where(np.isfinite(z),z,0.))
        else:
            m,s=t[finite].mean(),t[finite].std()
            if not np.isfinite(s) or s<=0:
                continue
            xx.append(np.clip((np.where(finite,t,m)-m)/s,-8,8))
            zz.append(np.clip((np.where(np.isfinite(z),z,m)-m)/s,-8,8))
    return np.column_stack([np.ones(len(train)),*xx]),np.column_stack([np.ones(len(test)),*zz])

def assign_folds(d):
    ids=np.sort(d.subject_id.unique())
    rng=np.random.default_rng(FOLD_SEED)
    rng.shuffle(ids)
    mapping={sid:i%FOLDS for i,sid in enumerate(ids)}
    return d.subject_id.map(mapping).astype(int)

def crossfit(d,vs):
    a=d.A.to_numpy(float)
    y=d.death_by_horizon.to_numpy(float)
    e=np.full(len(d),np.nan)
    m1=e.copy()
    m0=e.copy()
    folds=d.fold.to_numpy()
    for f in range(FOLDS):
        train=folds!=f; test=~train
        assert not set(d.subject_id[train])&set(d.subject_id[test])
        x,z=design(d.loc[train],d.loc[test],vs)
        at=a[train]; yt=y[train]
        e[test]=expit(z@ridge_fit(x,at))
        m1[test]=expit(z@ridge_fit(x[at==1],yt[at==1]))
        m0[test]=expit(z@ridge_fit(x[at==0],yt[at==0]))
    assert np.isfinite(np.column_stack([e,m1,m0])).all()
    p=np.clip(e,.01,.99)
    # Cross-fitted standardized and AIPW estimates in the same restricted population.
    mu1=m1+a*(y-m1)/p
    mu0=m0+(1-a)*(y-m0)/(1-p)
    obs=np.where(a==1,m1,m0)
    return {"standardization":np.array([m1.mean(),m0.mean(),(m1-m0).mean()]),
        "aipw":np.array([mu1.mean(),mu0.mean(),(mu1-mu0).mean()]),
        "prediction":{"treatment_auc":audit.auc(a,e),"treatment_brier":float(np.mean((a-e)**2)),
            "mortality_auc":audit.auc(y,obs),"mortality_brier":float(np.mean((y-obs)**2)),
            "propensity_clip_fraction":float(np.mean(p!=e))}}

def uniform_ridge_weights(d,vs):
    x,_=design(d,d,vs)
    a=d.A.to_numpy()
    p=np.clip(expit(x@ridge_fit(x,a)),.001,.999)
    w=d.copy()
    w["ps_den"]=p
    w["SW_A"]=np.where(a==1,a.mean()/p,(1-a.mean())/(1-p))
    return w

def point_models(d,reference):
    records=[]
    results={}
    for target,thr in [("original",(0,1)),("fixed_005_095",(.05,.95)),("strict_010_090",(.10,.90))]:
        sub=fixed_target(d,reference,thr)
        for name,vs in MODELS.items():
            w,method=(reference,"original_reference") if target=="original" and name=="M4" else fit_ps(sub,vs)
            vals=risk(w,w.death_by_horizon)
            info=fit_diagnostics(w,vs,method)
            records.append({"target":target,"model":name,"estimator":"original_propensity",
                **info,"risk_treated":vals[0],"risk_control":vals[1],"rd":vals[2]})
            if target=="fixed_005_095":
                fast_w,_=fit_ps(sub,vs,fast=True)
                assert abs(risk(fast_w,fast_w.death_by_horizon)[2]-vals[2])<1e-4, "matrix model parity"
                results["ipw:"+name]=vals
            # Uniform ridge is an outcome-independent diagnostic sensitivity; no bootstrap.
            if target!="original":
                wr=uniform_ridge_weights(sub,vs)
                v=risk(wr,wr.death_by_horizon)
                records.append({"target":target,"model":name,"estimator":"uniform_ridge",
                    **fit_diagnostics(wr,vs,"ridge_fixed_alpha"),"risk_treated":v[0],"risk_control":v[1],"rd":v[2]})
    cf=[]
    for target,thr in [("original",(0,1)),("fixed_005_095",(.05,.95))]:
        s=fixed_target(d,reference,thr)
        for name in ["M4_without_treatment","M4_without_antibiotic_history","M4"]:
            x=crossfit(s,MODELS[name])
            cf.append({"target":target,"model":name,**x["prediction"],
                "standardization":x["standardization"].tolist(),"aipw":x["aipw"].tolist()})
            if target=="fixed_005_095" and name=="M4":
                results["standardization:M4"]=x["standardization"]
                results["aipw:M4"]=x["aipw"]
    return records,cf,results

def clinical_features(d):
    # Full index-admission follow-up to discharge, inpatient death, or 168h.
    # First event observed before competing event; no inference about after discharge.
    names=["event_composite","event_support","event_death","event_creatinine","event_restart"]
    for c in names:
        d[c+"_flag"]=d[c].notna().astype(int)
        assert ((d[c].isna()) | ((d[c]>=d.analysis_time0)&(d[c]<=d.end))).all()
        event=d[c].notna()
        d[c+"_comp_death"]=(~event&d.event_death.notna()).astype(int)
        d[c+"_comp_discharge"]=(~event&d.event_discharge.notna()).astype(int)
        d[c+"_none"]=(~event&d.event_death.isna()&d.event_discharge.isna()).astype(int)
        assert (d[[c+"_flag",c+"_comp_death",c+"_comp_discharge",c+"_none"]].sum(axis=1)==1).all()
    assert (d.event_creatinine_flag<=d.creatinine_pair).all()
    d["creatinine_unmeasured"]=1-d.creatinine_pair
    d["creatinine_extreme_upper"]=d.event_creatinine_flag+d.creatinine_unmeasured
    d["day7_dead"]=d.event_death.notna().astype(int)
    d["day7_discharged_alive"]=d.event_discharge.notna().astype(int)
    alive_in=(d.day7_dead==0)&(d.day7_discharged_alive==0)
    d["day7_inpatient_broad"]=(alive_in&(d.broad_at_observation_end==1)).astype(int)
    d["day7_inpatient_no_broad"]=(alive_in&(d.broad_at_observation_end==0)).astype(int)
    day7=["day7_dead","day7_discharged_alive","day7_inpatient_broad","day7_inpatient_no_broad"]
    assert (d[day7].sum(axis=1)==1).all()
    d["observed_hours"]=(d.end-d.analysis_time0).dt.total_seconds()/3600
    d["inpatient_hours_no_broad"]=d.observed_hours-d.broad_hours_observed
    assert (d.inpatient_hours_no_broad>=-1e-7).all()
    return d

def clinical_spec(original,restricted):
    primary=["event_composite","event_support","event_death","event_creatinine","event_restart"]
    included=[]
    omitted={}
    for c in primary:
        col=c+"_flag"
        if all(safe_endpoint(x,x[col]) for x in (original,restricted)):
            included.append(col)
            # Entire competing event partition is suppressed if any nonstructural small cell.
            others=[c+"_comp_death",c+"_comp_discharge",c+"_none"]
            good=True
            for x in (original,restricted):
                for a in (0,1):
                    sub=x[x.A==a]
                    for v in others:
                        if audit.count(sub[v].sum(),len(sub)) is None:
                            good=False
            if good:
                included.extend(others)
            else:
                omitted[c+"_competing_partition"]="small cell protection"
        else:
            omitted[col]="event or complement gate failed"
    secondary=["support_at_landmark","icu_overlap","creatinine_pair","creatinine_unmeasured",
               "creatinine_extreme_upper","gap_24h","continuous_broad","broad_at_landmark"]
    for col in secondary:
        if all(safe_endpoint(x,x[col],min_pooled=0) for x in (original,restricted)):
            included.append(col)
        else:
            omitted[col]="small cell or complement gate failed"
    day7=["day7_dead","day7_discharged_alive","day7_inpatient_broad","day7_inpatient_no_broad"]
    if all(safe_endpoint(x,x[c],min_pooled=0) for c in day7 for x in (original,restricted)):
        included.extend(day7)
    else:
        omitted["day7_status_partition"]="small cell or complement gate failed"
    included+=["inpatient_hours_no_broad","observed_hours"]
    return included,omitted

def clinical_values(w,cols):
    out={}
    for c in cols:
        out[c]=risk(w,w[c])
    if all(c in out for c in ["event_creatinine_flag","creatinine_extreme_upper"]):
        low=out["event_creatinine_flag"]
        high=out["creatinine_extreme_upper"]
        out["creatinine_extreme_RD_bounds"]=np.array([low[0]-high[1],high[0]-low[1],high[0]-low[1]-(low[0]-high[1])])
    return out

def raw_counts(w,cols):
    out={}
    for col in cols:
        if col.endswith("_hours") or col=="inpatient_hours_no_broad":
            continue
        assert set(w[col].unique())<={0,1}
        item={}
        for a in (0,1):
            g=w.loc[w.A==a]
            n=audit.count(g[col].sum(),len(g))
            if n is None:
                raise RuntimeError("suppression_gate_inconsistency")
            item[str(a)]={"n":len(g),"events":n}
        out[col]=item
    return out

def conditional_restart(w):
    gap=w.gap_24h.to_numpy(bool)
    if not safe_endpoint(w,w.event_restart_flag,gap,min_pooled=0):
        return {"reason":"small cell protection"}
    vals=risk(w,w.event_restart_flag,gap)
    # Post-treatment conditional description only, no treatment contrast or CI.
    return {"treated_gap_n":int((gap&(w.A==1)).sum()),"control_gap_n":int((gap&(w.A==0)).sum()),
        "treated_restart_n":int((gap&(w.A==1)&w.event_restart_flag.eq(1)).sum()),
        "control_restart_n":int((gap&(w.A==0)&w.event_restart_flag.eq(1)).sum()),
        "weighted_treated_restart_fraction":float(vals[0]),"weighted_control_restart_fraction":float(vals[1]),
        "interpretation":"Descriptive among post-treatment admissions with an observed >=24h gap"}

def prepare_clinical():
    old=os.environ.pop("RUNRELAY_PROGRESS_FILE",None)
    try:
        r,d=audit.clinical(return_data=True)
    finally:
        if old is not None:
            os.environ["RUNRELAY_PROGRESS_FILE"]=old
    assert r["vasopressor_support"]["support_or_inpatient_death"]["count"]==1161
    assert r["vasopressor_support"]["any_inpatient_after_landmark"]["count"]==757
    assert r["inpatient_death"]["count"]==539
    assert r["creatinine_rise"]["measured_rise"]["count"]==3428
    assert r["antibiotic_restart"]["restart_after_gap"]["count"]==841
    d=clinical_features(d)
    for c,n in [("event_composite_flag",1161),("event_support_flag",757),("event_death_flag",539),
                ("event_creatinine_flag",3428),("event_restart_flag",841)]:
        assert int(d[c].sum())==n
    return d,r

def init_worker(d,package,specs):
    global _DATA,_PACKAGE,_SPECS,_GROUPS
    _DATA=d
    _PACKAGE=package
    _SPECS=specs
    _GROUPS=list(d.groupby("subject_id",sort=True).indices.values())
    for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[k]="1"

def bootstrap_one(seed):
    try:
        rng=np.random.default_rng(seed)
        picks=rng.integers(0,len(_GROUPS),len(_GROUPS))
        idx=np.concatenate([_GROUPS[i] for i in picks])
        d=_DATA.iloc[idx].reset_index(drop=True)
        with threadpool_limits(limits=1):
            ref,ref_method=fit_ps(d,FULL,fast=True)
            sub=fixed_target(d,ref,(.05,.95))
            if min(int(sub.A.sum()),int((sub.A==0).sum()))<11:
                raise ValueError("insufficient_support")
            full,method=fit_ps(sub,FULL,fast=True)
            methods={"reference":ref_method,"M4":method}
            values={}
            diag={**diagnostics_fast(full),"retained_fraction":len(sub)/len(d)}
            if _PACKAGE=="clinical":
                for target,w in (("fixed_005_095",full),("original",ref)):
                    for c,val in clinical_values(w,_SPECS).items():
                        values[target+":"+c]=val
            else:
                for name,vs in MODELS.items():
                    if name=="M4":
                        w=full
                    else:
                        w,m=fit_ps(sub,vs,fast=True)
                        methods[name]=m
                    values["ipw:"+name]=risk(w,w.death_by_horizon)
                cf=crossfit(sub,FULL)
                values["standardization:M4"]=cf["standardization"]
                values["aipw:M4"]=cf["aipw"]
            if not all(np.isfinite(v).all() for v in values.values()):
                raise ValueError("nonfinite_result")
        return values,methods,diag,None
    except Exception as exc:
        return None,None,None,type(exc).__name__

def run_bootstrap(d,package,specs):
    seeds=np.random.SeedSequence(SEED).generate_state(REPS,dtype=np.uint64)
    values=[]
    method_counts=Counter()
    failures=Counter()
    diag=[]
    with ProcessPoolExecutor(max_workers=JOBS,mp_context=get_context("fork"),
                             initializer=init_worker,initargs=(d,package,specs)) as ex:
        for j,(v,m,g,err) in enumerate(ex.map(bootstrap_one,seeds,chunksize=1),1):
            if err:
                failures[err]+=1
            else:
                values.append(v)
                diag.append(g)
                method_counts.update(name+":"+method for name,method in m.items())
            if j%10==0 or j==REPS:
                progress(j,REPS,"Patient-cluster bootstrap")
    meta={"bootstrap_requested":REPS,"bootstrap_successful":len(values),"failures":dict(failures),
        "fit_methods":dict(method_counts),"seed":SEED,"patients":int(d.subject_id.nunique()),
        "support_refitted_per_draw":True,"bootstrap_unit":"patient",
        "diagnostics":{c:{"min":float(pd.DataFrame(diag)[c].min()),
                          "p025":float(pd.DataFrame(diag)[c].quantile(.025)),
                          "median":float(pd.DataFrame(diag)[c].median()),
                          "p975":float(pd.DataFrame(diag)[c].quantile(.975)),
                          "max":float(pd.DataFrame(diag)[c].max())}
                       for c in diag[0]} if diag else {}}
    save_json(meta,package+"_bootstrap_diagnostics.json")
    if len(values)<950:
        raise RuntimeError("fewer_than_950_complete_draws")
    return values,meta

def ci_records(point,boot):
    rows=[]
    for k,p in point.items():
        a=np.asarray([r[k] for r in boot])
        q=np.quantile(a,[.025,.975],axis=0)
        fields=["treated","control","difference"]
        if k.endswith("creatinine_extreme_RD_bounds"):
            fields=["lower_bound","upper_bound","bound_width"]
        for i,field in enumerate(fields):
            rows.append({"analysis":k,"quantity":field,"estimate":float(p[i]),
                "lower_95":float(q[0,i]),"upper_95":float(q[1,i]),"n_success":len(a)})
    return rows

def paired_shifts(point,boot):
    rows=[]
    for label,contrast in SHIFTS.items():
        a,b=["ipw:"+x for x in contrast.split("|")]
        delta=float(point[a][2]-point[b][2])
        samples=np.array([r[a][2]-r[b][2] for r in boot])
        rows.append({"contrast":label,"model_minus_reference":contrast,"rd_change":delta,
            "lower_95":float(np.quantile(samples,.025)),"upper_95":float(np.quantile(samples,.975)),
            "n_success":len(samples)})
    return rows

def reference_check(d):
    ref,method=fit_ps(d,FULL)
    rd=risk(ref,ref.death_by_horizon)[2]
    assert abs(rd-.0083758268262657)<1e-4
    fixed=fixed_target(d,ref,(.05,.95))
    assert len(fixed)==7865 and int(fixed.A.sum())==1822
    w,m=fit_ps(fixed,FULL)
    dg=fit_diagnostics(w,FULL,m)
    assert dg["balance_gate"]
    # Matrix version used for resampling must reproduce the original reference
    # and supported target at the observed point. Do not silently change target.
    fast,fm=fit_ps(d,FULL,fast=True)
    assert np.array_equal(fast.ps_den.between(.05,.95),ref.ps_den.between(.05,.95))
    assert abs(risk(fast,fast.death_by_horizon)[2]-rd)<1e-4
    fw,_=fit_ps(fixed,FULL,fast=True)
    assert abs(risk(fw,fw.death_by_horizon)[2]-risk(w,w.death_by_horizon)[2])<1e-4
    return ref,method,fixed,w,dg

def smoke_tests():
    audit.smoke_tests()
    y=np.array([0,0,1,1])
    x=np.column_stack([np.ones(4),[-1.,-.5,.5,1.]])
    b=ridge_fit(x,y)
    assert b[1]>0 and np.isfinite(b).all()
    w=pd.DataFrame({"A":[1,1,0,0],"SW_A":[1.,2.,1.,1.]})
    assert np.allclose(risk(w,[1,0,1,0]),[1/3,1/2,-1/6])
    group=pd.DataFrame({"subject_id":[1,1,2,3,4,4]})
    assert assign_folds(group).iloc[0]==assign_folds(group).iloc[1]
    assert assign_folds(group).nunique()==3
    assert not safe_endpoint(w,[1,0,1,0],min_pooled=0)

def run(package):
    OUT.mkdir(parents=True,exist_ok=True)
    smoke_tests()
    if package=="clinical":
        d,feas=prepare_clinical()
        keys=KEYS+[c for c in d if c.endswith(("_flag","_comp_death","_comp_discharge","_none"))]
        keys+=["support_at_landmark","icu_overlap","creatinine_pair","creatinine_unmeasured",
            "creatinine_extreme_upper","gap_24h","continuous_broad","broad_at_landmark",
            "day7_dead","day7_discharged_alive","day7_inpatient_broad","day7_inpatient_no_broad",
            "inpatient_hours_no_broad","observed_hours"]
        d=d[list(dict.fromkeys(keys))].copy()
    else:
        d,_=audit.load_cohort()
        d=d[KEYS].copy()
    d=d.reset_index(drop=True)
    d["fold"]=assign_folds(d)
    with threadpool_limits(limits=1):
        ref,method,sub,full,dg=reference_check(d)
        if package=="clinical":
            cols,omitted=clinical_spec(d,sub)
            if "event_composite_flag" not in cols:
                raise RuntimeError("composite_endpoint_gate_failed")
            point={}
            desc={}
            counts={}
            for target,w in [("fixed_005_095",full),("original",ref)]:
                for k,v in clinical_values(w,cols).items():
                    point[target+":"+k]=v
                desc[target]=conditional_restart(w)
                counts[target]=raw_counts(w,cols)
            save_json({"fixed_target":dg,"original":fit_diagnostics(ref,FULL,method),
                "endpoint_columns":cols,"suppressed":omitted,"clinical_feasibility_parity":True,
                "conditional_restart":desc,"unweighted_event_counts":counts,
                "order_interval_audit":feas["order_interval_audit"],
                "interpretation":"Index-admission documented event risks, not latent AKI or post-discharge safety. Restart descriptive. Full-cohort ATE sensitivity has known balance failure.",
                "creatinine_bounds":"Extreme assumptions for unavailable comparable pairs only; not bounds on biologic AKI."},
                "clinical_design.json")
        else:
            rows,cf,point=point_models(d,ref)
            pd.DataFrame(rows).to_csv(OUT/"overlap_point_diagnostics.csv",index=False)
            save_json({"fixed_target":dg,"support_rule":[.05,.95],"strict_rule":[.1,.9],
                "uniform_ridge_alpha":ALPHA,"folds":FOLDS,"fold_seed":FOLD_SEED,
                "crossfit_prediction_and_point_estimates":cf,
                "three_arm_inference":"Deferred: feasibility failed pairwise SMD criterion",
                "interpretation":"Same-support block RDs and shifts are descriptive; reduced models may be imbalanced; no proof of causal bias removal."},
                "overlap_design.json")
            cols=[]
    progress(0,REPS,"Point estimates and safety checks complete")
    boot,meta=run_bootstrap(d,package,cols)
    pd.DataFrame(ci_records(point,boot)).to_csv(OUT/(package+"_results.csv"),index=False)
    if package=="overlap":
        pd.DataFrame(paired_shifts(point,boot)).to_csv(OUT/"overlap_paired_shifts.csv",index=False)
    print("Post-ICHE inference completed; aggregate summaries only",meta["bootstrap_successful"])

def main():
    p=argparse.ArgumentParser()
    p.add_argument("package",choices=["clinical","overlap"])
    args=p.parse_args()
    # Suppress warnings and exception payloads that could include restricted data.
    warnings.filterwarnings("ignore")
    try:
        run(args.package)
    except Exception as exc:
        print("Inference failed:",type(exc).__name__)
        raise SystemExit(1) from None

if __name__=="__main__":
    main()
