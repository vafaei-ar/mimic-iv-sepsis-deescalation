"""Post hoc sensitivity to use of recorded prescription stop times.

Preserves cohort, treatment/outcome definitions, and primary results.
Recorded starts are NOT verified order-entry times or administrations.
All patient-level objects remain on the workstation. Only aggregates export.
"""
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import audit_post_iche_extension_feasibility as audit
import run_post_iche_extension as base
from sepsis_deescalation import mimic_io
from sepsis_deescalation.config import load_config, resolve_mimic_source
from sepsis_deescalation.antibiotics import (
    systemic_antibiotic_mask, ANTI_MRSA_PATTERN, ANTIPSEUDOMONAL_PATTERN,
    CARBAPENEM_PATTERN, ANAEROBIC_PATTERN,
)
OUT=Path("outputs/publication_integration/post_iche_extension/start_only_sensitivity")
HISTORY=["systemic_abx_hours_pre72","systemic_abx_agents_pre72",
         "broad_abx_hours_pre72","broad_abx_agents_pre72","anti_mrsa_pre72",
         "antipseudomonal_pre72","carbapenem_pre72","anaerobic_coverage_pre72"]
NEW=["systemic_start_count_pre72","systemic_start_agents_pre72",
     "broad_start_count_pre72","broad_start_agents_pre72","anti_mrsa_start_pre72",
     "antipseudomonal_start_pre72","carbapenem_start_pre72","anaerobic_start_pre72"]
NO_HISTORY=[v for v in base.FULL if v not in HISTORY]
START_ONLY=NO_HISTORY+NEW
MODELS={"interval_history":base.FULL,"no_antibiotic_history":NO_HISTORY,
        "recorded_start_history":START_ONLY}
REPS=1000
assert len(base.FULL)-len(NO_HISTORY)==8 and len(set(START_ONLY))==len(base.FULL)

def build_start_features(d,rx):
    win=d[["hadm_id","first_broad_time","decision_time"]].copy()
    for c in ["first_broad_time","decision_time"]:
        win[c]=audit.dt(win[c])
    assert win[["first_broad_time","decision_time"]].notna().all().all()
    x=rx.merge(win,on="hadm_id",validate="many_to_one")
    x["recorded_start"]=audit.dt(x["starttime"])
    x=x.loc[(x.recorded_start>=x.first_broad_time)&(x.recorded_start<x.decision_time)].copy()
    # Do not use coverage preparation, stoptime, post-decision starts or future duration.
    a=x.loc[systemic_antibiotic_mask(x,False)].copy()
    b=x.loc[systemic_antibiotic_mask(x,True)].copy()
    d=d.copy()
    for prefix,z in (("systemic",a),("broad",b)):
        z["drug_simple"]=z.drug_lower.str.replace(r"\s+"," ",regex=True).str.strip()
        z=z.drop_duplicates(["hadm_id","recorded_start","drug_simple"])
        d[prefix+"_start_count_pre72"]=d.hadm_id.map(z.groupby("hadm_id").size()).fillna(0)
        d[prefix+"_start_agents_pre72"]=d.hadm_id.map(z.groupby("hadm_id").drug_simple.nunique()).fillna(0)
    for name,pattern,z in [
        ("anti_mrsa_start_pre72",ANTI_MRSA_PATTERN,b),
        ("antipseudomonal_start_pre72",ANTIPSEUDOMONAL_PATTERN,b),
        ("carbapenem_start_pre72",CARBAPENEM_PATTERN,b),
        ("anaerobic_start_pre72",ANAEROBIC_PATTERN,a)]:
        d[name]=d.hadm_id.isin(z.loc[z.drug_lower.str.contains(pattern,regex=True,na=False),"hadm_id"]).astype(int)
    assert d[NEW].notna().all().all()
    return d

def fit(d,vs):
    return base.uniform_ridge_weights(d,vs)

def rd(w):
    return float(base.risk(w,w.death_by_horizon)[2])

def calc(d,point=False):
    ref=fit(d,base.FULL)
    sub=base.fixed_target(d,ref,(.05,.95))
    if min(int(sub.A.sum()),int((sub.A==0).sum()))<20:
        raise ValueError("insufficient_reference_support")
    vals={}; rows=[]
    for target,s in [("full",d),("original_ridge_support",sub)]:
        for name,vs in MODELS.items():
            w=ref if target=="full" and name=="interval_history" else fit(s,vs)
            vals[target+":"+name]=rd(w)
            if point:
                diag=base.fit_diagnostics(w,vs,"uniform_ridge")
                rows.append({"target":target,"model":name,**diag,"rd":rd(w)})
    # New support is a different population; diagnostics and point estimate only.
    if point:
        newref=fit(d,START_ONLY)
        newsub=base.fixed_target(d,newref,(.05,.95))
        w=fit(newsub,START_ONLY)
        rows.append({"target":"recorded_start_support","model":"recorded_start_history",
                     **base.fit_diagnostics(w,START_ONLY,"uniform_ridge"),"rd":rd(w)})
    if not np.isfinite(list(vals.values())).all():
        raise ValueError("nonfinite")
    return vals,rows

def init(d):
    global DATA,GROUPS
    DATA=d
    GROUPS=list(d.groupby("subject_id",sort=False).indices.values())

def worker(seed):
    try:
        rng=np.random.default_rng(seed)
        idx=np.concatenate([GROUPS[i] for i in rng.integers(0,len(GROUPS),len(GROUPS))])
        with threadpool_limits(limits=1):
            return calc(DATA.iloc[idx].reset_index(drop=True))[0],None
    except Exception as exc:
        return None,type(exc).__name__

def save(name,x):
    (OUT/name).write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    status={"status":"started","requested":REPS,"source_analysis":"996X0RVF"}
    try:
        base.smoke_tests()
        d,_=audit.load_cohort()
        cfg=load_config("config/mimic.yaml")
        source=resolve_mimic_source(cfg)
        rx=mimic_io.prescriptions(source,d.hadm_id.astype(int).unique())
        d=build_start_features(d,rx)
        # Synthetic check: changes to all recorded stop times cannot change the proxies.
        mini=d.iloc[:10].copy()
        rmini=rx.loc[rx.hadm_id.isin(mini.hadm_id)].copy()
        check1=build_start_features(mini,rmini)[NEW]
        rmini["stoptime"]=pd.NaT
        check2=build_start_features(mini,rmini)[NEW]
        assert check1.equals(check2)
        del rx,rmini,mini
        with threadpool_limits(limits=1):
            point,rows=calc(d,True)
        r=pd.DataFrame(rows)
        ref=r.loc[(r.target=="full")&(r.model=="interval_history")].iloc[0]
        sub=r.loc[(r.target=="original_ridge_support")&(r.model=="interval_history")].iloc[0]
        assert (int(ref.n),int(ref.n_treated),int(sub.n),int(sub.n_treated))==(9589,1863,7826,1818)
        assert abs(ref.rd-.0094)<.00005 and abs(sub.rd+.0108)<.00005
        assert abs(ref.max_smd_full-.137)<.002 and abs(sub.max_smd_full-.052)<.002
        r.to_csv(OUT/"point_diagnostics.csv",index=False)
        save("design.json",{"original_covariates":HISTORY,"replacement_covariates":NEW,
             "comparison":"same full cohort and original full-model ridge support in each draw",
             "recorded_start_support":"point-only different population",
             "count_rule":"unique recorded drug/start pairs between first broad exposure and hour 72",
             "stop_time_independence_check":True,
             "limitations":"Recorded starts are not order-entry timestamps or confirmed administrations. Prior ongoing orders starting before first broad exposure are excluded. New proxies measure starts, not coverage duration. Original support uses the interval-based propensity model. No causal or safety conclusion.",
             "source_analysis":"996X0RVF","parity":True,
             "n":9589,"n_treated":1863,"support_n":7826,"support_treated":1818,
             "ridge_alpha":base.ALPHA,"seed":base.SEED})
        cols=list(dict.fromkeys(["subject_id","A","death_by_horizon"]+base.FULL+NEW))
        d=d[cols].copy()
        successes=[];fail=Counter()
        seeds=np.random.SeedSequence(base.SEED).generate_state(REPS,dtype=np.uint64)
        base.progress(0,REPS,"Recorded-start sensitivity")
        with ProcessPoolExecutor(max_workers=4,mp_context=get_context("fork"),
                                 initializer=init,initargs=(d,)) as ex:
            for j,(v,err) in enumerate(ex.map(worker,seeds,chunksize=1),1):
                if err:fail[err]+=1
                elif set(v)!=set(point):fail["key_mismatch"]+=1
                else:successes.append(v)
                if j%10==0 or j==REPS:base.progress(j,REPS,"Recorded-start sensitivity")
        status.update({"status":"complete" if len(successes)>=950 else "validation_failed",
                       "joint_successes":len(successes),"failures":dict(fail)})
        save("bootstrap_diagnostics.json",status)
        if len(successes)<950:raise RuntimeError("joint_success_gate")
        out=[]
        for key,val in point.items():
            arr=np.array([x[key] for x in successes])
            lo,hi=np.percentile(arr,[2.5,97.5])
            out.append({"analysis":key,"estimate":val,"lower_95":lo,"upper_95":hi,"quantity":"rd"})
        for target in ("full","original_ridge_support"):
            for model in ("interval_history","recorded_start_history"):
                a=target+":"+model;b=target+":no_antibiotic_history"
                v=np.array([x[a]-x[b] for x in successes]);lo,hi=np.percentile(v,[2.5,97.5])
                out.append({"analysis":a+" minus "+b,"estimate":point[a]-point[b],
                            "lower_95":lo,"upper_95":hi,"quantity":"paired_rd_shift"})
            a=target+":recorded_start_history";b=target+":interval_history"
            v=np.array([x[a]-x[b] for x in successes]);lo,hi=np.percentile(v,[2.5,97.5])
            out.append({"analysis":a+" minus "+b,"estimate":point[a]-point[b],
                        "lower_95":lo,"upper_95":hi,"quantity":"paired_rd_shift"})
        pd.DataFrame(out).to_csv(OUT/"mortality_results.csv",index=False)
        print("Recorded-start sensitivity complete",len(successes),REPS)
    except Exception as exc:
        if status["status"]=="started":status["status"]="failed"
        status["failure_type"]=type(exc).__name__
        save("bootstrap_diagnostics.json",status)
        raise SystemExit(1) from None
if __name__=="__main__":
    main()
