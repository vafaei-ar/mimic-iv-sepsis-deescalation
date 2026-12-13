#!/usr/bin/env python3
"""Uniform-ridge recovery inference; only protected aggregate summaries exported."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import audit_post_iche_extension_feasibility as audit
import run_post_iche_extension as base
from pilot_post_iche_recovery import full_diag

OUT = Path("outputs/publication_integration/post_iche_extension/recovery_v2/full")
D = None
GROUPS = None
COLS = None
PILOT_COUNTS = {"ridge_support": (7826,1818), "conditional_original_support": (7865,1822),
                "strict_ridge_support": (5882,1689)}
PRIMARY = "ridge_support"
CONDITIONAL = "conditional_original_support"
ORIGINAL = "full_cohort_ridge"

def save_json(obj,name):
    p=OUT/name
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)

def save_csv(rows,name):
    p=OUT/name
    tmp=p.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp,index=False)
    tmp.replace(p)

def init(d,cols):
    global D,GROUPS,COLS
    D=d
    COLS=cols
    GROUPS=list(d.groupby("subject_id",sort=True).indices.values())

def fit(d,vs):
    return base.uniform_ridge_weights(d,vs)

def rd(w):
    return base.risk(w,w.death_by_horizon)

def take(values,key,v):
    v=np.asarray(v,float)
    if v.shape!=(3,) or not np.isfinite(v).all():
        raise ValueError("nonfinite_or_invalid_estimate")
    values[key]=v

def evaluate(d,cols,point=False):
    """Shared point/bootstrap path, including common membership for every reduced model."""
    vals={}
    diags={}
    errors={}
    prediction=[]
    points=[]
    conditional={}
    counts={}
    stage="reference"
    try:
        ref=fit(d,base.FULL)
        sub=base.fixed_target(d,ref,(.05,.95))
        cond=d.loc[d.original_support].copy()
        if min(int(sub.A.sum()),int((sub.A==0).sum()),int(cond.A.sum()),
               int((cond.A==0).sum()))<11:
            raise ValueError("insufficient_support")
        stage="full_model"
        wfull=fit(sub,base.FULL)
        wcond=fit(cond,base.FULL)
    except Exception as exc:
        return {"values":vals,"diag":diags,"errors":{stage:type(exc).__name__}}
    for target,w in ((ORIGINAL,ref),(PRIMARY,wfull),(CONDITIONAL,wcond)):
        stage=target+":diagnostics"
        try:
            diags[target]=full_diag(w)
            take(vals,target+":ipw:M4",rd(w))
            if point:
                assert base.safe_endpoint(w,w.death_by_horizon)
                conditional[target]=base.conditional_restart(w)
                counts[target]=base.raw_counts(w,cols)
            for c in cols:
                stage=target+":clinical:"+c
                take(vals,target+":"+c,base.risk(w,w[c]))
            if "event_creatinine_flag" in cols and "creatinine_extreme_upper" in cols:
                low=vals[target+":event_creatinine_flag"]
                high=vals[target+":creatinine_extreme_upper"]
                lower=low[0]-high[1]
                upper=high[0]-low[1]
                take(vals,target+":creatinine_extreme_RD_bounds",[lower,upper,upper-lower])
        except Exception as exc:
            errors[stage]=type(exc).__name__
    for name,vs in base.MODELS.items():
        stage=PRIMARY+":ipw:"+name
        try:
            w=wfull if name=="M4" else fit(sub,vs)
            take(vals,stage,rd(w))
            if point:
                points.append({"target":PRIMARY,"model":name,
                   **base.fit_diagnostics(w,vs,"uniform_ridge"),"risk_treated":rd(w)[0],
                   "risk_control":rd(w)[1],"rd":rd(w)[2]})
        except Exception as exc:
            errors[stage]=type(exc).__name__
    for target,s in ((PRIMARY,sub),(CONDITIONAL,cond)):
        stage=target+":crossfit"
        try:
            cf=base.crossfit(s,base.FULL)
            for k in ("standardization","aipw"):
                take(vals,target+":"+k+":M4",cf[k])
            if point:
                prediction.append({"target":target,"model":"M4",**cf["prediction"]})
        except Exception as exc:
            errors[stage]=type(exc).__name__
    if point and not errors:
        for target,s,w0 in ((ORIGINAL,d,ref),
            ("strict_ridge_support",base.fixed_target(d,ref,(.10,.90)),None),
            (CONDITIONAL,cond,wcond)):
            for name,vs in base.MODELS.items():
                w=w0 if name=="M4" and w0 is not None else fit(s,vs)
                r=rd(w)
                points.append({"target":target,"model":name,
                    **base.fit_diagnostics(w,vs,"uniform_ridge"),
                    "risk_treated":r[0],"risk_control":r[1],"rd":r[2]})
        for target,s in ((ORIGINAL,d),(PRIMARY,sub)):
            for name in ("M4_without_treatment","M4_without_antibiotic_history","M4"):
                if target==PRIMARY and name=="M4":
                    continue
                cf=base.crossfit(s,base.MODELS[name])
                prediction.append({"target":target,"model":name,**cf["prediction"],
                    "standardization_point":cf["standardization"].tolist(),
                    "aipw_point":cf["aipw"].tolist()})
    return {"values":vals,"diag":diags,"errors":errors,"prediction":prediction,
            "points":points,"conditional":conditional,"counts":counts}

def worker(seed):
    try:
        rng=np.random.default_rng(seed)
        picks=rng.integers(0,len(GROUPS),len(GROUPS))
        idx=np.concatenate([GROUPS[i] for i in picks])
        d=D.iloc[idx].reset_index(drop=True)
        with threadpool_limits(limits=1):
            return evaluate(d,COLS)
    except Exception as exc:
        return {"values":{},"diag":{},"errors":{"worker":type(exc).__name__}}

def summarize(diag):
    if not diag:
        return {}
    f=pd.DataFrame(diag)
    out={}
    for c in f:
        if c=="balance_gate":
            out["balance_gate_passes"]=int(f[c].sum())
        else:
            z=f[c]
            out[c]={k:float(v) for k,v in zip(("min","p025","median","p975","max"),
                (z.min(),z.quantile(.025),z.median(),z.quantile(.975),z.max()))}
    return out

def ci_rows(point,complete):
    rows=[]
    for k,v in point.items():
        arr=np.asarray([r[k] for r in complete])
        q=np.quantile(arr,[.025,.975],axis=0)
        names=("treated","control","difference")
        if k.endswith("creatinine_extreme_RD_bounds"):
            names=("lower_bound","upper_bound","bound_width")
        for i,n in enumerate(names):
            rows.append({"analysis":k,"quantity":n,"estimate":float(v[i]),
                "lower_95":float(q[0,i]),"upper_95":float(q[1,i]),"n_success":len(arr)})
    return rows

def shifts(point,complete):
    rows=[]
    for label,s in base.SHIFTS.items():
        a,b=[PRIMARY+":ipw:"+x for x in s.split("|")]
        v=np.asarray([r[a][2]-r[b][2] for r in complete])
        rows.append({"contrast":label,"model_minus_reference":s,
            "rd_change":float(point[a][2]-point[b][2]),
            "lower_95":float(np.quantile(v,.025)),"upper_95":float(np.quantile(v,.975)),
            "n_success":len(v)})
    return rows

def main():
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True,exist_ok=True)
    stage="synthetic_checks"
    status={"status":"started","requested":base.REPS,"seed":base.SEED}
    try:
        base.smoke_tests()
        stage="endpoint_parity"
        d,feas=base.prepare_clinical()
        d=d.reset_index(drop=True)
        stage="support_parity"
        with threadpool_limits(limits=1):
            old,_,_,_,old_diag=base.reference_check(d)
            d["original_support"]=old.ps_den.between(.05,.95).to_numpy()
            d["fold"]=base.assign_folds(d)
            ref=fit(d,base.FULL)
            sub=base.fixed_target(d,ref,(.05,.95))
            cond=d.loc[d.original_support].copy()
            strict=base.fixed_target(d,ref,(.10,.90))
            for target,s in ((PRIMARY,sub),(CONDITIONAL,cond),("strict_ridge_support",strict)):
                assert (len(s),int(s.A.sum()))==PILOT_COUNTS[target]
                assert full_diag(fit(s,base.FULL))["balance_gate"]
            c1,o1=base.clinical_spec(d,sub)
            c2,o2=base.clinical_spec(d,cond)
            cols=[c for c in c1 if c in c2]
            assert all(c in cols for c in ["event_composite_flag","event_support_flag",
                 "event_death_flag","event_creatinine_flag","event_restart_flag"])
            keys=base.KEYS+["fold","original_support"]+cols
            # conditional restart requires these; all kept locally.
            keys+=["gap_24h","event_restart_flag"]
            d=d[list(dict.fromkeys(keys))].copy()
            stage="point_estimates"
            pt=evaluate(d,cols,point=True)
            if pt["errors"]:
                status.update({"status":"point_failed","errors":pt["errors"]})
                save_json(status,"bootstrap_diagnostics.json")
                raise RuntimeError("point_gate")
            point=pt["values"]
            assert len(point)>0
            save_json({"pilot_job":"SGY6723F","reference_original_formula":old_diag,
                "point_diagnostics":pt["diag"],"prediction":pt["prediction"],
                "unweighted_event_counts":pt["counts"],"conditional_restart":pt["conditional"],
                "ridge_alpha":base.ALPHA,"fold_seed":base.FOLD_SEED,"folds":base.FOLDS,
                "support_rule":[.05,.95],"strict_rule":[.10,.90],
                "clinical_columns":cols,"suppressed_ridge":o1,"suppressed_conditional":o2,
                "order_interval_audit":feas["order_interval_audit"],
                "clinical_endpoint_parity":True,"three_arm_inference":"not performed",
                "interpretation":"Exploratory recorded index-admission risks. Conditional membership sensitivity does not include support-selection uncertainty. Full-cohort ridge is a new sensitivity, not designated primary."},
                "design.json")
            save_csv(pt["points"],"point_diagnostics.csv")
        stage="bootstrap"
        keys=set(point)
        seeds=np.random.SeedSequence(base.SEED).generate_state(base.REPS,dtype=np.uint64)
        complete=[]
        failures=Counter()
        availability=Counter()
        paired=Counter()
        diag={t:[] for t in (ORIGINAL,PRIMARY,CONDITIONAL)}
        # Local aggregate-only checkpoint. Not a declared artifact; no patient IDs.
        local=OUT/"local_bootstrap_checkpoint.jsonl"
        base.progress(0,base.REPS,"Combined patient-cluster bootstrap")
        with local.open("w") as f, ProcessPoolExecutor(max_workers=4,
            mp_context=get_context("fork"),initializer=init,initargs=(d,cols)) as ex:
            for j,res in enumerate(ex.map(worker,seeds,chunksize=1),1):
                v=res["values"]
                availability.update(k for k in v if k in keys)
                for label,s in base.SHIFTS.items():
                    a,b=[PRIMARY+":ipw:"+x for x in s.split("|")]
                    if a in v and b in v:
                        paired[label]+=1
                for t,g in res["diag"].items():
                    diag[t].append(g)
                failures.update(k+":"+v for k,v in res["errors"].items())
                if not res["errors"] and set(v)==keys:
                    complete.append(v)
                elif not res["errors"]:
                    failures["output_key_mismatch"]+=1
                f.write(json.dumps({"rep":j,"values":{k:x.tolist() for k,x in v.items()},
                    "errors":res["errors"],"diag":res["diag"]},allow_nan=False)+"\n")
                if j%10==0 or j==base.REPS:
                    f.flush()
                    base.progress(j,base.REPS,"Combined patient-cluster bootstrap")
        status.update({"status":"complete" if len(complete)>=950 else "validation_failed",
            "requested":base.REPS,"complete_joint_draws":len(complete),
            "per_estimate_successes":dict(availability),"paired_successes":dict(paired),
            "stage_failures":dict(failures),"patients":int(d.subject_id.nunique()),
            "seed":base.SEED,"diagnostics":{t:summarize(g) for t,g in diag.items()},
            "no_filtering_of_high_weights_or_imbalanced_draws":True})
        save_json(status,"bootstrap_diagnostics.json")
        if len(complete)<950:
            raise RuntimeError("joint_success_gate")
        stage="write_intervals"
        rows=ci_rows(point,complete)
        # All mortality estimators have an explicit method suffix; everything else is clinical.
        mortality=[r for r in rows if any(x in r["analysis"] for x in
             (":ipw:",":aipw:",":standardization:"))]
        clinical=[r for r in rows if r not in mortality]
        save_csv(mortality,"mortality_results.csv")
        save_csv(clinical,"clinical_results.csv")
        save_csv(shifts(point,complete),"paired_shifts.csv")
        print("Combined inference complete",len(complete),base.REPS)
    except Exception as exc:
        status.update({"failure_stage":stage,"failure_type":type(exc).__name__})
        if status.get("status") not in ("validation_failed","point_failed"):
            status["status"]="failed"
        save_json(status,"bootstrap_diagnostics.json")
        print("Combined inference failed:",stage,type(exc).__name__)
        raise SystemExit(1) from None

if __name__=="__main__":
    main()
