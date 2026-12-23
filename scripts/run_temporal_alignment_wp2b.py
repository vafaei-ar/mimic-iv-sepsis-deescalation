#!/usr/bin/env python3
"""WP2b: fixed-cohort methodological contrasts, conditional on validated features.
No patient-level outputs. Historical reference remains distinct from rebuilt F.
"""
from __future__ import annotations
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

import validate_temporal_wp2_covariates as v
import run_post_iche_extension as base
from sepsis_deescalation import stats
from sepsis_deescalation.specification import PROGRESSIVE_MODELS

OUT=Path("outputs/publication_integration/temporal_alignment/wp2b")
CHECKPOINT=v.OUT/"local_only/covariates_BA1517ND.csv"
CHECKPOINT_SHA="eb8ec10be2dad2067fbedf48608d69025a8e250759b335839e3ae896ea0cd2df"
FULL=v.FULL
HIST=v.HISTORY
REPS=1000
SEED=base.SEED
TARGETS=("full","historical_F_support")
GRID=("A","B","C","D","E","F")
SPECS={}
for name,clinical,history in zip(GRID,(48,48,48,72,72,72),(0,48,72,0,48,72)):
    SPECS[name]=[x+"__c"+str(history if x in HIST else clinical)
                 for x in FULL if x not in HIST or history]
for name in ("historical_F","historical_D"):
    SPECS[name]=[x+"__ref72" for x in FULL if name=="historical_F" or x not in HIST]
for i,m in enumerate(PROGRESSIVE_MODELS[:3],1):
    SPECS["historical_M"+str(i)]=[x+"__ref72" for x in m["vars"]]
for name in ("M3_other","M3_other_recovery","M4_without_treatment","M4_without_recovery","M4_without_code_proxies"):
    SPECS["historical_"+name]=[x+"__ref72" for x in base.MODELS[name]]
REF=SPECS["historical_F"]
CONTRASTS={
 "B_minus_A":{"B":1,"A":-1},"E_minus_D":{"E":1,"D":-1},
 "C_minus_B":{"C":1,"B":-1},"F_minus_E":{"F":1,"E":-1},
 "D_minus_A":{"D":1,"A":-1},"E_minus_B":{"E":1,"B":-1},
 "F_minus_C":{"F":1,"C":-1},"interaction":{"F":1,"E":-1,"C":-1,"B":1},
 "F_minus_historical_F":{"F":1,"historical_F":-1},
 "D_minus_historical_D":{"D":1,"historical_D":-1},
 "historical_M2_minus_M1":{"historical_M2":1,"historical_M1":-1},
 "historical_M3_minus_M2":{"historical_M3":1,"historical_M2":-1},
 "historical_F_minus_M3":{"historical_F":1,"historical_M3":-1},
 "historical_other":{"historical_M3_other":1,"historical_M3":-1},
 "historical_recovery":{"historical_M3_other_recovery":1,"historical_M3_other":-1},
 "historical_diagnostic":{"historical_M4_without_treatment":1,"historical_M3_other_recovery":-1},
 "historical_treatment":{"historical_F":1,"historical_M4_without_treatment":-1},
 "historical_antibiotic_history":{"historical_F":1,"historical_D":-1},
 "historical_recovery_last":{"historical_F":1,"historical_M4_without_recovery":-1},
 "historical_code_proxy_sensitivity":{"historical_M4_without_code_proxies":1,"historical_F":-1}}
METRICS=("risk_absence","risk_presence","rd","ess_absence","ess_presence",
         "ess_fraction_absence","ess_fraction_presence","max_weight","weight_p99",
         "outside_support_fraction","outside_absence_fraction","outside_presence_fraction")
PAIRED=("rd","ess_absence","ess_presence","ess_fraction_absence","ess_fraction_presence",
        "max_weight","weight_p99","outside_support_fraction")

def require(ok,msg):
    if not bool(ok): raise RuntimeError(msg)

def save(name,obj):
    p=OUT/name
    q=p.with_suffix(".tmp")
    q.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    q.replace(p)

def csv(name,rows):
    p=OUT/name;q=p.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(q,index=False)
    q.replace(p)

def load():
    require(v.digest(CHECKPOINT)==CHECKPOINT_SHA,"Checkpoint hash mismatch")
    meta=json.loads((v.OUT/"validation.json").read_text())
    require(meta["status"]=="ready_for_review" and meta["checkpoint_sha256"]==CHECKPOINT_SHA
            and meta["historical_reference_gate"] and meta["synthetic_tests_passed"],"WP2a gate")
    require(v.digest(v.audit.PLAN)==meta["plan_sha256"],"Plan hash mismatch")
    cols=["hadm_id","subject_id","A"]+list(dict.fromkeys(c for cols in SPECS.values() for c in cols))
    d=pd.read_csv(CHECKPOINT,usecols=cols,float_precision="round_trip")
    original=pd.read_csv(v.audit.COHORT,usecols=["hadm_id","subject_id","A","death_by_horizon"]+FULL,
                         float_precision="round_trip",low_memory=False)
    require(d.hadm_id.is_unique and original.hadm_id.is_unique and len(d)==len(original)==9589,
            "Admission parity")
    original=original.set_index("hadm_id").loc[d.hadm_id].reset_index()
    require(d.hadm_id.equals(original.hadm_id) and d.subject_id.equals(original.subject_id)
            and d.A.equals(original.A),"Admission-level alignment")
    require(d.subject_id.nunique()==8452 and d.A.value_counts().to_dict()=={0:7726,1:1863},"Cohort parity")
    require(np.allclose(d[REF].to_numpy(float),original[FULL].to_numpy(float),rtol=1e-8,atol=1e-8,equal_nan=True),
            "Historical values changed")
    require(original.death_by_horizon.isin([0,1]).all(),"Invalid mortality")
    d["death_by_horizon"]=original.death_by_horizon.to_numpy()
    require(base.safe_endpoint(d,d.death_by_horizon),"Outcome disclosure gate")
    require(np.isfinite(d.drop(columns=["hadm_id","subject_id"]).to_numpy(float)).all(),"Nonfinite features")
    d["fold"]=base.assign_folds(d)
    return d

def fitted(d,cols):
    # Exactly the historical ridge preprocessing and penalty.
    x,_=base.design(d,d,cols)
    a=d.A.to_numpy(float)
    p=np.clip(expit(x@base.ridge_fit(x,a)),.001,.999)
    w=np.where(a==1,a.mean()/p,(1-a.mean())/(1-p))
    require(np.isfinite(w).all() and (w>0).all(),"Weight validity")
    return p,w

def metrics(d,p,w):
    a=d.A.to_numpy()==1
    y=d.death_by_horizon.to_numpy(float)
    t,c=w[a],w[~a]
    r1,r0=np.average(y[a],weights=t),np.average(y[~a],weights=c)
    et,ec=t.sum()**2/np.dot(t,t),c.sum()**2/np.dot(c,c)
    outside=(p<.05)|(p>.95)
    out=np.array([r1,r0,r1-r0,et,ec,et/a.sum(),ec/(~a).sum(),
                  w.max(),np.quantile(w,.99),outside.mean(),outside[a].mean(),outside[~a].mean()])
    require(np.isfinite(out).all(),"Nonfinite estimate")
    return out

def cross_auc(d,cols):
    a=d.A.to_numpy()
    ps=np.full(len(d),np.nan)
    for fold in range(base.FOLDS):
        te=d.fold.eq(fold).to_numpy(); tr=~te
        require(te.any() and np.unique(a[tr]).size==2,"Invalid fold")
        require(not set(d.subject_id[tr])&set(d.subject_id[te]),"Patient fold leakage")
        x,z=base.design(d.loc[tr],d.loc[te],cols)
        ps[te]=expit(z@base.ridge_fit(x,a[tr]))
    require(np.isfinite(ps).all(),"Missing fold predictions")
    return base.audit.auc(a,ps)

def point_diagnostics(d,p,w,cols,target,name):
    a=d.A.to_numpy()==1
    work=d.copy()
    work["SW_A"]=w
    ref=stats.balance_table(work,REF)
    inc=stats.balance_table(work,cols)
    # For the grid, the common rebuilt72 and rebuilt48 reference sets include
    # all terms at each cutoff, even if omitted from this particular model.
    rows=[]
    result={"target":target,"model":name,"n":len(d),"n_absence":int(a.sum()),
            "n_presence":int((~a).sum()),"n_terms_requested":len(cols),
            "treatment_auc_patient_disjoint":cross_auc(d,cols),
            "treatment_auc_in_sample":base.audit.auc(a,p)}
    for label,b in (("historical72",ref),("included",inc),
                    ("rebuilt72",stats.balance_table(work,SPECS["F"])),
                    ("rebuilt48",stats.balance_table(work,SPECS["B"]))):
        require(len(b)>0,"Empty balance")
        result["max_smd_"+label]=float(b.after.max())
        result["n_smd_gt_0_10_"+label]=int((b.after>.1).sum())
        result["worst_"+label]=str(b.loc[b.after.idxmax(),"variable"])
        for r in b.itertuples(index=False):
            rows.append(dict(target=target,model=name,reference_set=label,variable=r.variable,
                             before=r.before,after=r.after,signed_before=r.signed_before,signed_after=r.signed_after))
    for label,mask in (("absence",a),("presence",~a)):
        for q in (.01,.05,.25,.5,.75,.95,.99):
            result[f"ps_{label}_q{int(q*100):02d}"]=float(np.quantile(p[mask],q))
        result[f"weight_{label}_median"]=float(np.median(w[mask]))
        result[f"weight_{label}_p99"]=float(np.quantile(w[mask],.99))
        result[f"weight_{label}_max"]=float(w[mask].max())
    result["weight_median"]=float(np.median(w))
    return result,rows

def compute(d,point=False):
    p,w=fitted(d,REF)
    sub=d.loc[(p>=.05)&(p<=.95)].copy()
    require(min(int(sub.A.sum()),int((sub.A==0).sum()))>=20,"Insufficient fixed support")
    arrays=[];diagnostics=[];balances=[]
    for target,s in zip(TARGETS,(d,sub)):
        target_values=[]
        cache={}
        for name,cols in SPECS.items():
            key=tuple(cols)
            if key not in cache:
                cache[key]=(p,w) if target=="full" and name=="historical_F" else fitted(s,cols)
            pp,ww=cache[key]
            z=metrics(s,pp,ww)
            target_values.append(z)
            if point:
                diag,b=point_diagnostics(s,pp,ww,cols,target,name)
                diagnostics.append({**diag,**dict(zip(METRICS,z))})
                balances.extend(b)
        arrays.append(target_values)
    return np.array(arrays),diagnostics,balances

def init(d):
    global DATA,GROUPS
    DATA=d
    GROUPS=list(d.groupby("subject_id",sort=False).indices.values())

def worker(seed):
    try:
        rng=np.random.default_rng(seed)
        idx=np.concatenate([GROUPS[i] for i in rng.integers(0,len(GROUPS),len(GROUPS))])
        with threadpool_limits(limits=1):
            return compute(DATA.iloc[idx].reset_index(drop=True))[0],None
    except Exception as e:
        return None,type(e).__name__

def validate_point(rows):
    r={(x["target"],x["model"]):x for x in rows}
    for target,model,rd in [("full","historical_F",.00935369),
                            ("full","historical_D",-.01282040),
                            ("historical_F_support","historical_F",-.01076106),
                            ("historical_F_support","historical_D",-.01738765)]:
        require(abs(r[target,model]["rd"]-rd)<5e-6,"Historical RD parity")
    h=r["full","historical_F"];s=r["historical_F_support","historical_F"]
    require((h["n"],h["n_absence"],s["n"],s["n_absence"])==(9589,1863,7826,1818),"Support parity")
    require(abs(h["ess_absence"]-571.994712)<.05 and
            abs(h["max_smd_historical72"]-.137177176)<.00005 and
            abs(h["max_weight"]-37.695888)<.005,"Historical diagnostic parity")
    for t in TARGETS:
        require(len({(x["n"],x["n_absence"]) for x in rows if x["target"]==t})==1,"Target parity")

def smoke():
    require(len(FULL)==90 and len(HIST)==8,"Term count")
    require([len(SPECS[n]) for n in GRID]==[82,90,90,82,90,90],"Grid mapping")
    require(set(SPECS["historical_D"])==set(REF)-{x+"__ref72" for x in HIST},"Historical D mapping")
    require(all(set(c)<=set(SPECS) and sum(c.values())==0 for c in CONTRASTS.values()),"Contrast specification")
    # Each cell has one and only one representation of a term.
    require(all(len(c)==len({x.split("__")[0] for x in c}) for c in SPECS.values()),"Duplicate terms")
    d=pd.DataFrame({"A":[0,0,1,1],"death_by_horizon":[0,1,0,1]})
    z=metrics(d,np.repeat(.5,4),np.ones(4))
    require(np.allclose(z[:7],[.5,.5,0,2,2,1,1]),"Metric test")

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    status={"status":"started","requested":REPS,"source_wp2a":"BA1517ND","seed":SEED}
    stage="inputs"
    try:
        smoke()
        d=load()
        save("design.json",{"source_wp2a":"BA1517ND","checkpoint_sha256":CHECKPOINT_SHA,
             "plan_sha256":v.digest(v.audit.PLAN),"models":SPECS,"contrasts":CONTRASTS,
             "targets":list(TARGETS),"ridge_alpha":base.ALPHA,"bootstrap_seed":SEED,
             "fold_seed":base.FOLD_SEED,"folds":base.FOLDS,"bootstrap_reps":REPS,
             "bootstrap_min_joint_success":950,"support_rule":"historical corrected F PS [0.05,0.95], refitted each draw; same subset across models",
             "n":len(d),"patients":int(d.subject_id.nunique()),"absence":1863,"presence":7726,
             "inference":"Patient-cluster percentile bootstrap conditional on constructed covariates. Legacy feature-construction imputation and severity normalization fixed; ridge preprocessing re-estimated per fold and draw.",
             "prediction":"Patient-disjoint treatment-only folds conditional on constructed features and (for restricted analyses) full-sample support selection; not external validation.",
             "interpretation":"Model-specification contrasts, not causal bias or effect estimates. Historical corrected F distinct from rebuilt F. All model contrasts exploratory.",
             "synthetic_tests_passed":True})
        stage="point"
        with threadpool_limits(limits=1):
            point,rows,balance=compute(d,True)
        validate_point(rows)
        # Check actual mortality event counts for both groups in the selected support,
        # without exporting any counts or patient records.
        p,_=fitted(d,REF)
        s=d.loc[(p>=.05)&(p<=.95)]
        require(base.safe_endpoint(s,s.death_by_horizon),"Restricted outcome disclosure gate")
        csv("point_diagnostics.csv",rows)
        csv("balance.csv",balance)
        stage="bootstrap"
        successes=[];fail=Counter()
        seeds=np.random.SeedSequence(SEED).generate_state(REPS,dtype=np.uint64)
        base.progress(0,REPS,"WP2b shared patient-cluster resamples")
        with ProcessPoolExecutor(max_workers=4,mp_context=get_context("fork"),initializer=init,initargs=(d,)) as ex:
            for j,(z,err) in enumerate(ex.map(worker,seeds,chunksize=1),1):
                if err:fail[err]+=1
                elif z.shape!=point.shape or not np.isfinite(z).all():fail["invalid_array"]+=1
                else:successes.append(z)
                if j%10==0 or j==REPS:base.progress(j,REPS,"WP2b shared patient-cluster resamples")
        status.update(joint_successes=len(successes),failures=dict(fail),historical_parity=True,
                      status="complete" if len(successes)>=950 else "validation_failed")
        save("bootstrap_diagnostics.json",status)
        require(len(successes)>=950,"Joint success gate")
        stage="summaries"
        draws=np.stack(successes)
        summaries=[];paired=[]
        names=list(SPECS)
        for i,target in enumerate(TARGETS):
            for j,name in enumerate(names):
                for k,metric in enumerate(METRICS):
                    # Do not export per-resample values; intervals are aggregates.
                    lo,hi=np.percentile(draws[:,i,j,k],[2.5,97.5])
                    summaries.append(dict(target=target,model=name,metric=metric,estimate=point[i,j,k],lower_95=lo,upper_95=hi))
            for label,coefs in CONTRASTS.items():
                for metric in PAIRED:
                    k=METRICS.index(metric)
                    est=sum(c*point[i,names.index(n),k] for n,c in coefs.items())
                    z=sum(c*draws[:,i,names.index(n),k] for n,c in coefs.items())
                    lo,hi=np.percentile(z,[2.5,97.5])
                    paired.append(dict(target=target,contrast=label,metric=metric,estimate=est,lower_95=lo,upper_95=hi))
        csv("model_intervals.csv",summaries)
        csv("paired_contrasts.csv",paired)
        status["status"]="complete"
        save("bootstrap_diagnostics.json",status)
        print("WP2b complete; historical parity passed; joint resamples",len(successes),REPS)
    except Exception as e:
        status.update(status="failed",stage=stage,failure_type=type(e).__name__)
        save("bootstrap_diagnostics.json",status)
        raise SystemExit("WP2b failed at "+stage+" ("+type(e).__name__+")") from None

if __name__=="__main__":
    main()
