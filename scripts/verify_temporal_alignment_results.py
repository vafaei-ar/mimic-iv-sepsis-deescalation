#!/usr/bin/env python3
"""WP5 computational verification of existing WP1-4 results.

Separate numerical implementation; no new estimand, data extraction, seed,
model specification or patient-level output. Not independent human review.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from collections import Counter
import hashlib
import json
import os
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

ROOT=Path("outputs/publication_integration/temporal_alignment")
OUT=ROOT/"verification"
CHECKPOINT=ROOT/"wp2a/local_only/covariates_BA1517ND.csv"
REFERENCE=Path("outputs/mimic/mimic_iv_v5_7_final_20260820T003506Z/audits/vital_repair/analysis_cohort_vital_corrected.csv")
PLAN=Path("docs/plans/MIMIC_IV_Deescalation_Temporal_Analysis_Plan_2026-12-22.md")
HASHES={
  "outputs/publication_integration/temporal_alignment/wp1/coverage_and_icu.json": "9361b0cd9c2c3354fa1ddbf127bda7752e904c6868d777c7c14c53ee0db41c9d",
  "outputs/publication_integration/temporal_alignment/wp1/design_and_parity.json": "d9ebc428cfe6b95b3ea72ee3368cfd8cc908a74bbf20414aa8fb248c4b061f0a",
  "outputs/publication_integration/temporal_alignment/wp1/drug_class_transitions.json": "760d7c180c8cdfc0975ff9a5953a53889a1a09a83af301163fe9f7a512ae3d65",
  "outputs/publication_integration/temporal_alignment/wp1/measurement_timing.json": "c8e9adf50d2c36a1a1eadb0c91cefb502665aaf7cc989b97c2e46408aa56bdb2",
  "outputs/publication_integration/temporal_alignment/wp2a/feature_parity.json": "c3a22db3f8273f7fca36d3dcb70fca203244d84afcce348b884d52a7351a8aed",
  "outputs/publication_integration/temporal_alignment/wp2a/reference_weight_diagnostics.json": "0303df4f6c0ce3632daaf7438ea730cd7551202914af94c5af886a0cf33405f7",
  "outputs/publication_integration/temporal_alignment/wp2a/validation.json": "b81d01f2c81443037b7c59351abc6be8c8c0a5a43146dd530aff8d72c6fe3db0",
  "outputs/publication_integration/temporal_alignment/wp2a/variable_mapping.json": "a69025e3ef885ed77231d53ead71364d32d7dfc4396c6558b2f7acd31685d971",
  "outputs/publication_integration/temporal_alignment/wp2b/balance.csv": "6057702d51bb527aacb03164f3f37e6df3619a050c3680824554ee055d5f59e4",
  "outputs/publication_integration/temporal_alignment/wp2b/bootstrap_diagnostics.json": "0286f690c4a0a99a0939ebc97f1964eb176d7f17b6d551431d05e8324ac45206",
  "outputs/publication_integration/temporal_alignment/wp2b/design.json": "74f9b7ad6665fce25fc904fc8cb47b22810313572a8a37a616c7dc11547a6c7c",
  "outputs/publication_integration/temporal_alignment/wp2b/model_intervals.csv": "e0c22464e103a67d0379a7948e00fe67a91f2aa7d849d895c356528d8a1a0988",
  "outputs/publication_integration/temporal_alignment/wp2b/paired_contrasts.csv": "c35f432973db1e94a1eb838d0cea1bd124fbd17c6edd7626ab4938088200d73a",
  "outputs/publication_integration/temporal_alignment/wp2b/point_diagnostics.csv": "ecf4f4e3d17542f8c85f13e8928b921718aa51fc8a461fd2935d98843425905f",
  "outputs/publication_integration/temporal_alignment/wp3/coverage_categories.json": "43e8295d4d9bc9b496e361883e07226caf0022f0da5d1cf35668380f773774d0",
  "outputs/publication_integration/temporal_alignment/wp3/restart_risk_sets.json": "86209c32144f8008ea22d2b99abc698ae6e426d27ae51d7448d43bde9cefc6a1",
  "outputs/publication_integration/temporal_alignment/wp3/validation.json": "d07fb05d8fe09cf9860a088386bc0b27732d31acea3fea135b0ac43383c08279",
  "outputs/publication_integration/temporal_alignment/wp3/vasopressor_partition.json": "17c393d3770cff332a3e7ff7e832e1fc8ba44b0d43b7ab5e3e5aff4c97992207",
  "outputs/publication_integration/temporal_alignment/wp4/baseline_support_screen.json": "27cad7d397ac56d3ffef434e458eb8542a59c74d3ecbd0057f16ea1f3e8b72e5",
  "outputs/publication_integration/temporal_alignment/wp4/candidate_and_early_events.json": "49c38d38f88dddd1a69a496b85a618ef8368da3e332f2f9103c76d30a563fcc8",
  "outputs/publication_integration/temporal_alignment/wp4/measurement_availability.json": "27c95997dad6bad7d3db3cd18ccacbf8e77deafe7b1469490e6ba8a6c3e9b6b4",
  "outputs/publication_integration/temporal_alignment/wp4/observed_trajectories.json": "df819bb1cd49a1e5d85376a2e8a9e0de5a510645d7e462e41f175dea68f663fa",
  "outputs/publication_integration/temporal_alignment/wp4/validation.json": "d97f6efb6c919ce1f36158d8828437a0c07513eb7481655bc1ea0416228ecad9"
}
METRICS=["risk_absence","risk_presence","rd","ess_absence","ess_presence",
    "ess_fraction_absence","ess_fraction_presence","max_weight","weight_p99",
    "outside_support_fraction","outside_absence_fraction","outside_presence_fraction"]
# Tolerances are set before replay, not adjusted based on results.
# Risk units are fractions: 5e-6 = 0.0005 percentage points.
TOL={k:5e-6 for k in METRICS}
TOL.update(ess_absence=.1,ess_presence=.1,ess_fraction_absence=5e-5,
    ess_fraction_presence=5e-5,max_weight=.02,weight_p99=.002,
    outside_support_fraction=.0003,outside_absence_fraction=.0006,outside_presence_fraction=.0003)
BAL_TOL=2e-5
AUC_TOL=2e-5

def check(ok,message):
    if not bool(ok): raise RuntimeError(message)

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def save(name,obj):
    p=OUT/name;q=p.with_suffix(".tmp")
    q.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    q.replace(p)

def read_json(p):
    return json.loads(p.read_text())

def progress(n,msg):
    name=os.environ.get("RUNRELAY_PROGRESS_FILE")
    if name:
        p=Path(name);q=p.with_name(p.name+".tmp")
        q.write_text(json.dumps(dict(schema_version=1,current=n,total=1000,
            fraction=n/1000,phase="Numerical verification",message=msg,
            unit="replayed cluster draws",updated_at_epoch=time.time())))
        q.replace(p)

def matrix(train,test,cols):
    # Separate implementation of declared preprocessing, preserving column order.
    tr=[np.ones(len(train))];te=[np.ones(len(test))]
    for col in cols:
        a=train[col].to_numpy(float);b=test[col].to_numpy(float)
        f=np.isfinite(a);levels=np.unique(a[f])
        if len(levels)<2:continue
        if set(levels)<={0.,1.}:
            tr.append(np.where(f,a,0.));te.append(np.where(np.isfinite(b),b,0.))
        else:
            mean=a[f].mean();sd=a[f].std()
            if not np.isfinite(sd) or sd<=0:continue
            tr.append(np.clip((np.where(f,a,mean)-mean)/sd,-8,8))
            te.append(np.clip((np.where(np.isfinite(b),b,mean)-mean)/sd,-8,8))
    return np.column_stack(tr),np.column_stack(te)

def fit(train,test,cols):
    x,z=matrix(train,test,cols)
    y=train.A.to_numpy(float);n=len(y)
    check(np.unique(y).size==2,"Single treatment arm")
    def loss(beta):
        eta=x@beta
        g=x.T@(expit(eta)-y)/n
        g[1:]+=.001*beta[1:]
        return np.mean(np.logaddexp(0,eta)-y*eta)+.001/2*np.sum(beta[1:]**2),g
    start=np.zeros(x.shape[1]);p=np.clip(y.mean(),.001,.999)
    start[0]=np.log(p/(1-p))
    r=minimize(loss,start,jac=True,method="L-BFGS-B",
        options={"maxiter":500,"gtol":1e-7,"ftol":1e-11})
    check(r.success and np.isfinite(r.x).all(),"Optimizer failure")
    return expit(z@r.x)

def weighted(d,cols):
    p=np.clip(fit(d,d,cols),.001,.999)
    a=d.A.to_numpy()==1
    w=np.where(a,a.mean()/p,(1-a.mean())/(1-p))
    return p,w

def metrics(d,p,w):
    a=d.A.to_numpy()==1;y=d.death_by_horizon.to_numpy(float)
    w1,w0=w[a],w[~a]
    r1=np.dot(w1,y[a])/w1.sum();r0=np.dot(w0,y[~a])/w0.sum()
    e1=w1.sum()**2/np.dot(w1,w1);e0=w0.sum()**2/np.dot(w0,w0)
    o=(p<.05)|(p>.95)
    return np.array([r1,r0,r1-r0,e1,e0,e1/a.sum(),e0/(~a).sum(),
        w.max(),np.quantile(w,.99),o.mean(),o[a].mean(),o[~a].mean()])

def auc(a,p):
    a=np.asarray(a)==1
    ranks=rankdata(p,method="average")
    n=a.sum();m=(~a).sum()
    return float((ranks[a].sum()-n*(n+1)/2)/(n*m))

def cv(d,cols):
    pred=np.full(len(d),np.nan)
    for k in range(3):
        te=d.fold.eq(k);tr=~te
        check(not set(d.loc[tr,"subject_id"])&set(d.loc[te,"subject_id"]),"Patient leakage")
        pred[te.to_numpy()]=fit(d.loc[tr],d.loc[te],cols)
    check(np.isfinite(pred).all(),"CV predictions missing")
    return auc(d.A,pred)

def signed_smd(d,col,w):
    x=d[col].to_numpy(float);a=d.A.to_numpy()==1
    levels=np.unique(x[np.isfinite(x)])
    if len(levels)<2:return None
    binary=set(levels)<={0.,1.}
    x=np.where(np.isfinite(x),x,0. if binary else np.nanmean(x))
    def summary(mask):
        u=x[mask];v=w[mask];m=np.dot(u,v)/v.sum()
        var=m*(1-m) if binary else np.dot(v,(u-m)**2)/v.sum()
        return m,var
    mt,vt=summary(a);mc,vc=summary(~a)
    sd=np.sqrt((vt+vc)/2)
    return float((mt-mc)/sd) if sd>0 and np.isfinite(sd) else 0.

def targets(d):
    p,w=weighted(d,SPECS["historical_F"])
    sub=d.loc[(p>=.05)&(p<=.95)].copy()
    return [(d,(p,w)),(sub,None)]

def all_estimates(d):
    result=[]
    for i,(s,reference) in enumerate(targets(d)):
        vals=[]
        for name,cols in SPECS.items():
            p,w=reference if i==0 and name=="historical_F" else weighted(s,cols)
            vals.append(metrics(s,p,w))
        result.append(vals)
    return np.array(result)

def worker(seed):
    try:
        rng=np.random.default_rng(seed)
        idx=np.concatenate([GROUPS[i] for i in rng.integers(0,len(GROUPS),len(GROUPS))])
        with threadpool_limits(limits=1):
            out=all_estimates(DATA.iloc[idx].reset_index(drop=True))
        check(np.isfinite(out).all(),"Nonfinite replay")
        return out,None
    except Exception as e:return None,type(e).__name__

def init(d,specs):
    global DATA,GROUPS,SPECS
    DATA=d;SPECS=specs
    # Preserve first-appearance ordering of patient clusters.
    groups={}
    for i,p in enumerate(d.subject_id):groups.setdefault(p,[]).append(i)
    GROUPS=[np.asarray(v,dtype=int) for v in groups.values()]

class Audit:
    def __init__(self):
        self.counts=Counter();self.errors=Counter();self.max_error={};self.examples=[]
    def compare(self,kind,key,observed,expected,tol):
        self.counts[kind]+=1
        err=abs(float(observed)-float(expected))
        if not np.isfinite(err):err=float("inf")
        if np.isfinite(err):self.max_error[kind]=max(self.max_error.get(kind,0.),err)
        if err>tol:
            self.errors[kind]+=1
            if len(self.examples)<40:
                self.examples.append({"check":kind,"key":str(key),"absolute_error":err if np.isfinite(err) else None,
                    "tolerance":tol})
    def result(self):
        return {"checks":dict(self.counts),"failed_checks":dict(self.errors),
            "maximum_absolute_error_by_check_type":self.max_error,"discrepancy_examples":self.examples}

def main():
    global SPECS
    OUT.mkdir(parents=True,exist_ok=True)
    stage="integrity";report={"status":"started","source_jobs":["BQTQHT2C","BA1517ND","807550HA","3M6GG3CA","N9XP2B6K"]}
    q=Audit()
    try:
        verified={p:sha(Path(p))==h for p,h in HASHES.items()}
        save("artifact_integrity.json",{"checks":verified,"verified_count":sum(verified.values()),"expected_count":len(verified)})
        check(all(verified.values()),"Canonical artifact hash mismatch")
        design=read_json(ROOT/"wp2b/design.json")
        SPECS=design["models"];names=list(SPECS);tn=design["targets"]
        check(len(names)==16 and tn==["full","historical_F_support"],"Model design")
        check(design["ridge_alpha"]==.001 and design["bootstrap_reps"]==1000 and design["folds"]==3,"Estimator design")
        check(sha(CHECKPOINT)==design["checkpoint_sha256"] and sha(PLAN)==design["plan_sha256"],"Input digest")
        hist=[c.split("__")[0] for c in SPECS["historical_F"]]
        abx=set(hist)-{c.split("__")[0] for c in SPECS["historical_D"]}
        check(len(hist)==90 and len(abx)==8,"Covariate block counts")
        for name,c,h in zip("ABCDEF",[48,48,48,72,72,72],[0,48,72,0,48,72]):
            expected=[v+"__c"+str(h if v in abx else c) for v in hist if v not in abx or h]
            check(SPECS[name]==expected,"Grid column mapping")
        cols=["hadm_id","subject_id","A"]+list(dict.fromkeys(c for l in SPECS.values() for c in l))
        d=pd.read_csv(CHECKPOINT,usecols=cols,float_precision="round_trip")
        r=pd.read_csv(REFERENCE,usecols=["hadm_id","subject_id","A","death_by_horizon"]+hist,float_precision="round_trip",low_memory=False)
        check(d.hadm_id.is_unique and r.hadm_id.is_unique and len(d)==len(r)==9589,"Admission grain")
        r=r.set_index("hadm_id").loc[d.hadm_id].reset_index()
        check(d.subject_id.equals(r.subject_id) and d.A.equals(r.A),"Reference alignment")
        check(d.subject_id.nunique()==8452 and d.A.value_counts().to_dict()=={0:7726,1:1863},"Cohort counts")
        check(np.allclose(d[SPECS["historical_F"]].to_numpy(float),r[hist].to_numpy(float),atol=1e-8,rtol=1e-8),"Historical reference values")
        check(r.death_by_horizon.isin([0,1]).all(),"Mortality definition")
        d["death_by_horizon"]=r.death_by_horizon.to_numpy()
        patients=np.sort(d.subject_id.unique())
        np.random.default_rng(design["fold_seed"]).shuffle(patients)
        d["fold"]=d.subject_id.map({p:i%3 for i,p in enumerate(patients)})
        check(np.isfinite(d.drop(columns=["hadm_id","subject_id"]).to_numpy(float)).all(),"Nonfinite inputs")
        stage="point_and_balance"
        old=pd.read_csv(ROOT/"wp2b/point_diagnostics.csv").set_index(["target","model"],verify_integrity=True)
        bal=pd.read_csv(ROOT/"wp2b/balance.csv").set_index(["target","model","reference_set","variable"],verify_integrity=True)
        seen=set();point=[]
        with threadpool_limits(limits=1):
            for i,(s,reference) in enumerate(targets(d)):
                target=tn[i];vals=[]
                for name,cols in SPECS.items():
                    key=(target,name);z=old.loc[key]
                    p,w=reference if i==0 and name=="historical_F" else weighted(s,cols)
                    m=metrics(s,p,w);vals.append(m)
                    for k,value in zip(METRICS,m):q.compare(k,key,value,z[k],TOL[k])
                    for k,value in [("n",len(s)),("n_absence",int(s.A.sum())),("n_presence",int(s.A.eq(0).sum())),("n_terms_requested",len(cols))]:
                        q.compare("count",key+(k,),value,z[k],0)
                    q.compare("cv_auc",key,cv(s,cols),z.treatment_auc_patient_disjoint,AUC_TOL)
                    q.compare("in_sample_auc",key,auc(s.A,p),z.treatment_auc_in_sample,AUC_TOL)
                    for label,mask in [("absence",s.A.eq(1).to_numpy()),("presence",s.A.eq(0).to_numpy())]:
                        for prob in (.01,.05,.25,.5,.75,.95,.99):
                            k=f"ps_{label}_q{int(prob*100):02d}"
                            q.compare("ps_quantile",key+(k,),np.quantile(p[mask],prob),z[k],2e-5)
                        for label2,fn in [("median",np.median),("p99",lambda u:np.quantile(u,.99)),("max",np.max)]:
                            k=f"weight_{label}_{label2}"
                            q.compare("weight_quantile",key+(k,),fn(w[mask]),z[k],.02)
                    q.compare("weight_median",key,np.median(w),z.weight_median,.002)
                    for label,variables in [("historical72",SPECS["historical_F"]),("included",cols),("rebuilt72",SPECS["F"]),("rebuilt48",SPECS["B"])]:
                        abs_after=[]
                        for v in variables:
                            before=signed_smd(s,v,np.ones(len(s)))
                            if before is None:continue
                            after=signed_smd(s,v,w)
                            k=key+(label,v);seen.add(k);b=bal.loc[k]
                            for col,value in [("before",abs(before)),("after",abs(after)),("signed_before",before),("signed_after",after)]:
                                q.compare("variable_smd",k+(col,),value,b[col],BAL_TOL)
                            abs_after.append(abs(after))
                        q.compare("max_smd",key+(label,),max(abs_after),z["max_smd_"+label],BAL_TOL)
                        q.compare("smd_count",key+(label,),sum(x>.1 for x in abs_after),z["n_smd_gt_0_10_"+label],0)
                point.append(vals)
        check(seen==set(bal.index),"Balance key coverage")
        check(len(old)==32,"Point table row coverage")
        point=np.array(point)
        save("point_and_balance_verification.json",{"balance_rows_verified":len(seen),"model_target_pairs":len(old),
              "audit":q.result(),"tolerances":TOL,"balance_tolerance":BAL_TOL,"auc_tolerance":AUC_TOL})
        stage="bootstrap_replay"
        # Reproduce exactly the original seeds and cluster resamples. The original
        # output contains only quantiles, so a full replay verifies intervals.
        draws=[];fail=Counter()
        seeds=np.random.SeedSequence(design["bootstrap_seed"]).generate_state(1000,dtype=np.uint64)
        progress(0,"Point and balance audit saved; replaying original seeds")
        with ProcessPoolExecutor(max_workers=4,mp_context=get_context("fork"),initializer=init,initargs=(d,SPECS)) as ex:
            for j,(res,err) in enumerate(ex.map(worker,seeds,chunksize=1),1):
                if err:fail[err]+=1
                else:draws.append(res)
                if j%10==0 or j==1000:progress(j,"Replaying original patient-cluster resamples")
        original=read_json(ROOT/"wp2b/bootstrap_diagnostics.json")
        check(len(draws)==original["joint_successes"]==1000 and not fail,"Bootstrap success parity")
        boot=np.stack(draws)
        stage="intervals"
        mi=pd.read_csv(ROOT/"wp2b/model_intervals.csv").set_index(["target","model","metric"],verify_integrity=True)
        pc=pd.read_csv(ROOT/"wp2b/paired_contrasts.csv").set_index(["target","contrast","metric"],verify_integrity=True)
        check(len(mi)==2*16*len(METRICS),"Model interval row count")
        check(len(pc)==2*len(design["contrasts"])*8,"Paired interval row count")
        for (t,n,m),r0 in mi.iterrows():
            i,j,k=tn.index(t),names.index(n),METRICS.index(m)
            lo,hi=np.percentile(boot[:,i,j,k],[2.5,97.5])
            for col,val in [("estimate",point[i,j,k]),("lower_95",lo),("upper_95",hi)]:
                q.compare("interval_"+m,(t,n,col),val,r0[col],TOL[m])
        for (t,c,m),r0 in pc.iterrows():
            i,k=tn.index(t),METRICS.index(m)
            coeff=design["contrasts"][c]
            est=sum(v*point[i,names.index(n),k] for n,v in coeff.items())
            vals=sum(v*boot[:,i,names.index(n),k] for n,v in coeff.items())
            lo,hi=np.percentile(vals,[2.5,97.5])
            for col,val in [("estimate",est),("lower_95",lo),("upper_95",hi)]:
                q.compare("paired_"+m,(t,c,col),val,r0[col],2*TOL[m])
            # Direction of CI relative to zero is also a hard parity criterion.
            if m in ("rd","ess_absence"):
                q.compare("contrast_ci_direction",(t,c,m),int(lo>0)-int(hi<0),
                    int(r0.lower_95>0)-int(r0.upper_95<0),0)
        save("interval_verification.json",{"replayed_draws":len(draws),"failures":dict(fail),
            "model_interval_rows":len(mi),"paired_contrast_rows":len(pc),"audit":q.result()})
        report.update(status="passed" if not q.errors else "discrepancies",
            artifact_hashes_verified=sum(verified.values()),balance_rows=len(seen),
            point_model_target_pairs=len(old),replayed_draws=len(draws),audit=q.result(),
            human_independent_review=False,psu_independent_review=False,new_scientific_analysis=False,
            limitations=["Alternative implementation uses the same SciPy optimizer and model specification, not a different estimand.",
             "Replays original seeds and fixed constructed covariates; not new inference or external validation.",
             "WP1, WP2a, WP3 and WP4 artifacts verified by digest, not raw-source independent reconstruction.",
             "No claim of causal validity or independent human sign-off."])
        save("verification.json",report)
        check(not q.errors,"Numerical discrepancies require review")
        print("Verification passed; original aggregate artifacts and six-cell numerical replay checked.")
    except Exception as e:
        report.update(status="failed",stage=stage,failure_type=type(e).__name__,audit=q.result())
        save("verification.json",report)
        raise SystemExit("Verification failed at "+stage+" ("+type(e).__name__+")") from None

if __name__=="__main__":
    main()
