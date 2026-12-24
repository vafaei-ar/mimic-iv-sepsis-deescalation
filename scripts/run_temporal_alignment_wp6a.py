#!/usr/bin/env python3
"""Outcome-blinded semi-synthetic structural coupling benchmark, WP6a."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
import os
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import run_temporal_alignment_wp2b as b
import audit_temporal_alignment_wp1 as a
from sepsis_deescalation import mimic_io as io
from sepsis_deescalation.config import load_config,resolve_mimic_source
from sepsis_deescalation.antibiotics import (prepare_coverage,systemic_antibiotic_mask,
    ANTI_MRSA_PATTERN,ANTIPSEUDOMONAL_PATTERN,CARBAPENEM_PATTERN,ANAEROBIC_PATTERN)

ROOT=Path("outputs/publication_integration/temporal_alignment")
OUT=ROOT/"wp6a"
PLAN=Path("docs/plans/temporal_alignment_wp6_amendment.md")
REPS=200
SEED=20261224
GRID=list(b.GRID)
HIST=list(b.HIST)
HC=[v+"__c"+str(h) for h in (48,72) for v in HIST]
METRICS=["treatment_auc_patient_disjoint","ess_absence","ess_presence","ess_fraction_absence",
         "ess_fraction_presence","max_weight","weight_p99","outside_support_fraction",
         "outside_absence_fraction","outside_presence_fraction"]
CONTRASTS={k:v for k,v in b.CONTRASTS.items() if set(v)<=set(GRID)}
MARGINS=["active48","crossing72","union_hours_72_96_mean","absence_last_end_median",
         "internal_gap_fraction","absence_fraction"]+[x+"_mean" for x in HC[:4]+HC[8:12]]
SCENARIOS=["permutation","interval_simulation"]
def check(ok,msg):
    if not bool(ok):raise RuntimeError(msg)
def save(name,x):
    p=OUT/name;q=p.with_suffix(".tmp");q.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n");q.replace(p)
def csv(name,rows):
    p=OUT/name;q=p.with_suffix(".tmp");pd.DataFrame(rows).to_csv(q,index=False);q.replace(p)
def progress(n,msg):
    name=os.environ.get("RUNRELAY_PROGRESS_FILE")
    if name:
        p=Path(name);q=p.with_name(p.name+".tmp")
        q.write_text(json.dumps(dict(schema_version=1,current=n,total=2*REPS,fraction=n/(2*REPS),
            phase="WP6a outcome-blinded benchmark",message=msg,unit="benchmark replicates",updated_at_epoch=time.time())))
        q.replace(p)
def load():
    check(b.v.digest(b.CHECKPOINT)==b.CHECKPOINT_SHA,"Checkpoint digest")
    v=json.loads((b.v.OUT/"validation.json").read_text())
    check(v["historical_reference_gate"] and v["synthetic_tests_passed"] and
          v["checkpoint_sha256"]==b.CHECKPOINT_SHA and b.v.digest(a.PLAN)==v["plan_sha256"],"WP2a validation")
    check(json.loads((ROOT/"verification/verification.json").read_text())["status"]=="passed","WP5 gate")
    cols=["hadm_id","subject_id","A"]+list(dict.fromkeys(c for n in GRID for c in b.SPECS[n]))
    d=pd.read_csv(b.CHECKPOINT,usecols=cols,float_precision="round_trip")
    ref=a.read_reference().loc[d.hadm_id].reset_index(drop=True)
    check(len(d)==9589 and d.hadm_id.is_unique and d.subject_id.nunique()==8452,"Cohort")
    check(d.A.equals(ref.A) and d.subject_id.equals(ref.subject_id),"Reference alignment")
    check(np.isfinite(d.to_numpy(float)).all(),"Finite input")
    d["fold"]=b.base.assign_folds(d)
    return d,ref

class Intervals:
    def __init__(self,ref):
        cfg=load_config("config/mimic.yaml");source=resolve_mimic_source(cfg)
        check(cfg["medications"]["missing_stop_fill_hours"]==24,"Stop fill")
        rx=prepare_coverage(io.prescriptions(source,set(ref.hadm_id.astype(int))),24)
        rx["broad"]=systemic_antibiotic_mask(rx,True)
        rx["systemic"]=systemic_antibiotic_mask(rx,False)
        z=a.relative(rx.loc[rx.broad|rx.systemic],ref,"coverage_start","coverage_stop")
        z=z.loc[z.s.notna()&z.e.notna()&z.s.lt(96)&z.e.gt(0)].copy()
        z["s"]=z.s.clip(lower=0);z["e"]=z.e.clip(upper=96)
        z=z.loc[z.e.gt(z.s)].copy()
        z["row"]=z.hadm_id.map(pd.Series(np.arange(len(ref)),index=ref.hadm_id))
        check(z.row.notna().all(),"Interval alignment")
        z=z.sort_values(["row","s"],kind="stable")
        self.n=len(ref);self.row=z.row.to_numpy(int);self.s=z.s.to_numpy(float);self.e=z.e.to_numpy(float)
        self.broad=z.broad.to_numpy(bool);self.systemic=z.systemic.to_numpy(bool)
        drug=z.drug_lower.fillna("").str.replace(r"\s+"," ",regex=True).str.strip()
        dc,ds=pd.factorize(drug,sort=True);self.ndrug=len(ds);self.key=self.row*self.ndrug+dc
        self.classmask=[self.broad&drug.str.contains(p,regex=True,na=False).to_numpy()
            for p in (ANTI_MRSA_PATTERN,ANTIPSEUDOMONAL_PATTERN,CARBAPENEM_PATTERN)]
        self.classmask.append(self.systemic&drug.str.contains(ANAEROBIC_PATTERN,regex=True,na=False).to_numpy())
        # Order templates include all positive overlaps with [0,96).
        idx=np.flatnonzero(self.broad)
        groups=np.split(idx,np.flatnonzero(np.diff(self.row[idx]))+1)
        self.groups=[np.array([],dtype=int) for _ in range(self.n)]
        for g in groups:
            if len(g):self.groups[self.row[g[0]]]=g
        self.durations=self.e-self.s
        band=np.select([self.s==0,self.s<24,self.s<48,self.s<72],[0,1,2,3],default=4)
        self.pools=[]
        for flag in (False,True):
            for k in range(5):
                mask=(self.broad==flag)&(band==k)
                if not mask.any():continue
                pool=self.durations[mask]
                if len(pool)<50:pool=self.durations[self.broad==flag]
                self.pools.append((np.flatnonzero(mask),pool))
    def draw_ends(self,rng):
        d=np.empty(len(self.s))
        for idx,pool in self.pools:d[idx]=rng.choice(pool,len(idx),replace=True)
        return np.minimum(self.s+d,96)
    def features(self,e):
        result=[]
        for cutoff in (48,72):
            dur=np.maximum(0,np.minimum(e,cutoff)-self.s)
            active=dur>0
            for mask in (self.systemic,self.broad):
                inc=mask&active
                result.append(np.bincount(self.row[inc],weights=dur[inc],minlength=self.n))
                result.append(np.bincount(np.unique(self.key[inc])//self.ndrug,minlength=self.n).astype(float))
            for mask in self.classmask:
                result.append((np.bincount(self.row[mask&active],minlength=self.n)>0).astype(float))
        return np.column_stack(result)
    def paths(self,e):
        # columns: eligible, duration category, internal gap, active48,
        # crossing72, union hours in [72,96), last end within [48,96).
        z=np.zeros((self.n,7),float)
        for i,g in enumerate(self.groups):
            if not len(g):continue
            pairs=list(zip(self.s[g],e[g]))
            union=a.merged(pairs)
            eligible=a.active(union,0) and a.duration(union,48,72)>0
            post=a.clipped(union,72,96);u=sum(t-s for s,t in post)
            cat=0 if u==0 else 1 if u<6 else 2 if u<12 else 3 if u<24-a.EPS else 4
            late=a.clipped(union,48,96)
            z[i]=[eligible,cat,len(post)>1,a.active(union,48),a.crosses(pairs,72),u,max((t for s,t in late),default=0)]
        return z

def margins(features,paths):
    absent=paths[:,1]==0
    check(absent.any(),"No absence group")
    return np.array([paths[:,3].mean(),paths[:,4].mean(),paths[:,5].mean(),
        np.median(paths[absent,6]),paths[:,2].mean(),absent.mean()]+
        [features[:,j].mean() for j in [0,1,2,3,8,9,10,11]])

def diagnostics(d):
    values=[]
    for n in GRID:
        p,w=b.fitted(d,b.SPECS[n]);t=d.A.to_numpy()==1;wt,wc=w[t],w[~t]
        et=wt.sum()**2/np.dot(wt,wt);ec=wc.sum()**2/np.dot(wc,wc)
        outside=(p<.05)|(p>.95)
        values.append([b.cross_auc(d,b.SPECS[n]),et,ec,et/t.sum(),ec/(~t).sum(),
                       w.max(),np.quantile(w,.99),outside.mean(),outside[t].mean(),outside[~t].mean()])
    result=np.array(values)
    check(np.isfinite(result).all(),"Nonfinite benchmark")
    return result

def init(d,intervals,paths,features):
    global DATA,IV,PATHS,FEATURES,STRATA
    DATA=d;IV=intervals;PATHS=paths;FEATURES=features
    STRATA=Counter((int(c),int(g)) for c,g in paths[:,1:3])
def simulate(rng):
    pools={k:[] for k in STRATA};attempts=0
    # Store synthetic candidate arrays only in worker memory. If all required
    # strata are represented, stop. Never tune using model diagnostics.
    for attempt in range(1,6):
        e=IV.draw_ends(rng);p=IV.paths(e);f=IV.features(e);attempts=attempt
        for k in STRATA:
            mask=p[:,0].astype(bool)&(p[:,1]==k[0])&(p[:,2]==k[1])
            idx=np.flatnonzero(mask)
            if len(idx):pools[k].append((f[idx],p[idx],idx))
        if all(pools.values()):break
    check(all(pools.values()),"Unrepresented simulated calibration stratum")
    fs=[];ps=[];donors=[]
    for k,n in sorted(STRATA.items()):
        f=np.concatenate([x[0] for x in pools[k]])
        p=np.concatenate([x[1] for x in pools[k]])
        ids=np.concatenate([x[2] for x in pools[k]])
        j=rng.integers(0,len(p),size=n)
        fs.append(f[j]);ps.append(p[j]);donors.append(ids[j])
    order=rng.permutation(len(DATA))
    f=np.concatenate(fs)[order];p=np.concatenate(ps)[order]
    check(Counter((int(c),int(g)) for c,g in p[:,1:3])==STRATA,"Calibration parity")
    return f,p,attempts,int(np.unique(np.concatenate(donors)).size)
def worker(arg):
    scenario,seed=arg
    try:
        rng=np.random.default_rng(seed)
        if scenario=="permutation":
            idx=rng.permutation(len(DATA));f=FEATURES[idx];p=PATHS[idx];attempts=0;distinct=len(DATA)
        else:f,p,attempts,distinct=simulate(rng)
        d=DATA.copy()
        d[HC]=f
        d["A"]=(p[:,1]==0).astype(int)
        check(d.A.value_counts().to_dict()=={0:7726,1:1863},"Exposure prevalence")
        with threadpool_limits(limits=1):z=diagnostics(d)
        return scenario,z,margins(f,p),attempts,distinct,None
    except Exception as e:return scenario,None,None,None,None,type(e).__name__
def quant(z):
    lo,mid,hi=np.percentile(z,[2.5,50,97.5],axis=0)
    return lo,mid,hi
def smoke():
    check(a.duration([(0,72)],72,96)==0 and a.duration([(0,73)],72,96)==1,"Exposure boundary")
    check(a.duration([(70,80),(75,85)],72,96)==13,"Union")
    check(len(HIST)==8 and len(HC)==16 and len(CONTRASTS)==8,"Model mapping")
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    status={"status":"started","seed":SEED,"requested_per_scenario":REPS,"mortality_columns_read":False}
    stage="inputs"
    try:
        smoke();d,ref=load()
        stage="interval_reconstruction"
        iv=Intervals(ref);p=iv.paths(iv.e);f=iv.features(iv.e)
        check(p[:,0].all(),"Historical eligibility")
        check(np.array_equal((p[:,1]==0).astype(int),d.A.to_numpy()),"Exposure reconstruction")
        check(np.allclose(f,d[HC].to_numpy(float),atol=1e-8,rtol=1e-8),"Eight history terms at both cutoffs")
        cov=json.loads((ROOT/"wp1/coverage_and_icu.json").read_text())
        bins=cov["coverage_duration_bins"]["overall"]["counts"]
        check([int((p[:,1]==k).sum()) for k in range(5)]==[bins[k] for k in ["0",">0-<6","6-<12","12-<24","24"]],"Coverage calibration parity")
        check(int(p[:,2].sum())==cov["gap_then_new_segment_72_96"]["overall"]["n"],"Gap parity")
        check(int(p[:,3].sum())==cov["active_48"]["overall"]["n"] and int(p[:,4].sum())==cov["crossing_72"]["overall"]["n"],"Timing margin parity")
        stage="observed"
        with threadpool_limits(limits=1):obs=diagnostics(d)
        old=pd.read_csv(ROOT/"wp2b/point_diagnostics.csv").set_index(["target","model"])
        for i,n in enumerate(GRID):
            check(np.allclose(obs[i],old.loc[("full",n),METRICS].to_numpy(float),atol=1e-7,rtol=1e-7),"Observed diagnostic parity")
        observed_margins=margins(f,p)
        save("design.json",{"amendment_sha256":b.v.digest(PLAN),"checkpoint_sha256":b.CHECKPOINT_SHA,
            "scenarios":SCENARIOS,"replicates_per_scenario":REPS,"seed":SEED,"models":{n:b.SPECS[n] for n in GRID},
            "contrasts":CONTRASTS,"metrics":METRICS,"marginal_checks":MARGINS,
            "calibration":"Exact joint broad union-duration category and internal gap in [72,96); no calibration to model diagnostics",
            "duration_pools":"Observed clipped durations stratified by broad status and start band, fallback status if pool <50",
            "recipient_folds":"Original patient-disjoint folds; randomization at admission level; donor paths may repeat in simulation",
            "mortality_read":False,"source_parity_passed":True})
        stage="replicates";res={s:[] for s in SCENARIOS};mar={s:[] for s in SCENARIOS};gen={s:[] for s in SCENARIOS};fail={s:Counter() for s in SCENARIOS}
        seeds=np.random.SeedSequence(SEED).generate_state(2*REPS,dtype=np.uint64)
        jobs=[(s,seeds[i*REPS+j]) for i,s in enumerate(SCENARIOS) for j in range(REPS)]
        progress(0,"Observed interval, exposure and diagnostic parity passed")
        with ProcessPoolExecutor(max_workers=4,mp_context=get_context("fork"),initializer=init,initargs=(d,iv,p,f)) as ex:
            for j,(s,z,m,attempts,distinct,err) in enumerate(ex.map(worker,jobs,chunksize=1),1):
                if err:fail[s][err]+=1
                else:res[s].append(z);mar[s].append(m);gen[s].append([attempts,distinct])
                if j%5==0 or j==len(jobs):progress(j,"Benchmark replicates")
        status.update(successes={s:len(res[s]) for s in SCENARIOS},failures={s:dict(fail[s]) for s in SCENARIOS})
        # Preserve summaries even if one scenario has fewer successful runs.
        rows=[];contrasts=[];mrows=[]
        for s in SCENARIOS:
            if not res[s]:continue
            arr=np.stack(res[s]);lo,mid,hi=quant(arr)
            for i,n in enumerate(GRID):
                for j,m in enumerate(METRICS):rows.append(dict(scenario=s,model=n,metric=m,observed=obs[i,j],median=mid[i,j],p025=lo[i,j],p975=hi[i,j]))
            for k,coeff in CONTRASTS.items():
                q=sum(c*arr[:,GRID.index(n),:] for n,c in coeff.items())
                o=sum(c*obs[GRID.index(n),:] for n,c in coeff.items())
                lo,mid,hi=quant(q)
                for j,m in enumerate(METRICS):contrasts.append(dict(scenario=s,contrast=k,metric=m,observed=o[j],median=mid[j],p025=lo[j],p975=hi[j]))
            lo,mid,hi=quant(np.stack(mar[s]))
            for j,m in enumerate(MARGINS):mrows.append(dict(scenario=s,metric=m,observed=observed_margins[j],median=mid[j],p025=lo[j],p975=hi[j]))
            lo,mid,hi=quant(np.array(gen[s]))
            for j,m in enumerate(["generation_attempts","distinct_sampled_templates"]):mrows.append(dict(scenario=s,metric=m,observed=None,median=mid[j],p025=lo[j],p975=hi[j]))
        csv("benchmark_models.csv",rows);csv("benchmark_contrasts.csv",contrasts);csv("calibration_diagnostics.csv",mrows)
        status.update(status="complete" if all(len(res[s])>=190 for s in SCENARIOS) else "insufficient_replicates",
                      original_diagnostic_parity=True,history_and_exposure_parity=True,
                      interpretation="Monte Carlo percentiles, not sampling confidence intervals; coupling sufficiency under artificial assumptions only.")
        save("validation.json",status)
        check(status["status"]=="complete","Insufficient benchmark replicates")
    except Exception as e:
        status.update(status="failed",stage=stage,failure_type=type(e).__name__)
        save("validation.json",status)
        raise SystemExit("WP6a failed at "+stage+" ("+type(e).__name__+")") from None
if __name__=="__main__":main()
