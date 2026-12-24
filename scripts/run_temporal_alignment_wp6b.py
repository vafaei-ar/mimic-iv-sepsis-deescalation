#!/usr/bin/env python3
"""WP6b: two additional fixed-reference support populations, same six models."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import run_temporal_alignment_wp2b as b
import audit_temporal_alignment_wp1 as a

ROOT=Path("outputs/publication_integration/temporal_alignment")
OUT=ROOT/"wp6b"
PLAN=Path("docs/plans/temporal_alignment_wp6_amendment.md")
GRID=list(b.GRID)
REFS=("B","D")
TARGETS=tuple(n+"_support" for n in REFS)
CONTRASTS={k:v for k,v in b.CONTRASTS.items() if set(v)<=set(GRID)}
def check(ok,msg):
    if not bool(ok):raise RuntimeError(msg)
def save(name,x):
    p=OUT/name;q=p.with_suffix(".tmp");q.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n");q.replace(p)
def csv(name,rows):
    p=OUT/name;q=p.with_suffix(".tmp");pd.DataFrame(rows).to_csv(q,index=False);q.replace(p)
def select(d,cols):
    p,_=b.fitted(d,cols)
    return (p>=.05)&(p<=.95)
def compute(d,point=False):
    result=[];rows=[];balances=[]
    for ref,target in zip(REFS,TARGETS):
        s=d.loc[select(d,b.SPECS[ref])].copy()
        check(min(int(s.A.sum()),int(s.A.eq(0).sum()))>=20,"Support sample")
        if point:check(b.base.safe_endpoint(s,s.death_by_horizon),"Outcome disclosure gate")
        vals=[]
        for name in GRID:
            cols=b.SPECS[name];p,w=b.fitted(s,cols);z=b.metrics(s,p,w)
            vals.append(z)
            if point:
                diag,bal=b.point_diagnostics(s,p,w,cols,target,name)
                rows.append({**diag,**dict(zip(b.METRICS,z))});balances.extend(bal)
        result.append(vals)
    return np.array(result),rows,balances
def init(d):
    global DATA,GROUPS
    DATA=d;GROUPS=list(d.groupby("subject_id",sort=False).indices.values())
def worker(seed):
    try:
        rng=np.random.default_rng(seed)
        idx=np.concatenate([GROUPS[i] for i in rng.integers(0,len(GROUPS),len(GROUPS))])
        with threadpool_limits(limits=1):z=compute(DATA.iloc[idx].reset_index(drop=True))[0]
        check(z.shape==(2,6,len(b.METRICS)) and np.isfinite(z).all(),"Invalid array")
        return z,None
    except Exception as e:return None,type(e).__name__
def parity(d):
    old=pd.read_csv(ROOT/"wp2b/point_diagnostics.csv").set_index(["target","model"])
    support=select(d,b.REF)
    check((int(support.sum()),int(d.loc[support,"A"].sum()))==(7826,1818),"Historical support size")
    for t,s in [("full",d),("historical_F_support",d.loc[support])]:
        for name in GRID+["historical_F","historical_D"]:
            p,w=b.fitted(s,b.SPECS[name]);z=b.metrics(s,p,w)
            check(np.allclose(z,old.loc[(t,name),list(b.METRICS)].to_numpy(float),atol=1e-7,rtol=1e-7),"Original point parity")
    return support
def population_summary(d,historical):
    masks={"historical_F_support":historical,**{t:select(d,b.SPECS[n]) for n,t in zip(REFS,TARGETS)}}
    result={}
    for t,m in masks.items():
        n=int(m.sum());n1=int(d.loc[m,"A"].sum())
        check(a.safe_pair(n1,n),"Support arm disclosure")
        result[t]={"n":n,"n_absence":n1,"n_presence":n-n1}
    # Only publish pooled intersections if all four cells pass the same
    # complementary disclosure rule. No patient IDs or group-level intersections.
    pairs=[]
    names=list(masks)
    for i,t in enumerate(names):
        for u in names[i+1:]:
            x,y=masks[t],masks[u];n=len(d)
            cells=[int((x&y).sum()),int((x&~y).sum()),int((~x&y).sum()),int((~x&~y).sum())]
            ok=all(a.safe_pair(c,n) for c in cells)
            pairs.append({"targets":[t,u],"intersection":cells[0] if ok else None,
                          "jaccard":cells[0]/(cells[0]+cells[1]+cells[2]) if ok else None,
                          "suppressed":not ok})
    return {"populations":result,"overlap":pairs,
            "note":"Different analytical populations, not estimator comparisons across identical targets."}
def main():
    OUT.mkdir(parents=True,exist_ok=True);stage="inputs"
    status={"status":"started","requested":b.REPS,"seed":b.SEED}
    try:
        b.smoke();check(len(CONTRASTS)==8,"Contrast grid")
        check(json.loads((ROOT/"verification/verification.json").read_text())["status"]=="passed","WP5 gate")
        d=b.load()
        stage="point"
        with threadpool_limits(limits=1):
            historical=parity(d)
            pop=population_summary(d,historical)
            point,rows,balance=compute(d,True)
        for target in TARGETS:
            check(len({(r["n"],r["n_absence"]) for r in rows if r["target"]==target})==1,"Shared support population")
        save("design.json",{"amendment_sha256":b.v.digest(PLAN),"checkpoint_sha256":b.CHECKPOINT_SHA,
             "reference_models":dict(zip(TARGETS,REFS)),"reference_columns":{n:b.SPECS[n] for n in REFS},
             "models":{n:b.SPECS[n] for n in GRID},"contrasts":CONTRASTS,"bootstrap_reps":b.REPS,
             "bootstrap_seed":b.SEED,"fold_seed":b.base.FOLD_SEED,"ridge_alpha":b.base.ALPHA,
             "support_rule":"Each reference B or D fitted to full cohort, [0.05,0.95] subset fixed across all six refits within target; reselect within each draw",
             "inference":"Conditional on constructed covariates; shared original patient-cluster seeds; point-only AUC and balance.",
             "original_full_and_historical_support_parity":True,"new_outcomes":False})
        save("support_populations.json",pop)
        csv("point_diagnostics.csv",rows);csv("balance.csv",balance)
        stage="bootstrap"
        draws=[];fail=Counter()
        seeds=np.random.SeedSequence(b.SEED).generate_state(b.REPS,dtype=np.uint64)
        b.base.progress(0,b.REPS,"WP6b alternative-support resamples")
        with ProcessPoolExecutor(max_workers=4,mp_context=get_context("fork"),initializer=init,initargs=(d,)) as ex:
            for j,(z,err) in enumerate(ex.map(worker,seeds,chunksize=1),1):
                if err:fail[err]+=1
                else:draws.append(z)
                if j%10==0 or j==b.REPS:b.base.progress(j,b.REPS,"WP6b alternative-support resamples")
        status.update(joint_successes=len(draws),failures=dict(fail))
        check(len(draws)>=950,"Joint success gate")
        stage="summaries"
        draws=np.stack(draws);rows=[];paired=[]
        for i,t in enumerate(TARGETS):
            for j,n in enumerate(GRID):
                for k,m in enumerate(b.METRICS):
                    lo,hi=np.percentile(draws[:,i,j,k],[2.5,97.5])
                    rows.append(dict(target=t,model=n,metric=m,estimate=point[i,j,k],lower_95=lo,upper_95=hi))
            for label,coefs in CONTRASTS.items():
                for m in b.PAIRED:
                    k=b.METRICS.index(m)
                    est=sum(c*point[i,GRID.index(n),k] for n,c in coefs.items())
                    q=sum(c*draws[:,i,GRID.index(n),k] for n,c in coefs.items())
                    lo,hi=np.percentile(q,[2.5,97.5])
                    paired.append(dict(target=t,contrast=label,metric=m,estimate=est,lower_95=lo,upper_95=hi))
        check(len(rows)==144 and len(paired)==128,"Summary row count")
        csv("model_intervals.csv",rows);csv("paired_contrasts.csv",paired)
        status.update(status="complete",original_parity=True,within_target_paired_only=True,
             model_interval_rows=len(rows),paired_contrast_rows=len(paired),new_outcomes=False)
        save("validation.json",status)
        print("WP6b completed; both alternative reference populations analyzed.")
    except Exception as e:
        status.update(status="failed",stage=stage,failure_type=type(e).__name__)
        save("validation.json",status)
        raise SystemExit("WP6b failed at "+stage+" ("+type(e).__name__+")") from None
if __name__=="__main__":main()
