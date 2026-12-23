#!/usr/bin/env python3
"""WP3: descriptive exposure and observation-time clarification; no new causal models."""
from pathlib import Path
import json
import os
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import audit_temporal_alignment_wp1 as a
import run_temporal_alignment_wp2b as b
from sepsis_deescalation import mimic_io as io
from sepsis_deescalation.config import load_config, resolve_mimic_source
from sepsis_deescalation.antibiotics import prepare_coverage, systemic_antibiotic_mask, classify_treatment

OUT=Path("outputs/publication_integration/temporal_alignment/wp3")
MIN=11
HORIZON=264.0

def require(ok,msg):
    if not bool(ok): raise RuntimeError(msg)

def save(name,obj):
    p=OUT/name
    q=p.with_suffix(".tmp")
    q.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    q.replace(p)

def progress(n,message):
    name=os.environ.get("RUNRELAY_PROGRESS_FILE")
    if name:
        p=Path(name); q=p.with_name(p.name+".tmp")
        q.write_text(json.dumps(dict(schema_version=1,current=n,total=5,
            fraction=n/5,phase="WP3 descriptive endpoint clarification",message=message,
            unit="completed stages",updated_at_epoch=time.time())))
        q.replace(p)

def rel(d,col):
    return (pd.to_datetime(d[col],errors="coerce",format="mixed")-d.first_broad_time).dt.total_seconds()/3600

def gap_risk(pairs,end):
    # Intervals clipped to observed index admission. Entry is completion of the
    # FIRST observed 24h gap after landmark, not the beginning of that gap.
    prev=96.
    for s,e in a.merged(a.clipped(pairs,96,end)):
        if s-prev>=24-1e-9:
            return min(prev+24,s),s
        prev=e
    return (min(prev+24,end),np.nan) if end-prev>=24-1e-9 else (np.nan,np.nan)

def terminal_partition(event,end,cause):
    # event is strictly before observation end except an exact gap-completion
    # at end (eligible with zero risk time, no restart).
    return np.where(np.isfinite(event),"event",cause)

def group_summary(d,eligible,event,cause,entry=None,weights=None):
    # Mutually exclusive terminal states with complementary suppression across
    # treatment groups; no pooled cells that could recover hidden counts.
    labels=["event","death","discharge","day7"]
    rows={}
    for g in (1,0):
        mask=np.asarray(eligible)&d.A.eq(g).to_numpy()
        n=int(mask.sum())
        cat=terminal_partition(np.asarray(event),d.end_hour,cause)
        counts={k:int((mask&(cat==k)).sum()) for k in labels}
        require(sum(counts.values())==n,"Terminal partition")
        good=n>=MIN and all(a.safe_pair(x,n) for x in counts.values())
        row={"eligible_n":n,"partition":counts if good else None,"suppressed":not good}
        if good:
            row["percent"]={k:100*x/n for k,x in counts.items()}
            if weights is not None:
                w=np.asarray(weights)
                row["historically_weighted_percent"]={k:100*float(w[mask&(cat==k)].sum()/w[mask].sum()) for k in labels}
            if entry is not None:
                t=np.asarray(entry,float)
                stop=np.where(np.isfinite(event),event,d.end_hour)
                risk=stop[mask]-t[mask]
                available=d.end_hour.to_numpy()[mask]-t[mask]
                require((risk>=-1e-8).all() and (available>=-1e-8).all(),"Negative observation")
                days=float(risk.sum()/24)
                row.update(entry_hours_from_landmark_q25_median_q75=np.quantile(t[mask]-96,[.25,.5,.75]).tolist(),
                    available_hours_q25_median_q75=np.quantile(available,[.25,.5,.75]).tolist(),
                    observed_person_days_at_risk=days,
                    restart_rate_per_100_person_days=100*counts["event"]/days if days>0 else None,
                    zero_time_entries=None if not a.safe_pair(int((risk==0).sum()),n) else int((risk==0).sum()))
        rows[str(g)]=row
    # Suppress entire comparison when one arm fails to protect related cells.
    if any(z["suppressed"] for z in rows.values()):
        return {"suppressed":True,"reason":"terminal partition disclosure gate"}
    return rows

def smoke():
    require(gap_risk([(90,100),(124,130)],150)==(124,124),"Exact 24h gap")
    require(gap_risk([(90,100),(123,130)],150)[0]!=124,"Short gap")
    require(gap_risk([],120)[0]==120,"Gap at discharge")
    require(np.isnan(gap_risk([],119)[0]),"Insufficient observation")
    require(np.isnan(gap_risk([(96,264)],264)[0]),"Continuous coverage")

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    stage="inputs"
    try:
        smoke()
        d=a.read_reference().reset_index(drop=True)
        x=pd.read_csv(a.COHORT,usecols=["hadm_id","dischtime","deathtime","hospital_expire_flag"],low_memory=False)
        d=d.merge(x,on="hadm_id",validate="one_to_one").set_index("hadm_id",drop=False)
        for c in ("dischtime","deathtime"):
            d[c]=pd.to_datetime(d[c],errors="coerce",format="mixed")
        d["death_time"]=d.deathtime.where(d.deathtime.notna(),d.dischtime.where(d.hospital_expire_flag.eq(1)))
        dh=rel(d,"death_time");dis=rel(d,"dischtime")
        d["end_hour"]=pd.concat([dh,dis,pd.Series(HORIZON,index=d.index)],axis=1).min(axis=1)
        require(dis.gt(96).all() and d.end_hour.gt(96).all(),"Landmark observation")
        death=dh.notna()&dh.le(dis)&dh.le(HORIZON)
        discharge=~death&dis.le(HORIZON)
        cause=np.select([death,discharge],["death","discharge"],default="day7")
        require(int(death.sum())==539,"Historical death parity")
        # Use original fixed support and weights only for descriptive historical
        # restart comparison. Incident risk sets are NOT weighted or refitted.
        ck=b.load().set_index("hadm_id").loc[d.index].reset_index()
        with threadpool_limits(limits=1):
            p,w=b.fitted(ck,b.REF)
            support=(p>=.05)&(p<=.95)
            require((int(support.sum()),int(ck.loc[support,"A"].sum()))==(7826,1818),"Support parity")
            ps,ws=b.fitted(ck.loc[support],b.REF)
        cfg=load_config("config/mimic.yaml");source=resolve_mimic_source(cfg)
        ids=set(d.index.astype(int))
        progress(1,"Reference and observation clock parity")
        stage="prescriptions"
        rx=prepare_coverage(io.prescriptions(source,ids),int(cfg["medications"]["missing_stop_fill_hours"]))
        broad=rx.loc[systemic_antibiotic_mask(rx,True)].copy()
        systemic=rx.loc[systemic_antibiotic_mask(rx,False)].copy()
        chk=classify_treatment(d.reset_index(drop=True),broad,systemic).set_index("hadm_id").reindex(d.index)
        require(chk.A.eq(d.A).all() and chk.deescalation_type.eq(d.deescalation_type).all(),"Exposure parity")
        pairs=a.by_admission(d,a.relative(broad,d,"coverage_start","coverage_stop"))
        u=a.pair_series(d,pairs,lambda p:a.duration(p,72,96))
        cats=pd.Series(np.select([u.eq(0),u.lt(24-a.EPS)],["none","partial"],default="full"),index=d.index)
        require(cats.value_counts().to_dict()=={"full":5267,"partial":2459,"none":1863},"WP1 duration parity")
        exposure={"definition":"Recorded union duration in [72,96); no post96 data in classification",
                  "counts":{k:int(cats.eq(k).sum()) for k in ("none","partial","full")},
                  "partial_duration_hours_q25_median_q75":u[cats.eq("partial")].quantile([.25,.5,.75]).tolist(),
                  "mortality_by_three_groups_not_estimated":True}
        progress(2,"Three descriptive coverage categories")
        stage="restart"
        risk=np.asarray([gap_risk(pairs.get(int(h),[]),e) for h,e in zip(d.index,d.end_hour)],float)
        entry,event=risk.T
        elig=np.isfinite(entry)
        require(np.all(~np.isfinite(event)|elig),"Restart without entry")
        require(int(np.isfinite(event).sum())==841,"Historical restart parity")
        require(np.all(~elig|((entry>=120)&(entry<=d.end_hour))),"Gap clock")
        restart={"definition":"First observed restart after completion of first >=24h gap; time at risk ends at first restart, death, discharge or day7",
                 "full":group_summary(d,elig,event,cause,entry),
                 "historical_support":group_summary(d.loc[support],elig[support],event[support],cause[support],entry[support],ws),
                 "historical_overall_restart":a.summarize_binary(d,np.isfinite(event)),
                 "historical_gap":a.summarize_binary(d,elig),
                 "note":"Unweighted descriptive rates; historical support weighted conditional proportions retained for parity only. Zero-time entries possible at observation end or simultaneous gap completion and restart."}
        
        progress(3,"Restart risk-set observation time")
        stage="vasopressors"
        stays=io.read_csv_filtered(source,"icu/icustays.csv.gz",usecols=["hadm_id","stay_id","intime","outtime"],
             parse_dates=["intime","outtime"],filter_func=lambda c:c.hadm_id.isin(ids))
        st=a.relative(stays,d,"intime","outtime")
        st=st.merge(d[["end_hour"]],left_on="hadm_id",right_index=True)
        icu_overlap=d.index.isin(st.loc[st.s.lt(st.end_hour)&st.e.gt(96),"hadm_id"])
        inp=io.inputevents(source,stays.stay_id.astype(int).unique())
        v=inp.loc[inp.label_lower.str.contains("norepinephrine|phenylephrine|vasopressin|epinephrine|dopamine",na=False)
                 &~inp.statusdescription.fillna("").str.lower().str.contains("rewritten|cancel")].copy()
        v=v.loc[v.starttime.notna()].copy()
        invalid=v.endtime.isna()|v.endtime.le(v.starttime)
        v.loc[invalid,"endtime"]=v.loc[invalid,"starttime"]+pd.Timedelta(hours=1)
        vv=a.relative(v,d,"starttime","endtime").merge(d[["end_hour"]],left_on="hadm_id",right_index=True)
        obs=vv.loc[vv.s.lt(vv.end_hour)&vv.e.gt(96)]
        ongoing=d.index.isin(obs.loc[obs.s.le(96),"hadm_id"])
        any_support=d.index.isin(obs.hadm_id)
        require(int(any_support.sum())==757 and int((any_support|death).sum())==1161,"Historical support parity")
        first=d.index.to_series().map(obs.loc[obs.s.gt(96)].groupby("hadm_id").s.min()).to_numpy(float)
        first[ongoing]=np.nan
        require(np.array_equal(np.isfinite(first),any_support&~ongoing),"Incident support partition")
        vaso={"definition":"Recorded vasopressor overlap in all ICU stays, exclude cancelled/rewritten, repair missing/nonpositive end by 1h; active at 96 separately from strictly later start",
              "ongoing_at_landmark":a.summarize_binary(d,ongoing),
              "any_support_historical":a.summarize_binary(d,any_support),
              "icu_overlap_after_landmark":a.summarize_binary(d,icu_overlap),
              "incident_full":group_summary(d,~ongoing,first,cause),
              "incident_historical_support":group_summary(d.loc[support],(~ongoing)[support],first[support],cause[support]),
              "note":"Incident support estimates unweighted; conditional on post-treatment no recorded ongoing support; absent ICU records not evidence of clinical stability."}
        progress(4,"Ongoing and incident vasopressor parity")
        save("coverage_categories.json",exposure)
        save("restart_risk_sets.json",restart)
        save("vasopressor_partition.json",vaso)
        save("validation.json",{"status":"complete","admissions":len(d),"support_n":int(support.sum()),
            "historical_parity":True,"synthetic_tests_passed":True,"checkpoint_sha256":b.CHECKPOINT_SHA,
            "historical_any_support":757,"historical_death":539,"historical_composite":1161,"historical_restart":841,
            "new_causal_models":False,"kidney_analysis":False,
            "notes":["Historical ridge support refitted to reproduce fixed reference population; no new endpoint weighting.",
                     "Historical restart weights used only for descriptive conditional proportion. Three exposure groups only descriptive.",
                     "All outputs aggregate; suppress rare cells and review related releases."]})
        progress(5,"WP3 aggregates saved")
        print("WP3 completed; original endpoints reproduced.")
    except Exception as e:
        save("validation.json",{"status":"failed","stage":stage,"failure_type":type(e).__name__})
        raise SystemExit("WP3 failed at "+stage+" ("+type(e).__name__+")") from None

if __name__=="__main__":
    main()
