#!/usr/bin/env python3
"""WP4: hour-48 candidate cohort feasibility only. No outcome-effect estimator.

Historical cohort reconstruction is a separate validation, never an eligibility
condition for the new candidate. Future trajectories are descriptive.
"""
from pathlib import Path
import json
import os
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scipy.special import expit
import audit_temporal_alignment_wp1 as a
import run_post_iche_extension as ridge
from sepsis_deescalation import mimic_io as io, stats
from sepsis_deescalation.antibiotics import prepare_coverage, systemic_antibiotic_mask
from sepsis_deescalation.config import load_config, resolve_mimic_source
from sepsis_deescalation.features import lab_items, select_d_items
from sepsis_deescalation.microbiology import eligible_microbiology, classify_microbiology

OUT=Path("outputs/publication_integration/temporal_alignment/wp4")
TOTAL=7
MIN=11
EPS=1e-8

def require(ok,msg):
    if not bool(ok): raise RuntimeError(msg)

def progress(n,msg):
    name=os.environ.get("RUNRELAY_PROGRESS_FILE")
    if name:
        p=Path(name); q=p.with_name(p.name+".tmp")
        q.write_text(json.dumps(dict(schema_version=1,current=n,total=TOTAL,fraction=n/TOTAL,
            phase="WP4 feasibility only",message=msg,unit="completed stages",updated_at_epoch=time.time())))
        q.replace(p)

def save(name,obj):
    p=OUT/name; q=p.with_suffix(".tmp")
    q.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    q.replace(p)

def count(mask):
    n=int(np.asarray(mask,dtype=bool).sum())
    return n if n==0 or n>=MIN else None

def binary(mask,eligible=None):
    mask=np.asarray(mask,dtype=bool)
    e=np.ones(len(mask),bool) if eligible is None else np.asarray(eligible,dtype=bool)
    n,d=int((mask&e).sum()),int(e.sum())
    ok=a.safe_pair(n,d)
    return {"n":n if ok else None,"denominator":d if d>=MIN else None,
            "percent":100*n/d if ok else None,"suppressed":not ok}

def partition(labels,order):
    n=len(labels); c={k:int((labels==k).sum()) for k in order}
    require(sum(c.values())==n,"Partition mismatch")
    ok=all(a.safe_pair(x,n) for x in c.values())
    return {"denominator":n if n>=MIN else None,"counts":c if ok else None,"suppressed":not ok}

def qtile(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    return np.quantile(x,[.25,.5,.75]).tolist() if len(x)>=MIN else None

def relative(d,col):
    return (pd.to_datetime(d[col],errors="coerce",format="mixed")-d.first_broad_time).dt.total_seconds()/3600

def set_hours(d,h):
    z=d.copy();z["decision_time"]=z.first_broad_time+pd.Timedelta(hours=h)
    return z

def make_pairs(frame,d,start,stop):
    return a.by_admission(d,a.relative(frame,d,start,stop))

def series(d,pairs,fn):
    return a.pair_series(d,pairs,fn)

def micro_state(d,micro,h):
    z,sets,win=eligible_microbiology(set_hours(d,h).reset_index(drop=True),micro)
    return d.index.isin(z.hadm_id),sets,win

def overlap(pairs,lo,hi):
    return any(s<hi and e>lo for s,e in pairs)

def trajectory(pairs,end):
    # Four mutually exclusive observed patterns. Early discharge/death is not
    # exclusion from candidate eligibility or evidence of strategy deviation.
    if end<96-EPS: return "truncated_before96"
    if a.duration(pairs,48,96)>=48-EPS: return "continuous48_96"
    if a.duration(pairs,72,96)<=EPS: return "absence72_96"
    return "other_full_observation"

def cessation_compatible(pairs,end):
    # Candidate 24h grace-period proxy: uninterrupted coverage from 48 until
    # cessation by 72, then no restart through 96. Only assess observed paths.
    if end<96-EPS: return False
    z=a.merged(a.clipped(pairs,48,96))
    return bool(len(z)==1 and abs(z[0][0]-48)<=EPS and z[0][1]<=72+EPS)

def smoke():
    require(trajectory([(20,100)],96)=="continuous48_96","Sustained pattern")
    require(trajectory([(20,60)],96)=="absence72_96","Cessation pattern")
    require(trajectory([(20,80)],96)=="other_full_observation","Partial pattern")
    require(trajectory([(20,100)],80)=="truncated_before96","Early event retained")
    require(cessation_compatible([(20,60)],96) and not cessation_compatible([(20,54),(58,60)],96),"Cessation compatibility")
    require(not cessation_compatible([(20,60)],80),"Truncated path is not assigned")
    require(a.active([(20,49)],48) and not a.active([(20,48)],48),"Half-open eligibility")
    require(overlap([(41,43)],42,48) and not overlap([(40,42)],42,48),"Stability boundary")

def point_availability(z,d,concepts,source,rows,baseline):
    # z is a timestamped point-record table, already restricted to candidate
    # admissions and relevant items. Distinguish measurement from storage time.
    z=z.merge(d[["first_broad_time","observation_end"]],left_on="hadm_id",right_index=True,validate="many_to_one")
    z["hour"]=relative(z,"charttime")
    z["stored"]=relative(z,"storetime") if "storetime" in z else np.nan
    z=z.loc[z.hour.notna()&z.hour.ge(36)&z.hour.lt(z.observation_end)&z.hour.lt(96)].copy()
    for name in concepts:
        g=z.loc[z.concept.eq(name)]
        for lo,hi in [(36,48),(48,60),(60,72),(72,84),(84,96)]:
            e=d.observation_end.gt(lo)
            r=g.loc[g.hour.ge(lo)&g.hour.lt(hi)&g.valid]
            timely=r.loc[r.stored.notna()&r.stored.ge(r.hour)&r.stored.le(hi)&r.stored.lt(r.observation_end)]
            full=d.observation_end.ge(hi)
            rows.append({"source":source,"concept":name,"window":[lo,hi],
                "any_observation_in_window":binary(d.index.isin(r.hadm_id),e),
                "record_stored_by_window_end":binary(d.index.isin(timely.hadm_id),e),
                "full_window_observed":binary(full,e),
                "measurement_among_full_windows":binary(d.index.isin(r.hadm_id),full)})
            if lo==36:
                # A recent numeric value stored by hour48 is a baseline-only
                # diagnostic feature. No future observations enter the model.
                last=timely.sort_values("hour").drop_duplicates("hadm_id",keep="last").set_index("hadm_id").valuenum
                baseline[name]=baseline.index.map(last)
                baseline[name+"_missing"]=baseline[name].isna().astype(int)

def load_numeric(source,path,ids,items,key="hadm_id"):
    cols=["hadm_id","itemid","charttime","valuenum"]
    available=set(io.get_columns(source,path))
    if "storetime" in available: cols.append("storetime")
    if "valueuom" in available: cols.append("valueuom")
    if key!="hadm_id":cols.append(key)
    itemids=set(items.itemid.astype(int))
    return io.read_csv_filtered(source,path,usecols=cols,
        filter_func=lambda c:c[key].isin(ids)&c.itemid.isin(itemids),chunksize=500000)

def support(d,baseline,mask,labels):
    # Purely a discrimination/overlap screen among observed extreme patterns.
    # This selected population is NOT a trial and cannot establish positivity
    # for sequential or clone-censor weights.
    x=baseline.loc[mask].copy()
    x["A"]=(labels.loc[x.index]=="absence72_96").astype(int)
    x["subject_id"]=d.loc[x.index,"subject_id"]
    if x.A.value_counts().reindex([0,1],fill_value=0).min()<MIN:
        return {"status":"suppressed_or_insufficient"}
    cols=[c for c in baseline if c not in ("A","subject_id")]
    try:
        with threadpool_limits(limits=1):
            w=ridge.uniform_ridge_weights(x,cols)
            folds=ridge.assign_folds(x)
            p=np.full(len(x),np.nan)
            for f in range(ridge.FOLDS):
                tr=folds.ne(f);te=~tr
                require(not set(x.subject_id[tr])&set(x.subject_id[te]),"Patient leakage")
                train,test=ridge.design(x.loc[tr],x.loc[te],cols)
                p[te.to_numpy()]=expit(test@ridge.ridge_fit(train,x.loc[tr,"A"].to_numpy()))
            require(np.isfinite(p).all(),"Nonfinite CV")
            # Missing flags are included. Balance is descriptive under this
            # limited diagnostic specification, not a causal adjustment claim.
            b=stats.balance_table(w,cols)
            r={"status":"computed","n":len(x),"n_absence":int(x.A.sum()),
                "n_continuous":int(x.A.eq(0).sum()),"terms":cols,
                "treatment_auc_patient_disjoint":ridge.audit.auc(x.A,p),
                "max_smd_included":float(b.after.max()),"max_weight":float(w.SW_A.max()),
                "weight_p99":float(w.SW_A.quantile(.99)),
                "outside_support":binary(~w.ps_den.between(.05,.95))}
            for g in (0,1):
                s=w.loc[w.A.eq(g)]
                r[str(g)]={"ess":stats.effective_sample_size(s.SW_A),
                    "ps_q05_median_q95":s.ps_den.quantile([.05,.5,.95]).tolist(),
                    "outside_support":binary(~s.ps_den.between(.05,.95))}
            if r["outside_support"]["suppressed"] or any(r[str(g)]["outside_support"]["suppressed"] for g in (0,1)):
                for obj in (r,r["0"],r["1"]):
                    obj["outside_support"]={"suppressed":True}
            return r
    except Exception as e:
        return {"status":"diagnostic_failed","failure_type":type(e).__name__}

def main():
    OUT.mkdir(parents=True,exist_ok=True);stage="inputs"
    try:
        smoke()
        cfg=load_config("config/mimic.yaml");source=resolve_mimic_source(cfg)
        require(cfg["clock"]["decision_hours"]==72 and cfg["clock"]["classification_end_hours"]==96,"Historical clock")
        require(cfg["medications"]["missing_stop_fill_hours"]==24,"Historical stop fill")
        original=a.read_reference()
        master=io.master_admissions(source)
        adult=master.loc[master.intime.notna()&master.outtime.notna()&master.anchor_age.ge(18)].copy()
        require(adult.hadm_id.is_unique,"Admission grain")
        flow={"adult_icu":len(adult)}
        stage="anchor"
        rx=prepare_coverage(io.prescriptions(source,adult.hadm_id.astype(int).unique()),24)
        broad=rx.loc[systemic_antibiotic_mask(rx,True)&rx.coverage_start.notna()].copy()
        early=broad.merge(adult[["hadm_id","intime"]],on="hadm_id")
        early=early.loc[early.coverage_start.ge(early.intime-pd.Timedelta(hours=6))&
                       early.coverage_start.le(early.intime+pd.Timedelta(hours=24))]
        anchor=early.groupby("hadm_id").coverage_start.min().rename("first_broad_time")
        d=adult.merge(anchor,on="hadm_id",validate="one_to_one").set_index("hadm_id",drop=False)
        require(d.index.is_unique,"Anchor grain")
        flow["early_qualifying_broad"]=len(d)
        broad=broad.loc[broad.hadm_id.isin(d.index)].copy()
        del rx,adult,master,early
        bp=make_pairs(broad,d,"coverage_start","coverage_stop")
        active48=series(d,bp,lambda p:a.active(p,48))
        overlap48_72=series(d,bp,lambda p:overlap(p,48,72))
        historical_death=relative(d.assign(old_death=d.deathtime.fillna(d.dod)),"old_death")
        dis=relative(d,"dischtime")
        # Inpatient event ascertainment, with explicit discharge-time fallback.
        dt=d.deathtime.where(d.deathtime.notna(),d.dischtime.where(d.hospital_expire_flag.eq(1)))
        dh=relative(d.assign(inpatient_death=dt),"inpatient_death")
        alive48=relative(d,"admittime").le(48)&dis.gt(48)&(dh.isna()|dh.gt(48))
        old_alive96=dis.gt(96)&(historical_death.isna()|historical_death.gt(96))
        flow["alive_hospitalized48"]=int(alive48.sum())
        flow["active_broad48"]=int((alive48&active48).sum())
        progress(1,"Original source population and treatment anchors")
        stage="microbiology"
        micro=io.microbiology(source,d.index.astype(int))
        m48,sets48,win48=micro_state(d,micro,48)
        m72,sets72,_=micro_state(d,micro,72)
        candidate0=alive48&active48
        flow["micro_eligible48"]=int((candidate0&m48).sum())
        # Known positive determined by recorded result-availability timestamp.
        # Date fallback and eventual positive with missing time are not verified
        # knowledge at hour48; quantify uncertainty, never exclude on future result.
        strict48=d.index.isin(sets48["strict_eligible"])
        missingpositive=d.index.isin(sets48["positive_missing_result_time"])
        win48["timing_uncertain"]=win48.charttime.isna()|win48.storetime.isna()
        date_uncertain=d.index.isin(win48.loc[win48.timing_uncertain,"hadm_id"])
        # Availability proxies for positive result after hour48, separate from eligibility.
        eventually=d.index.isin(sets48["positive_eventual"])
        progress(2,"Microbiology at 48h and historical 72h")
        stage="stability_and_parity"
        stays=io.read_csv_filtered(source,"icu/icustays.csv.gz",
            usecols=["hadm_id","stay_id","intime","outtime"],parse_dates=["intime","outtime"],
            filter_func=lambda c:c.hadm_id.isin(d.index))
        icup=make_pairs(stays,d,"intime","outtime")
        icu48=series(d,icup,lambda p:a.active(p,48))
        inp=io.inputevents(source,stays.stay_id.astype(int).unique())
        v=inp.loc[inp.label_lower.str.contains("norepinephrine|phenylephrine|vasopressin|epinephrine|dopamine",na=False)&inp.starttime.notna()].copy()
        invalid=v.endtime.isna()|v.endtime.le(v.starttime)
        v.loc[invalid,"endtime"]=v.loc[invalid,"starttime"]+pd.Timedelta(hours=1)
        index_stays=set(d.stay_id.astype(int))
        vi=make_pairs(v.loc[v.stay_id.isin(index_stays)],d,"starttime","endtime")
        vc=make_pairs(v.loc[~v.statusdescription.fillna("").str.lower().str.contains("rewritten|cancel")],d,"starttime","endtime")
        press48=series(d,vc,lambda p:overlap(p,42,48) or a.active(p,48))
        legacy48=series(d,vi,lambda p:overlap(p,42,48))
        legacy72=series(d,vi,lambda p:overlap(p,66,72))
        hist=old_alive96&m72&~legacy72&overlap48_72
        require(set(d.index[hist])==set(original.index),"Historical admission membership parity")
        require(d.loc[original.index,"first_broad_time"].equals(original.first_broad_time),"Historical anchor parity")
        require(series(original,bp,lambda p:not overlap(p,72,96)).astype(int).eq(original.A).all(),"Historical treatment parity")
        # Original index-stay stability rule is an audited alternative. Primary
        # candidate uses all ICU stays and excludes cancelled/rewritten events.
        eligible=candidate0&m48&~press48
        flow["candidate48_all_hospital"]=int(eligible.sum())
        flow["candidate48_recorded_icu"]=int((eligible&icu48).sum())
        flow["candidate48_legacy_index_stability"]=int((candidate0&m48&~legacy48).sum())
        require(eligible.sum()>=MIN,"Candidate insufficient")
        # Future events are described only after eligibility has been fixed.
        d["observation_end"]=pd.concat([dis,dh],axis=1).min(axis=1)
        d["in_original"]=hist
        d["icu48"]=icu48
        d["death_hour"]=dh
        d["discharge_hour"]=dis
        d["end_cause"]=np.where(dh.notna()&dh.le(dis),"death","discharge")
        cand=d.loc[eligible].copy()
        require(cand.observation_end.gt(48).all(),"Eligibility clock")
        # Date-only DOD is not treated as an exact inpatient event time.
        dod=relative(d,"dod")
        early_end=cand.observation_end.lt(96)
        pre96_or_boundary=cand.observation_end.le(96)
        early_partition=np.select([early_end&cand.end_cause.eq("death"),early_end&cand.end_cause.eq("discharge")],
                                   ["death_before96","discharge_before96"],default="observed_through96")
        early_summary={
            "all_candidates":partition(early_partition,["death_before96","discharge_before96","observed_through96"]),
            "icu_at48_candidates":partition(early_partition[cand.icu48.to_numpy()],["death_before96","discharge_before96","observed_through96"]),
            "observed_end_exact96":binary(cand.observation_end.eq(96)),
            "excluded_by_historical_alive_stay96_gate":binary(~old_alive96.loc[cand.index]),
            "not_in_original_cohort":binary(~cand.in_original),
            "not_in_original_due_to_early_event_or_boundary":binary(~cand.in_original&pre96_or_boundary),
            "inpatient_death_time_fallback":binary(cand.deathtime.isna()&cand.hospital_expire_flag.eq(1)),
            "date_only_dod_recorded":binary(cand.deathtime.isna()&cand.dod.notna()),
            "date_only_dod_within_48_96_as_midnight_proxy":binary((cand.deathtime.isna()&dod.loc[cand.index].between(48,96))),
            "note":"Inpatient death time uses deathtime or discharge time for hospital expire flag. DOD is date resolution, not used as exact event time for new eligibility. No 30-day effects estimated."}
        micro_summary={"strict_culture_eligible":binary(strict48,eligible),
            "positive_with_missing_result_time":binary(missingpositive,eligible),
            "specimen_or_result_exact_time_missing":binary(date_uncertain,eligible),
            "eventual_positive_among_eligible":binary(eventually,eligible),
            "historical_index_stability_disagrees":binary(legacy48!=press48,eligible),
            "recorded_icu_at48":binary(icu48,eligible),
            "active_broad_exact_start48":binary(series(d,bp,lambda p:any(s==48 and e>48 for s,e in p)),eligible),
            "note":"Historical microbiology rule permits nonculture clinical tests and date fallback; no future culture result determines candidate membership. Pressor absence is a recorded stability proxy only."}
        progress(3,"Historical membership parity and candidate eligibility")
        stage="trajectories"
        labels=pd.Series([trajectory(bp.get(int(h),[]),e) for h,e in zip(cand.index,cand.observation_end)],index=cand.index)
        order=["continuous48_96","absence72_96","other_full_observation","truncated_before96"]
        traj={"all_candidates":partition(labels,order),
              "icu_at48_candidates":partition(labels[cand.icu48],order),
              "active_broad_by_hour":[],"coverage_in_observed_windows":[],
              "note":"Descriptive observed extreme patterns only. Early events retained separately, not assigned to a treatment group. Strict single-spell cessation is a separate descriptive compatibility proxy for a possible 24h grace period. No adherence or censoring model is fitted."}
        for h in (48,54,60,66,72,78,84,90,96):
            elig=cand.observation_end.gt(h)
            active=series(cand,bp,lambda p:a.active(p,h))
            traj["active_broad_by_hour"].append({"hour":h,"recorded_active":binary(active,elig),
                "recorded_icu":binary(series(cand,icup,lambda p:a.active(p,h)),elig)})
        for lo,hi in ((48,60),(60,72),(72,84),(84,96)):
            e=cand.observation_end.ge(hi)
            full=series(cand,bp,lambda p:a.duration(p,lo,hi)>=hi-lo-EPS)
            absent=series(cand,bp,lambda p:a.duration(p,lo,hi)<=EPS)
            traj["coverage_in_observed_windows"].append({"window":[lo,hi],"patterns":partition(
                np.select([full[e],absent[e]],["full","none"],default="partial"),["full","partial","none"])})
        strict_stop=pd.Series([cessation_compatible(bp.get(int(h),[]),e) for h,e in zip(cand.index,cand.observation_end)],index=cand.index)
        require((~strict_stop|labels.eq("absence72_96")).all(),"Strict cessation subset")
        traj["strict_single_spell_cessation_by72_then_no_restart"]=binary(strict_stop)
        traj["strict_cessation_among_absence72_96"]=binary(strict_stop,labels.eq("absence72_96"))
        traj["strict_cessation_or_continuous"]={"all_candidates":binary(strict_stop|labels.eq("continuous48_96")),
             "icu_at48_candidates":binary(strict_stop|labels.eq("continuous48_96"),cand.icu48)}
        baseline=pd.DataFrame(index=cand.index)
        baseline["age"]=cand.anchor_age
        baseline["male"]=cand.gender.eq("M").astype(int)
        baseline["icu_at48"]=cand.icu48.astype(int)
        baseline["broad_union_hours_0_48"]=series(cand,bp,lambda p:a.duration(p,0,48))
        baseline["broad_agent_hours_0_48"]=series(cand,bp,lambda p:sum(e-s for s,e in a.clipped(p,0,48)))
        baseline["pressor_any_0_42"]=series(cand,vc,lambda p:overlap(p,0,42)).astype(int)
        baseline["micro_strict_eligible"]=strict48[eligible]
        progress(4,"Observed trajectories and early events")
        stage="measurement"
        rows=[]
        items=lab_items(source,["Lactate","Creatinine","White Blood Cells","Platelet Count","Bilirubin, Total"])
        items=items.loc[items.fluid.fillna("").str.lower().str.contains("blood|serum|plasma")].copy()
        items["concept"]=items.label.str.lower().str.replace(" ","_",regex=False)
        labs=load_numeric(source,"hosp/labevents.csv.gz",set(cand.index),items)
        labs=labs.merge(items[["itemid","concept"]],on="itemid")
        labs["valuenum"]=pd.to_numeric(labs.valuenum,errors="coerce")
        labs["valid"]=np.isfinite(labs.valuenum)&labs.valuenum.ge(0)
        # Availability of a plausible numeric result, not harmonized lab units.
        # Only timestamped presence is used in overlap screen for labs.
        point_availability(labs,cand,sorted(items.concept.unique()),"hospital_lab_numeric",rows,baseline)
        del labs
        for concept in items.concept.unique():
            baseline.drop(columns=[concept],inplace=True,errors="ignore")
        progress(5,"Laboratory observation and storage clocks")
        stage="icu_measurement"
        patterns={"heart_rate":r"^heart rate$","map":r"blood pressure mean|arterial blood pressure mean|non invasive blood pressure mean",
                  "resp_rate":r"respiratory rate","spo2":r"o2 saturation|spo2|oxygen saturation",
                  "temperature":r"^temperature (celsius|fahrenheit)$",
                  "fio2":r"^inspired o2 fraction$|^fraction inspired oxygen$",
                  "gcs_eye":r"^gcs - eye opening$","gcs_motor":r"^gcs - motor response$","gcs_verbal":r"^gcs - verbal response$"}
        items=select_d_items(source,patterns)
        candstays=stays.loc[stays.hadm_id.isin(cand.index)]
        chart=load_numeric(source,"icu/chartevents.csv.gz",set(candstays.stay_id.astype(int)),items,key="stay_id")
        chart=chart.merge(items[["itemid","concept"]],on="itemid")
        chart["valuenum"]=pd.to_numeric(chart.valuenum,errors="coerce")
        chart["valid"]=np.isfinite(chart.valuenum)
        ranges={"heart_rate":(20,250),"map":(20,200),"resp_rate":(1,90),"spo2":(20,100),
                "fio2":(.2,100),"gcs_eye":(1,4),"gcs_motor":(1,6),"gcs_verbal":(1,5)}
        for c,(lo,hi) in ranges.items():
            bad=chart.concept.eq(c)&~chart.valuenum.between(lo,hi)
            chart.loc[bad,"valid"]=False
        tm=chart.concept.eq("temperature")
        chart.loc[tm&chart.valuenum.gt(70),"valuenum"]=(chart.loc[tm&chart.valuenum.gt(70),"valuenum"]-32)*5/9
        chart.loc[tm&~chart.valuenum.between(25,45),"valid"]=False
        point_availability(chart,cand,list(patterns),"icu_chart_numeric",rows,baseline)
        del chart
        # FiO2/GCS are availability proxies only, not a reconstructed SOFA.
        for c in ("fio2","gcs_eye","gcs_motor","gcs_verbal"):
            baseline.drop(columns=[c],inplace=True,errors="ignore")
        # Feasibility of urine and infusion measurements: recorded event
        # availability does not imply a valid value or verified absence.
        urineitems=select_d_items(source,{"urine_output":r"urine|foley|void|urinary"})
        urine_stays=set(candstays.stay_id); urine_ids=set(urineitems.itemid)
        urine=io.read_csv_filtered(source,"icu/outputevents.csv.gz",usecols=["hadm_id","stay_id","itemid","charttime","value"],
             filter_func=lambda c:c.stay_id.isin(urine_stays)&c.itemid.isin(urine_ids))
        urine=urine.merge(cand[["first_broad_time","observation_end"]],left_on="hadm_id",right_index=True)
        urine["hour"]=relative(urine,"charttime")
        urine["valid"]=pd.to_numeric(urine.value,errors="coerce").notna()
        for lo,hi in [(36,48),(48,60),(60,72),(72,84),(84,96)]:
            e=cand.observation_end.gt(lo)
            r=urine.loc[urine.hour.ge(lo)&urine.hour.lt(hi)&urine.hour.lt(urine.observation_end)&urine.valid]
            rows.append({"source":"icu_output_raw","concept":"urine_output","window":[lo,hi],
                "any_observation_in_window":binary(cand.index.isin(r.hadm_id),e),
                "record_stored_by_window_end":None,
                "note":"Raw numeric output events, not validated urine sums or timely availability."})
            rows.append({"source":"icu_input_interval","concept":"vasopressor","window":[lo,hi],
                "recorded_overlap":binary(pd.Series([overlap(vc.get(int(h),[]),lo,min(hi,end)) if end>lo else False
                      for h,end in zip(cand.index,cand.observation_end)],index=cand.index),e),
                "note":"Recorded support overlap, absence may reflect lack of observation."})
        progress(6,"ICU and longitudinal observation availability")
        stage="support"
        extreme=labels.eq("continuous48_96")|strict_stop
        screen={"all_hospital_extreme_patterns":support(cand,baseline,extreme,labels),
                "icu_at48_extreme_patterns":support(cand,baseline,extreme&cand.icu48,labels),
                "note":"Retrospective baseline-only screen among fully observed strict single-spell cessation by 72 with no restart and continuous 48-96 patterns. Does not establish sequential positivity, censoring weights, treatment assignment, or causal effects."}
        source_schema={}
        for path in ("hosp/prescriptions.csv.gz","hosp/emar.csv.gz","hosp/emar_detail.csv.gz",
                     "hosp/labevents.csv.gz","icu/chartevents.csv.gz","icu/inputevents.csv.gz"):
            exists=io.table_exists(source,path)
            cols=set(io.get_columns(source,path)) if exists else set()
            source_schema[path]={"exists":exists,"timing_columns":sorted(cols&{"starttime","stoptime","endtime","charttime","storetime","scheduletime","orderid","poe_id","emar_id","event_txt","dose_given","dose_due"})}
        save("candidate_and_early_events.json",{"flow":flow,"historical_exact_membership":True,
             "candidate_definition":"Early qualifying IV broad order, alive and hospitalized at 48h, active broad at 48h, clinical microbiology sampled by 48h without recorded available positive, no cleaned all-stay vasopressor overlap 42-48h or active at 48h. ICU-at-48 subset descriptive.",
             "microbiology_and_stability":micro_summary,"early_events":early_summary})
        save("observed_trajectories.json",traj)
        save("measurement_availability.json",{"rows":rows,"source_schema":source_schema,
             "notes":["Denominator is admissions with observation past window start; full-window availability separately reported for point events. Windows truncated by discharge/death.",
                      "Storetime is a proxy for record availability, not verified clinician knowledge. Lab units are not harmonized; lab overlap screen uses missingness only. ICU chart numeric presence does not validate derived scores.",
                      "eMAR schema inspected only; administration linkage/completeness not established. No order-revision times verified."]})
        save("baseline_support_screen.json",screen)
        save("validation.json",{"status":"complete","historical_exact_membership":True,"historical_anchor_and_treatment_parity":True,"historical_n":len(original),
             "candidate_n":len(cand),"synthetic_tests_passed":True,"longitudinal_effect_estimated":False,
             "longitudinal_positivity_established":False,"new_protocol_approved":False,
             "gate":"Independent methods review and explicit protocol approval required; no automatic causal-effect run.",
             "limitations":["Proxy exposure from prescription intervals; actual administrations, revisions and treatment intent not validated.",
                 "Hour-48 eligibility is an operational proxy, not a validated sepsis or clinical stability definition.",
                 "No time-varying confounder model, sequential adherence probabilities or censoring weights fitted.",
                 "Early in-hospital events described without treatment-group attribution; date-only out-of-hospital deaths not precisely timed.",
                 "Assess clinical strategy definitions, feasible grace period, culture availability, ward observation, discharge, death and residual confounding before separate study."]})
        progress(7,"Feasibility summaries saved")
        print("WP4 complete; exact historical membership verified; no treatment effect estimated.")
    except Exception as e:
        save("validation.json",{"status":"failed","stage":stage,"failure_type":type(e).__name__,"longitudinal_effect_estimated":False})
        raise SystemExit("WP4 failed at "+stage+" ("+type(e).__name__+")") from None

if __name__=="__main__":
    main()
