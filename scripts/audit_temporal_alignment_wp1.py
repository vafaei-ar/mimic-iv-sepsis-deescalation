#!/usr/bin/env python3
"""WP1: outcome-blinded timing audit; no outcome fields or models."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sepsis_deescalation import mimic_io as io
from sepsis_deescalation.antibiotics import (
    ANTI_MRSA_PATTERN, ANTIPSEUDOMONAL_PATTERN, NON_BROAD_PATTERN,
    BROAD_PATTERN, prepare_coverage, systemic_antibiotic_mask, classify_treatment,
)
from sepsis_deescalation.config import load_config, resolve_mimic_source
from sepsis_deescalation.features import lab_items, select_d_items

COHORT = Path("outputs/mimic/mimic_iv_v5_7_final_20260820T003506Z/audits/vital_repair/analysis_cohort_vital_corrected.csv")
OUT = Path("outputs/publication_integration/temporal_alignment/wp1")
PLAN = Path("docs/plans/MIMIC_IV_Deescalation_Temporal_Analysis_Plan_2026-12-22.md")
COLS = ["hadm_id", "subject_id", "stay_id", "first_broad_time", "decision_time", "analysis_time0", "A", "deescalation_type"]
EPS = 1e-8
MIN = 11
GROUPS = {"absence": 1, "presence": 0}
LABS = ["Lactate", "Creatinine", "White Blood Cells", "Platelet Count", "Bilirubin, Total"]
VITALS = {"heart_rate":r"^heart rate$", "resp_rate":r"respiratory rate", "spo2":r"o2 saturation|spo2|oxygen saturation", "map":r"blood pressure mean|arterial blood pressure mean|non invasive blood pressure mean", "temperature":r"temperature", "gcs_total":r"gcs.*total|glasgow coma scale.*total", "gcs_components":r"gcs.*(eye|motor|verbal)|(eye|motor|verbal).*gcs", "fio2":r"fraction inspired oxygen|fio2", "weight":r"admission weight|daily weight|weight", "height":r"height"}

def require(ok, message):
    if not bool(ok):
        raise RuntimeError(message)

def progress(n, msg):
    name = os.environ.get("RUNRELAY_PROGRESS_FILE")
    if name:
        p = Path(name)
        tmp = p.with_name(p.name+".tmp")
        tmp.write_text(json.dumps(dict(schema_version=1, current=n, total=7,
            fraction=n/7, phase="Temporal audit", message=msg, unit="completed checks",
            updated_at_epoch=time.time())))
        tmp.replace(p)

def merged(pairs):
    out=[]
    for s,e in sorted(pairs):
        if not np.isfinite(s) or not np.isfinite(e) or e<=s:
            continue
        if out and s<=out[-1][1]:
            out[-1]=(out[-1][0],max(e,out[-1][1]))
        else:
            out.append((s,e))
    return out

def clipped(pairs, lo, hi):
    return [(max(s,lo), min(e,hi)) for s,e in pairs if s<hi and e>lo]

def duration(pairs, lo, hi):
    return sum(e-s for s,e in merged(clipped(pairs,lo,hi)))

def active(pairs,t):
    return any(s<=t<e for s,e in pairs)

def crosses(pairs,t):
    return any(s<t<e for s,e in pairs)

def first_loss(pairs):
    # First end of merged broad coverage after 48, before 96.
    # If not active at 48, this is the first observed end after a later start,
    # not an inferred loss at hour 48. Report active-at-48 separately.
    return next((e for s,e in pairs if 48<e<=96 and s<96), np.nan)

def safe_pair(n,d):
    return d>=MIN and not (0<n<MIN or 0<d-n<MIN)

def mask_groups(d):
    return {"absence":d.A.eq(1), "presence":d.A.eq(0), "overall":pd.Series(True,index=d.index)}

def summarize_binary(d, mask, eligible=None):
    mask=pd.Series(mask,index=d.index).fillna(False).astype(bool)
    elig=pd.Series(True,index=d.index) if eligible is None else pd.Series(eligible,index=d.index).fillna(False).astype(bool)
    values={g:(int((m&elig&mask).sum()),int((m&elig).sum())) for g,m in mask_groups(d).items()}
    # Joint suppression prevents recovery by subtracting overall and other arm.
    suppress=not all(safe_pair(n,t) for n,t in values.values())
    return {g:{"n":None if suppress else n,"denominator":None if suppress and eligible is not None else t,
               "percent":None if suppress else round(100*n/t,2),"suppressed":suppress}
            for g,(n,t) in values.items()}

def partition(d, categories, labels):
    require(categories.isin(labels).all(),"Unrecognized partition category")
    values={g:[int((m&categories.eq(k)).sum()) for k in labels] for g,m in mask_groups(d).items()}
    # Suppress whole partition if any nonzero category or complement is small.
    suppress=not all(safe_pair(n,sum(v)) for v in values.values() for n in v)
    return {g:{"denominator":sum(v),"counts":dict(zip(labels,[None]*len(v) if suppress else v)),
               "suppressed":suppress} for g,v in values.items()}

def quantiles(d, series, eligible=None):
    z=pd.to_numeric(series,errors="coerce")
    if eligible is not None:
        z=z.where(eligible)
    vals={g:z[m].dropna() for g,m in mask_groups(d).items()}
    if not all(safe_pair(len(v),int(mask_groups(d)[g].sum())) for g,v in vals.items()):
        return {"suppressed":True}
    return {g:{"n":len(v),"q25_median_q75":[round(float(v.quantile(q)),2) for q in (.25,.5,.75)]}
            for g,v in vals.items() if len(v)>=MIN}

def smoke_tests():
    require(merged([(48,60),(55,72),(72,80)])==[(48,80)],"Union test")
    require(duration([(48,73),(70,96)],72,96)==24,"Simultaneous agent test")
    require(duration([(48,72),(96,100)],72,96)==0,"Boundary test")
    require(active([(48,72)],48) and not active([(48,72)],72),"Half-open test")
    require(not crosses([(72,80)],72) and crosses([(70,80)],72),"Crossing test")
    require(first_loss([(40,48),(49,55),(60,100)])==55,"First loss test")
    require(duration([(50,60),(65,70)],48,72)==15,"Gap test")
    t=pd.Timestamp("2000-01-01")
    v=prepare_coverage(pd.DataFrame({"starttime":[t,t],"stoptime":[pd.NaT,t]}),24)
    require((v.coverage_stop-v.coverage_start).dt.total_seconds().tolist()==[86400,3600],"Stop repair test")
    test=pd.DataFrame({"A":[0]*20+[1]*20})
    x=summarize_binary(test,[True]+[False]*39)
    require(all(z["n"] is None for z in x.values()),"Complementary suppression test")

def read_reference():
    d=pd.read_csv(COHORT,usecols=COLS,low_memory=False)
    require(len(d)==9589 and d.hadm_id.is_unique and d.hadm_id.notna().all(),"Reference admission parity failed")
    require(d.subject_id.notna().all() and d.subject_id.nunique()==8452,"Reference patient parity failed")
    require(d.A.value_counts().to_dict()=={0:7726,1:1863},"Reference treatment parity failed")
    require(d.deescalation_type.value_counts().to_dict()=={"continued_broad":7726,"narrowed_or_non_broad_only":1077,"stopped_all_observed_systemic_antibiotics":786},"Subtype parity failed")
    for col in ["first_broad_time","decision_time","analysis_time0"]:
        d[col]=pd.to_datetime(d[col],errors="coerce",format="mixed")
    require(d[["first_broad_time","decision_time","analysis_time0"]].notna().all().all(),"Missing time anchor")
    require((d.decision_time-d.first_broad_time).eq(pd.Timedelta(hours=72)).all(),"Decision anchor mismatch")
    require((d.analysis_time0-d.first_broad_time).eq(pd.Timedelta(hours=96)).all(),"Landmark anchor mismatch")
    return d.set_index("hadm_id",drop=False)

def relative(rx,d,start,stop):
    z=rx.merge(d[["hadm_id","first_broad_time"]].reset_index(drop=True),on="hadm_id",validate="many_to_one")
    z["s"]=(pd.to_datetime(z[start],errors="coerce")-z.first_broad_time).dt.total_seconds()/3600
    z["e"]=(pd.to_datetime(z[stop],errors="coerce")-z.first_broad_time).dt.total_seconds()/3600
    return z

def by_admission(d,z):
    return {int(h):list(zip(g.s,g.e)) for h,g in z.groupby("hadm_id",sort=False)}

def pair_series(d, pairs, fn):
    return pd.Series([fn(pairs.get(int(h),[])) for h in d.index],index=d.index)

def measurement_rows(d, z, concept, timecol, valuecol, loss, source, start=0):
    # Raw record availability, not equivalence to corrected/derived M4 features.
    z=z.merge(d[["hadm_id","first_broad_time"]].reset_index(drop=True),on="hadm_id",validate="many_to_one")
    z["hour"]=(pd.to_datetime(z[timecol],errors="coerce")-z.first_broad_time).dt.total_seconds()/3600
    z=z.loc[z.hour.ge(start)&z.hour.lt(72)].copy()
    if valuecol is None:
        z["valid"]=True
    else:
        z["valid"]=pd.to_numeric(z[valuecol],errors="coerce").notna()
    rows=[]
    for c,g in z.groupby(concept):
        for label,window in [("before48",g.hour.lt(48)),("before72",g.hour.lt(72)),("48to72",g.hour.ge(48))]:
            r=g.loc[window]
            for kind,rg in [("any_record",r),("numeric_present",r.loc[r.valid])]:
                if valuecol is None and kind=="numeric_present":
                    continue
                result=summarize_binary(d,d.index.isin(rg.hadm_id))
                rows.append({"source":source,"concept":str(c),"window":label,"measure":kind,"groups":result})
        late=g.loc[g.hour.ge(48)&g.valid].copy()
        late["loss"]=late.hadm_id.map(loss)
        late=late.loc[late.loss.notna()]
        # Strictly after observed first loss, among admissions with a timed late
        # record and identifiable loss; record fraction and admission fraction.
        late["after"]=late.hour.gt(late.loss)
        eligible=d.index.isin(late.hadm_id)
        rows.append({"source":source,"concept":str(c),"window":"48to72","measure":"admissions_with_record_after_first_loss_among_observable",
                     "groups":summarize_binary(d,d.index.isin(late.loc[late.after,"hadm_id"]),eligible)})
        record={}
        for name,m in mask_groups(d).items():
            a=late.loc[late.hadm_id.isin(d.index[m])]
            # Require sufficient distinct admissions in both event partitions;
            # jointly suppress small groups, not merely small row counts.
            n=int(a.after.sum()); t=len(a)
            ok=(safe_pair(n,t) and a.hadm_id.nunique()>=MIN and
                (not n or a.loc[a.after,"hadm_id"].nunique()>=MIN) and
                (n==t or a.loc[~a.after,"hadm_id"].nunique()>=MIN))
            record[name]=(n,t,ok)
        suppress=not all(x[2] for x in record.values())
        rows.append({"source":source,"concept":str(c),"window":"48to72","measure":"record_fraction_after_first_loss_among_observable",
                     "groups":{k:{"n":None if suppress else n,"denominator":None if suppress else t,
                                  "percent":None if suppress else round(100*n/t,2),"suppressed":suppress}
                               for k,(n,t,ok) in record.items()}})
    return rows

def main():
    smoke_tests()
    d=read_reference()
    cfg=load_config("config/mimic.yaml")
    require(int(cfg["medications"]["missing_stop_fill_hours"])==24,"Unexpected stop assumption")
    source=resolve_mimic_source(cfg)
    ids=set(d.index.astype(int))
    progress(1,"Synthetic checks and reference cohort parity")
    raw=io.prescriptions(source,ids)
    rx=prepare_coverage(raw,24)
    systemic=rx.loc[systemic_antibiotic_mask(rx,broad=False)].copy()
    broad=rx.loc[systemic_antibiotic_mask(rx,broad=True)].copy()
    check=classify_treatment(d.reset_index(drop=True),broad,systemic).set_index("hadm_id").reindex(d.index)
    require(check.A.eq(d.A).all() and check.deescalation_type.eq(d.deescalation_type).all(),"Per-admission treatment reconstruction failed")
    b=relative(broad,d,"coverage_start","coverage_stop")
    a=relative(systemic,d,"coverage_start","coverage_stop")
    bp=by_admission(d,b)
    unions={k:merged(v) for k,v in bp.items()}
    cross=pair_series(d,bp,lambda p:crosses(p,72))
    require(cross.sum()==7254 and not (cross&d.A.eq(1)).any(),"Hour-72 crossing parity failed")
    require(pair_series(d,bp,lambda p:duration(p,48,72)>0).all(),"Pre-window eligibility parity failed")
    u=pair_series(d,bp,lambda p:duration(p,72,96))
    agent=pair_series(d,bp,lambda p:sum(e-s for s,e in clipped(p,72,96)))
    require(u.between(0,24+EPS).all() and (u<=agent+EPS).all(),"Duration bounds failed")
    require(u.eq(0).eq(d.A.eq(1)).all(),"Union versus treatment parity failed")
    loss=pair_series(d,unions,first_loss)
    end=pair_series(d,unions,lambda p:max((min(e,96) for s,e in clipped(p,48,96)),default=np.nan))
    cat=pd.Series(np.select([u.eq(0),u.lt(6),u.lt(12),u.lt(24-EPS)],["0",">0-<6","6-<12","12-<24"],default="24"),index=d.index)
    audit={"coverage_duration_bins":partition(d,cat,["0",">0-<6","6-<12","12-<24","24"]),
           "union_hours_72_96":quantiles(d,u),"agent_hours_72_96":quantiles(d,agent),
           "last_covered_end_clipped_48_96":quantiles(d,end),
           "first_observed_loss_after48_to96":quantiles(d,loss),
           "observed_loss_by96":summarize_binary(d,loss.notna()),
           "gap_then_new_segment_72_96":summarize_binary(d,pair_series(d,unions,lambda p:len(clipped(p,72,96))>1)),
           "initial_gap_then_coverage_72_96":summarize_binary(d,pair_series(d,unions,lambda p:bool(clipped(p,72,96)) and not active(p,72))),
           "no_recorded_broad_72_96":summarize_binary(d,u.eq(0))}
    for t in (48,72,96):
        for kind,fn in [("active",lambda p:active(p,t)),("crossing",lambda p:crosses(p,t)),
                        ("start_exact",lambda p:any(s==t for s,e in p)),
                        ("stop_exact",lambda p:any(e==t for s,e in p))]:
            audit[f"{kind}_{t}"]=summarize_binary(d,pair_series(d,bp,fn))
    for t,hi in [(24,48),(48,72),(72,96)]:
        win=b.loc[b.s.lt(hi)&b.e.gt(t)]
        audit[f"assumed_stop_admissions_{t}_{hi}"]=summarize_binary(d,d.index.isin(win.loc[win.missing_stop_assumed.eq(1),"hadm_id"]))
        # Orders denominator; admission suppression also protects rare contributing groups.
        total=win.groupby("hadm_id").size()
        assumed=win.loc[win.missing_stop_assumed.eq(1)].groupby("hadm_id").size()
        eligible=d.index.isin(total.index)
        audit[f"assumed_stop_admissions_among_covered_{t}_{hi}"]=summarize_binary(d,d.index.isin(assumed.index),eligible)
        fractions={}
        for g,m in mask_groups(d).items():
            sub=win.loc[win.hadm_id.isin(d.index[m])]
            miss=sub.missing_stop_assumed.eq(1)
            n,t0=int(miss.sum()),len(sub)
            ok=(safe_pair(n,t0) and sub.hadm_id.nunique()>=MIN and
                (not n or sub.loc[miss,"hadm_id"].nunique()>=MIN) and
                (n==t0 or sub.loc[~miss,"hadm_id"].nunique()>=MIN))
            fractions[g]=(n,t0,ok)
        hidden=not all(x[2] for x in fractions.values())
        audit[f"assumed_stop_order_fraction_{t}_{hi}"]={g:{"n":None if hidden else n,
             "denominator":None if hidden else total,"percent":None if hidden else round(100*n/total,2),
             "suppressed":hidden} for g,(n,total,_) in fractions.items()}
    loss_bins=pd.Series(np.select([loss.isna(),loss.le(60),loss.le(72),loss.lt(96)],
         ["no_observed_end","48-60",">60-72",">72-<96"],default="96"),index=d.index)
    audit["first_observed_loss_bins"]=partition(d,loss_bins,
         ["48-60",">60-72",">72-<96","96","no_observed_end"])
    audit["last_end_by72"]=summarize_binary(d,end.le(72))
    audit["full_window_coverage"]=summarize_binary(d,u.ge(24-EPS))
    progress(2,"Coverage, duration and per-admission classification parity")
    classes={"anti_mrsa_iv":b.loc[b.drug_lower.str.contains(ANTI_MRSA_PATTERN,na=False)],
             "antipseudomonal_iv":b.loc[b.drug_lower.str.contains(ANTIPSEUDOMONAL_PATTERN,na=False)],
             "other_broad_iv":b.loc[~b.drug_lower.str.contains(ANTI_MRSA_PATTERN+"|"+ANTIPSEUDOMONAL_PATTERN,na=False)],
             "systemic_non_broad":a.loc[a.drug_lower.str.contains(NON_BROAD_PATTERN,na=False)&~a.drug_lower.str.contains(BROAD_PATTERN,na=False)]}
    drug={}
    flags={}
    for name,z in classes.items():
        for lo,hi in [(24,48),(48,72),(72,96)]:
            f=pd.Series(d.index.isin(z.loc[z.s.lt(hi)&z.e.gt(lo),"hadm_id"]),index=d.index)
            flags[name,lo]=f
            drug[f"{name}_{lo}_{hi}"]=summarize_binary(d,f)
        pre,post=flags[name,48],flags[name,72]
        drug[f"{name}_loss"]=summarize_binary(d,pre&~post)
        drug[f"{name}_gain"]=summarize_binary(d,~pre&post)
    for x,y in [("anti_mrsa_iv","antipseudomonal_iv"),("antipseudomonal_iv","anti_mrsa_iv")]:
        drug[f"loss_{x}_retains_{y}"]=summarize_binary(d,flags[x,48]&~flags[x,72]&flags[y,48]&flags[y,72])
    # Fixed drug vocabulary; no raw names or rare free-text values exported.
    agents={"vancomycin":"vancomycin","linezolid":"linezolid","daptomycin":"daptomycin",
            "piperacillin_tazobactam":"piperacillin|tazobactam|zosyn","cefepime":"cefepime",
            "ceftazidime":"ceftazidime","meropenem":"meropenem","imipenem":"imipenem",
            "aztreonam":"aztreonam","ceftolozane":"ceftolozane","avibactam":"avibactam"}
    for name,pat in agents.items():
        z=b.loc[b.drug_lower.str.contains(pat,na=False)]
        pre=pd.Series(d.index.isin(z.loc[z.s.lt(72)&z.e.gt(48),"hadm_id"]),index=d.index)
        post=pd.Series(d.index.isin(z.loc[z.s.lt(96)&z.e.gt(72),"hadm_id"]),index=d.index)
        drug[f"agent_{name}_loss"]=summarize_binary(d,pre&~post)
        drug[f"agent_{name}_retained"]=summarize_binary(d,pre&post)
        drug[f"agent_{name}_gain"]=summarize_binary(d,~pre&post)
    # Apply complementary suppression to related transition families, so
    # pre/post counts cannot reveal a suppressed loss or gain by subtraction.
    def suppress_family(keys):
        if any(v["suppressed"] for k in keys for v in drug[k].values()):
            for k in keys:
                for v in drug[k].values():
                    v.update(n=None,percent=None,suppressed=True)
    for name in classes:
        suppress_family([k for k in drug if k.startswith(name+"_") or k.startswith("loss_"+name+"_")])
    for name in agents:
        suppress_family([k for k in drug if k.startswith("agent_"+name+"_")])
    progress(3,"Drug-class and agent changes")
    stays=io.read_csv_filtered(source,"icu/icustays.csv.gz",usecols=["hadm_id","stay_id","intime","outtime"],
        parse_dates=["intime","outtime"],filter_func=lambda c:c.hadm_id.isin(ids))
    st=relative(stays,d,"intime","outtime")
    for t in (48,72,96):
        yes=pd.Series(d.index.isin(st.loc[st.s.le(t)&st.e.gt(t),"hadm_id"]),index=d.index)
        unknown=pd.Series(d.index.isin(st.loc[st.s.isna()|st.e.isna(),"hadm_id"]),index=d.index)&~yes
        audit[f"icu_at_{t}"]=partition(d,pd.Series(np.select([yes,unknown],["recorded_icu","unknown"],default="no_recorded_icu"),index=d.index),["recorded_icu","no_recorded_icu","unknown"])
    progress(4,"ICU status using all stays")
    rows=[]
    items=lab_items(source,LABS)
    labs=io.read_csv_filtered(source,"hosp/labevents.csv.gz",usecols=["hadm_id","itemid","charttime","valuenum"],
        filter_func=lambda c:c.hadm_id.isin(ids)&c.itemid.isin(set(items.itemid)))
    labs=labs.merge(items[["itemid","label"]],on="itemid",how="inner")
    rows+=measurement_rows(d,labs,"label","charttime","valuenum",loss,"laboratory_raw")
    del labs
    # Raw chart concept availability in original index ICU stay.
    ci=select_d_items(source,VITALS)
    si=set(d.stay_id.dropna().astype(int))
    ciids=set(ci.itemid)
    chart=io.read_csv_filtered(source,"icu/chartevents.csv.gz",usecols=["hadm_id","stay_id","itemid","charttime","valuenum"],
        filter_func=lambda c:c.stay_id.isin(si)&c.itemid.isin(ciids),chunksize=500000)
    chart=chart.merge(ci[["itemid","concept"]],on="itemid",how="inner")
    rows+=measurement_rows(d,chart,"concept","charttime","valuenum",loss,"index_stay_chart_raw")
    del chart
    progress(5,"Lab and chart measurement timing")
    oi=select_d_items(source,{"urine_output":r"urine|foley|void|urinary"})
    oiids=set(oi.itemid)
    urine=io.read_csv_filtered(source,"icu/outputevents.csv.gz",usecols=["hadm_id","stay_id","itemid","charttime","value"],
        filter_func=lambda c:c.stay_id.isin(si)&c.itemid.isin(oiids))
    urine["concept"]="urine_output"
    rows+=measurement_rows(d,urine,"concept","charttime","value",loss,"index_stay_output_raw")
    vi=select_d_items(source,{"vasopressor":r"norepinephrine|phenylephrine|vasopressin|epinephrine|dopamine"})
    viids=set(vi.itemid)
    vaso=io.read_csv_filtered(source,"icu/inputevents.csv.gz",usecols=["hadm_id","stay_id","itemid","starttime","statusdescription"],
        filter_func=lambda c:c.stay_id.isin(si)&c.itemid.isin(viids))
    vaso=vaso.loc[~vaso.statusdescription.fillna("").str.lower().str.contains("rewritten|cancel")].copy()
    vaso["concept"]="vasopressor_start"
    rows+=measurement_rows(d,vaso,"concept","starttime",None,loss,"index_stay_input_start_raw")
    steroid=raw.loc[raw.drug_lower.str.contains("hydrocortisone|methylprednisolone|prednisone|dexamethasone|prednisolone",na=False)].copy()
    steroid["concept"]="steroid_start"
    rows+=measurement_rows(d,steroid,"concept","starttime",None,loss,"prescription_start_raw")
    # Read only microbiology timestamp fields, not organism results.
    avail=set(io.get_columns(source,"hosp/microbiologyevents.csv.gz"))
    mcols=["hadm_id"]+[c for c in ("charttime","chartdate","storetime","storedate") if c in avail]
    micro=io.read_csv_filtered(source,"hosp/microbiologyevents.csv.gz",usecols=mcols,
        filter_func=lambda c:c.hadm_id.isin(ids))
    for c in ("charttime","chartdate","storetime","storedate"):
        micro[c]=pd.to_datetime(micro[c],errors="coerce") if c in micro else pd.NaT
    micro["specimen_time"]=micro.charttime.fillna(micro.chartdate)
    micro["availability_time"]=micro.storetime.fillna(micro.storedate)
    micro["concept"]="microbiology_specimen"
    rows+=measurement_rows(d,micro,"concept","specimen_time",None,loss,"microbiology_raw",start=-24)
    micro["concept"]="microbiology_result_timestamp"
    rows+=measurement_rows(d,micro,"concept","availability_time",None,loss,"microbiology_raw",start=-24)
    progress(6,"Additional timed clinical records")
    design={"plan_sha256":hashlib.sha256(PLAN.read_bytes()).hexdigest(),"cohort_columns":COLS,
            "admissions":len(d),"patients":int(d.subject_id.nunique()),"absence":1863,"presence":7726,
            "crossing72":7254,"crossing_all_presence":True,"per_admission_exposure_parity":True,
            "synthetic_tests_passed":True,"mortality_columns_read":False,"models_fitted":False,
            "original_survival_eligibility_retained":True,
            "notes":["Raw clinical record availability and numeric presence do not reproduce valid-value filters or final derived vital repair. Exact cutoff-specific variable mapping and parity are required before WP2.",
            "Clinical record timing uses original index stay for ICU measures; ICU location uses all stays. Microbiology availability timestamp does not establish clinician knowledge.",
            "Prescriptions provide recorded starts/stops, not order revision times; missing stops filled 24h, invalid stops repaired to 1h.",
            "Original ICD diagnosis and procedure proxies are hospital-wide; not verified predecision. GCS and FiO2 corrected descriptive/derived terms omitted as direct primary PS terms.",
            "First loss is first merged interval end in (48,96]; if not active at 48, loss follows later observed start. Not clinician intent.",
            "Last end clipped at 96 cannot distinguish ongoing coverage from an exact stop. Boundary counts use raw prepared intervals.",
            "Broad union hours differ from summed order-agent hours. Non-broad means mapped non-broad drugs excluding broad drug names, not the historical pooled treatment subtype.",
            "Counts and quantiles are grouped by historical binary classification. Small cells and complements suppressed jointly per metric; related releases need review before publication.",
            "Availability after loss uses strict greater-than and only identifiable first loss. No assumption that missing chart records imply stability."]}
    OUT.mkdir(parents=True,exist_ok=True)
    for name,obj in [("design_and_parity.json",design),("coverage_and_icu.json",audit),
                     ("drug_class_transitions.json",drug),("measurement_timing.json",rows)]:
        tmp=OUT/(name+".tmp")
        tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
        tmp.replace(OUT/name)
    progress(7,"Aggregate outputs saved")
    print("WP1 temporal audit completed; cohort and exposure parity passed.")

if __name__=="__main__":
    main()
