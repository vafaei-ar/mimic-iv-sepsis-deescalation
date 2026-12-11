#!/usr/bin/env python3
"""Outcome-blind feasibility for post-ICHE extensions. Aggregate output only."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from build_reviewer_support_package import COHORT, validate_primary
from sepsis_deescalation import stats, mimic_io
from sepsis_deescalation.antibiotics import (
    classify_treatment, prepare_coverage, systemic_antibiotic_mask,
)
from sepsis_deescalation.config import load_config, resolve_mimic_source
from sepsis_deescalation.features import lab_items
from sepsis_deescalation.specification import CANDIDATE_PS_VARS, PROGRESSIVE_MODELS

OUT = Path("outputs/publication_integration/post_iche_extension/feasibility")
GROUPS = ["continued_broad", "narrowed_or_non_broad_only",
          "stopped_all_observed_systemic_antibiotics"]
MIN_CELL = 11

def progress(n, total, message):
    name = os.environ.get("RUNRELAY_PROGRESS_FILE")
    if name:
        p = Path(name)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(dict(schema_version=1, current=n, total=total,
            fraction=n/total, phase="Extension feasibility", message=message,
            unit="completed checks", updated_at_epoch=time.time())))
        tmp.replace(p)

def count(n, total):
    """Suppress small numerator or complement (including exact subgroup size)."""
    n, total = int(n), int(total)
    if 0 < n < MIN_CELL or 0 < total-n < MIN_CELL:
        return None
    return n

def pooled(mask):
    mask = np.asarray(mask, dtype=bool)
    return {"n": len(mask), "count": count(mask.sum(), len(mask))}

def coverage_by_group(d, mask):
    mask = pd.Series(np.asarray(mask, dtype=bool), index=d.index)
    return {str(a): {"n": int((d.A == a).sum()),
                    "count": count(mask[d.A == a].sum(), (d.A == a).sum())}
            for a in (0, 1)}

def dt(x):
    return pd.to_datetime(x, errors="coerce", format="mixed")

def load_cohort():
    d = pd.read_csv(COHORT, low_memory=False)
    with threadpool_limits(limits=1):
        w, _ = validate_primary(d)
    assert d.hadm_id.is_unique and d.subject_id.notna().all()
    assert set(d.deescalation_type.unique()) == set(GROUPS)
    assert d.deescalation_type.value_counts().reindex(GROUPS).tolist() == [7726,1077,786]
    return d, w

def block_specs():
    full = list(CANDIDATE_PS_VARS)
    m3 = list(PROGRESSIVE_MODELS[2]["vars"])
    extra = [v for v in full if v not in m3]
    recovery = [v for v in extra if any(x in v for x in (
        "change","rising","falling","improved","stopped_before","early_last_0_24h","any_0_24h"))
        or v in ("sofa_like_0_24h","fever_last12h_pre72","vasopressor_any_48_72h")]
    diagnostic = [v for v in extra if any(x in v for x in (
        "micro_","culture","specimen","missing")) and v not in recovery]
    treatment = [v for v in extra if any(x in v for x in (
        "abx_","anti_mrsa","antipseudomonal","carbapenem","anaerobic","steroid","hydrocortisone"))
        and v not in recovery+diagnostic]
    other = [v for v in extra if v not in recovery+diagnostic+treatment]
    assert len(set(m3+other+recovery+diagnostic+treatment)) == len(full)
    base = m3+other
    models = {"M3":m3, "M3_other":base,
              "M3_other_recovery":base+recovery,
              "M4_without_treatment":base+recovery+diagnostic,
              "M4_without_recovery":base+diagnostic+treatment,
              "M4":full}
    models["M4_without_antibiotic_history"] = [
        v for v in full if v not in treatment or "steroid" in v or "hydrocortisone" in v]
    return {k:[v for v in full if v in vs] for k,vs in models.items()}, {
        "M3":m3,"other":other,"recovery":recovery,"diagnostic":diagnostic,"treatment":treatment}

def auc(y,p):
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    return float((rankdata(p)[y].sum()-n1*(n1+1)/2)/(n1*n0))

def summarize_fit(w, variables, method):
    full = stats.balance_table(w, CANDIDATE_PS_VARS)
    included = stats.balance_table(w, variables)
    row = {"n":len(w), "method":method, "treatment_auc_in_sample":auc(w.A, w.ps_den),
           "max_smd_full":float(full.after.max()),
           "max_smd_included":float(included.after.max()),
           "n_full_smd_gt_0_10":int((full.after > .1).sum()),
           "worst_full_covariate":str(full.loc[full.after.idxmax(),"variable"])}
    for a in (0,1):
        g = w.loc[w.A == a]
        row[str(a)] = {"n":len(g), "ess":stats.effective_sample_size(g.SW_A),
                       "weight_p99":float(g.SW_A.quantile(.99)),
                       "max_weight":float(g.SW_A.max()),
                       "ps_quantiles":{str(q):float(g.ps_den.quantile(q))
                                       for q in (.01,.05,.5,.95,.99)}}
    row["operational_gate"] = bool(row["max_smd_full"] <= .1 and
        min(row[str(a)]["ess"] for a in (0,1)) >= 200)
    return row

def multiarm(d):
    # Baseline-reference multinomial logistic ridge. Standardization exactly as
    # original preparation; intercepts unpenalized. Fixed alpha, no outcomes.
    prepared, vs, _ = stats.prepare_ps_covariates(d, CANDIDATE_PS_VARS)
    X = np.column_stack([np.ones(len(d)), prepared[vs].to_numpy(float)])
    a = pd.Categorical(d.deescalation_type, categories=GROUPS).codes
    assert (a >= 0).all()
    y = np.eye(3)[a]
    alpha = .001
    def loss_grad(flat):
        beta = flat.reshape(X.shape[1],2)
        logits = np.column_stack([np.zeros(len(X)), X @ beta])
        logp = logits - logsumexp(logits,axis=1,keepdims=True)
        p = np.exp(logp)
        grad = X.T @ (p[:,1:]-y[:,1:])/len(X)
        grad[1:] += alpha*beta[1:]
        return -float((y*logp).sum()/len(X)) + alpha/2*float((beta[1:]**2).sum()), grad.ravel()
    fit = minimize(loss_grad, np.zeros(X.shape[1]*2), jac=True, method="L-BFGS-B",
                   options={"maxiter":1000,"ftol":1e-11,"gtol":1e-7})
    if not fit.success:
        return {"converged":False,"gate":False}
    logits = np.column_stack([np.zeros(len(X)), X@fit.x.reshape(X.shape[1],2)])
    p = np.exp(logits-logsumexp(logits,axis=1,keepdims=True))
    # Prevent overflow in arithmetic, not a change in target support.
    p = np.maximum(p, 1e-12); p /= p.sum(axis=1,keepdims=True)
    h = 1/(1/p).sum(axis=1)
    weights = h/p[np.arange(len(a)),a]
    result = {"converged":True,"ridge_alpha":alpha,"groups":{},"max_pairwise_smd":{}}
    for i,g in enumerate(GROUPS):
        mask = a==i
        result["groups"][g] = {"n":int(mask.sum()),"ess":stats.effective_sample_size(weights[mask]),
            "n_all_ps_ge_005":count((mask & (p.min(axis=1)>=.05)).sum(),mask.sum())}
    for i,j in ((0,1),(0,2),(1,2)):
        mask = np.isin(a,[i,j])
        sub = d.loc[mask].copy()
        sub["A"] = (a[mask]==j).astype(int)
        sub["SW_A"] = weights[mask]
        bal = stats.balance_table(sub,CANDIDATE_PS_VARS)
        result["max_pairwise_smd"][f"{GROUPS[j]} vs {GROUPS[i]}"] = float(bal.after.max())
    result["gate"] = bool(min(g["ess"] for g in result["groups"].values())>=200 and
                          max(result["max_pairwise_smd"].values())<=.1 and
                          all(g["n_all_ps_ge_005"] is not None and g["n_all_ps_ge_005"]>=200
                              for g in result["groups"].values()))
    return result

def overlap():
    d, reference = load_cohort()
    models, blocks = block_specs()
    result = {"phase":"feasibility_only", "cohort_parity":True, "outcome_associations":False,
              "support_reference":"Full M4 fitted to original cohort; membership fixed across models",
              "blocks":blocks,"targets":{}}
    for i,(name,lo,hi) in enumerate([("original",0,1),("primary_fixed_support",.05,.95),
                                     ("strict_fixed_support",.10,.90)],1):
        sub = d.loc[reference.ps_den.between(lo,hi)].copy()
        counts = {str(a):count((sub.A==a).sum(),(d.A==a).sum()) for a in (0,1)}
        item = {"thresholds":[lo,hi],"retained_by_arm":counts,"models":{}}
        result["targets"][name] = item
        if all(v is not None and v>=200 for v in counts.values()):
            for label,vs in models.items():
                with threadpool_limits(limits=1):
                    w,_,diag = stats.fit_stabilized_iptw(sub,vs)
                item["models"][label] = summarize_fit(w,vs,diag["den_method"])
        else:
            item["reason"] = "insufficient observed support or suppressed retention count"
        progress(i,4,"Fixed-population propensity diagnostics")
    with threadpool_limits(limits=1):
        result["three_arm_overlap"] = multiarm(d)
    progress(4,4,"Three-strategy support diagnostics")
    return result

def first_creatinine_rise(sub, landmark, end, return_time=False):
    """Measurement-based threshold flag only; not incident AKI staging."""
    sub = sub.groupby("charttime",as_index=False)["valuenum"].median().sort_values("charttime")
    t = sub.charttime.to_numpy(dtype="datetime64[ns]")
    v = sub.valuenum.to_numpy(float)
    L, E = np.datetime64(landmark), np.datetime64(end)
    pre = (t < L) & (t >= L-np.timedelta64(7,"D"))
    post = (t >= L) & (t < E)
    comparable = False
    hit = False
    first_time = pd.NaT
    for i in np.flatnonzero(post):
        a = np.searchsorted(t,t[i]-np.timedelta64(48,"h"))
        b = np.searchsorted(t,t[i]-np.timedelta64(7,"D"))
        comparable |= b<i
        if (a<i and v[i]-v[a:i].min() >= .3-1e-9) or (b<i and v[i]>=1.5*v[b:i].min()):
            hit = True
            if pd.isna(first_time):
                first_time = pd.Timestamp(t[i])
    flags = (bool(pre.any()),bool(post.any()),bool(comparable),bool(hit))
    return (*flags, first_time) if return_time else flags

def merged_intervals(s, start, end):
    intervals=[]
    for a,b in s[["coverage_start","coverage_stop"]].itertuples(index=False,name=None):
        if pd.isna(a) or pd.isna(b):
            continue
        a,b=max(a,start),min(b,end)
        if b>a:
            intervals.append((a,b))
    out=[]
    for a,b in sorted(intervals):
        if out and a<=out[-1][1]:
            out[-1]=(out[-1][0],max(out[-1][1],b))
        else:
            out.append((a,b))
    return out

def clinical(return_data=False):
    d,_ = load_cohort()
    cfg = load_config("config/mimic.yaml")
    source = resolve_mimic_source(cfg)
    for c in ["analysis_time0","decision_time","first_broad_time","dischtime","deathtime","admittime"]:
        d[c] = dt(d[c])
    assert d[["analysis_time0","decision_time","dischtime","admittime"]].notna().all().all()
    assert (d.analysis_time0-d.decision_time == pd.Timedelta(hours=24)).all()
    assert (d.dischtime>d.analysis_time0).all()
    d["horizon"] = d.analysis_time0 + pd.Timedelta(days=7)
    d["inpatient_death"] = d.deathtime.where(d.deathtime.notna(),
        d.dischtime.where(d.hospital_expire_flag.eq(1)))
    d["end"] = d[["horizon","dischtime","inpatient_death"]].min(axis=1)
    assert (d.end>d.analysis_time0).all()
    death = d.inpatient_death.notna() & (d.inpatient_death<=d.horizon) & (d.inpatient_death<=d.dischtime)
    disch = ~death & (d.dischtime<=d.horizon)
    r = {"phase":"feasibility_only","cohort_parity":True,"outcome_associations":False,
         "n":len(d),"window_days":7,"inpatient_death":pooled(death),"live_discharge":pooled(disch),
         "observation_hours_median":float((d.end-d.analysis_time0).dt.total_seconds().median()/3600),
         "inpatient_death_timestamp_fallback":pooled(d.deathtime.isna() & d.hospital_expire_flag.eq(1)),
         "availability":{}}
    ids = set(d.hadm_id.astype(int))
    win = d[["hadm_id","analysis_time0","end","decision_time","admittime"]]
    progress(1,4,"Landmark and cohort parity")
    stays = mimic_io.read_csv_filtered(source,"icu/icustays.csv.gz",
        usecols=["hadm_id","stay_id","intime","outtime"],parse_dates=["intime","outtime"],
        filter_func=lambda c:c.hadm_id.isin(ids))
    st = stays.merge(win,on="hadm_id",validate="many_to_one")
    icu_ids = set(st.loc[(st.intime<st.end)&(st.outtime>st.analysis_time0),"hadm_id"])
    r["availability"]["any_icu_overlap_after_landmark"] = coverage_by_group(d,d.hadm_id.isin(icu_ids))
    inp = mimic_io.inputevents(source,stays.stay_id.astype(int).unique())
    v = inp.loc[inp.label_lower.str.contains(
        "norepinephrine|phenylephrine|vasopressin|epinephrine|dopamine",na=False) &
        ~inp.statusdescription.fillna("").str.lower().str.contains("rewritten|cancel")].copy()
    v["starttime"],v["endtime"] = dt(v.starttime),dt(v.endtime)
    # Use prior study's 1h assumption for invalid/missing stops, count admissions affected.
    invalid = v.endtime.isna() | (v.endtime<=v.starttime)
    v.loc[invalid,"endtime"] = v.loc[invalid,"starttime"] + pd.Timedelta(hours=1)
    v = v.merge(win,on="hadm_id",validate="many_to_one")
    observed = v.loc[(v.starttime<v.end)&(v.endtime>v.analysis_time0)]
    any_v = d.hadm_id.isin(observed.hadm_id)
    at_start = d.hadm_id.isin(observed.loc[(observed.starttime<=observed.analysis_time0)&
                                          (observed.endtime>observed.analysis_time0),"hadm_id"])
    r["vasopressor_support"] = {"any_inpatient_after_landmark":pooled(any_v),
        "ongoing_at_landmark":pooled(at_start),
        "support_or_inpatient_death":pooled(any_v|death),
        "missing_or_invalid_end_admissions":pooled(d.hadm_id.isin(inp.loc[invalid.index[invalid],"hadm_id"])),
        "definition":"Recorded vasopressor interval overlap, including all ICU stays in index admission; not incident shock"}
    if return_data:
        first_support = observed.assign(event=observed[["starttime","analysis_time0"]].max(axis=1)).groupby("hadm_id").event.min()
        d["event_support"] = d.hadm_id.map(first_support)
        d["event_death"] = d.inpatient_death.where(death)
        d["event_discharge"] = d.dischtime.where(disch)
        d["event_composite"] = d[["event_support","event_death"]].min(axis=1)
        d["support_at_landmark"] = at_start.astype(int)
        d["icu_overlap"] = d.hadm_id.isin(icu_ids).astype(int)
    del inp,v,observed
    progress(2,4,"Vasopressor coverage and inpatient endpoint feasibility")
    items = lab_items(source,["Creatinine"])
    # Restrict to blood/serum/plasma labels, exclude urine and other fluids.
    items = items.loc[items.fluid.fillna("").str.lower().str.contains("blood|serum|plasma")]
    assert len(items)>0
    itemids = set(items.itemid.astype(int))
    labs = mimic_io.read_csv_filtered(source,"hosp/labevents.csv.gz",
        usecols=["hadm_id","itemid","charttime","valuenum","valueuom"],parse_dates=["charttime"],
        filter_func=lambda c:c.hadm_id.isin(ids)&c.itemid.isin(itemids))
    labs = labs.merge(win,on="hadm_id",validate="many_to_one")
    labs["charttime"] = dt(labs.charttime)
    labs = labs.loc[(labs.charttime>=labs.analysis_time0-pd.Timedelta(days=7))&
                    (labs.charttime>=labs.admittime)&(labs.charttime<labs.end)].copy()
    labunit = labs.valueuom.fillna("").str.lower().str.replace(" ","",regex=False)
    valid = labunit.eq("mg/dl") & labs.valuenum.between(.1,30)
    r["creatinine_unit_or_plausibility_excluded_admissions"] = pooled(d.hadm_id.isin(labs.loc[~valid,"hadm_id"]))
    labs = labs.loc[valid].copy()
    measured = {}
    for h,g in labs.groupby("hadm_id",sort=False):
        measured[h] = first_creatinine_rise(g,g.analysis_time0.iloc[0],g.end.iloc[0],return_time=return_data)
    arr = np.array([measured.get(h,(False,False,False,False))[:4] for h in d.hadm_id],dtype=bool)
    for j,name in enumerate(["prelandmark_creatinine","postlandmark_creatinine","comparable_timed_pair"]):
        r["availability"][name]=coverage_by_group(d,arr[:,j])
    r["creatinine_rise"] = {"measured_rise":pooled(arr[:,3]),
        "comparable_pair_n":count(arr[:,2].sum(),len(d)),
        "definition":"Measured creatinine rise satisfying timed serum-creatinine thresholds; not validated incident AKI"}
    if return_data:
        d["creatinine_pair"] = arr[:,2].astype(int)
        d["event_creatinine"] = pd.to_datetime([measured[h][4] if h in measured else pd.NaT for h in d.hadm_id])
    del labs
    progress(3,4,"Creatinine measurement and threshold feasibility")
    raw = mimic_io.prescriptions(source,ids)
    rx = prepare_coverage(raw,int(cfg["medications"]["missing_stop_fill_hours"]))
    broad = rx.loc[systemic_antibiotic_mask(rx,True)].copy()
    any_abx = rx.loc[systemic_antibiotic_mask(rx,False)].copy()
    checked = classify_treatment(d,broad,any_abx)
    assert checked.A.equals(d.A) and checked.deescalation_type.equals(d.deescalation_type), "prescription classification parity failed"
    r["prescription_classification_parity"] = True
    link = broad.merge(win,on="hadm_id",validate="many_to_one")
    crossing = link.loc[(link.coverage_start<link.decision_time)&(link.coverage_stop>link.decision_time)]
    r["order_interval_audit"] = {"starts_before_and_spans_decision":pooled(d.hadm_id.isin(crossing.hadm_id)),
      "crossing_has_assumed_stop":pooled(d.hadm_id.isin(crossing.loc[crossing.missing_stop_assumed==1,"hadm_id"])),
      "note":"Recorded order interval spans the decision; may be retrospectively recorded. Not evidence of actual information available at decision."}
    gp = {h:g for h,g in link.groupby("hadm_id",sort=False)}
    off24, restart, continuous, at_landmark = [],[],[],[]
    restart_times, broad_free_times, broad_at_end = [],[],[]
    gap = pd.Timedelta(hours=24)
    for h,L,E in d[["hadm_id","analysis_time0","end"]].itertuples(index=False,name=None):
        g = gp.get(h)
        intervals = [] if g is None else merged_intervals(g,L,E)
        prev=L; had_gap=False; restarted=False; first_restart=pd.NaT
        for a,b in intervals:
            if a-prev>=gap:
                had_gap=True; restarted=True
                if pd.isna(first_restart):
                    first_restart=a
            prev=b
        had_gap |= E-prev>=gap
        off24.append(had_gap)
        restart.append(restarted)
        continuous.append(bool(len(intervals)==1 and intervals[0]==(L,E)))
        at_landmark.append(bool(intervals and intervals[0][0]==L))
        restart_times.append(first_restart)
        broad_free_times.append(float(sum((b-a).total_seconds() for a,b in intervals)/3600))
        broad_at_end.append(bool(intervals and intervals[-1][1]==E))
    r["antibiotic_restart"]={"observed_gap_at_least_24h":pooled(off24),
      "restart_after_gap":pooled(restart),"continuous_through_observation":pooled(continuous),
      "broad_coverage_at_landmark":pooled(at_landmark),
      "definition":"Prescription-based broad IV coverage; restart after >=24h uncovered during index-admission follow-up; conditional comparison descriptive only"}
    progress(4,4,"Prescription coverage and restart feasibility")
    if return_data:
        d["event_restart"] = pd.to_datetime(restart_times)
        d["gap_24h"] = np.asarray(off24,dtype=int)
        d["continuous_broad"] = np.asarray(continuous,dtype=int)
        d["broad_at_landmark"] = np.asarray(at_landmark,dtype=int)
        d["broad_hours_observed"] = broad_free_times
        d["broad_at_observation_end"] = np.asarray(broad_at_end,dtype=int)
        return r,d
    return r

def smoke_tests():
    L = pd.Timestamp("2020-01-10")
    E = L + pd.Timedelta(days=7)
    lab = pd.DataFrame({"charttime":[L-pd.Timedelta(hours=12), L+pd.Timedelta(hours=12)],
                        "valuenum":[1.,1.3]})
    assert first_creatinine_rise(lab,L,E)==(True,True,True,True)
    lab["valuenum"]=[1.,1.1]
    assert first_creatinine_rise(lab,L,E)==(True,True,True,False)
    lab=lab.iloc[[1]]
    assert first_creatinine_rise(lab,L,E)==(False,True,False,False)
    i=pd.DataFrame({"coverage_start":[L-pd.Timedelta(hours=2), L+pd.Timedelta(hours=1)],
                    "coverage_stop":[L+pd.Timedelta(hours=1), L+pd.Timedelta(hours=3)]})
    assert merged_intervals(i,L,E)==[(L,L+pd.Timedelta(hours=3))]
    assert count(1,100) is None and count(99,100) is None and count(0,100)==0
    assert abs(auc([0,1],[0.1,0.9])-1)<1e-12

def main():
    p=argparse.ArgumentParser()
    p.add_argument("package",choices=["clinical","overlap"])
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    # Fail with type only; no patient-level exception payload in shared logs.
    try:
        smoke_tests()
        result=clinical() if args.package=="clinical" else overlap()
        target=OUT/(args.package+"_feasibility.json")
        tmp=target.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        tmp.replace(target)
    except Exception as e:
        print("Feasibility failed:",type(e).__name__)
        raise SystemExit(1) from None
    print("Feasibility complete; no new outcome effect estimates; aggregate only")

if __name__=="__main__":
    main()
