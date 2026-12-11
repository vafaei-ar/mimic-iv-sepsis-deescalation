#!/usr/bin/env python3
"""Bounded post-ICHE stability pilot. No new outcome contrasts exported."""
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

OUT = Path("outputs/publication_integration/post_iche_extension/recovery_v2")
PILOT = 30
LEGACY = 12
D = None
GROUPS = None
COLS = None

def save(obj):
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/"recovery_pilot.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def init(d,cols):
    global D,GROUPS,COLS
    D=d
    COLS=cols
    GROUPS=list(d.groupby("subject_id",sort=True).indices.values())

def diagnose_legacy(d):
    stage="reference"
    try:
        ref,_=base.fit_ps(d,base.FULL,fast=True)
        stage="support_selection"
        sub=base.fixed_target(d,ref,(.05,.95))
        if min(int(sub.A.sum()),int((sub.A==0).sum()))<11:
            raise ValueError("insufficient_support")
        for name,vs in base.MODELS.items():
            stage=name
            w,_=base.fit_ps(sub,vs,fast=True)
            if not np.isfinite(base.risk(w,w.death_by_horizon)).all():
                raise ValueError("nonfinite_risk")
        stage="crossfit"
        cf=base.crossfit(sub,base.FULL)
        if not all(np.isfinite(cf[k]).all() for k in ("standardization","aipw")):
            raise ValueError("nonfinite_crossfit")
        return "success"
    except Exception as exc:
        return stage+":"+type(exc).__name__

def full_diag(w):
    g=base.fit_diagnostics(w,base.FULL,"ridge_fixed_alpha")
    return {k:g[k] for k in ("n","n_treated","ess_treated","ess_control",
                            "max_weight","max_smd_full","balance_gate")}

def run_one(task):
    rep,seed=task
    rng=np.random.default_rng(seed)
    picks=rng.integers(0,len(GROUPS),len(GROUPS))
    idx=np.concatenate([GROUPS[i] for i in picks])
    d=D.iloc[idx].reset_index(drop=True)
    stage="reference"
    with threadpool_limits(limits=1):
        legacy=diagnose_legacy(d) if rep<LEGACY else "not_attempted"
        try:
            ref=base.uniform_ridge_weights(d,base.FULL)
            stage="support_selection"
            sub=base.fixed_target(d,ref,(.05,.95))
            cond=d.loc[d.original_support].copy()
            if min(int(sub.A.sum()),int((sub.A==0).sum()),int(cond.A.sum()),
                   int((cond.A==0).sum()))<11:
                raise ValueError("insufficient_support")
            vals=[]
            stage="ridge_progressive"
            for name,vs in base.MODELS.items():
                stage="ridge:"+name
                w=base.uniform_ridge_weights(sub,vs)
                vals.append(base.risk(w,w.death_by_horizon))
                if name=="M4":
                    full=w
            stage="conditional_fixed_membership"
            fw=base.uniform_ridge_weights(cond,base.FULL)
            vals.append(base.risk(fw,fw.death_by_horizon))
            stage="crossfit_refit_support"
            cf=base.crossfit(sub,base.FULL)
            vals.extend([cf["standardization"],cf["aipw"]])
            stage="crossfit_fixed_membership"
            cf=base.crossfit(cond,base.FULL)
            vals.extend([cf["standardization"],cf["aipw"]])
            stage="clinical_values"
            for w in (ref,full,fw):
                vals.extend(base.clinical_values(w,COLS).values())
            stage="finite_checks"
            if not all(np.isfinite(v).all() for v in vals):
                raise ValueError("nonfinite_result")
            stage="diagnostics"
            return {"legacy":legacy,"error":None,"refit_support":full_diag(full),
                    "fixed_original_support":full_diag(fw),
                    "retained_fraction":len(sub)/len(d)}
        except Exception as exc:
            return {"legacy":legacy,"error":stage+":"+type(exc).__name__}

def summaries(results,key):
    rows=[x[key] for x in results if x["error"] is None]
    if not rows:
        return {}
    frame=pd.DataFrame(rows)
    out={}
    for c in frame:
        if c=="balance_gate":
            out["balance_gate_passes"]=int(frame[c].sum())
        else:
            z=frame[c]
            out[c]={"min":float(z.min()),"median":float(z.median()),"max":float(z.max())}
    return out

def main():
    warnings.filterwarnings("ignore")
    stage="synthetic_checks"
    report={"purpose":"Numerical recovery pilot; no new comparative outcome estimates",
            "pilot_requested":PILOT,"legacy_attempts":LEGACY,
            "ridge_alpha":base.ALPHA,"support_thresholds":[.05,.95],
            "seed":base.SEED,"status":"started"}
    try:
        base.smoke_tests()
        stage="clinical_endpoint_parity"
        d,feas=base.prepare_clinical()
        stage="original_reference_parity"
        with threadpool_limits(limits=1):
            ref,_,fixed,_,dg=base.reference_check(d)
            d=d.reset_index(drop=True)
            d["original_support"]=ref.ps_den.between(.05,.95).to_numpy()
            d["fold"]=base.assign_folds(d)
            stage="uniform_ridge_point_support"
            ridge_ref=base.uniform_ridge_weights(d,base.FULL)
            sub=base.fixed_target(d,ridge_ref,(.05,.95))
            strict=base.fixed_target(d,ridge_ref,(.10,.90))
            cond=d.loc[d.original_support].copy()
            full=base.uniform_ridge_weights(sub,base.FULL)
            fw=base.uniform_ridge_weights(cond,base.FULL)
            sw=base.uniform_ridge_weights(strict,base.FULL)
            stage="clinical_endpoint_gates"
            c1,o1=base.clinical_spec(d,sub)
            c2,o2=base.clinical_spec(d,cond)
            cols=[c for c in c1 if c in c2]
            assert "event_composite_flag" in cols
            report.update({"original_formula_support":dg,
                "revised_ridge_support":full_diag(full),
                "original_membership_ridge_fit":full_diag(fw),
                "strict_ridge_support":full_diag(sw),
                "membership_disagreement_count":audit.count(
                    (d.original_support.to_numpy()!=ridge_ref.ps_den.between(.05,.95).to_numpy()).sum(),len(d)),
                "clinical_endpoint_parity":True,
                "eligible_clinical_columns":cols,
                "suppressed_refit":o1,"suppressed_fixed":o2,
                "status":"point_diagnostics_complete"})
            save(report)
            if not report["revised_ridge_support"]["balance_gate"] or not report["original_membership_ridge_fit"]["balance_gate"]:
                report["status"]="point_gate_failed"
                save(report)
                return
        stage="pilot_bootstrap"
        seeds=np.random.SeedSequence(base.SEED).generate_state(base.REPS,dtype=np.uint64)[:PILOT]
        tasks=list(enumerate(seeds))
        results=[]
        base.progress(0,PILOT,"Recovery pilot")
        with ProcessPoolExecutor(max_workers=4,mp_context=get_context("fork"),
                                 initializer=init,initargs=(d,cols)) as ex:
            for j,res in enumerate(ex.map(run_one,tasks,chunksize=1),1):
                results.append(res)
                base.progress(j,PILOT,"Recovery pilot")
        n=sum(x["error"] is None for x in results)
        report.update({"status":"pilot_complete","revised_successful":n,
            "revised_failures":dict(Counter(x["error"] for x in results if x["error"])),
            "legacy_stage_counts":dict(Counter(x["legacy"] for x in results if x["legacy"]!="not_attempted")),
            "refit_support_bootstrap":summaries(results,"refit_support"),
            "fixed_original_support_bootstrap":summaries(results,"fixed_original_support"),
            "retained_fraction_summary":({"min":min(x["retained_fraction"] for x in results if x["error"] is None),
                "max":max(x["retained_fraction"] for x in results if x["error"] is None)}
                if n else {}),
            "pilot_success_gate":n==PILOT})
        save(report)
        print("Recovery pilot finished; aggregate diagnostics only",n,PILOT)
    except Exception as exc:
        report.update({"status":"failed","failure_stage":stage,"failure_type":type(exc).__name__})
        save(report)
        print("Recovery pilot failed:",stage,type(exc).__name__)
        raise SystemExit(1) from None

if __name__=="__main__":
    main()
