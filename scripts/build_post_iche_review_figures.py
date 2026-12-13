#!/usr/bin/env python3
"""Render post-ICHE review figures from validated aggregate results, without refitting."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import build_iche_review_assets as original

ROOT=Path("outputs/publication_integration/post_iche_extension/recovery_v2/full")
OUT=ROOT.parent/"review_figures"
EXPECTED={
    "bootstrap_diagnostics.json":"bdb5e2382a43d34ba02ddf1a07c58f9122b2e7e2f4354191ee8dcce5ea1fefca",
    "clinical_results.csv":"f521ea86ba63f2b25aa88fa135be46ef43261fbafadce18927d4187b6e10e50a",
    "design.json":"a94bf9d1360666203e9e81f6ff31af538f242fd86ae450bf20aa81003c5caa74",
    "mortality_results.csv":"20f594a521bcd1aadbaeb92ad1ac688fadaf3cdb2954daf51401b0adcc3e6e2f",
    "paired_shifts.csv":"bf093d7a534af092dcc7e3fdf0b544659cc411ed18611baef19d138475ebc31b",
    "point_diagnostics.csv":"467d8847683ec00df9c0bd05d517e75ce8b2b811585dd7e4f04506964f48b3b3"
}
BLUE="#2166ac"
GRAY="#636363"
ORANGE="#b35806"
def read_inputs():
    for name,sha in EXPECTED.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha, name
    d=json.loads((ROOT/"design.json").read_text())
    b=json.loads((ROOT/"bootstrap_diagnostics.json").read_text())
    assert b["complete_joint_draws"]==1000 and not b["stage_failures"]
    assert d["point_diagnostics"]["ridge_support"]["n"]==7826
    assert d["point_diagnostics"]["ridge_support"]["n_treated"]==1818
    m=pd.read_csv(ROOT/"mortality_results.csv")
    c=pd.read_csv(ROOT/"clinical_results.csv")
    p=pd.read_csv(ROOT/"point_diagnostics.csv")
    assert m.n_success.eq(1000).all() and c.n_success.eq(1000).all()
    return d,m,c,p

def vals(df,name,q="difference",factor=100):
    row=df.loc[(df.analysis==name)&(df.quantity==q)]
    assert len(row)==1
    return row[["estimate","lower_95","upper_95"]].iloc[0].to_numpy(float)*factor

def style():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.titlesize":9,
        "axes.labelsize":8,"xtick.labelsize":8,"ytick.labelsize":8,
        "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,
        "axes.linewidth":.7,"xtick.major.width":.7,"ytick.major.width":.7,
        "figure.facecolor":"white","savefig.facecolor":"white"})

def panel(ax,label,title):
    ax.set_title(label+"  "+title,loc="left",fontweight="bold",pad=9)
def mark(ax,x,y,color,marker="o",filled=True):
    ax.errorbar(x[0],y,xerr=[[max(0,x[0]-x[1])],[max(0,x[2]-x[0])]],fmt=marker,
                color=color,mfc=color if filled else "white",mec=color,
                markersize=4,elinewidth=1.1,capsize=2.1,zorder=3)
def save(fig,stem):
    for fmt,dpi in [("pdf",None),("png",600),("tiff",1200)]:
        kw={"dpi":dpi} if dpi else {}
        if fmt=="tiff":kw["pil_kwargs"]={"compression":"tiff_lzw"}
        fig.savefig(OUT/(stem+"."+fmt),**kw)
    plt.close(fig)

def figure4(d,m,p):
    fig=plt.figure(figsize=(7.1,5.8))
    gs=fig.add_gridspec(2,1,height_ratios=[1.06,1],left=.34,right=.94,top=.93,bottom=.10,hspace=.56)
    a,b=fig.add_subplot(gs[0]),fig.add_subplot(gs[1])
    models=["M3","M3_other","M3_other_recovery","M4_without_treatment","M4"]
    labels=["Day-3 status","+ Other clinical","+ Recovery","+ Diagnostic/measurement","+ Treatment intensity"]
    for i,(model,label) in enumerate(zip(models,labels)):
        x=vals(m,"ridge_support:ipw:"+model)
        mark(a,x,i+.12,BLUE)
        raw=p.loc[(p.target=="full_cohort_ridge")&(p.model==model),"rd"]
        assert len(raw)==1
        if model=="M4":
            mark(a,vals(m,"full_cohort_ridge:ipw:M4"),i-.12,GRAY,"s",False)
        else:
            a.plot(float(raw.iloc[0])*100,i-.12,"s",color=GRAY,mfc="white",markersize=4)
    a.axvline(0,color="#777777",ls="--",lw=.75)
    a.set(yticks=range(5),yticklabels=labels,ylim=(4.5,-.5),xlim=(-6.5,6.5),
          xlabel="30-day mortality risk difference (percentage points)")
    a.plot([],[],"o",color=BLUE,label="Common support (7,826)")
    a.plot([],[],"s",color=GRAY,mfc="white",label="Full cohort (9,589)")
    a.legend(loc="lower right",frameon=False,fontsize=7)
    panel(a,"a","Adjustment within each population")
    entries=[("ridge_support:ipw:M4","Common support: IPW"),
        ("ridge_support:standardization:M4","Outcome standardization"),
        ("ridge_support:aipw:M4","Augmented IPW"),
        ("conditional_original_support:ipw:M4","Earlier support: IPW"),
        ("full_cohort_ridge:ipw:M4","Full cohort: IPW")]
    for i,(key,label) in enumerate(entries):
        mark(b,vals(m,key),i,BLUE if i<3 else GRAY,"o" if i<3 else "s",i<3)
    b.axvline(0,color="#777777",ls="--",lw=.75)
    b.set(yticks=range(len(entries)),yticklabels=[e[1] for e in entries],ylim=(4.5,-.5),
          xlim=(-6.5,6.5),xlabel="30-day mortality risk difference (percentage points)")
    panel(b,"b","Fully adjusted estimates")
    save(fig,"Fig4_common_support_mortality")

def figure5(d,c):
    fig=plt.figure(figsize=(7.1,6.2))
    gs=fig.add_gridspec(3,1,height_ratios=[2.2,1.1,1.2],left=.33,right=.94,
                        top=.94,bottom=.08,hspace=.74)
    a,b,z=[fig.add_subplot(gs[i]) for i in range(3)]
    es=[("event_composite_flag","Vasopressors or inpatient death"),
        ("event_support_flag","Vasopressor support"),
        ("event_death_flag","Inpatient death"),
        ("event_creatinine_flag","Documented creatinine rise"),
        ("event_restart_flag","Broad-spectrum restart"),
        ("day7_discharged_alive","Discharged alive"),
        ("day7_inpatient_broad","In hospital with broad coverage")]
    for i,(key,label) in enumerate(es):
        mark(a,vals(c,"ridge_support:"+key),i,BLUE)
    a.axvline(0,color="#777777",ls="--",lw=.75)
    a.set(yticks=range(len(es)),yticklabels=[x[1] for x in es],ylim=(len(es)-.5,-.5),
          xlim=(-15,15),xlabel="7-day risk difference (percentage points)")
    panel(a,"a","Recorded inpatient outcomes")
    for i,(q,label,col) in enumerate([("treated","De-escalation",BLUE),("control","Continuation",GRAY)]):
        mark(b,vals(c,"ridge_support:inpatient_hours_no_broad",q,1),i,col)
    b.set(yticks=[0,1],yticklabels=["De-escalation","Continuation"],ylim=(1.5,-.5),
          xlim=(0,110),xlabel="Mean observed inpatient hours without broad coverage")
    panel(b,"b","Time without broad-spectrum coverage")
    gap=[vals(c,"ridge_support:gap_24h",q)[0] for q in ("treated","control")]
    rest=d["conditional_restart"]["ridge_support"]
    restart=[100*rest["weighted_treated_restart_fraction"],100*rest["weighted_control_restart_fraction"]]
    for i,(v,lab) in enumerate([(gap,"Gap of at least 24 h"),(restart,"Restart among those with a gap")]):
        z.barh(i-.15,v[0],height=.25,color=BLUE)
        z.barh(i+.15,v[1],height=.25,color=GRAY)
        for y,k in [(i-.15,v[0]),(i+.15,v[1])]:
            z.text(k+1,y,f"{k:.1f}%",va="center",fontsize=7.5)
    z.set(yticks=[0,1],yticklabels=["Gap of at least 24 h","Restart among those with a gap"],
          ylim=(1.5,-.5),xlim=(0,100),xlabel="Weighted proportion (%)")
    z.legend(handles=[plt.Rectangle((0,0),1,1,color=BLUE,label="De-escalation"),
                      plt.Rectangle((0,0),1,1,color=GRAY,label="Continuation")],
             loc="center right",frameon=False,fontsize=7)
    panel(z,"c","Coverage gaps and conditional restart")
    save(fig,"Fig5_clinical_trajectories")

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    d,m,c,p=read_inputs()
    # Recreate the existing three main figures using their established code,
    # but redirect writes to the new review folder.
    original.OUT=OUT
    original.main()
    style()
    figure4(d,m,p)
    figure5(d,c)
    (OUT/"figure_provenance.json").write_text(json.dumps({"source_job":"996X0RVF",
        "verified_sha256":EXPECTED,"bootstrap_success":1000,
        "new_figures":["Fig4_common_support_mortality","Fig5_clinical_trajectories"],
        "note":"Aggregate-only rendering. No statistical refitting."},indent=2)+"\n")
if __name__=="__main__":
    main()
