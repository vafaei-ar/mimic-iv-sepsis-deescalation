#!/usr/bin/env python3
"""Final figure set for the coupling manuscript. Plot validated aggregates only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import plot_temporal_manuscript_figures as v1

ROOT=v1.ROOT
OUT=ROOT/"manuscript_figures_v4"
INPUTS={**v1.INPUTS,
 "wp6a/benchmark_contrasts.csv":"539f663ab16a7484bcad1911cef496c7e45fef1d048b4ca7028bd3c477ac3d47",
 "wp6a/validation.json":"11aba4995faae2c66bf131c9f37f4edf86f3b7effa754bf94c4e72168b61f875",
 "wp6b/model_intervals.csv":"c130a4b028365bb3ac5dfb4485f1163bbd05a0b2a8e3ba0af4075ce962bdb3d5",
 "wp6b/paired_contrasts.csv":"597e7a67c490393b9377463fda5e9d5cae43c309acfa05b6b34bc08db2012582",
 "wp6b/support_populations.json":"72131c7c3f3cebfb66d0bf44c25061d521e15febbc58f49370db1bd920253db8",
 "wp6b/validation.json":"3e285ef00c5dce572b02cfa5be1ad4ee8c2578b7efb3e777eec5046a188330a2"}
OBS="#2166AC"; PERM="#287D74"; SIM="#B45F06"; GRAY="#555555"
def readcsv(p,keys):return pd.read_csv(ROOT/p).set_index(keys,verify_integrity=True)
def save(fig,stem):return v1.save(fig,stem)

def tiff_copies():
    # Preserve vector and original 600 dpi PNG files plus lossless PLOS upload copies.
    from PIL import Image
    files=[]
    names={"Fig1_temporal_audit":"Fig1.tif","Fig2_overlap_six_cell":"Fig2.tif",
           "Fig3_coupling_benchmark":"Fig3.tif","FigS3_mortality_support":"S3_Fig.tif"}
    for stem,name in names.items():
        tif=OUT/name
        with Image.open(OUT/(stem+".png")) as im:
            im.convert("RGB").save(tif,compression="tiff_lzw",dpi=(600,600))
        with Image.open(tif) as im:
            v1.check(im.info.get("dpi")== (600.0,600.0),"TIFF DPI")
        v1.check(tif.stat().st_size<=10_000_000,"TIFF exceeds 10 MB")
        files.append(tif)
    return files

def benchmark(bench,paired,point):
    fig,axs=plt.subplots(2,3,figsize=(7.1,4.25),sharex="col")
    fig.subplots_adjust(left=.215,right=.98,top=.80,bottom=.25,wspace=.32,hspace=.58)
    metrics=[("ess_absence","ESS change",1),("outside_support_fraction","Outside-range change (pp)",100),
             ("treatment_auc_patient_disjoint","Treatment AUC change",1)]
    scenarios=[("Observed",OBS,"o"),("permutation",PERM,"s"),("interval_simulation",SIM,"^")]
    for i,contrast in enumerate(["C_minus_B","F_minus_E"]):
        for j,(metric,title,scale) in enumerate(metrics):
            ax=axs[i,j]
            for y,(sc,c,m) in enumerate(scenarios):
                if sc=="Observed":
                    val=float(bench.loc[("permutation",contrast,metric),"observed"])
                    if metric!="treatment_auc_patient_disjoint":
                        r=paired.loc[("full",contrast,metric)]
                        v1.check(np.isclose(val,r.estimate,atol=1e-8),"Observed benchmark/paired parity")
                        lo,hi=r.lower_95,r.upper_95
                    else:
                        n0,n1=("B","C") if i==0 else ("E","F")
                        v1.check(np.isclose(val,point.loc[("full",n1),metric]-point.loc[("full",n0),metric]),"AUC parity")
                        lo=hi=val
                else:
                    r=bench.loc[(sc,contrast,metric)]
                    val,lo,hi=r["median"],r.p025,r.p975
                ax.hlines(y,lo*scale,hi*scale,color=c,lw=1.35)
                ax.plot(val*scale,y,marker=m,color=c,ms=4.6,ls="none")
            ax.set_yticks([0,1,2],["Observed","Permutation","Interval simulation"])
            if j!=0:ax.tick_params(axis="y",labelleft=False)
            ax.set_ylim(2.5,-.5);v1.grid(ax,"x")
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.tick_params(axis="y",length=0)
            if i==0:ax.set_title(title,pad=11)
            if i==1:
                ax.set_xlabel(["Effective sample size","Percentage points","AUC units"][j])
            if j==0:ax.text(-.02,1.37 if i==0 else 1.08,("A  Clinical cutoff 48 h (C − B)" if i==0 else "B  Clinical cutoff 72 h (F − E)"),
                          transform=ax.transAxes,fontsize=9,weight="bold",ha="left",va="bottom")
    # Zero is meaningful for all change metrics; ensure visible without hiding ranges.
    for j in range(3):
        l,h=axs[0,j].get_xlim();l=min(l,0);h=max(h,0);pad=(h-l)*.04
        for ax in axs[:,j]:
            ax.set_xlim(l-pad,h+pad);ax.axvline(0,color=GRAY,ls=":",lw=.85)
    fig.text(.08,.10,"Observed: 95% cluster-bootstrap intervals for ESS and overlap (AUC point only).",fontsize=7.5)
    fig.text(.08,.06,"Benchmarks: median and 2.5th–97.5th Monte Carlo percentiles, 200 replicates each.",fontsize=7.5)
    return save(fig,"Fig3_coupling_benchmark")
def mortality(mi,pc,pop):
    fig=plt.figure(figsize=(7.1,5.65))
    gs=fig.add_gridspec(2,2,height_ratios=[1,1.10],left=.14,right=.98,bottom=.19,top=.86,wspace=.40,hspace=.52)
    panels=[("full","historical_F_support"),("B_support","D_support")]
    titles={"full":"Full cohort","historical_F_support":"Historical M4 support","B_support":"B support","D_support":"D support"}
    counts={"full":9589,**{k:v["n"] for k,v in pop["populations"].items()}}
    colors={"full":OBS,"historical_F_support":"#555555","B_support":PERM,"D_support":SIM}
    marks=dict(zip(titles,["o","D","s","^"]))
    for i,pair in enumerate(panels):
        ax=fig.add_subplot(gs[0,i]);v1.label(ax,"AB"[i])
        for target,off in zip(pair,(-.13,.13)):
            for j,n in enumerate("ABCDEF"):
                r=mi.loc[(target,n,"rd")]*100
                ax.hlines(j+off,r.lower_95,r.upper_95,color=colors[target],lw=1.1)
                ax.plot(r.estimate,j+off,marker=marks[target],color=colors[target],ms=4)
        ax.set_yticks(np.arange(6),list("ABCDEF"));ax.set_ylim(5.55,-.55)
        ax.set_xlim(-6,7);ax.axvline(0,ls=":",color=GRAY,lw=.9);v1.grid(ax,"x")
        ax.set_xlabel("Mortality RD (percentage points)")
        ax.legend(handles=[Line2D([0],[0],marker=marks[t],color=colors[t],ls="-",
          label=f"{titles[t]} ({counts[t]:,})",ms=4) for t in pair],loc="lower center",
          bbox_to_anchor=(.5,1.01),frameon=False,fontsize=7.5)
    ax=fig.add_subplot(gs[1,:]);ax.text(-.08,1.05,"C",transform=ax.transAxes,fontsize=10,weight="bold",va="top")
    for j,contrast in enumerate(("C_minus_B","F_minus_E")):
        for k,t in enumerate(titles):
            y=j*5+k
            r=pc.loc[(t,contrast,"rd")]*100
            ax.hlines(y,r.lower_95,r.upper_95,color=colors[t],lw=1.1)
            ax.plot(r.estimate,y,marker=marks[t],color=colors[t],ms=4)
    ax.set_yticks([1.5,6.5],["C − B\nClinical to 48 h","F − E\nClinical to 72 h"])
    ax.set_ylim(8.6,-.6);ax.set_xlim(-2,6.5);ax.axvline(0,ls=":",color=GRAY,lw=.9)
    v1.grid(ax,"x");ax.set_xlabel("Paired change in mortality RD (percentage points)")
    ax.legend(handles=[Line2D([0],[0],marker=marks[t],color=colors[t],ls="-",label=titles[t],ms=4) for t in titles],
         ncol=2,loc="upper center",bbox_to_anchor=(.5,-.22),frameon=False,fontsize=7.5)
    return save(fig,"FigS3_mortality_support")
def main():
    OUT.mkdir(parents=True,exist_ok=True);v1.OUT=OUT
    for p,h in INPUTS.items():v1.check(v1.sha(ROOT/p)==h,"Input digest mismatch: "+p)
    v1.check(v1.read("verification/verification.json")["status"]=="passed","WP5 gate")
    a=v1.read("wp6a/validation.json");b=v1.read("wp6b/validation.json")
    v1.check(a["status"]=="complete" and a["successes"]=={"permutation":200,"interval_simulation":200}
       and not a["mortality_columns_read"],"Benchmark gate")
    v1.check(b["status"]=="complete" and b["joint_successes"]==1000,"Alternative support gate")
    cov=v1.read("wp1/coverage_and_icu.json")
    pt=readcsv("wp2b/point_diagnostics.csv",["target","model"])
    mi=readcsv("wp2b/model_intervals.csv",["target","model","metric"])
    pc=readcsv("wp2b/paired_contrasts.csv",["target","contrast","metric"])
    bench=readcsv("wp6a/benchmark_contrasts.csv",["scenario","contrast","metric"])
    altmi=readcsv("wp6b/model_intervals.csv",["target","model","metric"])
    altpc=readcsv("wp6b/paired_contrasts.csv",["target","contrast","metric"])
    files=v1.fig1(cov)+v1.fig2(pt,mi)+benchmark(bench,pc,pt)+mortality(pd.concat([mi,altmi]),pd.concat([pc,altpc]),v1.read("wp6b/support_populations.json"))
    files+=tiff_copies()
    report={"source_hashes":INPUTS,"source_jobs":["659KHVGT","F9NE2SQM","NADH848D"],
        "figure_files":{p.name:{"sha256":v1.sha(p),"bytes":p.stat().st_size} for p in files},
        "generator":"scripts/plot_coupling_manuscript_figures.py",
        "reuses":"scripts/plot_temporal_manuscript_figures.py",
        "matplotlib":matplotlib.__version__,"numpy":np.__version__,"pandas":pd.__version__,
        "font_family":v1.FONT,"width_inches":7.1,"raster_dpi":600,"uses_verified_aggregates":True,
        "no_patient_rows_read":True,"new_estimates":False,"visual_review":"Pending review of rendered outputs"}
    (OUT/"figure_provenance.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Generated three main figures and one supplementary figure.")
if __name__=="__main__":main()
