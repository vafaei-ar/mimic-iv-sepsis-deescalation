#!/usr/bin/env python3
"""Publication figures for the temporal manuscript, from verified aggregates only.

No row-level reads, refits, simulated data, or manual entry of estimates.
"""
from pathlib import Path
import hashlib
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib import font_manager

ROOT=Path("outputs/publication_integration/temporal_alignment")
OUT=ROOT/"manuscript_figures_v1"
INPUTS={
 "wp1/coverage_and_icu.json":"9361b0cd9c2c3354fa1ddbf127bda7752e904c6868d777c7c14c53ee0db41c9d",
 "wp2b/point_diagnostics.csv":"ecf4f4e3d17542f8c85f13e8928b921718aa51fc8a461fd2935d98843425905f",
 "wp2b/model_intervals.csv":"e0c22464e103a67d0379a7948e00fe67a91f2aa7d849d895c356528d8a1a0988",
 "wp2b/paired_contrasts.csv":"c35f432973db1e94a1eb838d0cea1bd124fbd17c6edd7626ab4938088200d73a",
 "wp3/coverage_categories.json":"43e8295d4d9bc9b496e361883e07226caf0022f0da5d1cf35668380f773774d0",
 "verification/verification.json":"aa3f48ccc4f4a18dcd65e819161f6e8bc9d342ae1f2a2f70fe48d7c2ac468f87"}
BLUE="#2166AC"; ORANGE="#B45F06"; GRAY="#545454"; LIGHT="#E5E5E5"
FONT="DejaVu Sans"
plt.rcParams.update({"font.family":FONT,"font.size":8,"axes.labelsize":8,
 "axes.titlesize":9,"axes.titleweight":"regular","axes.spines.top":False,
 "axes.spines.right":False,"axes.linewidth":.65,"xtick.major.width":.65,
 "ytick.major.width":.65,"xtick.labelsize":7.5,"ytick.labelsize":7.5,
 "legend.fontsize":7.5,"pdf.fonttype":42,"ps.fonttype":42,
 "svg.fonttype":"none","savefig.facecolor":"white","figure.facecolor":"white",
 "lines.linewidth":1.3})
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(x,msg):
    if not bool(x):raise RuntimeError(msg)
def read(p):return json.loads((ROOT/p).read_text())
def label(ax,s):ax.text(-.12,1.13,s,transform=ax.transAxes,weight="bold",fontsize=10,va="bottom",ha="left")
def grid(ax,axis="y"):
    ax.grid(axis=axis,alpha=.22,lw=.5)
    ax.set_axisbelow(True)
def save(fig,stem):
    files=[]
    for ext in ("pdf","png"):
        p=OUT/(stem+"."+ext)
        fig.savefig(p,dpi=600,metadata={"Creator":"Matplotlib; temporal manuscript figures"} if ext=="pdf" else None)
        files.append(p)
    plt.close(fig)
    return files
def legend_handles(labels):
    return [Line2D([0],[0],color=c,marker=m,ls=ls,label=l,markersize=4.5)
            for c,m,ls,l in zip([BLUE,ORANGE],["o","s"],["-","--"],labels)]
def fig1(cov):
    fig=plt.figure(figsize=(7.1,5.35))
    gs=fig.add_gridspec(2,3,height_ratios=[.91,1.12],
       left=.10,right=.98,top=.94,bottom=.12,wspace=.52,hspace=.68)
    ax=fig.add_subplot(gs[0,:]);ax.text(-.055,1.06,"A",transform=ax.transAxes,weight="bold",fontsize=10,va="top",ha="left")
    ax.set_xlim(-4,111);ax.set_ylim(-.15,3.6)
    ax.set_yticks([]);ax.set_xticks([0,24,48,72,96])
    ax.set_xlabel("Hours from first qualifying broad-spectrum exposure")
    for spine in ("left","bottom"):ax.spines[spine].set_visible(False)
    ax.tick_params(axis="x",length=0,pad=1)
    # Stop guide lines below the reassessment and landmark labels.
    for h in (48,72,96):
        ax.vlines(h,-.15,3.10,ls=":",color=".5",lw=.75,zorder=0)
    ax.add_patch(Rectangle((0,2.65),72,.42,color="#DAE8F5",ec="none"))
    ax.text(36,2.86,"Clinical and antibiotic-history measurement to 72 h",ha="center",va="center",fontsize=8)
    ax.add_patch(Rectangle((0,1.96),48,.42,color="#DCEBD9",ec="none"))
    ax.text(24,2.17,"Earlier measurement to 48 h",ha="center",va="center",fontsize=8)
    ax.add_patch(Rectangle((48,1.26),24,.40,color=".85",ec="none"))
    ax.text(60,1.46,"Broad overlap required",ha="center",va="center",fontsize=7.2)
    ax.add_patch(Rectangle((72,.56),24,.48,color="#F3D9B6",ec="none"))
    ax.text(84,.8,"Classify coverage",ha="center",va="center",fontsize=7.4)
    ax.annotate("",xy=(109,.8),xytext=(96,.8),arrowprops=dict(arrowstyle="->",lw=1.2,color=".25"))
    ax.text(102.5,.43,"Follow-up",ha="center",va="center",fontsize=7.2)
    ax.text(72,3.30,"Nominal reassessment",ha="center",va="center",fontsize=7.8)
    ax.text(96,3.30,"Landmark",ha="center",va="center",fontsize=7.8)
    ax=fig.add_subplot(gs[1,0]);label(ax,"B")
    q=cov["last_covered_end_clipped_48_96"]["absence"]["q25_median_q75"]
    n=cov["last_covered_end_clipped_48_96"]["absence"]["n"]
    ax.set_title("Last coverage end\n(absence group)",pad=6)
    ax.axvline(72,color=GRAY,lw=.85,ls="--")
    ax.errorbar(q[1],0,xerr=[[q[1]-q[0]],[q[2]-q[1]]],fmt="o",color=BLUE,
       capsize=4,ms=5,lw=2)
    ax.text(q[1],.28,f"{q[1]:g} h ({q[0]:g}–{q[2]:g})",ha="center",fontsize=8)
    ax.set_xlim(47,78);ax.set_ylim(-.6,.6);ax.set_xticks([48,60,72])
    ax.set_xlabel(f"Hour (n = {n:,})");ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax=fig.add_subplot(gs[1,1]);label(ax,"C")
    d=cov["coverage_duration_bins"]["presence"];keys=[">0-<6","6-<12","12-<24","24"]
    vals=np.array([d["counts"][k] for k in keys])/d["denominator"]*100
    y=np.arange(4)
    ax.barh(y,vals,color=["#A9B6C2"]*3+[BLUE],height=.60)
    for i,v in enumerate(vals):ax.text(v+1,i,f"{v:.1f}%",va="center",fontsize=7.2)
    ax.set_yticks(y,[">0–<6","6–<12","12–<24","24"]);ax.invert_yaxis()
    ax.set_title("Coverage duration (h)\n(presence group)",pad=6)
    ax.set_xlim(0,86);ax.set_xticks([0,25,50,75])
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.set_xlabel(f"Admissions (n = {d['denominator']:,})");grid(ax,"x")
    ax=fig.add_subplot(gs[1,2]);label(ax,"D")
    for g,c,m,ls in [("absence",BLUE,"o","-"),("presence",ORANGE,"s","--")]:
        v=[cov[f"icu_at_{h}"][g]["counts"]["recorded_icu"]/cov[f"icu_at_{h}"][g]["denominator"]*100 for h in (48,72,96)]
        ax.plot([48,72,96],v,color=c,marker=m,ls=ls,ms=4)
    ax.set_title("Recorded ICU\npresence",pad=6);ax.set_xticks([48,72,96]);ax.set_ylim(0,80)
    ax.set_xlabel("Hour");ax.set_ylabel("Admissions (%)");grid(ax)
    ax.legend(handles=legend_handles(["Absence","Presence"]),loc="lower left",frameon=False,handlelength=1.7,fontsize=7)
    return save(fig,"Fig1_temporal_audit")
def fig2(pt,mi):
    fig,axs=plt.subplots(2,2,figsize=(7.1,5.45))
    fig.subplots_adjust(left=.115,right=.98,bottom=.17,top=.92,wspace=.36,hspace=.52)
    x=np.arange(3)
    specs=[("ess_absence","Absence-group ESS",1,True),
           ("outside_support_fraction","Outside PS 0.05–0.95 (%)",100,True),
           ("max_weight","Maximum stabilized weight",1,False),
           ("treatment_auc_patient_disjoint","Treatment AUC",1,False)]
    for j,(ax,(metric,title,scale,interval)) in enumerate(zip(axs.flat,specs)):
        label(ax,"ABCD"[j])
        for names,c,m,ls,offset in [("ABC",BLUE,"o","-",-.065),("DEF",ORANGE,"s","--",.065)]:
            xp=x+offset if interval else x
            vals=np.array([pt.loc[("full",n),metric] for n in names])*scale
            if interval:
                lo=np.array([mi.loc[("full",n,metric),"lower_95"] for n in names])*scale
                hi=np.array([mi.loc[("full",n,metric),"upper_95"] for n in names])*scale
                # Draw interval endpoints directly: percentile intervals need not contain point.
                ax.vlines(xp,lo,hi,color=c,alpha=.75,lw=1.05)
                ax.hlines(lo,xp-.035,xp+.035,color=c,lw=1.05);ax.hlines(hi,xp-.035,xp+.035,color=c,lw=1.05)
            ax.plot(xp,vals,marker=m,ms=4.5,color=c,ls=ls)
        ax.set_xticks(x,["None","To 48 h","To 72 h"])
        ax.set_ylabel(title);ax.set_xlim(-.18,2.18);grid(ax)
        if metric=="treatment_auc_patient_disjoint":ax.set_ylim(.5,.85)
        elif metric=="ess_absence":ax.set_ylim(0,1900);ax.yaxis.set_major_locator(MaxNLocator(5,integer=True))
        else:ax.set_ylim(bottom=0)
    fig.legend(handles=legend_handles(["Clinical cutoff 48 h (A–C)","Clinical cutoff 72 h (D–F)"]),
               loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.52,.036))
    fig.text(.52,.105,"Antibiotic-history specification",ha="center",fontsize=8)
    return save(fig,"Fig2_overlap_six_cell")
def fig3(mi,pc):
    fig,axs=plt.subplots(1,2,figsize=(7.1,3.8),gridspec_kw={"width_ratios":[1.12,1]})
    fig.subplots_adjust(left=.15,right=.97,bottom=.22,top=.88,wspace=.68)
    ax,ax2=axs;label(ax,"A");label(ax2,"B")
    ys=np.arange(6);labels=["A · 48 / none","B · 48 / 48","C · 48 / 72","D · 72 / none","E · 72 / 48","F · 72 / 72"]
    for target,c,m,off in [("full",BLUE,"o",-.13),("historical_F_support",ORANGE,"s",.13)]:
        for y,n in zip(ys,"ABCDEF"):
            r=mi.loc[(target,n,"rd")]*100
            ax.hlines(y+off,r.lower_95,r.upper_95,color=c,lw=1.1)
            ax.plot(r.estimate,y+off,marker=m,color=c,ms=4)
    ax.set_yticks(ys,labels);ax.invert_yaxis();ax.axvline(0,ls=":",lw=1,color=".35")
    ax.set_title("Six-model mortality estimates",pad=9);ax.set_xlabel("Mortality RD (percentage points)")
    ax.set_xlim(-6,7);grid(ax,"x")
    for target,c,m,off in [("full",BLUE,"o",-.13),("historical_F_support",ORANGE,"s",.13)]:
        for y,n in enumerate(["C_minus_B","F_minus_E"]):
            r=pc.loc[(target,n,"rd")]*100
            ax2.hlines(y+off,r.lower_95,r.upper_95,color=c,lw=1.1)
            ax2.plot(r.estimate,y+off,marker=m,color=c,ms=4)
    ax2.set_yticks([0,1],["C − B\nClinical to 48 h","F − E\nClinical to 72 h"])
    ax2.set_ylim(1.6,-.6);ax2.axvline(0,ls=":",lw=1,color=".35")
    ax2.set_title("Paired change with\nhistory extended to 72 h",pad=6);ax2.set_xlabel("Change in RD (percentage points)")
    ax2.set_xlim(-2,6);grid(ax2,"x")
    fig.legend(handles=[Line2D([0],[0],marker="o",ls="-",color=BLUE,label="Full cohort (9,589)",ms=4),
       Line2D([0],[0],marker="s",ls="-",color=ORANGE,label="Historical M4 support (7,826)",ms=4)],
       loc="lower center",bbox_to_anchor=(.52,.04),ncol=2,frameon=False)
    return save(fig,"Fig3_mortality_specification")
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for p,h in INPUTS.items():check(sha(ROOT/p)==h,"Verified source digest mismatch")
    check(read("verification/verification.json")["status"]=="passed","Verification gate")
    cov=read("wp1/coverage_and_icu.json")
    wp3=read("wp3/coverage_categories.json")
    check(wp3["counts"]=={"none":1863,"partial":2459,"full":5267},"Coverage parity")
    pt=pd.read_csv(ROOT/"wp2b/point_diagnostics.csv").set_index(["target","model"],verify_integrity=True)
    mi=pd.read_csv(ROOT/"wp2b/model_intervals.csv").set_index(["target","model","metric"],verify_integrity=True)
    pc=pd.read_csv(ROOT/"wp2b/paired_contrasts.csv").set_index(["target","contrast","metric"],verify_integrity=True)
    check(len(pt)==32 and len(mi)==384 and len(pc)==320,"Result table coverage")
    check(all(pt.loc[("full",n),"n"]==9589 for n in "ABCDEF"),"Full cohort parity")
    check(all(pt.loc[("historical_F_support",n),"n"]==7826 for n in "ABCDEF"),"Support parity")
    files=fig1(cov)+fig2(pt,mi)+fig3(mi,pc)
    report={"source_hashes":INPUTS,"verification_job":"659KHVGT",
        "figure_files":{p.name:{"sha256":sha(p),"bytes":p.stat().st_size} for p in files},
        "generator":"scripts/plot_temporal_manuscript_figures.py",
        "matplotlib":matplotlib.__version__,"numpy":np.__version__,"pandas":pd.__version__,
        "font_family":FONT,"width_inches":7.1,"raster_dpi":600,
        "uses_actual_verified_aggregates":True,"no_patient_rows_read":True,
        "new_estimates":False,"visual_review":"Pending review of rendered outputs"}
    (OUT/"figure_provenance.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Generated three figures from verified aggregate outputs.")
if __name__=="__main__":main()
