#!/usr/bin/env python3
"""Version 3 review figures; presentation-only, verified aggregate inputs.

The earlier export and task remain unchanged. No propensity or outcome models
are fitted. The original three-figure audit verifies frozen source parity.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import build_post_iche_review_figures as legacy
import build_nature_figures as base
import build_submission_figures as submission

OUT = legacy.ROOT.parent / "review_figures_v3"
BLUE, GRAY, INK, ORANGE = "#2166ac", "#636363", "#252525", "#b35806"
W = 180 / 25.4

def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 9,
        "ytick.labelsize": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": .7,
        "pdf.fonttype": 42, "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })

def canvas(height):
    style()
    return plt.figure(figsize=(W, height))

def label(fig, y, letter, title):
    fig.text(.025, y, letter, fontsize=12, weight="bold", va="top")
    fig.text(.075, y, title, fontsize=10.5, weight="bold", va="top")

def clean(ax):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", length=3, width=.7)

def point(ax, triple, y, color=BLUE, marker="o", filled=True):
    e, lo, hi = map(float, triple)
    if not (np.isfinite([e, lo, hi]).all() and lo <= hi):
        raise ValueError("Invalid estimate or confidence interval")
    ax.hlines(y, lo, hi, color=color, lw=1.15)
    ax.plot([lo, hi], [y, y], "|", color=color, ms=5)
    ax.plot(e, y, marker=marker, color=color, mfc=color if filled else "white",
            mec=color, ms=4.7, zorder=3, linestyle="none")

def forest(ax, labels, values, ys, lim, ticks, xlabel, colors=None, markers=None,
           numbers=True, fontsize=9, decimals=2):
    colors = colors or [BLUE]*len(labels)
    markers = markers or ["o"]*len(labels)
    ax.axvline(0, color="#777777", lw=.8, ls="--", zorder=0)
    for y, v, col, mk in zip(ys, values, colors, markers):
        if min(v) < lim[0] or max(v) > lim[1]:
            raise ValueError("Forest interval outside plotting range")
        point(ax, v, y, col, mk, filled=(mk!="s"))
        if numbers:
            fmt = f"{{:+.{decimals}f}}"
            e, lo, hi = [fmt.format(x) for x in v]
            ax.text(1.055, y, f"{e} ({lo}, {hi})",
                    transform=ax.get_yaxis_transform(), fontsize=8.5,
                    va="center", ha="left", clip_on=False, color=INK)
    ax.set_yticks(ys, labels, fontsize=fontsize)
    ax.set_xlim(*lim)
    ax.set_xticks(ticks)
    ax.set_xlabel(xlabel, labelpad=4)
    clean(ax)

def save(fig, name):
    # Check actual rendered text geometry before publishing any figure.
    # Only text artists drawn on active axes, explicit axis annotations,
    # and figure-level notes are included. Ticks on hidden axes are excluded.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = list(fig.texts)
    for ax in fig.axes:
        texts.extend(ax.texts)
        if ax.axison:
            texts.extend(ax.get_xticklabels())
            texts.extend(ax.get_yticklabels())
            texts.extend([ax.xaxis.label, ax.yaxis.label])
    bounds = []
    tol = fig.dpi / 72  # one typographic point
    for t in texts:
        if not t.get_visible() or not t.get_text().strip():
            continue
        box = t.get_window_extent(renderer)
        if box.width <= 0 or box.height <= 0:
            continue
        if (box.x0 < -tol or box.y0 < -tol or
                box.x1 > fig.bbox.width + tol or box.y1 > fig.bbox.height + tol):
            raise ValueError(f"{name}: text outside canvas: {t.get_text()}")
        for prev, other in bounds:
            overlap_x = min(box.x1, other.x1) - max(box.x0, other.x0)
            overlap_y = min(box.y1, other.y1) - max(box.y0, other.y0)
            if overlap_x > tol and overlap_y > tol:
                raise ValueError(f"{name}: text overlap: {t.get_text()} / {prev}")
        bounds.append((t.get_text(), box))
    legacy.OUT = OUT
    legacy.save(fig, name)

def figure1():
    f = pd.read_csv(base.FLOW).set_index("stage")
    n = f.loc[base.FLOW_STAGE_ORDER, "n"].to_numpy(int)
    if np.any(np.diff(n)>0):
        raise ValueError("Non-monotone cohort flow")
    arms = f.loc[["De-escalated/stopped","Continued broad-spectrum"], "n"].to_numpy(int)
    assert arms.sum() == n[-1]
    fig = canvas(4.65)
    label(fig,.975,"a","Decision and follow-up")
    a=fig.add_axes([.055,.70,.89,.21])
    a.set(xlim=(0,1),ylim=(0,1)); a.axis("off")
    xs=[.12,.53,.67,.91]
    names=["First qualifying\nIV broad-spectrum\nexposure","72 h\nDecision","96 h\nLandmark","96 h + 30 d\nMortality horizon"]
    a.plot([xs[0],.79],[.43,.43],color=INK,lw=1)
    a.annotate("",xy=(.98,.43),xytext=(.82,.43),arrowprops={"arrowstyle":"->","lw":1,"color":INK})
    for x in [.795,.81]:
        a.plot([x-.008,x+.008],[.36,.50],color=INK,lw=1)
    for x, name in zip(xs,names):
        a.plot([x,x],[.37,.49],color=INK,lw=1.2)
        a.text(x,.54,name,ha="center",va="bottom",fontsize=8.5,linespacing=1.05)
    for l,r,col,txt in [(xs[0],xs[1],"#e4e4e4","Pre-decision covariates"),
                        (xs[1],xs[2],"#c8def1","Treatment\nclassification"),
                        (xs[2],xs[3],"#e4e4e4","Outcome follow-up")]:
        a.add_patch(Rectangle((l,.22),r-l,.075,color=col,ec="none"))
        a.text((l+r)/2,.16,txt,ha="center",va="top",fontsize=8.1)
    a.text(.99,-.15,"Schematic; follow-up compressed",ha="right",va="top",fontsize=8,color=GRAY)
    label(fig,.64,"b","MIMIC-IV cohort attrition")
    b=fig.add_axes([.37,.28,.35,.32])
    y=np.arange(len(n))[::-1]; prev=np.r_[n[0],n[:-1]]
    b.barh(y,prev,color="#e8e8e8",height=.53)
    b.barh(y,n,color=[GRAY]*4+[INK],height=.53)
    short=["Adult ICU admissions","Early IV broad-spectrum exposure;\nalive and hospitalized at 96 h",
           "Microbiology sampled; no positive\nresult available by 72 h",
           "No vasopressor overlap, 66-72 h","IV broad-spectrum coverage, 48-72 h"]
    b.set_yticks(y,short,fontsize=8.4)
    b.set(xlim=(0,n[0]*1.02),ylim=(-.6,4.6),xticks=[])
    for spine in b.spines.values(): spine.set_visible(False)
    b.tick_params(axis="y",length=0,pad=5)
    for x,header in [(1.08,"Retained"),(1.49,"Excluded")]:
        b.text(x,1.05,header,transform=b.transAxes,fontsize=8.5,weight="bold",ha="left")
    for yi,ni,pi in zip(y,n,prev):
        b.text(1.08,yi,f"{ni:,}",transform=b.get_yaxis_transform(),ha="left",va="center",fontsize=9)
        b.text(1.49,yi,f"{pi-ni:,}" if pi>ni else "—",transform=b.get_yaxis_transform(),ha="left",va="center",fontsize=9,color=GRAY)
    label(fig,.24,"c",f"Treatment classification (n = {n[-1]:,})")
    c=fig.add_axes([.12,.06,.80,.12])
    pct=100*arms/arms.sum()
    c.barh(0,pct[0],height=.45,color=BLUE)
    c.barh(0,pct[1],left=pct[0],height=.45,color=GRAY)
    for x,v in zip([pct[0]/2,pct[0]+pct[1]/2],pct):
        c.text(x,0,f"{v:.1f}%",ha="center",va="center",weight="bold",color="white",fontsize=9)
    c.text(0,-.38,f"De-escalation or stopping (n = {arms[0]:,})",ha="left",va="top",fontsize=8.5)
    c.text(100,-.38,f"Continuation (n = {arms[1]:,})",ha="right",va="top",fontsize=8.5)
    c.set(xlim=(0,100),ylim=(-.85,.55)); c.axis("off")
    save(fig,"Fig1_target_trial_and_cohort")

def figure2():
    mort=pd.read_csv(base.HARM/"harmonized_mortality_results.csv")
    prog=pd.read_csv(base.HARM/"mimic_progressive_adjustment.csv")
    p=base.prepare_progressive_mortality(mort,prog)
    v=p[["risk_difference","rd_lower_95","rd_upper_95"]].to_numpy(float)*100
    fig=canvas(2.8); ax=fig.add_axes([.36,.30,.34,.55])
    y=np.arange(4)[::-1]
    ax.plot(v[:,0],y,color="#d0d0d0",lw=.8,zorder=1)
    forest(ax,["M1  Demographics, comorbidity","M2  + Baseline severity","M3  + Day-3 clinical status","M4  + Trajectories and intensity"],
           v,y,(-7,7),[-6,-3,0,3,6],"30-day mortality RD (percentage points)",
           colors=[GRAY]*3+[BLUE],fontsize=8.6)
    ax.set_ylim(-.6,3.6)
    ax.get_yticklabels()[-1].set_weight("bold")
    ax.text(1.055,1.03,"RD (95% CI), pp",transform=ax.transAxes,weight="bold",fontsize=9)
    fig.text(.18,.105,"Lower estimated mortality",fontsize=8.3,ha="left",color=GRAY)
    fig.text(.87,.105,"Higher estimated mortality",fontsize=8.3,ha="right",color=GRAY)
    fig.text(.53,.052,"with de-escalation or stopping",fontsize=8.3,ha="center",color=GRAY)
    save(fig,"Fig2_progressive_adjustment")

def figure3():
    mort=pd.read_csv(base.HARM/"harmonized_mortality_results.csv")
    sec=submission.apply_publication_secondary_overrides(pd.read_csv(base.HARM/"harmonized_secondary_outcomes.csv"))
    mm=mort.loc[mort.dataset_analysis.str.startswith("MIMIC-IV primary")].iloc[0]
    pm=mort.loc[mort.dataset_analysis.str.startswith("PSU modified")].iloc[0]
    rows=[np.array([[r.mortality_rd,r.rd_ci95_low,r.rd_ci95_high] for r in (mm,pm)])*100]
    for name in ("Hospital-free days","Antibiotic-free days"):
        s=sec.loc[sec.outcome.eq(name)].set_index("dataset").loc[["MIMIC-IV","PSU"]]
        rows.append(s[["estimate","ci95_low","ci95_high"]].to_numpy(float))
    fig=canvas(4.55)
    labs=[f"MIMIC-IV (n = {int(mm.cohort_n):,})",f"Penn State (n = {int(pm.cohort_n):,})"]
    for i,(top,title,unit,lim,ticks,v) in enumerate(zip([.94,.63,.32],
            ["30-day post-landmark mortality","Hospital-free days","Antibiotic-free days"],
            ["Risk difference (percentage points)","Difference in days","Difference in days"],
            [(-7,7),(-1,4),(-1,4)],[[-6,-3,0,3,6],[-1,0,1,2,3,4],[-1,0,1,2,3,4]],rows)):
        label(fig,top,"abc"[i],title)
        ax=fig.add_axes([.32,top-.205+(.025 if i==2 else 0),.38,.145-(.025 if i==2 else 0)])
        forest(ax,labs,v,[1,0],lim,ticks,unit,colors=[BLUE,ORANGE],markers=["o","D"],fontsize=8.6)
        ax.set_ylim(-.5,1.5)
        if i==0: ax.text(1.055,1.03,"Difference (95% CI)",transform=ax.transAxes,fontsize=8.5,weight="bold")
    fig.text(.025,.012,"Penn State: modified external comparison. Estimates are not pooled.",fontsize=8.4,color=GRAY)
    save(fig,"Fig3_cross_dataset_outcomes")

def figure4(d,m,p):
    fig=canvas(6.45)
    diag=d["point_diagnostics"]
    full=diag["full_cohort_ridge"]; support=diag["ridge_support"]; earlier=diag["conditional_original_support"]
    label(fig,.975,"a","Sequential adjustment within each population")
    a=fig.add_axes([.36,.615,.34,.255])
    models=["M3","M3_other","M3_other_recovery","M4_without_treatment","M4"]
    labs=["M3: Day-3 status","+ Other clinical","+ Recovery","+ Diagnostic/measurement","+ Treatment intensity"]
    for i,model in enumerate(models):
        point(a,legacy.vals(m,"ridge_support:ipw:"+model),i+.12,BLUE)
        raw=p.loc[(p.target=="full_cohort_ridge")&(p.model==model),"rd"]
        assert len(raw)==1
        if model=="M4": point(a,legacy.vals(m,"full_cohort_ridge:ipw:M4"),i-.12,GRAY,"s",False)
        else: a.plot(float(raw.iloc[0])*100,i-.12,marker="s",color=GRAY,mfc="white",ms=4.7,linestyle="none")
    a.axvline(0,color="#777777",ls="--",lw=.8,zorder=0)
    a.set(yticks=range(5),yticklabels=labs,ylim=(4.5,-.5),xlim=(-6.5,6.5),
          xticks=[-6,-3,0,3,6],xlabel="30-day mortality RD (percentage points)")
    clean(a)
    handles=[Line2D([],[],marker="o",color=BLUE,ls="none",label=f"Common support (n = {support['n']:,})"),
             Line2D([],[],marker="s",mfc="white",color=GRAY,ls="none",label=f"Full cohort (n = {full['n']:,})")]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.35,.942),ncol=1,frameon=False,fontsize=8.5,handletextpad=.5)
    fig.text(.735,.755,"Full cohort: 95% CI\nshown for M4 only.\nReduced models show\npoint estimates.",fontsize=8.5,color=GRAY,va="center",linespacing=1.4)
    label(fig,.49,"b","Fully adjusted estimates")
    b=fig.add_axes([.36,.26,.34,.19])
    entries=[("ridge_support:ipw:M4",f"Common support: IPW"),
             ("ridge_support:standardization:M4","Outcome standardization"),
             ("ridge_support:aipw:M4","Augmented IPW"),
             ("conditional_original_support:ipw:M4",f"Earlier fixed support (n = {earlier['n']:,})"),
             ("full_cohort_ridge:ipw:M4",f"Full cohort (n = {full['n']:,})")]
    forest(b,[e[1] for e in entries],[legacy.vals(m,e[0]) for e in entries],list(range(5)),(-6.5,6.5),[-6,-3,0,3,6],
           "30-day mortality RD (percentage points)",colors=[BLUE]*3+[ORANGE,GRAY],
           markers=["o","o","o","D","s"],fontsize=8.3)
    b.set_ylim(4.5,-.5)
    b.text(1.055,1.025,"RD (95% CI), pp",transform=b.transAxes,fontsize=8.5,weight="bold")
    label(fig,.165,"c","Fully adjusted weighting diagnostics")
    for x,txt in [(.50,"Full cohort"),(.78,"Common support")]:
        fig.text(x,.128,txt,ha="center",va="top",fontsize=8.5,weight="bold",linespacing=1.05)
    for y,(name,key,fmt) in zip([.080,.052,.024],[("Maximum absolute SMD","max_smd_full",".3f"),
            ("Treated effective sample size","ess_treated",",.0f"),("Maximum weight","max_weight",".2f")]):
        fig.text(.075,y,name,fontsize=8.5,va="center")
        fig.text(.50,y,format(full[key],fmt),ha="center",va="center",fontsize=9,color=GRAY)
        fig.text(.78,y,format(support[key],fmt),ha="center",va="center",fontsize=9,color=BLUE,weight="bold")
    save(fig,"Fig4_common_support_mortality")

def figure5(d,c):
    fig=canvas(7.25)
    n=d["point_diagnostics"]["ridge_support"]["n"]
    label(fig,.978,"a",f"Recorded seven-day outcomes (n = {n:,})")
    a=fig.add_axes([.36,.62,.34,.30])
    groups=[
        ("Clinical events",[(9,"event_composite_flag","Vasopressors or inpatient death"),
             (8,"event_support_flag","Vasopressor support"),(7,"event_death_flag","Inpatient death"),
             (6,"event_creatinine_flag","Documented creatinine rise*")]),
        ("Treatment event",[(3.9,"event_restart_flag","Broad-spectrum restart")]),
        ("Day-seven status",[(1.8,"day7_discharged_alive","Discharged alive"),
             (.8,"day7_inpatient_broad","In hospital with broad coverage")])]
    entries=[e for _,items in groups for e in items]
    forest(a,[e[2] for e in entries],[legacy.vals(c,"ridge_support:"+e[1]) for e in entries],
           [e[0] for e in entries],(-15,15),[-15,-10,-5,0,5,10,15],"Risk difference (percentage points)",fontsize=8.4)
    a.set_ylim(0,11)
    for yy,(title,_) in zip([10,4.95,2.85],groups):
        a.text(-.03,yy,title,transform=a.get_yaxis_transform(),ha="right",va="center",weight="bold",fontsize=8.5)
    a.text(1.055,1.01,"RD (95% CI), pp",transform=a.transAxes,fontsize=8.5,weight="bold")
    pair=[legacy.vals(c,"ridge_support:creatinine_pair",q)[0] for q in ("treated","control")]
    fig.text(.025,.55,f"*Documented rise, not incident AKI. Comparable measurements: {pair[0]:.1f}% vs {pair[1]:.1f}%\n   (de-escalation or stopping vs continuation).",
             fontsize=8.4,color=GRAY,va="top",linespacing=1.2)
    label(fig,.485,"b","Observed inpatient time without broad-spectrum coverage")
    b=fig.add_axes([.36,.36,.59,.085])
    for yy,q,col,mk in [(1,"treated",BLUE,"o"),(0,"control",GRAY,"s")]:
        point(b,legacy.vals(c,"ridge_support:inpatient_hours_no_broad",q,1),yy,col,mk,filled=(mk!="s"))
    b.set(yticks=[1,0],yticklabels=["De-escalation or stopping","Continuation"],ylim=(-.5,1.5),xlim=(0,110),
          xticks=[0,20,40,60,80,100],xlabel="Mean observed inpatient hours")
    clean(b)
    v=legacy.vals(c,"ridge_support:inpatient_hours_no_broad","difference",1)
    fig.text(.36,.280,f"Difference: +{v[0]:.1f} h (95% CI, {v[1]:.1f} to {v[2]:.1f})",fontsize=9,weight="bold")
    label(fig,.235,"c","Coverage gaps and restart after a gap")
    z=fig.add_axes([.36,.092,.59,.105])
    gap=[legacy.vals(c,"ridge_support:gap_24h",q)[0] for q in ("treated","control")]
    r=d["conditional_restart"]["ridge_support"]
    restart=[100*r["weighted_treated_restart_fraction"],100*r["weighted_control_restart_fraction"]]
    yy=[3,2,0.8,-.2]; vv=gap+restart
    labs=["Gap: de-escalation or stopping","Gap: continuation",
          f"Restart: de-escalation/stopping (n={r['treated_gap_n']:,})",
          f"Restart: continuation (n={r['control_gap_n']:,})"]
    for j,(y,vv_i) in enumerate(zip(yy,vv)):
        col=[BLUE,GRAY][j%2]
        z.barh(y,vv_i,color=col,height=.56,edgecolor=col,hatch=None if j%2==0 else "//",linewidth=.5)
        z.text(vv_i+1.5,y,f"{vv_i:.1f}%",va="center",fontsize=8.5)
    z.set(yticks=yy,yticklabels=labs,ylim=(-.65,3.55),xlim=(0,100),xticks=[0,25,50,75,100],
          xlabel="Weighted proportion (%)")
    z.tick_params(axis="y",labelsize=8.1)
    clean(z)
    fig.text(.025,.01,"Gap ≥24 h: all admissions. Restart: admissions with a gap only (descriptive).",
             fontsize=8.4,color=GRAY)
    save(fig,"Fig5_clinical_trajectories")

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    d,m,c,p=legacy.read_inputs()
    # Preserve the prior audit checks; substitute only the drawing functions.
    legacy.original.OUT=OUT
    base.build_fig1=figure1
    base.build_fig2=figure2
    submission.build_fig3=figure3
    legacy.original.main()
    figure4(d,m,p)
    figure5(d,c)
    (OUT/"figure_provenance.json").write_text(json.dumps({
        "source_job":"996X0RVF","prior_figure_job":"B7D6TGMP",
        "verified_sha256":legacy.EXPECTED,"bootstrap_success":1000,
        "render_version":3,"prior_revision_job":"V8Q6M3K7","note":"Presentation only. Earlier exports preserved. No model fitting."
    },indent=2)+"\n")
    print("Five revised figures exported; validated aggregate sources unchanged.")

if __name__=="__main__":
    main()
