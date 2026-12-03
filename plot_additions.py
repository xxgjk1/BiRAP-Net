"""Draw three vector figures from the adjacent evidence directory."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
OUT = ROOT / "figures"
plt.rcParams.update({"font.family":"STIXGeneral","font.size":10,"pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.6})
blue, ochre, green = "#2d6590", "#af5828", "#277769"
def rows(f):
    with (EVIDENCE / f).open() as stream:
        return list(csv.DictReader(stream))
def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / (name+".pdf"),bbox_inches="tight",pad_inches=0.06)
    plt.close(fig)
def pooled_example():
    original=np.array([[.7,.2,.1],[.1,.5,.4]])
    shifted=np.array([[.4,.2,.4],[.1,.5,.4]])
    values=np.array([0.,1.,2.])
    matrices=[original,original[::-1],shifted]
    titles=["(a) Original reads","(b) Swap receivers","(c) Shift source weight"]
    fig,axs=plt.subplots(1,3,figsize=(7.05,2.30))
    fig.subplots_adjust(wspace=.46,left=.08,right=.99,bottom=.32,top=.90)
    for ax,w,title in zip(axs,matrices,titles):
        wbar=w.mean(axis=0)
        grid=np.vstack([w,np.full(3,np.nan),wbar])
        ax.imshow(grid,vmin=0,vmax=.8,cmap="Blues",aspect="auto")
        for y in [0,1,3]:
            for x in range(3):
                z=grid[y,x]
                ax.text(x,y,f"{z:.2f}",ha="center",va="center",color="white" if z>.47 else "#152d44")
        ax.set(xticks=[0,1,2],xticklabels=["$u_1$","$u_2$","$u_3$"],yticks=[0,1,3],yticklabels=["$q_1$","$q_2$","Mean"])
        ax.xaxis.tick_top()
        ax.tick_params(length=0,pad=3)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.text(.5,-.15,f"Pooled message = {wbar @ values:.2f}",ha="center",transform=ax.transAxes)
        ax.text(.5,-.38,title,ha="center",transform=ax.transAxes,fontweight="bold")
        assert np.allclose(w.sum(axis=1),1)
    save(fig,"pooling_identity")
def recording_contrasts():
    comparisons=rows("fullres_self_control_v1/paired.csv")
    adapted=rows("feeding_acaf_baseline_20261203_v1/paired.csv")
    cohorts=["test","2022_6_27","2022_6_28","2022_6_29","later"]
    fig,axes=plt.subplots(1,3,sharey=True,figsize=(7.15,2.52))
    fig.subplots_adjust(wspace=.13,bottom=.32,left=.13,right=.985,top=.99)
    for ax,key,title,color in zip(axes,["fixed4","self_read","acaf"],["(a) BiRAP-Net − Bins","(b) BiRAP-Net − Self","(c) BiRAP-Net − ACAF-Net"],[blue,green,ochre]):
        for i,c in enumerate(cohorts):
            if key=="acaf":
                r,=[r for r in adapted if r["cohort"]==c and r["metric"]=="macro_f1"]
                lo,v,hi=[float(r[k]) for k in ["low95","delta","high95"]]
            else:
                r,=[r for r in comparisons if r["cohort"]==c and r["metric"]=="macro_f1" and r["lhs"]=="dense" and r["rhs"]==key]
                lo,v,hi=[float(r[k]) for k in ["lo","delta","hi"]]
            ax.plot([lo,hi],[i,i],lw=1.5,color=color)
            ax.plot(v,i,marker="D" if i==4 else "o",ms=5,color=color)
        ax.axvline(0,color="0.52",ls=":",lw=.9,zorder=0)
        ax.axhline(3.5,color=".83",lw=.6)
        ax.set(xlim=(-5,10),xticks=[-4,0,4,8],yticks=range(5),ylim=(4.55,-.55))
        ax.set_yticklabels(["Historical","June 27","June 28","June 29","Later pooled"])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.text(.5,-.34,title,transform=ax.transAxes,ha="center",fontweight="bold")
    save(fig,"date_contrasts")
def sentiment_profiles():
    fig,axs=plt.subplots(1,3,sharey=True,figsize=(7.15,2.58))
    fig.subplots_adjust(wspace=.13,bottom=.34,left=.09,right=.99,top=.96)
    data=rows("mosei_prediction_quartiles.csv")
    for ax,method,color,letter in zip(axs,["Cross","MMML","FUSE-Net"],[blue,green,ochre],"abc"):
        rr=[r for r in data if r["method"]==method]
        x,q1,med,q3=([float(r[k]) for r in rr] for k in ["true_median","q25","median","q75"])
        ax.plot([-3,3],[-3,3],ls="--",lw=.9,color="0.57")
        ax.fill_between(x,q1,q3,color=color,alpha=.18)
        ax.plot(x,med,marker="o",markersize=3.8,color=color)
        ax.set(xlim=(-3.15,3.15),ylim=(-3.15,3.15),xticks=[-3,0,3],yticks=[-3,0,3],xlabel="Reference score")
        display = "BiRAP-Net" if method == "Cross" else method
        ax.text(.5,-.46,f"({letter}) {display}",transform=ax.transAxes,ha="center",fontweight="bold")
    axs[0].set_ylabel("Predicted score")
    save(fig,"sentiment_profiles")
if __name__=="__main__":
    pooled_example();recording_contrasts();sentiment_profiles()
