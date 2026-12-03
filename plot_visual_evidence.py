"""Draw paper figures from saved aggregate scores, paired errors and timings."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT=Path(__file__).resolve().parent
E=ROOT/'evidence/fullres_self_control_v1'
blue,green,red,grey='#336b94','#277d70','#aa513e','#46535e'
plt.rcParams.update({'font.family':'STIXGeneral','font.size':9,'axes.linewidth':.6,'pdf.fonttype':42,
                     'axes.spines.right':False,'axes.spines.top':False})
def export(fig,name):
    (ROOT/"figures").mkdir(exist_ok=True)
    fig.savefig(ROOT/'figures'/f'{name}.pdf',bbox_inches='tight',pad_inches=.04)
    plt.close(fig)

def waterfall():
    with (E/'summary.csv').open() as stream:
        scores={r['method']:r for r in csv.DictReader(stream) if r['cohort']=='later'}
    names=['None','Weak','Medium','Strong']
    parts=[(float(scores['dense'][k.lower()+'_f1'])-float(scores['fixed4'][k.lower()+'_f1']))/4 for k in names]
    total=float(scores['dense']['macro_f1'])-float(scores['fixed4']['macro_f1'])
    assert abs(sum(parts)-total)<1e-10
    fig,ax=plt.subplots(figsize=(3.42,1.95))
    current=0
    for i,d in enumerate(parts+[total]):
        start=0 if i==4 else current
        end=start+d
        ax.bar(i,abs(d),bottom=min(start,end),width=.68,color=blue if i==4 else green if d>0 else red)
        ax.text(i,max(start,end)+.13,f'{d:+.2f}',ha='center',fontsize=8)
        if i<4: ax.plot([i+.34,i+1-.34],[end,end],color=grey,ls=':',lw=.75)
        current=end
    ax.axhline(0,color='.5',lw=.7)
    ax.set(xticks=range(5),xticklabels=names+['Net'],ylabel='Macro-F1 difference (pp)',ylim=(-.13,4.65),yticks=[0,1,2,3,4])
    ax.tick_params(axis='x',length=0);export(fig,'class_waterfall')

def paired_violins():
    with np.load(ROOT/'evidence/mosei_paired_errors.npz') as file:
        names=file.files; values=[file[n] for n in names]
    fig,ax=plt.subplots(figsize=(3.42,2.16))
    # Each density extends from the empirical minimum to maximum.
    v=ax.violinplot(values,positions=np.arange(4),vert=False,widths=.78,points=161,
                    showextrema=False,bw_method=.23)
    for i,(body,y) in enumerate(zip(v['bodies'],values)):
        body.set_facecolor('#abc9d6');body.set_edgecolor(blue);body.set_alpha(.95);body.set_linewidth(.65)
        q1,med,q3=np.quantile(y,[.25,.5,.75])
        ax.plot([q1,q3],[i,i],color=grey,lw=2.4)
        ax.plot(med,i,'o',ms=3.4,color='white',mec=grey,mew=.75)
        ax.text(1.03,i,f'{100*np.mean(y<0):.1f}%',transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=8)
    ax.text(1.03,-.48,'BiRAP-Net wins',transform=ax.get_yaxis_transform(),ha='left',fontsize=8)
    ax.axvline(0,color=grey,lw=.8,ls=':',zorder=0)
    ax.set(yticks=np.arange(4),yticklabels=names,xlabel='Paired absolute-error difference')
    ax.set_ylim(3.55,-.55);ax.xaxis.set_major_locator(MaxNLocator(5));ax.tick_params(axis='y',length=0)
    export(fig,'paired_error_violins')

def timing():
    fig,axes=plt.subplots(1,2,figsize=(6.35,1.42))
    fig.subplots_adjust(wspace=.43,bottom=.43,top=.97)
    for ax,task,panel in zip(axes,['feeding','mosei'],['(a) Feeding','(b) MOSEI']):
        d=json.loads((E/(task+'_cost.json')).read_text())
        for i,(key,color) in enumerate([('dense',blue),('self_read',green)]):
            times=np.array(d[key]['ms_per_batch'])
            assert len(times)==12 and abs(np.median(times)-d[key]['median_ms'])<1e-10
            # Offset by acquisition order so every timed block remains visible.
            ax.plot(times,i+np.linspace(-.22,.22,len(times)),linestyle='none',marker='o',
                    ms=3.6,mfc='white',mec=color,mew=.8)
            median=np.median(times)
            ax.plot([median]*2,[i-.27,i+.27],lw=2,color=color)
        ax.set(yticks=[0,1],yticklabels=['BiRAP-Net','Self'],ylim=(1.4,-.4),xlabel='ms per batch')
        ax.tick_params(axis='y',length=0);ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.text(.5,-.77,panel,transform=ax.transAxes,ha='center',fontweight='bold')
    export(fig,'latency_strips')
if __name__=='__main__':waterfall();paired_violins();timing()
