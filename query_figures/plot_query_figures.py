"""Rebuild Figs. 12, 18 and 21 from saved summaries. Optional argument: export folder."""
import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

src = Path(__file__).resolve().parent
evidence=src.parent/'evidence'
source=evidence/'global_guided_pool_v1'
controls=evidence/'fullres_self_control_v1'
out = Path(sys.argv[1]) if len(sys.argv)>1 else src/'figures'
out.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update({
    'font.family':'serif','font.serif':['Liberation Serif','Times New Roman','DejaVu Serif'],
    'font.size':8.2,'pdf.fonttype':42,'axes.linewidth':0.55,'xtick.major.size':2,
    'ytick.major.size':0, 'axes.spines.top':False, 'axes.spines.right':False,
    'axes.spines.left':False,'axes.edgecolor':'#45525D'})
blue, green, orange, purple = '#22659a','#087e70','#b24c2c','#705298'
cohorts = ['test','2022_6_27','2022_6_28','2022_6_29','later']
labels = ['Historical','June 27','June 28','June 29','Later pooled']

def rows(filename):
    with (src/filename).open() as f:
        return list(csv.DictReader(f))

data = {(r['cohort'],r['metric']):r for r in rows(source/'paired.csv')
        if r['lhs']=='dense' and r['rhs']=='guided_pool'}

def save(fig, name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.025)
    plt.close(fig)

def panel(ax, label, y):
    ax.text(.5,y,label,ha='center',va='top',transform=ax.transAxes,fontsize=8.4)

def date_plot():
    pairs={(r['cohort'],r['rhs']):r for r in rows('prior_pairs.csv')}
    for c in cohorts:
        pairs[c,'Single query']=data[c,'macro_f1']
    fig,axes=plt.subplots(1,4,figsize=(6.84,1.70),sharey=True)
    fig.subplots_adjust(left=.106,right=.995,bottom=.26,top=.98,wspace=.15)
    for i,(ax,name,color) in enumerate(zip(axes,['Bins','Self','Single query','ACAF-Net'],
                                           [blue,green,purple,orange])):
        ax.set_xlim(-5,9.6)
        ax.set_ylim(4.5,-.5)
        ax.set_yticks(range(5),labels)
        ax.set_xticks([-4,0,4,8])
        ax.axvline(0,color='#526778',lw=.68,ls=':')
        ax.axhline(3.5,color='#9aa7b2',lw=.55)
        for j,c in enumerate(cohorts):
            r=pairs[c,name]
            lo,est,hi=[float(r[k]) for k in ['lo','delta','hi']]
            assert -5<lo<=est<=hi<9.6
            ax.hlines(j,lo,hi,color=color,lw=1.1)
            ax.plot(est,j,marker='D' if j==4 else 'o',ms=4.1,mew=.4,mec='white',color=color)
        panel(ax,f'({chr(97+i)}) vs. {name}',-.245)
    save(fig,'date_contrasts')

def query_plot():
    fig,axs=plt.subplots(1,3,figsize=(7.12,2.15),gridspec_kw={'width_ratios':[1.44,1.13,1.03]})
    fig.subplots_adjust(left=.105,right=.988,bottom=.25,top=.84,wspace=.265)
    a,b,c=axs
    for ax in [a,b]:
        ax.set_ylim(4.5,-.5)
        ax.set_yticks(range(5))
        ax.axhline(3.5,color='#778494',lw=.56)
    a.set_yticklabels(labels)
    a.tick_params(labeltop=True,top=False,bottom=False,labelbottom=False)
    a.set_xticks(range(4),['None','Weak','Med.','Strong'])
    a.set_xlim(-.5,3.5)
    a.spines['bottom'].set_visible(False)
    for i,k in enumerate(cohorts):
        for j,met in enumerate(['none','weak','medium','strong']):
            diff=float(data[k,met+'_f1']['delta'])
            tint=mpl.colors.to_rgb(green if diff>0 else orange)
            a.add_patch(plt.Rectangle((j-.485,i-.475),.97,.95,color=tint,alpha=.045+.49*np.sqrt(abs(diff)/7),lw=0))
            a.text(j,i,f'{diff:+.2f}'.replace('-','−'),ha='center',va='center',fontsize=8.2)
    b.set_yticklabels([])
    b.axvline(0,color='k',lw=.5)
    b.set_xticks([-400,-200,0,200,400],['400','200','0','200','400'])
    b.set_xlim(-565,565)
    for i,k in enumerate(cohorts):
        rec=data[k,'macro_f1']
        for sign,field,color in [(-1,'harmed',orange),(1,'rescued',green)]:
            count=int(rec[field])
            b.barh(i,sign*count,height=.48,color=color)
            b.text(sign*(count+16),i,str(count),ha='left' if sign>0 else 'right',va='center',fontsize=7.6)
    for x,t in [(.25,'New errors'),(.75,'Corrections')]:
        b.text(x,1.04,t,ha='center',transform=b.transAxes,fontsize=8.1)
    errors={(r['method'],r['seed']):float(r['mae']) for r in rows(source/'mosei/per_seed.csv')}
    for seed,col,mk in zip(['25','42','3407'],[blue,green,purple],['o','s','^']):
        vals=[errors[k,seed] for k in ['fixed4','guided_pool','dense']]
        c.plot(range(3),vals,lw=1.25,color=col,marker=mk,ms=4,mec='white',mew=.45,label=seed)
    c.set_ylim(.616,.649)
    c.set_xlim(-.15,2.18)
    c.set_yticks([.62,.63,.64])
    c.grid(axis='y',color='#d0d6da',lw=.4)
    c.set_xticks(range(3),['Bins','Single','BiRAP-Net'],fontsize=7.4)
    c.legend(loc='lower center',bbox_to_anchor=(.51,1.0),ncol=3,frameon=False,borderaxespad=0,
             handlelength=.8,columnspacing=.5,handletextpad=.23,fontsize=7.6)
    for ax,title in zip(axs,['(a) Class F1 change (pp)','(b) Feeding decisions','(c) MOSEI test MAE']):
        panel(ax,title,-.215)
    save(fig,'query_outcomes')

def timing_plot():
    fig,axs=plt.subplots(1,2,figsize=(6.6,1.55))
    fig.subplots_adjust(left=.147,right=.985,bottom=.31,top=.97,wspace=.49)
    for ax,task,title in zip(axs,['feeding','mosei'],['(a) Feeding (ms per batch)','(b) MOSEI (ms per batch)']):
        ax.axhline(1.5,color='#abb7c2',lw=.6)
        ax.set_yticks(range(4),['BiRAP-Net','Self','BiRAP-Net','Single query'])
        ax.set_ylim(3.5,-.5)
        for i,(session,control,color) in enumerate([('self','self_read',green),('query','guided_pool',purple)]):
            stats=json.loads(((controls if session=='self' else source)/f'{task}_cost.json').read_text())
            for j,(model,col) in enumerate([('dense',blue),(control,color)]):
                y=2*i+j
                samples=stats[model]['ms_per_batch']
                assert len(samples)==12
                ax.scatter(samples,y+np.linspace(-.275,.275,12),s=9.2,color=col,alpha=.77,lw=0)
                ax.vlines(np.median(samples),y-.36,y+.36,color='black',lw=1.15)
        ax.grid(axis='x',color='#d0d6da',lw=.45)
        ax.set_axisbelow(True)
        ax.set_xticks([.610,.615,.620,.625,.630,.635] if task=='feeding' else [1.2,1.3,1.4,1.5,1.6])
        panel(ax,title,-.28)
    save(fig,'latency_strips')

if __name__=='__main__':
    date_plot()
    query_plot()
    timing_plot()
