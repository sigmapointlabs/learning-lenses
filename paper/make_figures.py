"""Render the four manuscript figures from supplied rounded report summaries.
No model inference, bootstrap recomputation or imputed confidence intervals.
Run: python make_figures.py (requires matplotlib, numpy).
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
D=json.loads((ROOT/'data/summary.json').read_text())
OUT=ROOT/'figures'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.titleweight':'medium','axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white','axes.facecolor':'white','figure.facecolor':'white'})
BLUE='#23608e'; ORANGE='#a75c20'; GRAY='#555f6b'; LIGHT='#e4e8ed'; DARK='#23303d'; ALT='#828c97'

def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.09,metadata={'Creator':'learning-lenses circulation summary plots','CreationDate':None,'ModDate':None})
    plt.close(fig)

def panel(ax,t):
    ax.set_title(t,loc='left',pad=8)
    ax.grid(axis='y',color=LIGHT,lw=.65)
    ax.set_axisbelow(True)

def ticklabel(x):
    return str(x) if x<1000 else str(x//1000)+'k'

def steps_axis(ax,steps):
    ax.set_xticks(range(len(steps)),[ticklabel(s) for s in steps]); ax.set_xlim(-.22,len(steps)-.78)
    ax.tick_params(axis='x',length=3)

def error(ax,y,triplet,color,marker='o',ms=5):
    m,l,h=triplet
    ax.errorbar(m,y,xerr=[[m-l],[h-m]],fmt=marker,ms=ms,color=color,elinewidth=1.25,capsize=3,zorder=3)

# 1. Same matched task, three levels of resolution.
s=D['s4_olmo_natural_4k_16k']
fig,ax=plt.subplots(figsize=(6.8,2.65)); fig.subplots_adjust(left=.27,right=.96,top=.77,bottom=.23)
fig.text(.02,.94,'First choice correct on 12 of 96 questions at each checkpoint',weight='medium',size=12,color=DARK)
fig.text(.02,.84,'OLMo 2–1B · natural-language matched task · 4k to 16k updates',size=9,color=GRAY)
ys=[2,1,0]
ax.axvline(0,color=GRAY,lw=.9,zorder=0)
error(ax,2,s['raw_saved'],DARK,marker='D',ms=5)
error(ax,1,[s['admissibility_saved'],*s['admissibility_ci95']],BLUE,marker='s',ms=6)
error(ax,0,s['discrimination_saved'],ORANGE)
ax.set_yticks(ys,['Total cost','Validity','Discrimination'])
ax.set_ylim(-.55,2.55); ax.set_xlim(-.39,1.48); ax.grid(axis='x',color=LIGHT,lw=.6); ax.set_axisbelow(True)
ax.set_xlabel('Bits saved per answer (positive = lower loss)')
for y,m,txt,col in [(2,.850,'+0.850',DARK),(1,.843,'+0.843',BLUE),(0,.008,'+0.008',ORANGE)]:
    ax.annotate(txt,(m,y),xytext=(0,10),textcoords='offset points',ha='center',color=col,fontsize=9,weight='medium')
ax.spines['left'].set_visible(False); ax.tick_params(axis='y',length=0)
save(fig,'s4_diagnostic')

# 2. Ordinary loss and the absolute targeted costs. The same late checkpoint
# axis keeps the opposing factual changes easy to see; the early ordinary curve
# is retained in the data. Matched controls are shown, not just their difference.
p=D['pythia_original']; x=np.arange(len(p['steps']))
fig,axs=plt.subplots(2,1,figsize=(6.8,4.8),sharex=True,gridspec_kw={'height_ratios':[1,1.35]}); fig.subplots_adjust(left=.12,right=.98,top=.91,bottom=.15,hspace=.45)
for ax in axs:
    ax.axvspan(3.94,5.06,color='#dbe7f0',alpha=.65,zorder=0)
    steps_axis(ax,p['steps']); ax.tick_params(axis='x',length=3)
ax=axs[0]; panel(ax,'A   Ordinary held-out language loss'); ax.plot(x,p['ordinary'],'o-',color=GRAY,lw=1.7,ms=4); ax.set_ylabel('Bits / native token'); ax.set_ylim(3.5,16.7)
ax=axs[1]; panel(ax,'B   Predicting supplied versus withheld associations');
for key,col,lab in [('ret',BLUE,'Retention'),('gen',ORANGE,'Generalization')]:
    ax.plot(x[2:],p[key+'_factual'][2:],'o-',color=col,lw=1.8,ms=4,label=lab)
    ax.plot(x[2:],p[key+'_control'][2:],'o--',color=col,alpha=.48,lw=1.05,ms=2.8)
ax.set_ylim(1.2,5.65); ax.set_ylabel('Bits / target token')
ax.set_xlabel('Sampled checkpoints (training steps, equal display spacing)')
handles=[Line2D([0],[0],color=BLUE,lw=1.8,label='Retention'),Line2D([0],[0],color=ORANGE,lw=1.8,label='Generalization'),Line2D([0],[0],color=GRAY,lw=1.7,label='Informative'),Line2D([0],[0],color=GRAY,lw=1.1,ls='--',label='Control')]
ax.legend(handles=handles,loc='upper left',frameon=False,ncol=2,fontsize=8,columnspacing=1.1,handlelength=2.2)
ax.annotate('Recall worsens',xy=(5,2.679),xytext=(5.48,3.43),arrowprops=dict(arrowstyle='-',color=BLUE,lw=.8),fontsize=8,color=BLUE)
ax.annotate('Generalization improves',xy=(5,2.285),xytext=(3.8,1.51),arrowprops=dict(arrowstyle='-',color=ORANGE,lw=.8),fontsize=8,color=ORANGE)
save(fig,'pythia_trajectory')

# 3. Responses to class and member interventions, with the same y scale.
o=D['olmo_early']; fig,axs=plt.subplots(1,2,figsize=(6.8,2.95),sharey=True); fig.subplots_adjust(left=.12,right=.98,top=.83,bottom=.22,wspace=.15)
for ax,series,title,shade in [(axs[0],p,'A   Pythia-1B',(5,6)),(axs[1],o,'B   OLMo 2–1B',(2,4))]:
    panel(ax,title); xx=np.arange(len(series['steps'])); ax.axvspan(shade[0],shade[1],color='#dbe7f0',alpha=.65,zorder=0)
    for k,col,label in [('class',BLUE,'Class reversal'),('member',ORANGE,'Member reversal')]:
        vals=series[k] if k in series else (np.array(series[k+'_old'])+np.array(series[k+'_new']))/2
        ax.plot(xx,vals,'o-',ms=3.7,lw=1.6,color=col,label=label)
    steps_axis(ax,series['steps']); ax.tick_params(axis='x',labelrotation=45); ax.set_ylim(-.07,1.82)
axs[0].set_ylabel('Reversal response (bits)')
handles,labels=axs[0].get_legend_handles_labels(); fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1.01),frameon=False,ncol=2,fontsize=9)
fig.text(.5,.015,'Sampled steps (equal display spacing; not equal exposure)',ha='center',size=8,color=GRAY)
save(fig,'cross_family')

# 4. Format effect, paired fresh panel.
fig,ax=plt.subplots(figsize=(6.8,3.0)); fig.subplots_adjust(left=.34,right=.97,top=.88,bottom=.20); ax.axvline(0,color=GRAY,lw=.8); ax.grid(axis='x',color=LIGHT,lw=.65)
rows=D['format']; positions=[3.1,2.3,.9,.1]; labels=['Retention vs. generalization\noriginal','alternate','Class vs. member\noriginal','alternate']
for i,r in enumerate(rows):
    for j,(k,col,mark) in enumerate([('original',BLUE,'o'),('alternate',ORANGE,'s')]):
        y=positions[2*i+j]; error(ax,y,r[k],col,mark); m,l,h=r[k]; ax.annotate(f'{m:+.3f}',(h,y),xytext=(6,0),textcoords='offset points',va='center',fontsize=9,color=col)
ax.set_yticks(positions,labels); ax.set_xlim(-.52,1.68); ax.set_ylim(-.45,3.7); ax.set_xlabel('Difference in adjacent gain changes (bits; simultaneous 95% bands)'); ax.tick_params(axis='y',length=0); ax.spines['left'].set_visible(False)
ax.set_title('Same predictive problems, different presentation',loc='left',pad=9)
save(fig,'format_sensitivity')
