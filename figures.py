"""All plotted marks except schematic elements come from the supplied measurements."""
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from pathlib import Path
import pandas as pd
F=Path('figures'); F.mkdir(exist_ok=True);P=Path('results')
ink='#18334A';teal='#00776E';red='#B74B1A';blue='#345FA4';gray='#526677';grid='#D7DFE4'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.2,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':gray,'xtick.color':gray,'ytick.color':gray,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,'axes.labelsize':9,'xtick.labelsize':8.4,'ytick.labelsize':8.4,'legend.fontsize':8.8,'legend.frameon':False,'axes.axisbelow':True})
def save(fig,n):
    fig.savefig(F/(n+'.pdf'),facecolor='white')
    fig.savefig(F/(n+'.png'),dpi=380,facecolor='white')
    plt.close(fig)
def box(a,x,y,w,h,t,focus=0):
    color=['#EAF1F6','#E3F2ED','#FFF1E6'][focus]
    edge=[ink,teal,red][focus]
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.006,rounding_size=.06',facecolor=color,edgecolor=edge,lw=1))
    a.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=8.6,color=edge,linespacing=1.25,weight='medium')
def arrow(a,x,y,u,v,c=gray):
    a.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=10,color=c,lw=1.1,shrinkA=0,shrinkB=1))
fig,ax=plt.subplots(figsize=(6.45,2.67));fig.subplots_adjust(0,0,1,1);ax.set(xlim=(0,10),ylim=(0,4.1));ax.axis('off')
box(ax,.06,1.42,1.64,.99,'Ready queue\nEDF order')
box(ax,2.09,1.42,1.72,.99,'Dispatch\nReserve time')
box(ax,4.27,1.42,2.36,.99,'Checkpoint decision\nExpected gain vs. cost',1)
box(ax,7.1,1.42,1.55,.99,'Classify\nonce')
box(ax,4.27,3.02,2.36,.86,'Next block of\nLandweber steps',1)
box(ax,4.27,.024,2.36,.81,'Calibrated accuracy\nand timing tables',2)
ax.text(9.42,1.925,'Class\nlabel',va='center',ha='center',fontsize=8.8,weight='bold')
for l,r in [(1.7,2.08),(3.81,4.26),(6.64,7.09),(8.65,9.05)]:arrow(ax,l,1.915,r,1.915)
arrow(ax,4.75,2.41,4.75,3.02,teal);arrow(ax,6.15,3.02,6.15,2.41,teal)
ax.text(4.57,2.72,'Continue',ha='right',va='center',color=teal,fontsize=8)
ax.text(6.33,2.72,'Updated residual',ha='left',va='center',color=teal,fontsize=8)
arrow(ax,5.45,.84,5.45,1.42,red)
arrow(ax,2.95,1.41,2.95,.78,gray)
ax.text(2.95,.41,'Drop if the minimum\nbudget cannot fit',ha='center',va='center',fontsize=8.1,color=gray)
ax.text(.09,3.79,'Single worker',weight='bold',size=10.5,va='top')
ax.text(.09,3.4,'Five decision depths\n0, 2, 6, 14 and 30',va='top',size=8.5,color=gray,linespacing=1.35)
save(fig,'Fig1_runtime')
# Initial information, before the first optional block.
df=pd.read_csv(P/'cells.csv').query('checkpoint==0 and ratio_bin==0')
fig,ax=plt.subplots(figsize=(6.45,2.48));fig.subplots_adjust(.10,.23,.98,.84)
for k,c,m,off in [(2,teal,'o',-.15),(6,blue,'s',0),(14,red,'^',.15)]:
    v=(df[f'acc{k}']-df.acc0)*100
    x=np.arange(1,9)+off
    ax.vlines(x,0,v,colors=c,linewidth=1.4)
    ax.scatter(x,v,color=c,marker=m,s=23,label=f'{k} iterations',zorder=5)
ax.set_xticks(range(1,9));ax.set_yticks([-10,-5,0,5,10,15]);ax.set(ylim=(-12,18),xlim=(.55,8.45),xlabel='Initial residual octile  (low to high)',ylabel='Accuracy change (pp)')
ax.grid(axis='y',color=grid,lw=.55);ax.axhline(0,color=gray,lw=.9)
ax.legend(loc='upper center',bbox_to_anchor=(.5,1.31),ncol=3,handletextpad=.2,columnspacing=1.4)
save(fig,'Fig2_calibration')
df=pd.read_csv(P/'restoration.csv')
fig,aa=plt.subplots(1,2,figsize=(6.45,2.88));fig.subplots_adjust(.088,.205,.98,.738,wspace=.27)
for i,(a,y,t) in enumerate(zip(aa,['accuracy_pct','pooled_psnr_db'],['(a)  Classification accuracy (%)','(b)  Pooled PSNR (dB)'])):
    for name,lab,c,m in [('gaussian','Gaussian',teal,'o'),('defocus','Defocus',blue,'s'),('noisy','Mixed noise',red,'^')]:
        v=df[df['set']==name]
        a.plot(np.arange(5),v[y],marker=m,markersize=4.7,color=c,lw=1.65,label=lab)
    a.set_xticks(np.arange(5),[0,2,6,14,30]);a.set_xlabel('Iterations',labelpad=3)
    a.set_title(t,fontsize=9.2,loc='left',fontweight='bold',pad=7)
    a.set_xlim(-.18,4.18);a.grid(axis='y',color=grid,lw=.65)
    if i==0:a.set(ylim=(38,76),yticks=[40,50,60,70])
    else:a.set(ylim=(15,31),yticks=[16,20,24,28])
fig.legend(*aa[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.025),ncol=3,columnspacing=1.7,handlelength=2)
save(fig,'Fig3_restoration')
df=pd.read_csv(P/'main_ci.csv')
fig,ax=plt.subplots(figsize=(6.45,2.8));fig.subplots_adjust(.102,.20,.98,.84)
for i,(name,lab,c,m) in enumerate([('EDF2','Fixed 2',teal,'o'),('EDF6','Fixed 6',blue,'s'),('Initial','Initial plan',red,'^')]):
    w=df[df.baseline.eq(name)&df.condition.isin(['0.25','0.5','0.75','0.95','1.15'])]
    y=w.delta_pp.to_numpy()
    ax.errorbar(np.arange(5)+(i-1)*.14,y,yerr=[y-w.lo.to_numpy(),w.hi.to_numpy()-y],fmt=m,color=c,ms=5,capsize=3,lw=1.2,label=lab)
ax.set(xlim=(-.45,4.45),ylim=(-2.35,3.05),xlabel='Nominal load',ylabel='Adaptive minus baseline (pp)')
ax.set_xticks(range(5),['0.25','0.50','0.75','0.95','1.15']);ax.set_yticks(range(-2,4))
ax.axhline(0,color=gray,lw=.95);ax.grid(axis='y',color=grid,lw=.6)
ax.legend(loc='upper center',bbox_to_anchor=(.5,1.27),ncol=3,handletextpad=.35,columnspacing=1.5)
save(fig,'Fig4_load')
h=pd.read_csv(P/'host_load.csv'); r=pd.read_csv(P/'main_design.csv').query("arrivals=='burst'").groupby(['rho','policy'],as_index=False).on_time_correct_pct.mean()
fig,aa=plt.subplots(1,2,figsize=(6.45,2.87),sharey=True);fig.subplots_adjust(.186,.20,.98,.74,wspace=.14)
names=['Adaptive','Initial','EDF2','EDF6','Cap6','EDF0']
for i,(a,rho) in enumerate(zip(aa,[.5,.95])):
    x=h[h.rho==rho].set_index('policy').loc[names].on_time_correct_pct.to_numpy()
    y=r[np.isclose(r.rho,rho)].set_index('policy').loc[names].on_time_correct_pct.to_numpy()
    for k in range(len(x)):a.plot([x[k],y[k]],[-k,-k],lw=1.4,color='#8799A8')
    a.scatter(y,-np.arange(len(x)),marker='o',facecolor='white',edgecolors=blue,linewidth=1.5,s=35,label='Trace replay',zorder=5)
    a.scatter(x,-np.arange(len(x)),marker='D',facecolor=teal,edgecolors=teal,s=22,label='Timed execution',zorder=6)
    a.set_xlim((50.8,61.7) if not i else (45,55.9));a.set_ylim(-5.5,.55)
    a.set_yticks(-np.arange(len(x)),['Adaptive','Initial plan','Fixed 2','Fixed 6','Guarded 6','Raw'])
    a.grid(axis='x',lw=.6,color=grid);a.set_xlabel('On-time correct (%)',labelpad=3)
    a.set_title(f'({chr(97+i)})  Load {rho:.2f}',loc='left',fontweight='bold',size=9.4)
fig.legend(*aa[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.56,1.02),ncol=2,handletextpad=.25)
save(fig,'Fig5_live')
