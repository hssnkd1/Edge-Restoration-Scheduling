"""Regenerate descriptive values and paired, block-level percentile intervals."""
from pathlib import Path
import json
import pandas as pd
import numpy as np

P=Path('results')
D=['gaussian','defocus','noisy']
depth=[0,2,6,14,30]
def collect(prefix,names):
    return pd.concat([pd.read_csv(P/f'{prefix}_{n}.csv') for n in names],ignore_index=True)

def summarize(frame,by):
    s=frame.groupby(by).agg(n=('success','size'),served=('served','sum'),timely=('timely','sum'),correct=('correct','sum'),success=('success','sum'),steps=('steps','sum'),busy=('busy_us','sum'),ctrl=('control_us','sum'),mean_p95=('p95_us','mean'))
    n=s.n*250
    out=pd.DataFrame(dict(arrivals_n=n,success_n=s.success,on_time_correct_pct=100*s.success/n,drop_pct=100*(n-s.served)/n,late_pct=100*(s.served-s.timely)/n,served_accuracy_pct=100*s.correct/s.served,mean_k_served=s.steps/s.served,busy_us_per_arrival=s.busy/n,ctrl_us_per_arrival=s.ctrl/n,mean_p95_us=s.mean_p95))
    return out
def intervals(df,tag):
    rng=np.random.default_rng(92391)
    n=len(df.block.unique())
    idx=rng.integers(0,n,(10000,n))
    rows=[]
    for key,group in [('all',df)]+[(str(k),f) for k,f in df.groupby('rho')]+list(df.groupby('dataset'))+list(df.groupby('arrivals')):
        w=group.pivot_table(index='block',columns='policy',values='success',aggfunc='mean')*.4
        for pol in w:
            x=(w.Adaptive-w[pol]).values
            lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5])
            rows.append([key,pol,x.mean(),lo,hi])
    pd.DataFrame(rows,columns=['condition','baseline','delta_pp','lo','hi']).to_csv(P/(tag+'_ci.csv'),index=False)

def tables(d,tag):
    for label,cols in [('total',[]),('load',['rho']),('input',['dataset']),('design',['dataset','rho','arrivals'])]:
        summarize(d,cols+['policy']).to_csv(P/(tag+'_'+label+'.csv'))
    intervals(d,tag)

def restoration():
    out=[];times=[]; flips=[]
    for name in ['cal',*D,'external']:
        df=pd.read_csv(P/f'{name}.csv')
        for s in ('input_us',*[f'b{j}' for j in range(5)],'cnn'):
            v=df[s] if s!='cnn' else df[[f'c{j}' for j in range(5)]].to_numpy().ravel()
            times.append([name,s,*np.percentile(v,[50,90,95,99])])
        for j,k in enumerate(depth):
            mse=df['m'+str(j)].to_numpy()
            right=df['p'+str(j)]==df.y
            out.append([name,k,len(df),right.sum(),right.mean()*100,np.mean(mse),-10*np.log10(np.mean(mse)),np.median(df['r'+str(j)])])
            if j:
                prev=df['p'+str(j-1)]==df.y
                flips.append([name,depth[j-1],k,int((prev&~right).sum()),int((~prev&right).sum()),int((df['r'+str(j)]>df['r'+str(j-1)]+1e-7).sum())])
    pd.DataFrame(out,columns='set k n correct accuracy_pct mse pooled_psnr_db median_r'.split()).to_csv(P/'restoration.csv',index=False)
    pd.DataFrame(flips,columns='set from_k to_k lost gained residual_increases'.split()).to_csv(P/'changes.csv',index=False)
    pd.DataFrame(times,columns='set stage p50 p90 p95 p99'.split()).to_csv(P/'timings.csv',index=False)
if __name__=='__main__':
    restoration()
    tables(collect('replay',D),'main')
    tables(collect('replay',['external']),'shift')
    if all((P/f'wall_{d}.csv').is_file() and len(open(P/f'wall_{d}.csv').readlines())==481 for d in D):
        tables(collect('wall',D),'host')
    else:print('Wall-clock logs incomplete. Host summaries skipped.')
