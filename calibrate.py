"""Fit continuation tables and generate paired request streams from calibration only."""
from pathlib import Path
import numpy as np
import pandas as pd
P=Path('results')
J=5; Q=8; R=4
df=pd.read_csv(P/'cal.csv')
assert len(df)==15000
r=df[[f'r{j}' for j in range(J)]].to_numpy()
ok=df[[f'p{j}' for j in range(J)]].to_numpy()==df['y'].to_numpy()[:,None]
cls=df[[f'c{j}' for j in range(J)]].to_numpy().ravel()
b=df[[f'b{j}' for j in range(J)]].to_numpy()
initial=df.input_us.to_numpy()
B=float(np.median(cls))
cost=[B,np.quantile(initial,.9),np.quantile(cls,.9),*np.quantile(b,.9,axis=0)]
edges=np.quantile(r[:,0],np.arange(1,Q)/Q)
bins=np.searchsorted(edges,r[:,0],side='right')
values=[]; bounds=[]; cells=[]
for j in range(J-1):
    for q in range(Q):
        mask=bins==q
        ratios=r[:,j]/np.maximum(r[:,0],1e-12)
        e=np.quantile(ratios[mask],np.arange(1,R)/R) if j else np.zeros(R-1)
        bounds.extend(e)
        for l in range(R):
            sub=(mask & (np.searchsorted(e,ratios,side='right')==l)) if j else mask
            a=ok[sub].mean(axis=0)
            assert sub.sum()>250
            cells.append([j,q,l,sub.sum(),*a])
            values.extend(a)
pd.DataFrame(cells,columns=['checkpoint','r0bin','ratio_bin','n','acc0','acc2','acc6','acc14','acc30']).to_csv(P/'cells.csv',index=False)
np.savetxt('models/policy.txt',np.array([*cost,*edges,*bounds,*values]),fmt='%.16g')
print('Median inference time, p90 input, inference, probe and blocks (us):',cost)
rng=np.random.default_rng(73291)
ids=rng.permutation(10000).reshape(40,250)
with (P/'arrivals.txt').open('w') as f:
    for i,row in enumerate(ids):
        poisson=np.r_[0.,rng.exponential(size=249)].cumsum()
        burst=np.repeat(np.r_[0.,rng.uniform(3.2,4.8,size=62)].cumsum(),4)[:250]
        rel=rng.choice([4,8],size=250)
        for p,v,w,d in zip(row,poisson,burst,rel):
            print(p,format(v,'.12f'),format(w,'.12f'),d,file=f)
