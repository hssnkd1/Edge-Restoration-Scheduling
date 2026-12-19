"""Recheck stored arrays, all policy aggregates and cross-build results."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
P=Path('results')
R={}
a=np.load(P/'torch_clean_logits.npy')
b=np.fromfile(P/'clean_logits.bin',dtype='<f4').reshape(-1,10)
assert a.shape==b.shape==(10000,10)
R['max_clean_logit_gap']=float(np.abs(a-b).max())
R['clean_label_disagreements']=int(np.sum(a.argmax(1)!=b.argmax(1)))
assert R['clean_label_disagreements']==0 and R['max_clean_logit_gap']<1e-3
d=pd.read_csv(P/'gaussian.csv')
R['clean_correct']=int((a.argmax(1)==d.y).sum())
pcols=['p'+str(j) for j in range(5)]
rcols=['r'+str(j) for j in range(5)]
if (P/'arm_profile.csv').exists():
    e=pd.read_csv(P/'arm_profile.csv')
    R['arm_label_disagreements']=int((d.loc[:len(e)-1,pcols].to_numpy()!=e[pcols].to_numpy()).sum())
    R['arm_predictions']=int(e[pcols].size)
    R['arm_max_residual_gap']=float(np.abs(d.loc[:len(e)-1,rcols].to_numpy()-e[rcols].to_numpy()).max())
    assert R['arm_label_disagreements']==0
    for suffix in ('.csv','.csv.jobs'):
        assert (P/('arm_check'+suffix)).read_bytes()==(P/('native_check'+suffix)).read_bytes()
    R['arm_scheduler_jobs']=len(pd.read_csv(P/'arm_check.csv.jobs'))
for name in ('cal','gaussian','defocus','noisy','external'):
    df=pd.read_csv(P/(name+'.csv'))
    assert np.isfinite(df).all().all() and np.array_equal(df.id,np.arange(len(df)))
    assert (np.diff(df[rcols].to_numpy(),axis=1)<=1e-7).all()
    if name=='cal':continue
    if name!='external': assert (d.y==df.y).all()
    rep=pd.read_csv(P/('replay_'+name+'.csv'))
    blocks=len(df)//250
    assert len(rep)==blocks*200 and rep.groupby(['arrivals','rho','block']).policy.nunique().eq(20).all()
    for t in [rep]:
        assert ((t.success<=t.correct)&(t.success<=t.timely)&(t.timely<=t.served)&(t.correct<=t.served)&(t.served<=250)).all()
    stream=np.loadtxt(P/('external_arrivals.txt' if name=='external' else 'arrivals.txt'))
    assert np.array_equal(np.sort(stream[:,0]),np.arange(len(df)))
    path=P/('wall_'+name+'.csv')
    if not path.exists(): continue
    x=pd.read_csv(path); jobs=pd.read_csv(str(path)+'.jobs')
    assert len(x)==480 and len(jobs)==120000
    assert np.all(np.sort(jobs.id.to_numpy().reshape(-1,250),axis=1)==np.sort(stream[:,0].reshape(-1,250),axis=1)[x.block.to_numpy()])
    timely=(jobs.pred!=-1)&(jobs.latency_us<=jobs.deadline_us)
    y=df.y.to_numpy()[jobs.id]
    assert np.array_equal((timely&(jobs.pred==y)).to_numpy().reshape(-1,250).sum(axis=1),x.success)
    valid=jobs.depth>=0
    j=np.searchsorted([0,2,6,14,30],jobs.depth[valid])
    assert np.array_equal(jobs.pred[valid].to_numpy(),df[pcols].to_numpy()[jobs.id[valid],j])
    R['wall_'+name+'_checked']=int(len(jobs))
if '--images' in sys.argv:
    from scipy.ndimage import gaussian_filter
    raw=np.fromfile('data/gaussian.bin',offset=4,count=64*6147,dtype='u1').reshape(64,6147)
    target=raw[:,3075:].reshape(-1,32,32,3)/255.
    obs=raw[:,3:3075].reshape(-1,32,32,3)/255.
    def H(x): return gaussian_filter(x,sigma=(0,1,1,0),truncate=3.,mode='reflect')
    xx=obs.copy();gaps=[]
    for i in range(31):
        res=obs-H(xx)
        if i in (0,2,6,14,30):
            j=[0,2,6,14,30].index(i)
            for v,lab in [(np.sqrt((res**2).mean(axis=(1,2,3))),'r'),(((xx-target)**2).mean(axis=(1,2,3)),'m')]:
                gaps.append(float(np.max(np.abs(v-d[lab+str(j)].values[:64]))))
        xx=np.clip(xx+1.6*H(res),0,1)
    R['max_scipy_rms_or_mse_gap']=max(gaps)
    assert max(gaps)<1e-6
print(json.dumps(R,indent=2))
