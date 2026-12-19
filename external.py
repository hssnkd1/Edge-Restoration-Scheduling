"""Frozen-policy generalization check with an anisotropic, mismatched PSF."""
import numpy as np
from scipy.ndimage import gaussian_filter
from train import dataset,D
x=np.load(D/'cifar10.1_v6_data.npy')
y=np.load(D/'cifar10.1_v6_labels.npy')
assert x.shape==(2000,32,32,3) and y.shape==(2000,)
rng=np.random.default_rng(8127)
vertical=rng.integers(0,2,len(x))
noise=rng.integers(0,3,len(x))
obs=np.empty_like(x)
for v in [0,1]:
    idx=np.flatnonzero(vertical==v)
    sig=(.55,1.45) if v==0 else (1.45,.55)
    z=gaussian_filter(x[idx].astype('f')/255,(0,*sig,0),mode='reflect')
    z+=rng.standard_normal(z.shape,dtype=np.float32)*np.array([0.,.02,.06])[noise[idx],None,None,None]
    obs[idx]=np.rint(255*z.clip(0,1)).astype('u1')
dataset('external',x,y,obs,vertical,noise)
r=rng.permutation(2000)
arr=np.loadtxt('results/arrivals.txt')[:2000]
arr[:,0]=r
np.savetxt('results/external_arrivals.txt',arr,fmt=['%d','%.12f','%.12f','%d'])
