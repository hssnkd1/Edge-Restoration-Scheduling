"""Train the reference network or prepare calibrated and evaluation input streams."""
import io, sys, json, os
from pathlib import Path
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
from scipy.ndimage import gaussian_filter
import torch
from torch import nn

D = Path('data')
R = Path('results')
M = Path('models')
for p in (R,M,D): p.mkdir(exist_ok=True)
SEED=27491
torch.set_num_threads(int(os.getenv('TRAIN_THREADS','4')))
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.use_deterministic_algorithms(True)

def load(split):
    raw = pq.read_table(D/(split+'.parquet'))
    X = np.stack([np.asarray(Image.open(io.BytesIO(r.as_py()['bytes'])).convert('RGB')) for r in raw['img']])
    return X,raw['label'].to_numpy().astype('int64')

def net():
    modules=[]
    for ni,no in ((3,16),(16,32),(32,64)):
        modules += [nn.Conv2d(ni,no,3,padding=1,bias=False),nn.BatchNorm2d(no),nn.ReLU(),nn.MaxPool2d(2)]
    return nn.Sequential(*modules,nn.Flatten(),nn.Linear(1024,10)).to(memory_format=torch.channels_last)

def tensor(x):
    return torch.from_numpy(x).permute(0,3,1,2).float()/127.5-1

def train(X,y):
    model=net()
    x=tensor(X); t=torch.tensor(y)
    n=len(x); batch=256
    optim=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=20,eta_min=.0001)
    log=[]
    for ep in range(20):
        model.train()
        total=0
        for idx in torch.randperm(n).split(batch):
            z=x[idx]
            if torch.rand(())<.5: z=z.flip(3)
            a,b=torch.randint(0,7,(2,))
            z=nn.functional.pad(z,(3,3,3,3),mode='reflect')[:,:,a:a+32,b:b+32].contiguous(memory_format=torch.channels_last)
            optim.zero_grad(set_to_none=True)
            out=model(z)
            loss=nn.functional.cross_entropy(out,t[idx])
            loss.backward(); optim.step()
            total+=(out.argmax(1)==t[idx]).sum().item()
        scheduler.step()
        log.append((ep+1,total/n))
        print('epoch/augmented training accuracy', log[-1],flush=True)
    torch.save(model.state_dict(),M/'cnn.pt')
    np.savetxt(R/'training.csv',log,delimiter=',',header='epoch,augmented_accuracy',comments='',fmt=['%d','%.7f'])
    return model.eval()

@torch.no_grad()
def export(model):
    # Convolution layout is kernel-height, kernel-width, input, output (NHWC).
    with (M/'cnn.bin').open('wb') as f:
        for i in (0,4,8):
            m=nn.utils.fusion.fuse_conv_bn_eval(model[i],model[i+1])
            m.weight.permute(2,3,1,0).contiguous().numpy().astype('<f4').tofile(f)
            m.bias.numpy().astype('<f4').tofile(f)
        model[-1].weight.reshape(10,64,4,4).permute(0,2,3,1).contiguous().numpy().astype('<f4').tofile(f)
        model[-1].bias.numpy().astype('<f4').tofile(f)

def degraded(X,seed):
    """Independent synthetic Gaussian PSFs and read noise. No test-set fitting."""
    rng=np.random.default_rng(seed)
    sigmas=np.array([0.,.55,.85,1.15,1.5])
    noise=np.array([0.,.015,.05,.10])
    a=rng.integers(0,len(sigmas),len(X)); b=rng.integers(0,len(noise),len(X))
    out=np.empty_like(X)
    for i,s in enumerate(sigmas):
        ids=np.flatnonzero(a==i)
        z=X[ids].astype('f')/255
        if s: z=gaussian_filter(z,(0,s,s,0),mode='reflect')
        z+=rng.standard_normal(z.shape,dtype=np.float32)*noise[b[ids],None,None,None]
        out[ids]=np.rint(z.clip(0,1)*255).astype('u1')
    return out,a,b

def dataset(name,X,y,obs,level,noise):
    assert len(X)==len(obs)==len(y) and X.shape[1:]==(32,32,3)
    with (D/(name+'.bin')).open('wb') as f:
        np.asarray([len(y)],'<i4').tofile(f)
        for z,a,c,l,e in zip(obs,X,y,level,noise):
            f.write(bytes((int(c),int(l),int(e)))+z.tobytes()+a.tobytes())

if __name__=='__main__':
    X,y=load('train')
    ids=np.random.default_rng(SEED).permutation(len(X))
    a,b=ids[:45000],ids[45000:]
    np.save(R/'calibration_indices.npy',b)
    if '--train' in sys.argv: model=train(X[a],y[a])
    else:
        model=net()
        model.load_state_dict(torch.load(M/'cnn.pt',map_location='cpu',weights_only=True))
        model.eval()
    export(model)
    Xc=np.tile(X[b],(3,1,1,1))
    dataset('cal',Xc,np.tile(y[b],3),*degraded(Xc,3456))
    X,y=load('test')
    with torch.inference_mode():
        logits=torch.cat([model(tensor(x)) for x in np.array_split(X,50)]).numpy()
        np.save(R/'torch_clean_logits.npy',logits)
        print("clean test accuracy",np.mean(logits.argmax(1)==y))
    labels=np.load(D/'labels.npy')
    assert np.array_equal(np.tile(y,5),labels)
    level=np.random.default_rng(872).permutation(np.tile(np.arange(5),2000))
    for n in ('gaussian','defocus'):
        obs=np.load(D/(n+'_blur.npy'),mmap_mode='r')
        dataset(n,X,y,obs[np.arange(10000)+level*10000],level+1,np.zeros(len(y)))
    dataset('noisy',X,y,*degraded(X,874))
