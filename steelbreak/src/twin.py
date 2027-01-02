"""One image at inference. Paired supervision near a simulated boundary at training only."""
from surface import scene,ROOT,nd,np,design
import torch,torch.nn as nn,torch.nn.functional as F
import pandas as pd
import sys,time
torch.set_num_threads(3)
torch.use_deterministic_algorithms(True)

def case(i,gap=6):
    ims,ax,ln,_,spot=scene(i,extra_masks=True)
    u=np.indices(ax.shape)[int(ax.shape[1]>ax.shape[0])]
    s=set(u[ax&spot])
    xs=set(u[ax])
    c=min((int(x) for x in xs if x-1 in xs and ((x-1 in s)!=(x in s)) and 28<=x<=165),key=lambda x:(abs(x-96),x))
    l=nd.maximum_filter(ax&(u>=c-10)&(u<c-7),5)
    r=nd.maximum_filter(ax&(u>=c+7)&(u<c+10),5)
    erase=(u>=c-gap//2)&(u<c+gap//2)
    a=ims['cross'];b=np.where(erase,ims['cross_control'],a)
    mid=ax&(u==c)
    path=ax&(u>=c-9)&(u<c+9)
    cut=nd.maximum_filter(mid,11)&(u>=c-1)&(u<=c)
    return np.stack([a,b]),np.stack([ln,ln&~erase]),l,r,path,cut,mid
def inputs(im):
    x=im.astype('f')
    a=x-nd.gaussian_filter(x,(0,1.3,1.3))
    b=x-nd.gaussian_filter(x,(0,4,4))
    return np.stack([a/10,b/15,np.abs(a)/10,np.abs(b)/15],1).clip(-5,5)
def dataset():
    rows=[];rng=np.random.default_rng(413)
    for i in range(6000,6480):
        ims,gt,l,r,path,cut,mid=case(i)
        y,x=np.argwhere(mid)[0]
        y,x=[np.clip(k-rng.integers(16,25),0,d-40) for k,d in zip([y,x],mid.shape)]
        rows.append([a[...,y:y+40,x:x+40] for a in (inputs(ims),gt,path,cut)])
    return [torch.from_numpy(np.stack(x)) for x in zip(*rows)]
def model():
    layers=[]
    for i,d in enumerate([1,1,2,3,2,1]):
        layers.extend([nn.Conv2d(16 if i else 4,16,3,padding=d,dilation=d,bias=False),nn.BatchNorm2d(16),nn.ReLU()])
    return nn.Sequential(*layers,nn.Conv2d(16,1,1)).to(memory_format=torch.channels_last)
def train(mode,seed,ds,steps=500):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=model()
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00012)
    start=time.time()
    for step in range(steps):
        ids=rng.integers(0,480,12)
        x,y,path,cut=[a[ids] for a in ds]
        z=net(x.flatten(0,1).contiguous(memory_format=torch.channels_last)).reshape_as(y)
        y=y.float()
        p=z.sigmoid()
        loss=F.binary_cross_entropy_with_logits(z,y,weight=1+3*y)+1-((2*(p*y).sum((2,3))+1)/((p+y).sum((2,3))+1)).mean()
        if mode=='cldice':
            from cldice import auxiliary
            loss=loss+auxiliary(p,y)
        elif mode!='base':
            # Smallest logit on the continuous axis and largest in the transverse cut.
            a=z[:,0].masked_fill(~path,1e4).flatten(1).amin(1)
            b=z[:,1].masked_fill(~cut,-1e4).flatten(1).amax(1)
            if mode=='pair':
                loss=loss+.15*(F.softplus(2+b-a)+.5*(F.softplus(-a)+F.softplus(b))).mean()
            elif mode=='extreme':
                loss=loss+.225*(F.softplus(-a)+F.softplus(b)).mean()
            else:raise ValueError(mode)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
        if step%100==99:print(mode,seed,step+1,round(time.time()-start,1),float(loss.detach()),flush=True)
    np.savez_compressed(ROOT/f'{mode}{seed}.npz',**{k:v.cpu().numpy() for k,v in net.state_dict().items()})
def load(mode,seed):
    net=model()
    with np.load(ROOT/f'{mode}{seed}.npz') as f:net.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
    return net.eval()
def spans(m,l,r):
    lab,n=nd.label(m,np.ones((3,3)))
    return int(bool((set(lab[l])&set(lab[r]))-{0}))
if __name__=='__main__':
    ds=dataset()
    for seed in map(int,sys.argv[1:]):
        for mode in ('base','pair','extreme'):train(mode,seed,ds)
