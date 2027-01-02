"""Дополнительная проверка покрытия всей оси модельной трещины без изменения весов.
Выполнение из корня: OPENBLAS_NUM_THREADS=1 python src/trace_axis.py
"""
from surface import ROOT, scene, design, np, nd
from metric import best_component
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

def infer(x,weights):
    # Перенос сохраненных весов в NumPy для проверки в режиме вывода.
    for i,d in enumerate([1,1,2,3,2,1]):
        k=str(i*3)+'.'
        b=str(i*3+1)+'.'
        w=weights[k+'weight'].transpose(2,3,1,0).copy()
        h,u,c=x.shape
        pad=np.pad(x,((d,d),(d,d),(0,0)))
        v=np.lib.stride_tricks.as_strided(pad,(h,u,3,3,c),
           strides=(pad.strides[0],pad.strides[1],d*pad.strides[0],d*pad.strides[1],pad.strides[2]),writeable=False)
        out=v.reshape(h*u,9*c)@w.reshape(9*c,16)
        out-=weights[b+'running_mean']
        out*=weights[b+'weight']/np.sqrt(weights[b+'running_var']+1e-5)
        out+=weights[b+'bias']
        x=np.maximum(out,0).reshape(h,u,16)
    return expit((x@weights['18.weight'][0,:,0,0])+weights['18.bias'][0])
def features(im):
    x=im.astype('f')
    a=x-nd.gaussian_filter(x,1.3)
    b=x-nd.gaussian_filter(x,4)
    return np.stack((a/10,b/15,np.abs(a)/10,np.abs(b)/15),axis=-1).clip(-5,5)
def main():
    variants={}
    for s in [41,42,43]:
        for k in ['base','extreme','pair']:
            with np.load(ROOT/f'{k}{s}.npz') as raw:w=dict(raw)
            variants[k,s]=(w,pd.read_csv(ROOT/f'hold_{k}{s}.csv').set_index('i'))
    rows=[]
    for i in range(12000,12480):
        if design(i)['kind']!='crack':continue
        ims,ax,gt,_,spot=scene(i,extra_masks=True)
        im=ims['cross']
        if im.shape[1]!=192:im,ax,gt,spot=im.T,ax.T,gt.T,spot.T
        x=features(im)
        # Полоса и ось участвуют только в оценке. Маска сети строится независимо.
        band=nd.maximum_filter(ax,5)
        xs=set(np.where(ax)[1]);inside=set(np.where(ax&spot)[1])
        mid=min((z for z in xs if z-1 in xs and ((z-1 in inside)!=(z in inside)) and 28<=z<=165),key=lambda j:(abs(j-96),j))
        u=np.arange(192)
        left=nd.maximum_filter(ax&(u>=mid-10)&(u<mid-7),5)
        right=nd.maximum_filter(ax&(u>=mid+7)&(u<mid+10),5)
        for (k,s),(w,tab) in variants.items():
            ref=tab.loc[i]
            m=infer(x,w)>=ref.t
            lab=nd.label(m,np.ones((3,3)))[0]
            link=int(bool((set(lab[left])&set(lab[right]))-{0}))
            assert link==ref.intact,(s,k,i)
            frac=best_component(m&band,ax)
            rows.append((i,k,s,ref.t,int(ax.sum()),round(ax.sum()*frac),frac,int(frac==1),link))
        if i%80==0:print(i,flush=True)
    data=pd.DataFrame(rows,columns='scene method seed threshold axis_pixels covered fraction full linked'.split())
    data.to_csv(ROOT/'trace_axis.csv',index=False)
    print(data.groupby(['method','seed']).agg({'fraction':'mean','full':'sum','linked':'sum'}))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
