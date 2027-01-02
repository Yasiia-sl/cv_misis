"""Refinement of the neighbourhood of V using local multiscale contrast."""
from surface import *
from experiment import spans
from link import join,closing,options
from windows import shorter
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
def pair(i,gap=6):
    ims,ax,ln,_,spot=scene(i,extra_masks=True)
    u=np.indices(ax.shape)[int(ax.shape[1]>ax.shape[0])]
    s=set(u[ax&spot])
    choices=[int(x) for x in np.unique(u[ax]) if x-1 in u[ax] and ((x-1 in s)!=(x in s)) and 28<=x<=165]
    c=min(choices,key=lambda x:(abs(x-96),x))
    l=nd.maximum_filter(ax&(u>=c-10)&(u<c-7),5)
    r=nd.maximum_filter(ax&(u>=c+7)&(u<c+10),5)
    for g in [0,gap]:
        erase=(u>=c-g//2)&(u<c+g//2)
        yield g,np.where(erase,ims['cross_control'],ims['cross']),ln&~erase,l,r
def features(im):
    score=response(im)
    v=shorter(im,3)
    roi=nd.maximum_filter(v,9)
    a=nd.gaussian_filter(im.astype('f'),.7)
    f=[score[k][roi] for k in ['along','sides','mean']]
    f.append(v[roi])
    y,x=np.where(roi)
    p=np.pad(a,6,mode='reflect')
    for radius in (2,4,6):
        g=[]
        for dy,dx in [(0,radius),(radius,0),(round(.707*radius),round(.707*radius)),(round(.707*radius),-round(.707*radius))]:
            b=p[y+6+dy,x+6+dx]-a[roi]
            d=p[y+6-dy,x+6-dx]-a[roi]
            g.append(np.maximum(np.minimum(b,d),np.minimum(-b,-d)))
        f.extend([np.max(g,axis=0),np.min(g,axis=0)])
    for sigma in (1,2,4):
        b=nd.gaussian_filter(a,sigma)
        f.extend([abs(b[roi]-a[roi]),np.hypot(*np.gradient(b))[roi]])
    return np.stack(f,axis=1),roi,v,score
def train():
    rng=np.random.default_rng(42)
    X,Y=[],[]
    for i in range(2400,2880):
        gap,img,gt,_,_=list(pair(i))[i//24%2]
        x,roi,_,_=features(img)
        y=gt[roi]
        if len(y):
            idx=rng.choice(len(y),min(len(y),500),replace=False)
            X.append(x[idx]);Y.append(y[idx])
    return RandomForestClassifier(n_estimators=48,max_depth=12,min_samples_leaf=5,random_state=42,n_jobs=2).fit(np.vstack(X),np.concatenate(Y))
def predict(net,img):
    x,roi,v,s=features(img)
    prob=np.zeros_like(img,dtype=float)
    if len(x):prob[roi]=net.predict_proba(x)[:,1]
    return prob,roi,v,s
def run(net,start,n,thresholds):
    rows=[]
    for i in range(start,start+n):
        for gap,img,gt,l,r in pair(i):
            prob,roi,v,s=predict(net,img)
            for t in thresholds:
                m=prob>=t
                rows.append([i,gap,t,spans(m,l,r),int(m[l].any() and m[r].any()),2*(gt&m).sum()/(gt.sum()+m.sum())])
    d=pd.DataFrame(rows,columns='seed gap method link seen dice'.split())
    d.to_csv(ROOT/f'short{start}.csv',index=False)
    t=d.pivot(index='seed',columns=['method','gap'],values=['link','seen'])
    res={}
    for k,g in d.groupby('method'):
        a=t['link',k,0];b=t['link',k,6];c=t['seen',k,6]
        res[k]=(int((a*(c-b)).sum()),-int(b.sum()),k)
        print(k,res[k],int(a.sum()),int((1-c).sum()),round(g.dice.mean(),3),flush=True)
    return max(res.values())[2]
if __name__=='__main__':
    net=train();net.n_jobs=1
    import joblib
    joblib.dump(net,ROOT/'forest.joblib',compress=3)
    best=run(net,0,240,[.025,.05,.075,.1,.15,.2,.25,.3,.4,.5])
    print('chosen',best,flush=True)
    run(net,3000,480,[best])
