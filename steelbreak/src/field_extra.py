"""Сопоставление на снимках с единым правилом настройки и снижения порога."""
from field_eval import *
import bg
def main():
    images,masks,split,labels=photos()
    queries={n:list(q.itertuples()) for n,q in labels.groupby('name')}
    names=split['validation']+split['evaluation']
    X=np.stack([images[n] for n in names]);Y=np.stack([masks[n] for n in names])
    rows=[]
    def evaluate(kind,seed,score,step):
        val=[(dice(score[:20]>=t,Y[:20]).mean(),t) for t in (np.arange(1,20)*step)]
        best,t=max(val)
        for n,p in zip(names[20:],score[20:]):
            lab=nd.label(p>=t,np.ones((3,3)))[0]
            for a in queries[n]:
                pred=compare(lab,a)
                small=min(t,float(p[a.y1-2:a.y1+3,a.x1-2:a.x1+3].max()),float(p[a.y2-2:a.y2+3,a.x2-2:a.x2+3].max()))
                alt=compare(nd.label(p>=small,np.ones((3,3)))[0],a) if pred=='missing' else pred
                rows.append([n,a.task,a.human,kind,seed,t,small,pred,alt,int(alt==a.human)])
        print(kind,seed,t,sum(a[-1] for a in rows[-231:]),flush=True)
    for k in ['base','cldice']:
        for seed in SEEDS:evaluate(k,seed,predict(load(k,seed),X),.05)
    maps=[response(x) for x in X]
    for k in ['mean','sides','along']:evaluate(k,0,np.stack([a[k] for a in maps]),.75 if k=='along' else 1.)
    evaluate('short',0,np.stack([short_score(x,3) for x in X]),.75)
    evaluate('Frangi',0,np.stack([np.maximum(*[frangi(im.astype('f'),sigmas=[1,2],beta=.5,gamma=10,black_ridges=v) for v in (True,False)]) for im in X]),.025)
    net=bg.restore()
    with torch.inference_mode():evaluate('BGCrack',0,np.stack([bg.masks(net,[x])[0] for x in X]),.05)
    pd.DataFrame(rows,columns='name task truth kind seed t lowered initial pred correct'.split()).to_csv(OUT/'extra.csv',index=False)
if __name__=='__main__':main()
