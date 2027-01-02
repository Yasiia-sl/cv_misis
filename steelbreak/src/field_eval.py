"""Одинаковая калибровка и проверка, включая контроль без дообучения."""
from field import *
from time import sleep
def predict(net,imgs):
    with torch.inference_mode():
        return np.concatenate([net(torch.from_numpy(inputs(imgs[i:i+8]))).sigmoid().numpy()[:,0] for i in range(0,len(imgs),8)])
def dice(mask,truth):
    return 2*(mask&truth).sum((1,2))/(mask.sum((1,2))+truth.sum((1,2)))
def compare(mask,t):
    left=mask[t.y1-2:t.y1+3,t.x1-2:t.x1+3]
    right=mask[t.y2-2:t.y2+3,t.x2-2:t.x2+3]
    if not (left.any() and right.any()):return 'missing'
    return 'join' if set(left.ravel()).intersection(right.ravel())-{0} else 'separate'
def run(stage,kind,seed):
    if stage=='fine':
        for _ in range(360):
            if (OUT/f'loss_{kind}{seed}.csv').exists():break
            sleep(1)
        net=restore(kind,seed)
    else:net=load(kind,seed)
    score=predict(net,X)
    val=[(dice(score[:20]>=t,Y[:20]).mean(),t) for t in (np.arange(1,20)/20)]
    best,t=max(val)
    rows=[];pics=[]
    common=[stage,kind,seed,t]
    pred=score[20:]>=t
    for n,m,d in zip(split['evaluation'],pred,dice(pred,Y[20:])):
        pics.append([*common,n,d])
        lab=nd.label(m,np.ones((3,3)))[0]
        for a in queries[n]:
            ans=compare(lab,a)
            rows.append([*common,n,a.task,a.human,ans,int(ans==a.human)])
    print(stage,kind,seed,t,sum(a[-1] for a in rows),round(np.mean([a[-1] for a in pics]),4),flush=True)
    return rows,pics,[[stage,kind,seed,cut,ds] for ds,cut in val]
if __name__=='__main__':
    images,masks,split,labels=photos()
    queries={n:list(q.itertuples()) for n,q in labels.groupby('name')}
    names=split['validation']+split['evaluation']
    X=np.stack([images[n] for n in names]);Y=np.stack([masks[n] for n in names])
    tasks=[];pics=[];vals=[]
    for stage in ['before','fine']:
        for seed in SEEDS:
            for kind in MODES:
                if stage=='before' and kind=='scratch':continue
                a,b,c=run(stage,kind,seed)
                tasks.extend(a);pics.extend(b);vals.extend(c)
                for data,key,cols in [(tasks,'answers','t name task truth pred ok'),(pics,'photos','t name dice'),(vals,'calibration','t dice')]:
                    pd.DataFrame(data,columns=('stage kind seed '+cols).split()).to_csv(OUT/f'{key}.csv',index=False)
