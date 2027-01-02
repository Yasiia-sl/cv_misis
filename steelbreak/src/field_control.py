"""Проверка простого снижения порога и подготовка масок для демонстрации."""
from field_eval import *
def run():
    images,masks,split,labels=photos()
    queries={n:list(q.itertuples()) for n,q in labels.groupby('name')}
    names=split['evaluation']
    X=np.stack([images[n] for n in names])
    orig=pd.read_csv(OUT/'answers.csv')
    rows=[];bits=[]
    for kind in ['extreme','pair']:
        for seed in SEEDS:
            for stage in ['before','fine']:
                net=(load if stage=='before' else restore)(kind,seed)
                prob=predict(net,X)
                z=orig[(orig.stage==stage)&(orig.kind==kind)&(orig.seed==seed)].set_index('task')
                t=z.t.iloc[0]
                bits.append(np.packbits((prob>=t).reshape(len(names),-1),axis=1))
                for n,p in zip(names,prob):
                    for a in queries[n]:
                        small=min(t,float(p[a.y1-2:a.y1+3,a.x1-2:a.x1+3].max()),float(p[a.y2-2:a.y2+3,a.x2-2:a.x2+3].max()))
                        pred=compare(nd.label(p>=small,np.ones((3,3)))[0],a)
                        assert pred!='missing'
                        if z.loc[a.task,'pred']!='missing':assert pred==z.loc[a.task,'pred']
                        rows.append([n,a.task,a.human,stage,kind,seed,t,small,pred,int(pred==a.human)])
                print(kind,seed,stage,flush=True)
    np.savez_compressed(OUT/'binary.npz',names=names,packed=np.array(bits).reshape(2,3,2,116,5000))
    q=pd.DataFrame(rows,columns='name task truth stage kind seed t lowered pred correct'.split())
    q.to_csv(OUT/'control.csv',index=False)
    print(q.groupby(['kind','stage','seed']).correct.sum())
if __name__=='__main__':run()
