"""Демонстрация ответов для всех заданий на исходных кадрах NEU."""
from field_eval import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
    images,masks,split,labels=photos()
    names=split['evaluation']
    X=np.stack([images[n] for n in names])
    query=labels.set_index('task')
    q=pd.read_csv(OUT/'control.csv',float_precision='round_trip')
    init=pd.read_csv(OUT/'answers.csv')
    from source_images import local_images
    data=local_images()
    urls={path[4:-4]:uri for path,uri in data if path[4:-4] in names}
    rows=[];ranges=[];shots={}
    for seed in SEEDS:
        P=predict(load('pair',seed),X)
        before=init.query("stage=='before' and kind=='pair' and seed==@seed").set_index('task')
        for r in q.query("kind=='pair' and stage=='before' and seed==@seed").sort_values('task').itertuples():
            u=query.loc[r.task]
            p=P[names.index(r.name)]
            y,x=np.indices(p.shape)
            a=(abs(x-u.x1)<=2)&(abs(y-u.y1)<=2)
            b=(abs(x-u.x2)<=2)&(abs(y-u.y2)<=2)
            c=reconstruction(np.where(a,p,0),p,method='dilation',footprint=np.ones((3,3)))[b].max()
            mx=min(p[a].max(),p[b].max())
            ranges.append([seed,r.name,r.task,r.truth,float(c),float(mx)])
            arr=[p>=r.t,p>=r.lowered]
            answers=[compare(nd.label(m,np.ones((3,3)))[0],u) for m in arr]
            assert answers==[before.loc[r.task,'pred'],r.pred]
            if seed!=41:continue
            bits=[base64.b64encode(np.packbits(m).tobytes()).decode() for m in arr]
            rows.append(dict(name=r.name,id=r.task,x=[int(u.x1),int(u.x2)],y=[int(u.y1),int(u.y2)],truth=r.truth,prior=answers[0],post=answers[1],t=r.lowered,bits=bits))
            if answers[0]=='missing' and u.distance>=16:
                shots[r.task]=[images[r.name],*arr]
                print(r.task,r.name,round(u.distance,1),r.truth,r.pred,round(r.lowered,5),flush=True)
    pd.DataFrame(ranges,columns='seed name task truth bridge visible'.split()).to_csv(OUT/'levels.csv',index=False)
    (ROOT/'SteelBreak_NEU.html').write_text((ROOT/'src/point_demo.html').read_text().replace('/*PAYLOAD*/',json.dumps([rows,urls],separators=(',',':'))))
    for k in shots:np.savez_compressed(OUT/f'tmp_{k}.npz',arr=np.stack(shots[k]))
if __name__=='__main__':main()
