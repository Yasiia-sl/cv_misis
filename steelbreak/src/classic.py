from eval_gap import *
from surface import response
from raw_window import short_score
from skimage.filters import frangi
def evaluate(start,n,thresholds):
    rows=[]
    for i in range(start,start+n):
        ims,gt,l,r,*_=case(i)
        score=[response(a) for a in ims]
        maps={k:np.stack([v[k] for v in score]) for k in score[0]}
        maps['short']=np.stack([short_score(a,3) for a in ims])
        maps['Frangi']=np.stack([np.maximum(*[frangi(im.astype('f'),sigmas=[1,2],beta=.5,gamma=10,black_ridges=v) for v in (True,False)]) for im in ims])
        for method,p in maps.items():
            for t in thresholds[method]:rows.append(results(i,gt,l,r,p,t,method,0))
    return pd.DataFrame(rows)
if __name__=='__main__':
    levels={k:np.arange(1,20)*step for k,step in zip(['mean','sides','along','short','Frangi'],[1,1,.75,.75,.025])}
    dev=evaluate(8208,192,levels)
    dev.to_csv(ROOT/'dev_classic.csv',index=False)
    opts={}
    for k,g in dev.groupby('method'):
        m=g.groupby('t')[['good','false']].sum()
        opts[k]=[max((v.good,-v.false,t) for t,v in m.iterrows())[2]]
    print(opts,flush=True)
    test=evaluate(9600,480,opts)
    test.to_csv(ROOT/'test_classic.csv',index=False)
    print(test.groupby('method').good.sum())
