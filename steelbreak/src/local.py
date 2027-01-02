"""Estimate a threshold from visible candidate scores, without using the answer."""
from interval import *
from skimage.filters import threshold_otsu
from surface import response
from scipy.stats import binomtest
def features():
    rows=[]
    for name,im,a,b,f in dataset():
        for k,r in {**response(im),'short':short_score(im,3)}.items():
            abc=np.sort([r[w].max() for w in (a,b,f)])
            rows.append([name,k,*abc,threshold_otsu(r),np.percentile(r,95),np.std(r)])
    pd.DataFrame(rows,columns='name method weakest middle strongest otsu q95 sd'.split()).to_csv(ROOT/'scales.csv',index=False)
def run():
    data=pd.read_csv(ROOT/'interval_classical.csv',float_precision='round_trip').merge(pd.read_csv(ROOT/'scales.csv',float_precision='round_trip'),on=['name','method'])
    allrows=[]
    for method,g in data.groupby('method'):
        for key in ['one','weakest','middle','strongest','otsu','q95','sd']:
            w=g[key].to_numpy() if key!='one' else np.ones(len(g))
            a=g.forbid.to_numpy()/w;b=g.upper.to_numpy()/w
            def optimum(j):
                candidates=np.unique(b[j])
                scores=((a[j,None]<candidates)&(candidates<=b[j,None])).sum(0)
                return candidates[scores.argmax()]
            t=optimum(np.arange(95))
            hits=sum((a<t)&(t<=b))
            for i,name in enumerate(g.name):
                cut=optimum(np.delete(np.arange(95),i))
                allrows.append([name,method,key,hits,t,cut,int(a[i]<cut<=b[i]),int(a[i]<.5<=b[i])])
    d=pd.DataFrame(allrows,columns='name method scale oracle oracle_t cut ok half'.split())
    print(d.groupby(['method','scale']).agg({'oracle':'max','oracle_t':'max','ok':'sum','half':'sum'}).to_string())
    d.to_csv(ROOT/'local.csv',index=False)
if __name__=='__main__':features();run()
