from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def ci(d):
    return [d.mean(),*np.quantile(np.random.default_rng(42).choice(d.to_numpy(),(10000,len(d))).mean(axis=1),[.025,.975])]
def diag():
    files=sorted(ROOT.glob('interval_*.csv'))
    if not files:return
    q=pd.concat([pd.read_csv(x,float_precision='round_trip') for x in files])
    records=[]
    for k,g in q.groupby('method'):
        assert len(g)==95
        a=g.forbid.to_numpy()
        b=g.upper.to_numpy()
        assert (g.possible==(b>a)).all()
        def counts(j):
            return ((a[j,None]<b[None,j])&(b[j,None]>=b[None,j])).sum(0)
        t=b[np.argmax(counts(np.arange(95)))]
        loo=[]
        for i in range(len(b)):
            j=np.delete(np.arange(len(b)),i)
            t1=b[j][np.argmax(counts(j))]
            loo.append(int(a[i]<t1<=b[i]))
        p=int((a<b).sum());h=int(((a<t)&(b>=t)).sum())
        records.append([k,p,h,sum(loo),95-p,p-h,t])
    out=pd.DataFrame(records,columns='model possible best_global leave_one_out impossible conflict threshold'.split())
    out.to_csv(ROOT/'bounds.csv',index=False)
    print(out.to_string(index=False))
def primary():
    files=sorted(ROOT.glob('test_*.csv'))
    d=pd.concat([pd.read_csv(x) for x in files])
    g=d.groupby(['method','seed'])
    assert (g.size()==480).all()
    m=g[['good','intact','false','missing']].sum().join(g[['t','dice']].mean())
    print(m.to_string())
    m.to_csv(ROOT/'results.csv')
    h=d.groupby(['method','i']).mean(numeric_only=True).reset_index()
    res=[]
    for key in ['good','intact','false','missing','dice']:
        t=h.pivot(index='i',columns='method',values=key)
        if 'pair' not in t:continue
        for k in t:
            if k!='pair':res.append([key,k,*ci(t.pair-t[k])])
    out=pd.DataFrame(res,columns='measure reference change low high'.split())
    print(out[out.measure=='good'].to_string(index=False))
    out.to_csv(ROOT/'deltas.csv',index=False)
if __name__=='__main__':diag();primary()
