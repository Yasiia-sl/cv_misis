from analyze import *
def result(group):
    q=pd.concat([pd.read_csv(x) for x in sorted(ROOT.glob(group+'_*.csv'))])
    assert (q.groupby(['method','seed']).size()==480).all()
    assert len(q.i.unique())==480
    g=q.groupby(['method','i'])[['good','intact','false','missing','dice']].mean()
    s=g.groupby(level=0).sum()
    s['dice']/=480
    s['percent']=s.good/4.8
    print(s.round(4))
    s.to_csv(ROOT/f'{group}summary.csv')
    rows=[]
    for k in ['good','false','missing','dice']:
        tmp=g[k].unstack(0)
        for ref in tmp:
            if ref!='extreme':rows.append([k,ref,*ci(tmp.extreme-tmp[ref])])
    x=pd.DataFrame(rows,columns='metric reference difference lo hi'.split())
    print(x.loc[x.metric=='good'])
    x.to_csv(ROOT/f'{group}differences.csv',index=False)
if __name__=='__main__':
    result('test')
    result('hold')
    q=pd.read_csv(ROOT/'transfer.csv')
    assert (q.groupby(['method','seed']).size()==231).all()
    print(q.groupby('method').ok.mean())
    per=q.groupby(['method','name']).ok.agg(['sum','size'])
    print(per.groupby(level=0).sum())
