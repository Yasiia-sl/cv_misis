from pathlib import Path
import pandas as pd,numpy as np,re
root=Path(__file__).resolve().parents[1]
def read(pattern):return pd.concat([pd.read_csv(x) for x in sorted(root.glob(pattern))])
test,hold,dev=map(read,['test_*.csv','hold_*.csv','dev_*.csv'])
for data,start,n in [(test,9600,480),(hold,12000,480),(dev,8208,192)]:
    assert set(data.i)==set(range(start,start+n))
    assert not (data.false*data.missing).any()
    assert (data.good==data.intact*(1-data.false-data.missing)).all()
    assert not data.duplicated(['method','seed','i','t']).any()
assert set(test.method)=={'mean','along','sides','short','Frangi','bg','forest','base','extreme','pair','cldice'}
for method in ['base','extreme','pair','cldice']:
    assert len(hold[hold.method==method])==1440
for (k,s),q in dev.groupby(['method','seed']):
    scores=q.groupby('t')[['good','false']].sum()
    assert len(scores)==19
    opt=max((v.good,-v.false,t) for t,v in scores.iterrows())[2]
    for data in [test,hold]:
        z=data[(data.method==k)&(data.seed==s)]
        if len(z):assert len(z)==480 and np.allclose(z.t,opt)
q=pd.read_csv(root/'transfer.csv')
assert q.groupby(['method','seed']).size().eq(231).all()
assert q.name.nunique()==116
g=q.groupby(['name','method']).ok.sum().unstack()
n=q[q.method=='base'].groupby('name').size()
ids=np.random.default_rng(42).integers(0,len(n),(10000,len(n)))
for k in ['extreme','pair']:
    diff=g[k]-g.base
    print(k,'NEU vs base',diff.sum()/n.sum(),np.quantile(diff.to_numpy()[ids].sum(1)/n.to_numpy()[ids].sum(1),[.025,.975]))
s=(root.parent/'article.tex').read_text()
assert list(dict.fromkeys(re.findall(r'\\cite\{([^}]+)',s)))==re.findall(r'\\bibitem\{([^}]+)',s)
assert all((root.parent/f).is_file() for f in re.findall(r'\\includegraphics\[[^]]+\]\{([^}]+)',s))
print('OK')
