"""Точный максимум по постоянным порогам и разбор ошибок выбора порога."""
import numpy as np,pandas as pd
from pathlib import Path
out=Path(__file__).resolve().parents[1]/'real'
def read(key):return pd.read_csv(out/f'{key}.csv',float_precision='round_trip')
def main():
    c=read('control').query("stage=='before'").copy()
    a=read('answers').query("stage=='before'")
    c=c.merge(a[['name','task','seed','kind','pred']].rename(columns={'pred':'initial'}),on=['name','task','seed','kind'],validate='one_to_one')
    z=pd.concat([c,read('extra')],ignore_index=True)
    assert (z.correct==(z.pred==z.truth)).all()
    assert z.groupby(['kind','seed']).size().eq(231).all()
    q=read('levels')
    rows=[]
    for seed,d in q.groupby('seed'):
        g=c[(c.seed==seed)&(c.kind=='pair')].set_index('task').loc[d.task]
        br=d.bridge.to_numpy()[:,None];vis=d.visible.to_numpy()[:,None]
        assert (br<=vis).all()
        def pred(t):return np.where(t>vis,'missing',np.where(t<=br,'join','separate'))
        targets=d.truth.to_numpy()[:,None]
        assert np.array_equal(pred(.05).ravel(),g.initial.to_numpy())
        assert np.array_equal(pred(np.minimum(vis,.05)).ravel(),g.pred.to_numpy())
        trial=np.unique(np.r_[d.bridge,d.visible])[None,:]
        scores=(pred(trial)==targets).sum(0)
        rows.append([seed,scores.max(),trial[0,scores.argmax()],g.correct.sum()])
    orc=pd.DataFrame(rows,columns=['seed','upper_fixed','best_t','adaptive'])
    print(orc.to_string(index=False))
    orc.to_csv(out/'fixed_ceiling.csv',index=False)
    z['first']=z.initial==z.truth
    z['added']=z.initial=='missing'
    z['merge']=(z.truth=='separate')&(z.pred=='join')
    z['split']=(z.truth=='join')&(z.pred=='separate')
    assert (z['merge']*1+z['split']*1+z.correct==1).all()
    assert (z.loc[~z.added,'initial']==z.loc[~z.added,'pred']).all()
    s=z.groupby(['kind','seed'])[['first','added','correct','merge','split']].sum()
    print(s.to_string())
    s.to_csv(out/'levels_summary.csv')
    k=z.groupby(['kind','name','task']).correct.mean().unstack(0)
    k['prior']=z[z.kind=='pair'].groupby(['name','task'])['first'].mean()
    n=k.groupby('name').size()
    idx=np.random.default_rng(42).integers(0,len(n),(10000,len(n)))
    rows=[]
    for v in k:
        diff=k.pair-k[v]
        u=diff.groupby('name').sum().to_numpy()
        lo,hi=np.quantile(100*u[idx].sum(1)/n.to_numpy()[idx].sum(1),[.025,.975])
        rows.append([v,100*k[v].mean(),100*diff.mean(),lo,hi])
    comp=pd.DataFrame(rows,columns='ref accuracy advantage_pp lo hi'.split())
    print(comp.round(2).to_string(index=False));comp.to_csv(out/'levels_diff.csv',index=False)
if __name__=='__main__':main()
