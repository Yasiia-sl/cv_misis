"""Два порядка проверки заданных участков. Автоматический выбор точек не выполняется."""
import pandas as pd,numpy as np
from pathlib import Path
out=Path(__file__).resolve().parents[1]/'real'
keys=['name','task','truth','seed','kind']
def main():
    q=pd.read_csv(out/'answers.csv')
    g=q[q.kind!='scratch'].pivot(index=keys,columns='stage',values='pred').reset_index()
    assert len(g)==231*12 and not g.isna().any().any()
    g['cascade']=g.before.where(g.before!='missing',g.fine)
    g['reverse']=g.fine.where(g.fine!='missing',g.before)
    g.to_csv(out/'cascade.csv',index=False)
    h=g.melt(id_vars=keys,var_name='order',value_name='pred')
    h['correct']=(h.pred==h.truth).astype(int)
    h['missing']=(h.pred=='missing').astype(int)
    h['merge']=((h.pred=='join')&(h.truth=='separate')).astype(int)
    h['breaks']=((h.pred=='separate')&(h.truth=='join')).astype(int)
    assert h[['correct','missing','merge','breaks']].sum(axis=1).eq(1).all()
    r=h.groupby(['kind','order','seed'])[['correct','missing','merge','breaks']].sum()
    r['pct']=r.correct/231*100
    r.to_csv(out/'cascade_runs.csv')
    sm=r.groupby(['kind','order']).mean()
    sm.to_csv(out/'cascade_summary.csv')
    print(sm.round(2).to_string())
    print(r.loc['pair'].round(2).to_string())
    h['v']=h.kind+'_'+h.order
    t=h.pivot(index=['name','task','seed'],columns='v',values='correct')
    n=t.groupby('name').size()
    idx=np.random.default_rng(42).integers(0,len(n),(10000,len(n)))
    rows=[]
    for v in t:
        u=t.pair_cascade-t[v]
        d=u.groupby('name').sum()
        lo,hi=np.quantile(100*d.to_numpy()[idx].sum(1)/n.to_numpy()[idx].sum(1),[.025,.975])
        rows.append([v,(u>0).sum(),(u<0).sum(),100*u.mean(),lo,hi])
    comp=pd.DataFrame(rows,columns='reference improved lost gain_pp low high'.split())
    comp.to_csv(out/'cascade_diff.csv',index=False)
    print(comp.round(2).to_string(index=False))
if __name__=='__main__':main()
