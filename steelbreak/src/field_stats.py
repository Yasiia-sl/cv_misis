"""Проверка и сравнение наблюдений по целым фотографиям."""
from pathlib import Path
import pandas as pd,numpy as np
root=Path(__file__).resolve().parents[1]
folder=root/'real'
def read(key):return pd.read_csv(folder/(key+'.csv'))
def main():
    s=read('split')
    assert s.name.is_unique and s.groupby('split').size().to_dict()==dict(train=64,validation=20,evaluation=116)
    labs=pd.read_csv(root.parent/'steelpairs/human_labels.csv')
    labs=labs[labs.human!='invalid'].set_index('task')
    names=set(s[s.split=='evaluation'].name)
    assert set(labs.name)==names
    a,p,c=map(read,['answers','photos','calibration'])
    keys=['stage','kind','seed']
    assert len(a)==27*231 and len(p)==27*116 and len(c)==27*19
    assert (a.ok==(a.truth==a.pred).astype(int)).all()
    assert (a.truth==a.task.map(labs.human)).all() and (a.name==a.task.map(labs.name)).all()
    assert not p.duplicated(keys+['name']).any() and not a.duplicated(keys+['task']).any()
    assert set(p.name)==names and p.dice.between(0,1).all()
    assert set(c.t)==set(np.arange(1,20)/20) and not c.duplicated(keys+['t']).any()
    opt=c.sort_values(['dice','t']).groupby(keys).last().t
    for z in [a,p]:
        assert z.groupby(keys).t.nunique().eq(1).all()
        assert z.groupby(keys).t.first().equals(opt)
    a['missing']=(a.pred=='missing').astype(int)
    a['merge']=((a.pred=='join')&(a.truth=='separate')).astype(int)
    a['breaks']=((a.pred=='separate')&(a.truth=='join')).astype(int)
    assert (a[['ok','missing','merge','breaks']].sum(axis=1)==1).all()
    stats=a.groupby(keys)[['ok','missing','breaks','merge']].sum().join(p.groupby(keys).dice.mean()).join(opt)
    stats['accuracy']=stats.ok/231*100
    stats.to_csv(folder/'runs.csv')
    summary=stats.drop(columns='t').groupby(['stage','kind']).mean()
    summary.to_csv(folder/'summary.csv')
    print(stats.round(4).to_string());print(summary.round(4).to_string())
    for z in [a,p]:z['variant']=z.stage+'_'+z.kind
    tab=a.pivot(index=['name','task','seed'],columns='variant',values='ok')
    dice=p.pivot(index=['name','seed'],columns='variant',values='dice')
    pairs=tab.groupby('name').sum()
    n=tab.groupby('name').size()
    idx=np.random.default_rng(42).integers(0,116,(10000,116))
    comp=[]
    for after in ['fine_pair','fine_extreme','fine_base','fine_cldice']:
        for before in ['before_'+after[5:],'fine_base','fine_scratch','fine_cldice']:
            if before==after:continue
            u=tab[after]-tab[before]; g=pairs[after]-pairs[before]
            diff=dice[after]-dice[before]
            dd=diff.groupby('name').mean().reindex(n.index)
            lo,hi=np.quantile(100*g.to_numpy()[idx].sum(1)/n.to_numpy()[idx].sum(1),[.025,.975])
            dl,dh=np.quantile(dd.to_numpy()[idx].mean(1),[.025,.975])
            comp.append([after,before,(u>0).sum(),(u<0).sum(),100*u.mean(),lo,hi,diff.mean(),dl,dh])
    results=pd.DataFrame(comp,columns='after before fixed lost delta_pp low high delta_dice low_dice high_dice'.split())
    results.to_csv(folder/'differences.csv',index=False)
    print(results.round(4).to_string(index=False))
if __name__=='__main__':main()
