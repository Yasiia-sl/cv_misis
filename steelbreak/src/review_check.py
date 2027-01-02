"""Два независимых контроля по снимкам «Северстали» и построчным данным опыта."""
from surface import ROOT,response,detect
import json,re,io,base64,numpy as np,pandas as pd
from PIL import Image
def frames():
    folder=ROOT.parent/'frames'
    files=pd.read_csv(ROOT.parent/'experiments/results/severstal_pixels.csv').image
    return {code:np.array(Image.open(folder/f'{code}.webp').convert('L')) for code in files}
def check():
    table=pd.read_csv(ROOT.parent/'experiments/results/severstal_pixels.csv').set_index('image')
    shots=frames()
    assert len(shots)==7 and set(table.index)==set(shots)
    for code,img in shots.items():
        scores=response(img)
        with np.load(ROOT.parent/f'experiments/results/masks/{code}.npz') as raw:
            for key,cut in [('mean',15.),('sides',10.),('along',6.5)]:
                m=detect(scores[key],cut)
                assert np.array_equal(m,raw[key]),(code,key,np.sum(m!=raw[key]))
            assert set(raw.files)==set(table.columns)
            for key in raw.files:assert raw[key].sum()==table.loc[code,key]
    print('Побитовое совпадение масок А, Б, В на 7 снимках. Сверена площадь всех 42 масок.')
    p=pd.read_csv(ROOT.parent/'experiments/results/links.csv')
    assert set(p.seed)==set(range(240,720)) and len(p)==480*4*5
    assert not p.duplicated(['seed','gap','method']).any()
    x=p[p.gap==0].pivot(index='seed',columns='method',values='best')
    y=p[p.gap==0].pivot(index='seed',columns='method',values='coverage')
    initial=y.raw.ge(.8);broken=initial & x.raw.lt(.8)
    q=p[p.gap==6].pivot(index='seed',columns='method',values='span')
    r=pd.read_csv(ROOT.parent/'experiments/results/link_summary.csv').set_index('method')
    assert (initial.sum(),broken.sum(),x.raw.ge(.8).sum())==(265,83,182)
    for k in r.index:
        assert r.loc[k,'one']==x[k].ge(.8).sum()
        assert r.loc[k,'recovered83']==(broken & x[k].ge(.8)).sum()
        assert r.loc[k,'new6']==q.loc[q.raw==0,k].sum()
    print('Покрыто до и после, восстановлено, добавлено ложных связей при промежутке 6 пикселей')
    print(x.raw.ge(.8).sum(), x.contrast.ge(.8).sum(),x.loc[broken,'contrast'].ge(.8).sum(),q.loc[q.raw==0,'contrast'].sum())
    out=pd.DataFrame({'before':x.raw,'total':y.raw,'after':x.contrast,'recovered':x.contrast.ge(.8).astype(int)})[broken]
    out.to_csv(ROOT/'results/broken_83.csv')
if __name__=='__main__':check()
