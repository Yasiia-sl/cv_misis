from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
a=pd.read_csv(ROOT/'trace_axis.csv')
assert len(a)==240*9 and not a.duplicated(['scene','method','seed']).any()
assert set(a.scene)==set(range(12000,12480,2))
assert np.allclose(a.covered/a.axis_pixels,a.fraction)
assert ((a.axis_pixels==a.covered)==a.full).all()
assert a.full.le(a.linked).all()
for (k,s),q in a.groupby(['method','seed']):
    check=pd.read_csv(ROOT/f'hold_{k}{s}.csv').set_index('i').loc[q.scene]
    assert np.array_equal(check.intact,q.linked)
    assert np.allclose(check.t,q.threshold)
m=a.groupby(['scene','method'])[['fraction','full','linked']].mean()
j=np.random.default_rng(42).integers(0,240,(10000,240))
for v in ['fraction','full','linked']:
    r=m[v].unstack()
    d=(r.extreme-r.base).values*100
    print(v,r.mean().round(5).to_dict(),d.mean(),np.quantile(d[j].mean(1),[.025,.975]))
