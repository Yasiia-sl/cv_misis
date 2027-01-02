"""Сверка записанных в демонстрации масок со всеми ответами первого запуска."""
from pathlib import Path
import pandas as pd,numpy as np,base64,json,re
from scipy import ndimage
root=Path(__file__).resolve().parents[1]
html=(root/'SteelBreak_NEU.html').read_text()
rows,images=json.JSONDecoder().raw_decode(html.split('const [rows,photos]=',1)[1])[0]
assert len(images)==116 and len(rows)==231 and len({r['id'] for r in rows})==231
q=pd.read_csv(root/'real/control.csv').query("stage=='before' and kind=='pair' and seed==41").set_index('task')
for r in rows:
    a=q.loc[r['id']]
    assert r['name']==a['name'] and a.truth==r['truth'] and a.pred==r['post']
    for k,b in zip(['prior','post'],r['bits']):
        m=np.unpackbits(np.frombuffer(base64.b64decode(b),dtype=np.uint8)).reshape(200,200)
        lab=ndimage.label(m,np.ones((3,3)))[0]
        l,h=[set(lab[y-2:y+3,x-2:x+3].ravel())-{0} for x,y in zip(r['x'],r['y'])]
        assert r[k]==('missing' if not (l and h) else 'join' if l&h else 'separate')
print('231/231')
