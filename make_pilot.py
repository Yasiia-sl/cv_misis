"""Generate a private, offline, blinded pilot from the supplied CSV."""
import argparse, base64, hashlib, io, json
from pathlib import Path
from PIL import Image
import numpy as np
from scipy.ndimage import label, find_objects
from geometry import annotations
from rle import rle_to_mask


def rank(row):
    return hashlib.sha256(('pilot-v1/'+row[0]+'/'+str(row[1])).encode()).digest()


def make(path,output):
    rows = sorted(annotations(path),key=rank)
    seen=set()
    sample=[]
    for c in (2,4,1,3):
        pool=[r for r in rows if r[1]==c and r[0] not in seen][:25]
        if len(pool)!=25:
            raise ValueError('Not enough unique images')
        sample.extend(pool)
        seen.update(r[0] for r in pool)
    items=[]
    for name,c,txt in sorted(sample,key=rank):
        a,n=label(rle_to_mask(txt,(256,1600)),structure=np.ones((3,3)))
        j=int(np.argmax(np.bincount(a.ravel())[1:]))+1
        box=find_objects(a)[j-1]
        m=a[box]==j
        out=io.BytesIO()
        Image.fromarray(np.pad(m,5)).save(out,format='PNG')
        items.append(dict(image=name,class_id=c,component=j,area_px=int(m.sum()),
                          width=m.shape[1],height=m.shape[0],png=base64.b64encode(out.getvalue()).decode()))
    template=Path(__file__).with_name('pilot_template.html').read_text(encoding='utf8')
    data=json.dumps(items).replace('<',r'\u003c')
    output.write_text(template.replace('/*DATA*/[]',data),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('csv',type=Path)
    p.add_argument('--out',type=Path,default=Path('run/pilot.html'))
    args=p.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    make(args.csv,args.out)
