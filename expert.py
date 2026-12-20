"""Audit the pilot and calculate per-component translations in the original frame."""
import argparse
import base64
import csv
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label, find_objects
from geometry import annotations
from make_pilot import rank
from rle import rle_to_mask
from metrics import save

SHAPES = ('Вытянутая', 'Компактная', 'Неправильная', 'Разветвлённая')


def require(test, reason):
    if not test:
        raise ValueError(reason)


def shifts(m):
    a = np.count_nonzero(m)
    require(a > 0, 'Empty region')
    values = []
    for axis in (0, 1):
        other = np.roll(m, 1, axis)
        if axis == 0:
            other[0, :] = False
        else:
            other[:, 0] = False
        values.append(2*np.count_nonzero(m & other)/(a+np.count_nonzero(other)))
    return values


def read_labels(directory):
    with (directory/'labels.csv').open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    state = json.loads((directory/'session.json').read_text(encoding='utf-8-sig'))
    ids = ['/'.join([r['image'],r['class_id'],r['component']]) for r in rows]
    require(ids == state['ids'], 'Session order or identifiers differ')
    require([r['expert_shape'] for r in rows] == state['answers'], 'Session responses differ')
    require(all(r['expert_shape'] in SHAPES for r in rows), 'Incomplete or unknown answer')
    require(len({r['image'] for r in rows}) == len(rows) == 100, 'Expected 100 distinct frames')
    require(Counter(r['class_id'] for r in rows) == dict.fromkeys('1234',25),'Unexpected strata')
    return rows


def analyse(path, directory, html=None):
    rows = read_labels(directory)
    source = sorted(annotations(path),key=rank)
    seen=set()
    selected=[]
    for c in (2,4,1,3):
        part=[r for r in source if r[1]==c and r[0] not in seen][:25]
        seen.update(r[0] for r in part)
        selected.extend(part)
    if html:
        items=json.JSONDecoder().raw_decode(html.read_text(encoding='utf8').split('const data=',1)[1])[0]
        require(len(items)==100,'Wrong pilot size')
    for idx,(r,(name,c,txt)) in enumerate(zip(rows,sorted(selected,key=rank),strict=True)):
        require((name,c)==(r['image'],int(r['class_id'])),'Selection differs')
        a,n=label(rle_to_mask(txt,(256,1600)),structure=np.ones((3,3)))
        j=int(np.argmax(np.bincount(a.ravel())[1:]))+1
        m=a==j
        area=int(m.sum())
        require((j,area)==(int(r['component']),int(r['area_px'])),name)
        crop=m[find_objects(a)[j-1]]
        if html:
            d=items[idx]
            require((name,c,j,area)==(d['image'],d['class_id'],d['component'],d['area_px']),name)
            with Image.open(io.BytesIO(base64.b64decode(d['png']))) as im:
                require(np.array_equal(np.asarray(im,dtype=bool),np.pad(crop,5)),name)
        down,right=shifts(m)
        pd,pr=shifts(np.pad(crop,1))
        require(np.isclose(pd,np.count_nonzero(crop[1:] & crop[:-1])/area),name)
        require(np.isclose(pr,np.count_nonzero(crop[:,1:] & crop[:,:-1])/area),name)
        r.update(down=down,right=right,gap=abs(down-right),pad_gap=abs(pd-pr),
                 right_worse=int(right<down),touches_exit=int(m[-1].any() or m[:,-1].any()))
    return rows


def summarize(rows):
    results=[]
    for c in ('all','1','2','3','4'):
        for shape in (*SHAPES,'Остальные'):
            subset=[r for r in rows if (c=='all' or r['class_id']==c) and
                    (r['expert_shape']==shape if shape!='Остальные' else r['expert_shape']!=SHAPES[0])]
            if not subset:
                continue
            line=dict(class_id=c,shape=shape,n=len(subset),right_worse=sum(r['right_worse'] for r in subset))
            for key in ('area_px','down','right','gap','pad_gap'):
                v=[float(r[key]) for r in subset]
                line[key+'_median']=np.median(v)
                if key=='gap':
                    line['q25'],line['q75']=np.quantile(v,[.25,.75])
            results.append(line)
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('csv',type=Path)
    p.add_argument('--pilot',type=Path)
    p.add_argument('--out',type=Path,default=Path('run/expert'))
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    records=analyse(args.csv,Path('annotations'),args.pilot)
    save(args.out/'regions.csv',records)
    save(args.out/'summary.csv',summarize(records))
    print(len(records),'regions checked. Touching bottom or right:',sum(r['touches_exit'] for r in records))
