"""Analyse the Severstal train.csv without loading images. Pixel coordinates only."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.ndimage import label,find_objects
from rle import rle_to_mask
from metrics import save


def annotations(path):
    seen=set()
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        for i,row in enumerate(csv.DictReader(f),2):
            if 'ImageId_ClassId' in row:
                name,c=row['ImageId_ClassId'].rsplit('_',1)
            else:
                name,c=row['ImageId'],row['ClassId']
            c=int(c)
            if not name or c not in (1,2,3,4) or (name,c) in seen:
                raise ValueError(f'Row {i}: invalid or duplicate image and class')
            seen.add((name,c))
            value=row['EncodedPixels'].strip()
            if value.lower() not in ('','nan','-1'):
                yield name,c,value


def properties(mask):
    y,x=np.nonzero(mask)
    n=len(x)
    w,h=int(np.ptp(x)+1),int(np.ptp(y)+1)
    angle=None
    if n>1:
        cov=np.cov([x,y],bias=True)
        a,b=cov[0]
        d=cov[1,1]
        if not np.isclose(np.hypot(a-d,2*b),0):
            angle=float(np.degrees(np.arctan2(2*b,a-d))/2%180)
    return dict(area_px=n,width_px=w,height_px=h,fill=n/(w*h),axis_deg=angle)


def run(path,out,shape=(256,1600)):
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    stats={c:[] for c in range(1,5)}
    names=set()
    with (out/'components.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames='image class_id component area_px width_px height_px fill axis_deg'.split())
        writer.writeheader()
        for name,c,rle in annotations(path):
            mask=rle_to_mask(rle,shape)
            indexed,n=label(mask,structure=np.ones((3,3),dtype=int))
            names.add(name)
            stats[c].append((int(mask.sum()),n))
            for j,box in enumerate(find_objects(indexed),1):
                writer.writerow(dict(image=name,class_id=c,component=j,**properties(indexed[box]==j)))
    if not names:
        raise ValueError('No positive masks in CSV')
    rows=[]
    for c,v in stats.items():
        areas=[row[0] for row in v]
        q=np.percentile(areas,[25,50,75]) if areas else (None,None,None)
        rows.append(dict(class_id=c,positive_frames=len(v),components=sum(row[1] for row in v),
                         total_area_px=sum(areas),q25_px=q[0],median_px=q[1],q75_px=q[2]))
    save(out/'geometry.csv',rows)
    print('Unique annotated frames:',len(names))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('csv',type=Path)
    p.add_argument('--out',type=Path,default=Path('run'))
    args=p.parse_args()
    run(args.csv,args.out)
