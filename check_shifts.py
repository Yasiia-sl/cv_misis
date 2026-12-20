"""Independent audit of translations and class-wise paired comparisons."""
import csv
from pathlib import Path
import numpy as np
from geometry import annotations
from metrics import save
import argparse


def verify(path, folder):
    with (folder/'sensitivity.csv').open() as f:
        rows = list(csv.DictReader(f))
    diffs = {k: [] for k in range(1,5)}
    for (name,c,txt), row in zip(annotations(path),rows,strict=True):
        assert (name,c)==(row['image'],int(row['class_id']))
        pairs = np.fromstring(txt,sep=' ',dtype=int).reshape(-1,2)
        x = np.zeros(409601,dtype=np.int16)
        np.add.at(x,pairs[:,0]-1,1)
        np.add.at(x,pairs.sum(axis=1)-1,-1)
        m = np.cumsum(x[:-1],dtype=np.int16).astype(bool).reshape(1600,256).T
        a = np.count_nonzero(m)
        assert a==int(row['area_px'])
        for axis,key in [(0,'dice_down'),(1,'dice_right')]:
            shifted = np.roll(m,1,axis)
            if axis==0:
                shifted[0,:]=False
            else:
                shifted[:,0]=False
            d = 2*np.count_nonzero(m & shifted)/(a+np.count_nonzero(shifted))
            assert d==float(row[key])
        diffs[c].append(float(row['dice_down'])-float(row['dice_right']))
    results = []
    for c,values in diffs.items():
        v=np.array(values)
        if v.size:
            results.append(dict(class_id=c,n=len(v),right_worse=np.sum(v>0),down_worse=np.sum(v<0),
                                equal=np.sum(v==0),median_down_minus_right=np.median(v)))
    save(folder/'paired.csv',results)
    print('Verified',len(rows),'masks')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('csv',type=Path)
    p.add_argument('--out',type=Path,default=Path('run/real'))
    args=p.parse_args()
    verify(args.csv,args.out)
