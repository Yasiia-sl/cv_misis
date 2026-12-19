"""Controlled round-trip experiment. The legacy function copies the indexing convention only."""
from pathlib import Path
import numpy as np
from rle import mask_to_rle,rle_to_mask
from metrics import save


def legacy(rle,shape):
    v=list(map(int,rle.split()))
    a=np.zeros(np.prod(shape),dtype=np.uint8)
    for start,length in zip(v[::2],v[1::2]):
        a[start:start+length]=1
    return a.reshape(shape,order='F')


def cases():
    for orientation in ['horizontal','vertical']:
        for width in [1,2,4,8,16,32]:
            a=np.zeros((256,1600),dtype=np.uint8)
            h,w=(width,128) if orientation=='horizontal' else (128,width)
            a[64:64+h,512:512+w]=1
            yield orientation,width,a


def compare(x,y):
    common=int(np.count_nonzero(x & y))
    total=int(x.sum()+y.sum())
    return (2*common/total if total else 1, common/(total-common) if total else 1)


def experiment():
    rows=[]
    for orientation,w,a in cases():
        text=mask_to_rle(a)
        for tag,decode in [('original',legacy),('corrected',rle_to_mask)]:
            b=decode(text,a.shape)
            dice,iou=compare(a,b)
            rows.append(dict(orientation=orientation,width=w,length=128,decoder=tag,
                             dice=dice,iou=iou,changed_pixels=int((a!=b).sum())))
    return rows


if __name__=='__main__':
    out=Path(__file__).parent/'results'
    out.mkdir(exist_ok=True)
    save(out/'roundtrip.csv',experiment())
