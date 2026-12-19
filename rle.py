"""One-based starts, column-major order; no PyTorch dependency."""
import numpy as np


def mask_to_rle(img):
    a=np.asarray(img)
    if a.ndim!=2 or not np.isin(a,[0,1]).all():
        raise ValueError('Expected a two-dimensional binary mask (0/1)')
    pixels=np.pad(a.ravel(order='F'),1)
    runs=np.flatnonzero(pixels[1:]!=pixels[:-1])+1
    runs[1::2]-=runs[::2]
    return ' '.join(map(str,runs))


def rle_to_mask(rle,shape):
    h,w=shape
    if h<=0 or w<=0:
        raise ValueError('Invalid shape')
    flat=np.zeros(h*w,dtype=np.uint8)
    if rle is None or str(rle).strip().lower() in ('','-1','nan'):
        return flat.reshape(shape,order='F')
    runs=list(map(int,str(rle).split()))
    if len(runs)%2:
        raise ValueError('Each start must have a length')
    last=0
    for start,length in zip(runs[::2],runs[1::2]):
        first=start-1
        end=first+length
        if first<last or length<1 or end>flat.size:
            raise ValueError('Overlapping, unsorted or out-of-range run')
        flat[first:end]=1
        last=end
    return flat.reshape(shape,order='F').copy()
