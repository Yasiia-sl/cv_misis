"""One-index decoding error vs one-pixel translations. No images or weights needed."""
import argparse
from pathlib import Path
import numpy as np
from geometry import annotations
from metrics import save
from rle import rle_to_mask, mask_to_rle
from rle_study import legacy


def score(text, shape=(256,1600)):
    m = rle_to_mask(text, shape)
    shifted = legacy(text, shape)
    flat = m.ravel(order="F")
    area = int(np.count_nonzero(flat))
    if not area:
        raise ValueError("A positive mask is required")
    # Adjacent encoded intervals form a single maximal run.
    v = np.fromstring(text, sep=" ", dtype=np.int64)
    k = 1 + int(np.count_nonzero(v[2::2] > v[:-2:2] + v[1:-1:2]))
    b = int(flat[-1])
    overlap = np.count_nonzero(m & shifted)
    retained = np.count_nonzero(shifted)
    if overlap != area-k or retained != area-b:
        raise ArithmeticError("Intersection or area mismatch")
    # Translations use zero padding and clipping, with no column wrapping.
    down = 2*np.count_nonzero(m[1:] & m[:-1])/(2*area-np.count_nonzero(m[-1]))
    right = 2*np.count_nonzero(m[:,1:] & m[:,:-1])/(2*area-np.count_nonzero(m[:,-1]))
    return dict(area_px=area, runs=k, last=b, bottom_px=np.count_nonzero(m[-1]),
                wrapped_px=np.count_nonzero(m[-1,:-1]), sensitivity=k/area,
                formula=2*(area-k)/(2*area-b), dice_index=2*overlap/(area+retained),
                dice_down=down, dice_right=right)


def full_test():
    for i in range(1,65536):
        m = ((i >> np.arange(16)) & 1).astype(np.uint8).reshape(4,4)
        score(mask_to_rle(m), m.shape)
    print("65535 nonempty 4x4 masks OK")


def run(path, out):
    out.mkdir(exist_ok=True, parents=True)
    rows = [dict(image=f,class_id=c,**score(t)) for f,c,t in annotations(path)]
    save(out/'sensitivity.csv',rows)
    summary = []
    for c in [1,2,3,4,0]:
        group = [r for r in rows if not c or r['class_id']==c]
        if not group:
            continue
        d = dict(class_id=c or "all", masks=len(group), frames=len({r['image'] for r in group}),
                 clipped=sum(r['last'] for r in group), wrapping=sum(r['wrapped_px']>0 for r in group),
                 below_095=sum(r['dice_index']<.95 for r in group),
                 mismatch=sum(r['formula']!=r['dice_index'] for r in group))
        for key in ['area_px','dice_index','dice_down','dice_right']:
            a = [r[key] for r in group]
            for label,x in zip(['q25','median','q75','mean'],[*np.quantile(a,[.25,.5,.75]),np.mean(a)]):
                d[key+'_'+label]=float(x)
        summary.append(d)
    save(out/'summary.csv',summary)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('csv',type=Path)
    p.add_argument('--out',type=Path,default=Path('run/real'))
    p.add_argument('--exhaustive',action='store_true')
    args=p.parse_args()
    if args.exhaustive:
        full_test()
    run(args.csv,args.out)
