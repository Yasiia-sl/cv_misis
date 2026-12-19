"""Evaluate aligned grayscale PNG masks, one file per frame."""
import csv, sys
from pathlib import Path
import numpy as np
from PIL import Image


def scores(gt,pred):
    if gt.shape != pred.shape:
        raise ValueError('Mask size mismatch')
    tp=int((gt & pred).sum())
    fp=int((~gt & pred).sum())
    fn=int((gt & ~pred).sum())
    if not tp+fp+fn:
        return tp,fp,fn,None,None
    return tp,fp,fn,tp/(tp+fp+fn),2*tp/(2*tp+fp+fn)


def mask(path):
    with Image.open(path) as im:
        if im.mode not in ('L','1'):
            raise ValueError(f'Expected binary grayscale PNG: {path}')
        x=np.asarray(im)
        if not (np.isin(x,[0,1]).all() or np.isin(x,[0,255]).all()):
            raise ValueError(f'Binarize before evaluation: {path}')
        return x>0


def main(gt,pred):
    files={p.name for p in gt.glob('*.png')}
    if not files or files!={p.name for p in pred.glob('*.png')}:
        raise ValueError('PNG file names must match and be nonempty')
    w=csv.writer(sys.stdout)
    w.writerow(['image','tp','fp','fn','iou','dice'])
    values=[]
    for f in sorted(files):
        row=scores(mask(gt/f),mask(pred/f))
        w.writerow([f,*row])
        if row[-1] is not None:
            values.append(row[-2:])
    if values:
        print('Macro IoU, Dice:',np.mean(values,axis=0),file=sys.stderr)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
