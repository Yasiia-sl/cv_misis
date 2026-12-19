"""Score matched frame/class masks. Input: GT and prediction directories with 1..4 subfolders."""
import argparse
from pathlib import Path
from statistics import mean
from evaluate import mask,scores
from metrics import save


def compare(gt,pred,out):
    groups=[{p.name for p in (root/str(c)).glob('*.png')} for root in (gt,pred) for c in range(1,5)]
    if not groups[0] or any(s!=groups[0] for s in groups):
        raise ValueError('Need matching PNG files for all frames and classes, including empty masks')
    rows=[]
    for name in sorted(groups[0]):
        for c in range(1,5):
            rel=Path(str(c))/name
            tp,fp,fn,iou,dice=scores(mask(gt/rel),mask(pred/rel))
            rows.append(dict(frame=name,label=c,tp=tp,fp=fp,fn=fn,empty_pair=int(dice is None),
                             dice_all=1 if dice is None else dice,dice_nonempty=dice,iou_nonempty=iou))
    summary=[]
    for label in [1,2,3,4,'all']:
        part=[r for r in rows if label=='all' or r['label']==label]
        active=[r for r in part if not r['empty_pair']]
        positive=[r for r in part if r['tp']+r['fn']>0]
        summary.append(dict(label=label,pairs=len(part),empty=len(part)-len(active),positive=len(positive),
            false_alarms=len(active)-len(positive),dice_all=mean(r['dice_all'] for r in part),
            dice_nonempty=mean(r['dice_nonempty'] for r in active) if active else None,
            dice_truth_positive=mean(r['dice_all'] for r in positive) if positive else None))
    out.mkdir(exist_ok=True,parents=True)
    save(out/'pairs.csv',rows)
    save(out/'summary.csv',summary)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('gt',type=Path)
    p.add_argument('pred',type=Path)
    p.add_argument('--out',type=Path,default=Path('run'))
    a=p.parse_args()
    compare(a.gt,a.pred,a.out)
