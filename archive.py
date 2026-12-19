"""Read saved Jupyter outputs as JSON, without executing notebook cells."""
import argparse
import json
from pathlib import Path
import re
from metrics import save


def outputs(path):
    for i,cell in enumerate(json.loads(path.read_text(encoding="utf-8"))["cells"]):
        yield i, "".join("".join(o.get("text",[])) for o in cell.get("outputs",[]))


def conditional_dice(mean):
    if not .75 <= mean <= 1:
        raise ValueError("Incompatible with three correct empty pairs")
    return 4*mean-3


def run(folder,out):
    out.mkdir(exist_ok=True,parents=True)
    records=[]
    pattern=r"Epoch (\d+/\d+)\s+lr=(\S+)\s+t=(\d+)s\s+loss=(\S+)\s+dice=(\S+)\s+val_loss=(\S+)"
    for cell,text in outputs(folder/'Segmentation.ipynb'):
        for chunk in text.split(' - Training with ')[1:]:
            m=re.search(pattern,chunk)
            if not m:
                continue
            epoch,lr,secs,loss,dice,vl=m.groups()
            records.append(dict(cell=cell,stage=chunk.splitlines()[0].strip(),epoch=epoch,
                              logged_lr=lr,seconds=secs,loss=loss,val_dice=dice,val_loss=vl))
    samples=[]
    for cell,text in outputs(folder/'Validation.ipynb'):
        for value in re.findall(r'Sample dice is ([0-9.]+)',text):
            samples.append(dict(cell=cell,index=len(samples),mean_dice=value))
    if len(records)!=3 or len(samples)!=50:
        raise ValueError('Expected original snapshots with 3 stages and 50 sample outputs')
    save(out/'stages.csv',records)
    save(out/'examples.csv',samples)
    # Areas transcribed from Truth and Pred captions in the four selected plots.
    cases=[]
    for i,cls,gt,pred in [(10,1,4390,2076),(22,2,7363,7325),(32,3,15117,20070),(44,4,64312,76222)]:
        mean=float(samples[i]['mean_dice'])
        active=conditional_dice(mean)
        if active>2*min(gt,pred)/(gt+pred)+.0002:
            raise ValueError('Check plot order and areas')
        cases.append(dict(index=i,class_id=cls,truth_px=gt,pred_px=pred,frame_dice=mean,
                          inferred_single_channel=round(active,4)))
    save(out/'single_channel.csv',cases)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path,default=Path('run'))
    args=p.parse_args()
    run(args.folder,args.out)
