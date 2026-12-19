"""Recalculate the four matrices transcribed from Classification.ipynb, cell 55 (zero-based)."""
import csv
from pathlib import Path
from statistics import mean


def statistics(tn,fp,fn,tp):
    n=tn+fp+fn+tp
    if n<=0 or min(tn,fp,fn,tp)<0:
        raise ValueError('Invalid confusion matrix')
    return dict(n=n,positive=tp+fn,accuracy=(tp+tn)/n,
                precision=tp/(tp+fp) if tp+fp else 0,
                recall=tp/(tp+fn) if tp+fn else 0,
                f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else 0,
                negative_baseline=(tn+fp)/n)


def save(path,rows):
    with open(path,'w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    folder=Path(__file__).parent/'results'
    with open(folder/'matrices.csv') as f:
        data=[{k:int(v) for k,v in r.items()} for r in csv.DictReader(f)]
    for row in data:
        row.update(statistics(*(row[k] for k in ('tn','fp','fn','tp'))))
        assert row['n']==5030
    save(folder/'recalculated.csv',data)
    for k in ['accuracy','precision','recall','f1','negative_baseline']:
        print(k,mean(r[k] for r in data))
    print('micro',statistics(*(sum(r[k] for r in data) for k in ('tn','fp','fn','tp'))))
    weights=[dict(class_id=r['class_id']) for r in data]
    for key in ('f1','recall','fn'):
        values=[r[key] if key=='fn' else 1-r[key] for r in data]
        for row,v in zip(weights,values):
            row[key+'_rule']=v/sum(values) if sum(values) else 1/len(data)
    save(folder/'allocation.csv',weights)
