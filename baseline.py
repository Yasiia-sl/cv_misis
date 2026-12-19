"""Independent, image-at-a-time CPU baseline. No Kaggle project imports."""
import argparse
import csv
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import sobel
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix
from metrics import statistics, save


def labels(folder,annotations):
    files=sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png'})
    y={p.name:[0]*4 for p in files}
    if not y:
        raise ValueError('No images')
    with open(annotations,encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if 'ImageId_ClassId' in r:
                name,c=r['ImageId_ClassId'].rsplit('_',1)
            else:
                name,c=r['ImageId'],r['ClassId']
            if name not in y or int(c) not in range(1,5):
                raise ValueError(f'Check image directory and CSV: {name}, {c}')
            if r['EncodedPixels'].strip().lower() not in ('','nan','-1'):
                y[name][int(c)-1]=1
    return files,np.asarray(list(y.values()))


def features(path):
    with Image.open(path) as im:
        a=np.asarray(im.convert('L').resize((800,128),Image.Resampling.BOX),dtype=np.float32)
    values=[]
    for b in [a,np.hypot(sobel(a,0),sobel(a,1))]:
        blocks=b.reshape(4,32,20,40).transpose(0,2,1,3).reshape(80,-1)
        for v in [blocks.mean(1),blocks.std(1),blocks.max(1)]:
            values.extend(np.percentile(v,[0,10,50,90,100]))
    return values


def run(folder,annotations,out):
    files,y=labels(folder,annotations)
    print(len(files),'frames, labels:',y.sum(0))
    x=np.array([features(p) for p in files])
    train,other=train_test_split(np.arange(len(files)),test_size=.3,random_state=42)
    val,test=train_test_split(other,test_size=.5,random_state=42)
    out.mkdir(exist_ok=True,parents=True)
    save(out/'split.csv',[dict(image=files[i].name,split=s) for s,idx in
                           [('train',train),('val',val),('test',test)] for i in idx])
    report=[]
    scores=np.zeros(y.shape)
    for c in range(4):
        if any(len(np.unique(y[idx,c]))<2 for idx in (train,val,test)):
            raise ValueError(f'Class {c+1}: need both labels on each split')
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=42))
        model.fit(x[train],y[train,c])
        scores[:,c]=model.predict_proba(x)[:,1]

    def evaluate(idx,t,p,truth):
        cm=confusion_matrix(truth[idx],p[idx]>t,labels=[0,1]).ravel()
        return dict(zip(('tn','fp','fn','tp'),cm),**statistics(*cm))
    grid=np.arange(20,70)/100
    for target in ['accuracy','f1']:
        binary=np.zeros(len(y),dtype=bool)
        for c in range(4):
            t=max(grid,key=lambda v:evaluate(val,v,scores[:,c],y[:,c])[target])
            binary |= scores[:,c]>t
            report.append(dict(objective=target,label=c+1,threshold=t,
                              **evaluate(test,t,scores[:,c],y[:,c])))
        report.append(dict(objective=target,label='any',threshold='OR',
                           **evaluate(test,.5,binary,y.any(1))))
    save(out/'test.csv',report)
    save(out/'predictions.csv',[dict(image=files[i].name,split=s,label=c+1,
        truth=y[i,c],probability=scores[i,c]) for s,idx in [('val',val),('test',test)]
        for i in idx for c in range(4)])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('images',type=Path)
    p.add_argument('csv',type=Path)
    p.add_argument('--out',type=Path,default=Path('run'))
    args=p.parse_args()
    run(args.images,args.csv,args.out)
