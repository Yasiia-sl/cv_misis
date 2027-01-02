"""Иллюстрация на одном снимке, два разных решения. Обе пары были оценены независимо."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
def main(ids):
    d=pd.read_csv(root.parent/'steelpairs/human_labels.csv').set_index('task')
    fig,ax=plt.subplots(len(ids),3,figsize=(7,2.4*len(ids)+.3))
    for j,key in enumerate(['Снимок NEU','Первый порог','Сниженный порог']):
        ax[0,j].set_title(key,fontsize=13)
    for i,k in enumerate(ids):
        r=d.loc[k]
        arr=np.load(root/'real'/f'tmp_{k}.npz')['arr']
        for j,g in enumerate(arr):
            z=ax[i,j];z.imshow(g,cmap='gray',vmin=0,vmax=255 if j==0 else 1,interpolation='nearest')
            for x,y,c in [(r.x1,r.y1,'#ff9126'),(r.x2,r.y2,'#00cbf7')]:
                z.add_patch(plt.Rectangle((x-2.5,y-2.5),5,5,fill=False,edgecolor=c,linewidth=1.6))
            xx=np.clip(.5*(r.x1+r.x2),42,157);yy=np.clip(.5*(r.y1+r.y2),42,157)
            z.set_xlim(xx-42,xx+42);z.set_ylim(yy+42,yy-42);z.axis('off')
    fig.subplots_adjust(left=.01,right=.99,top=1-.32/(2.4*len(ids)+.3),bottom=.01,hspace=.04,wspace=.04)
    fig.savefig(root.parent/'figures/point.pdf',bbox_inches='tight',pad_inches=.03)
if __name__=='__main__':main([33,99,69])
