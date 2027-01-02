"""Иллюстрация и проверка результатов по одной модели на неизменных порогах."""
from trace_axis import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def render(i):
    x,a,_gt,_m=scene(i)
    img=x['cross']
    if img.shape[1]!=192:img,a=img.T,a.T
    masklist=[]
    for k in ('base','extreme'):
        t=pd.read_csv(ROOT/f'hold_{k}41.csv').t.iloc[0]
        with np.load(ROOT/f'{k}41.npz') as w:masklist.append(infer(features(img),w)>=t)
    y,x=np.where(a)
    fig,ax=plt.subplots(3,1,figsize=(7.1,5.25))
    for j,(g,label) in enumerate(zip([img,*masklist],['Исходное изображение','Базовая сеть','Сеть с двумя штрафами'])):
        z=ax[j];z.set_title(label,fontsize=14,pad=3)
        z.imshow(g,cmap='gray',vmin=60 if j==0 else 0,vmax=195 if j==0 else 1,interpolation='nearest')
        z.set_xlim(0,191);z.set_ylim(y.mean()+19.5,y.mean()-19.5)
        for u in (x.min(),x.max()):
            z.axvline(u,c='#00a6c8',lw=1.1,ls='--')
        if j==1:
            for h,u in [(40,80),(140,101)]:
                z.add_patch(plt.Circle((h,u),6.5,edgecolor='#fb9625',fill=False,linewidth=1.5))
        z.axis('off')
    fig.subplots_adjust(left=.01,right=.99,top=.93,bottom=.01,hspace=.34)
    fig.savefig(ROOT.parent/'figures/axis.pdf',bbox_inches='tight',pad_inches=.02)
def main():
    data=pd.read_csv(ROOT/'trace_axis.csv')
    t=data[data.seed==41].pivot(index='scene',columns='method',values=['full','linked','fraction'])
    for i in t[(t['full'].extreme==1)&(t['linked'].base==1)&(t['fraction'].base<.85)].index:
        a=scene(i)[1]
        if a.shape[1]!=192:a=a.T
        y=np.where(a)[0]
        if np.max(abs(y-y.mean()))<=15:
            print(i,design(i),t.loc[i]);render(i);break
if __name__=='__main__':main()
