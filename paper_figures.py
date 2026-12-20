"""Generate article figures and the supplementary allocation chart."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from rle_study import cases,legacy,mask_to_rle,compare
import csv
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
folder=Path('figures')
folder.mkdir(exist_ok=True)
def save(f,name):
    f.savefig(folder/(name+'.png'),dpi=320,bbox_inches='tight',pad_inches=.05)
    plt.close(f)
def field(name,key):
    with open('results/'+name+'.csv') as stream:
        return np.array([float(r[key]) for r in csv.DictReader(stream)])
fn=field('matrices','fn')
p=field('matrices','tp')+fn
f,ax=plt.subplots(1,2,figsize=(4.45,2.1),layout='constrained')
for a,x,t in zip(ax,[fn,100*fn/p],['Число пропусков','Доля пропусков, %']):
    b=a.bar(range(1,5),x,color=['#1e5369' if v==max(x) else '#a7bfc6' for v in x],width=.66)
    a.set_xticks([1,2,3,4]);a.set_ylim(0,max(x)*1.25);a.set_title(t,fontsize=9);a.set_xlabel('Класс')
    a.bar_label(b,labels=[str(int(v)) if x is fn else f'{v:.2f}'.replace('.',',') for v in x],fontsize=8)
save(f,'errors')
f,ax=plt.subplots(2,3,figsize=(4.4,2.95),layout='constrained')
for orient,w,a in cases():
    if w!=2:continue
    i=int(orient=='vertical')
    b=legacy(mask_to_rle(a),a.shape)
    for j,x in enumerate([a,b,a.astype(int)+2*b]):
        z=ax[i,j]
        cut=x[61:71,509:519]
        z.imshow(cut,cmap=ListedColormap(['white','#c47c26','#4a93bd','#172b44']),vmin=0,vmax=3,interpolation='nearest')
        z.set_xticks(np.arange(-.5,10,1));z.set_yticks(np.arange(-.5,10,1));z.grid(color='#ccc',lw=.3);z.tick_params(length=0,labelbottom=False,labelleft=False)
        if i==0:z.set_title(['Эталон','Декодирование','Совмещение'][j],fontsize=9)
        if j==0:z.set_ylabel(['а','б'][i],rotation=0,labelpad=9)
save(f,'masks')
f,ax=plt.subplots(figsize=(4.2,2.35),layout='constrained')
for i,name in enumerate(['horizontal','vertical']):
    data=[compare(x,legacy(mask_to_rle(x),x.shape))[0] for o,w,x in cases() if o==name]
    ax.plot(range(6),data,marker=['o','s'][i],ls=['-','--'][i],color=['#1e5369','#b56618'][i],label=['Горизонтальная','Вертикальная'][i])
ax.set_xticks(range(6),[1,2,4,8,16,32]);ax.set_ylim(-.04,1.08);ax.set_xlabel('Толщина полосы, пикс.');ax.set_ylabel('Коэффициент Дайса');ax.legend(loc='lower right',fontsize=8,frameon=False);ax.grid(axis='y',linewidth=.3)
save(f,'dice')
f,ax=plt.subplots(figsize=(4.2,2.55),layout='constrained')
for j,(key,label) in enumerate([('f1_rule','1 − F₁'),('recall_rule','1 − R'),('fn_rule','FN')]):
    v=100*field('allocation',key)
    b=ax.bar(np.arange(4)+(j-1)*.27,v,.26,color=['#a7bfc6','#1e5369','#b56618'][j],label=label)
    ax.bar_label(b,labels=[('%.1f'%n).replace('.',',') for n in v],fontsize=8,padding=2,rotation=90)
ax.set_xticks(range(4),['1','2','3','4']);ax.set_ylim(0,82);ax.set_ylabel('Доля примеров, %');ax.set_xlabel('Класс');ax.legend(loc='upper left',frameon=False,ncol=2,columnspacing=.8,fontsize=8)
save(f,'quota')

# The expert annotations refer to connected components, not entire class masks.
with open('results/expert/summary.csv',encoding='utf8') as stream:
    pilot={(r['class_id'],r['shape']):r for r in csv.DictReader(stream)}
f,ax=plt.subplots(figsize=(4.8,2.52),layout='constrained')
for shift,group,color,marker in [(.15,'Вытянутая','#07576b','o'),(-.15,'Остальные','#af4d11','s')]:
    for c in range(1,5):
        row=pilot.get((str(c),group))
        y=4-c+shift
        if row is None:
            ax.text(.003,y,'нет наблюдений',fontsize=8,va='center',color='#545454')
            continue
        lo,md,hi=[float(row[k]) for k in ('q25','gap_median','q75')]
        ax.plot([lo,hi],[y,y],lw=2,color=color)
        ax.plot(md,y,marker,color=color,ms=5,label=('Вытянутые' if shift>0 else 'Остальные') if c==1 else None)
        ax.text(hi+.002,y,row['n'],color=color,fontsize=8,va='center')
ax.set_yticks(range(4),['Класс '+str(i) for i in [4,3,2,1]])
ax.set_xticks(np.arange(5)*.02,['0','0,02','0,04','0,06','0,08'])
ax.set_xlim(0,.093)
ax.set_ylim(-.48,3.54)
ax.grid(axis='x',alpha=.25)
ax.set_xlabel('Абсолютная разность коэффициентов Дайса')
ax.legend(loc='lower center',bbox_to_anchor=(.5,.99),ncol=2,frameon=False)
save(f,'expert')

# Recover the two pre-existing validation visualizations without executing notebook cells.
import base64
import json
notebook = json.loads(Path('reference/notebooks/Validation.ipynb').read_text(encoding='utf8'))
panels = [o['data']['image/png'] for o in notebook['cells'][58]['outputs']
          if 'image/png' in o.get('data', {})]
for idx in (0, 10):
    (folder / f'example{idx}.png').write_bytes(base64.b64decode(panels[idx]))
