from eval_gap import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def show(mode,seed,i):
    a=case(i)[0]
    net=load(mode,seed)
    t=pd.read_csv(ROOT/f'test_{mode}{seed}.csv').t.iloc[0]
    with torch.inference_mode():
        b=a if a.shape[2]==192 else a.transpose(0,2,1)
        p=net(torch.from_numpy(inputs(b))).sigmoid().numpy()[:,0]
    return (p if a.shape[2]==192 else p.transpose(0,2,1))>=t
def plot(i):
    ims,gt,l,r,path,cut,mid=case(i)
    print(i,design(i))
    y,x=np.argwhere(mid)[0]
    fig,axes=plt.subplots(2,4,figsize=(8,3.8))
    for j,(arr,label) in enumerate(zip([ims,gt,show('base',41,i),show('extreme',41,i)],['Снимок','Эталон','Базовая сеть','Два штрафа'])):
        for row in [0,1]:
            ax=axes[row,j];ax.imshow(arr[row],cmap='gray',vmin=60 if j==0 else 0,vmax=195 if j==0 else 1,interpolation='nearest')
            for g,color in [(l,'#db6821'),(r,'#009ed7')]:ax.contour(g,levels=[0.5],colors=[color],linewidths=1.1)
            ax.set_xlim(x-19,x+19);ax.set_ylim(y+17,y-17);ax.axis('off')
            if row==0:ax.set_title(label,fontsize=14)
    fig.subplots_adjust(left=.01,right=.99,top=.89,bottom=.01,hspace=.04,wspace=.04)
    fig.savefig(ROOT.parent/'figures'/f'example{i}.pdf',bbox_inches='tight',pad_inches=.02)
if __name__=='__main__':
    a=pd.read_csv(ROOT/'test_base41.csv').set_index('i')
    b=pd.read_csv(ROOT/'test_extreme41.csv').set_index('i')
    for mask in [(a.intact==0)&(b.good==1)&(a.missing==0),(a.good==1)&(b.false==1)]:
        ids=[int(i) for i in a[mask].index if design(i)['kind']=='crack' and design(i)['amplitude']>=24]
        if ids:plot(ids[0])
