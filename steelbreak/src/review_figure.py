"""Рисунок 1. Одни и те же фрагменты полных изображений и масок."""
from review_check import frames,ROOT,np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
    data=frames()
    keys=[('Снимок',None),('А','mean'),('Б','sides'),('В','along'),('Франги','frangi'),('BGCrack','bg')]
    fig,ax=plt.subplots(6,2,figsize=(7.1,7.65),gridspec_kw={'wspace':.025,'hspace':.045})
    fig.subplots_adjust(left=.1,bottom=.01,right=.99,top=.99)
    for j,(fn,sl) in enumerate([('2cd524ca5',np.s_[115:231,908:1223]),('2cdb702b8',np.s_[124:240,998:1313])]):
        im=data[fn][sl]
        with np.load(ROOT.parent/f'experiments/results/masks/{fn}.npz') as raw:
            for i,(tag,key) in enumerate(keys):
                a=ax[i,j];a.imshow(im,cmap='gray',vmin=0,vmax=255,interpolation='none')
                if key:
                    paint=np.zeros((*im.shape,4));paint[raw[key][sl]]=[0.,.78,.86,.93]
                    a.imshow(paint,interpolation='none')
                if not j:a.text(-.035,.5,tag,va='center',ha='right',rotation=90 if len(tag)>1 else 0,transform=a.transAxes,fontsize=14)
                a.axis('off')
    fig.savefig(ROOT.parent/'figures/severstal.pdf',bbox_inches='tight',pad_inches=.01)
if __name__=='__main__':main()
