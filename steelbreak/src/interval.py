"""Exact feasible intervals for two opposite decisions on one image, before size filtering."""
from twin import ROOT,load,spans,inputs,torch,nd,np,pd
from surface import response
from raw_window import short_score
from skimage.morphology import reconstruction
from skimage.filters import frangi
from PIL import Image
import base64,io,json,re,sys

def evaluate_map(g,a,b,f):
    g=g.astype('float64')
    assert np.isfinite(g).all() and g.min()>=0
    seed=np.where(a,g,0)
    reach=reconstruction(seed,g,method='dilation',footprint=np.ones((3,3)))
    C=reach[b].max()
    L=reach[f].max()
    M=g[f].max()
    U=min(C,M)
    # Independent check at both ends by component labeling.
    assert spans(g>=C,a,b) and not spans(g>C,a,b)
    assert spans(g>=L,a,f) and not spans(g>L,a,f)
    assert (U>L)==bool(U>0 and (g[f]>=U).any() and spans(g>=U,a,b) and not spans(g>=U,a,f))
    return dict(join=C,forbid=L,visible=M,upper=U,possible=int(L<U))
def dataset():
    from source_images import local_images
    data=local_images()
    pairs=pd.read_csv(ROOT.parent/'steelpairs/human_labels.csv')
    y,x=np.indices((200,200))
    def window(t,c):
        return (abs(x-t['x'+c])<=2)&(abs(y-t['y'+c])<=2)
    for name,uri in data:
        stem=name[4:-4]
        q=pairs[pairs.name==stem]
        if set(q.human)!=set(['join','separate']) or len(q)!=2:continue
        pos=q[q.human=='join'].iloc[0];neg=q[q.human=='separate'].iloc[0]
        a=window(pos,'1');b=window(pos,'2');f=window(neg,'2')
        assert (a==window(neg,'1')).all() and not (a&b|a&f|b&f).any()
        im=np.asarray(Image.open(io.BytesIO(base64.b64decode(uri.split(',')[1]))).convert('L'))
        yield stem,im,a,b,f
def main(mode):
    rows=[]
    if mode=='bg':
        import bg
        net=bg.restore()
    elif mode=='cnn':
        models={k+str(s):load(k,s) for s in [41,42,43] for k in ['base','pair','extreme']}
    elif mode=='forest':
        import joblib
        from short_rf import predict
        net=joblib.load(ROOT/'forest.joblib');net.n_jobs=1
    for name,im,a,b,f in dataset():
        if mode=='bg':maps={'BGCrack':bg.masks(net,[im])[0]}
        elif mode=='cnn':
            with torch.inference_mode():
                t=torch.from_numpy(inputs(im[None]))
                maps={k:v(t).sigmoid().numpy()[0,0] for k,v in models.items()}
        elif mode=='forest':maps={'forest':predict(net,im)[0]}
        else:
            maps=response(im)
            maps['short']=short_score(im,3)
            maps['Frangi']=np.maximum(*[frangi(im.astype('f'),sigmas=[1,2],beta=.5,gamma=10,black_ridges=v) for v in (True,False)])
        for k,g in maps.items():
            rows.append(dict(name=name,method=k,**evaluate_map(g,a,b,f)))
    d=pd.DataFrame(rows)
    assert d.name.nunique()==95
    d.to_csv(ROOT/f'interval_{mode}.csv',index=False)
    print(d.groupby('method').possible.sum(),flush=True)
if __name__=='__main__':
    for m in sys.argv[1:]:main(m)
