"""Адаптация на 64 кадрах NEU. Тестовые фотографии для обучения не используются."""
from interval import *
import torch.nn.functional as F
from twin import model
import hashlib
OUT=ROOT/'real'
MODES=['base','extreme','pair','cldice','scratch']
SEEDS=[41,42,43]
def photos():
    from source_images import local_images
    data=local_images()
    refs=pd.read_csv(ROOT.parent/'steelpairs/sources.csv').set_index('name')
    images={}; masks={}
    for path,uri in data:
        name=path[4:-4]
        if not name.startswith('scratches_'):continue
        raw=base64.b64decode(uri.split(',')[1])
        ann=(ROOT.parent/'neu/ann'/(name+'.png')).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==refs.loc[name,'image_sha256']
        assert hashlib.sha256(ann).hexdigest()==refs.loc[name,'annotation_sha256']
        images[name]=np.asarray(Image.open(io.BytesIO(raw)).convert('L'))
        masks[name]=(np.asarray(Image.open(io.BytesIO(ann)))==6)
    labels=pd.read_csv(ROOT.parent/'steelpairs/human_labels.csv')
    test=sorted(set(labels.name))
    rest=sorted(set(images)-set(test))
    assert len(images)==200 and len(test)==116 and len(rest)==84
    np.random.default_rng(2027).shuffle(rest)
    split={'train':rest[:64],'validation':rest[64:],'evaluation':test}
    return images,masks,split,labels[labels.human!='invalid']
def batches(names,images,masks,seed):
    rng=np.random.default_rng(seed)
    xx=np.stack([images[n] for n in names])
    yy=np.stack([masks[n] for n in names])
    items=np.concatenate([inputs(xx),yy[:,None]],axis=1)
    for step in range(300):
        batch=[]
        for i in rng.integers(len(names),size=8):
            y,x=rng.integers(137,size=2)
            z=items[i,:,y:y+64,x:x+64]
            if rng.integers(2):z=z[:,:,::-1]
            batch.append(np.rot90(z,rng.integers(4),axes=(-2,-1)))
        b=torch.from_numpy(np.stack(batch))
        yield b[:,:4].contiguous(memory_format=torch.channels_last),b[:,4:]
def adapt(seed,kind,images,masks,split):
    torch.manual_seed(seed)
    net=(model() if kind=='scratch' else load(kind,seed)).train()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,300,eta_min=.00004)
    log=[]
    for j,(x,y) in enumerate(batches(split['train'],images,masks,seed)):
        z=net(x);p=z.sigmoid()
        loss=F.binary_cross_entropy_with_logits(z,y,weight=1+3*y)+1-((2*(p*y).sum((2,3))+1)/((p+y).sum((2,3))+1)).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
        log.append(loss.item())
    np.savez_compressed(OUT/f'{kind}{seed}.npz',**{k:v.cpu().numpy() for k,v in net.state_dict().items()})
    pd.DataFrame({'step':range(1,301),'loss':log}).to_csv(OUT/f'loss_{kind}{seed}.csv',index=False)
    print(kind,seed,np.mean(log[-30:]),flush=True)
def restore(kind,seed):
    net=model()
    with np.load(OUT/f'{kind}{seed}.npz') as f:net.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
    return net.eval()
if __name__=='__main__':
    images,masks,split,labels=photos()
    pd.DataFrame([(n,k) for k,v in split.items() for n in v],columns=['name','split']).to_csv(OUT/'split.csv',index=False)
    for seed in SEEDS:
        for kind in MODES:adapt(seed,kind,images,masks,split)
