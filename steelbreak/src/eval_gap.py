from twin import *
def results(i,gt,l,r,p,t,method,seed):
    a,b=p>=t
    linked=spans(a,l,r)
    wrong=spans(b,l,r)
    miss=int(not (b[l].any() and b[r].any()))
    dice=np.mean([2*(m&y).sum()/(m.sum()+y.sum()) for m,y in zip([a,b],gt)])
    return dict(i=i,method=method,seed=seed,t=t,good=int(linked and not wrong and not miss),intact=linked,false=wrong,missing=miss,dice=dice)
def evaluate(net,method,seed,start,n,thresholds,gap=6):
    rows=[]
    for j in range(start,start+n,8):
        batch=[case(i,gap) for i in range(j,j+8)]
        ims=np.concatenate([a if a.shape[2]==192 else a.transpose(0,2,1) for a,*_ in batch])
        if method=='bg':
            import bg
            outs=np.stack(bg.masks(net,ims))
        elif method=='forest':
            from short_rf import predict
            outs=np.stack([predict(net,img)[0] for img in ims])
        else:
            with torch.inference_mode():
                outs=net(torch.from_numpy(inputs(ims)).contiguous(memory_format=torch.channels_last))[:,0].sigmoid().numpy()
        for h,(a,gt,l,r,*_) in enumerate(batch):
            p=outs[2*h:2*h+2]
            if a.shape[2]!=192:p=p.transpose(0,2,1)
            for t in thresholds:rows.append(results(j+h,gt,l,r,p,t,method,seed))
    return pd.DataFrame(rows)
def run(method,seed):
    if method=='bg':
        import bg
        net=bg.restore()
    elif method=='forest':
        import joblib
        net=joblib.load(ROOT/'forest.joblib');net.n_jobs=1
    else:net=load(method,seed)
    dev=evaluate(net,method,seed,8208,192,np.arange(1,20)/20)
    dev.to_csv(ROOT/f'dev_{method}{seed}.csv',index=False)
    m=dev.groupby('t')[['good','false']].sum()
    t=max((v.good,-v.false,k) for k,v in m.iterrows())[2]
    d=evaluate(net,method,seed,9600,480,[t])
    d.to_csv(ROOT/f'test_{method}{seed}.csv',index=False)
    print(method,seed,t,d[['good','intact','false','missing']].sum().tolist(),d.dice.mean(),flush=True)
if __name__=='__main__':
    for a in sys.argv[1:]:
        if a.isdigit():
            for method in ('base','pair','extreme'):run(method,int(a))
        else:run(a,0)
