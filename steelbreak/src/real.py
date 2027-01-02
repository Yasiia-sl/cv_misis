from interval import *
def main():
    from source_images import local_images
    data=local_images()
    pairs=pd.read_csv(ROOT.parent/'steelpairs/human_labels.csv')
    pairs=pairs[pairs.human!='invalid']
    y,x=np.indices((200,200))
    rows=[]
    for seed in [41,42,43]:
        for k in ['base','pair','extreme']:
            while not (ROOT/f'test_{k}{seed}.csv').exists():
                import time
                time.sleep(2)
            net=load(k,seed)
            cut=pd.read_csv(ROOT/f'test_{k}{seed}.csv').t.iloc[0]
            for name,uri in data:
                stem=name[4:-4]
                q=pairs[pairs.name==stem]
                if not len(q):continue
                im=np.asarray(Image.open(io.BytesIO(base64.b64decode(uri.split(',')[1]))).convert('L'))
                with torch.inference_mode():
                    m=net(torch.from_numpy(inputs(im[None]))).sigmoid().numpy()[0,0]>=cut
                for t in q.itertuples():
                    l=(abs(y-t.y1)<=2)&(abs(x-t.x1)<=2)
                    r=(abs(y-t.y2)<=2)&(abs(x-t.x2)<=2)
                    pred='missing' if not(m[l].any() and m[r].any()) else 'join' if spans(m,l,r) else 'separate'
                    rows.append([stem,k,seed,t.task,t.human,pred,pred==t.human])
            print(k,seed,sum(v[-1] for v in rows[-231:]),flush=True)
    d=pd.DataFrame(rows,columns='name method seed task truth pred ok'.split())
    d.to_csv(ROOT/'transfer.csv',index=False)
    assert len(d)==231*9
    print(d.groupby(['method','ok','pred']).size())
if __name__=='__main__':main()
