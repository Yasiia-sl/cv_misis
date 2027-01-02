from eval_gap import *
ds=dataset()
for s in (41,42,43):
    train('cldice',s,ds)
    run('cldice',s)
    t=pd.read_csv(ROOT/f'test_cldice{s}.csv').t.iloc[0]
    h=evaluate(load('cldice',s),'cldice',s,12000,480,[t])
    h.to_csv(ROOT/f'hold_cldice{s}.csv',index=False)
    print(s,t,h.good.sum(),flush=True)
