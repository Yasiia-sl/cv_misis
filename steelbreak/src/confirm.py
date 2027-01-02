from eval_gap import *
def main():
    for s in [41,42,43]:
        for k in ['base','extreme','pair']:
            f=ROOT/f'test_{k}{s}.csv'
            while not f.exists():time.sleep(2)
            t=pd.read_csv(f).t.iloc[0]
            d=evaluate(load(k,s),k,s,12000,480,[t])
            d.to_csv(ROOT/f'hold_{k}{s}.csv',index=False)
            print(k,s,t,d.good.sum(),flush=True)
if __name__=='__main__':main()
