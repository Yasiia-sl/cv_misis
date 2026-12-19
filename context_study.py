"""Sampling geometry for the three 3x3 ASPP branches. No network weights required."""
from pathlib import Path
from metrics import save


def count(h,w,d):
    valid=(h+2*max(h-d,0))*(w+2*max(w-d,0))
    return valid/(h*w)


def study():
    return [dict(height=h,width=w,dilation=d,mean_valid=count(h,w,d),
                 fraction_valid=count(h,w,d)/9) for h,w in [(8,8),(8,16),(8,32),(8,50)]
            for d in (6,12,18)]


if __name__=='__main__':
    save(Path(__file__).parent/'results/aspp.csv',study())
