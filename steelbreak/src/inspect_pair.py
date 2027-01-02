"""Проверка двух участков произвольного снимка без разметки. Пример в README."""
from field_eval import *
import argparse
from pathlib import Path
from types import SimpleNamespace
def main():
    parser=argparse.ArgumentParser(description='Связь двух участков по маске L2, запуск 41')
    parser.add_argument('photo',help='Файл изображения или имя из набора NEU, например scratches_113')
    parser.add_argument('coords',nargs=4,type=int,metavar='N',help='x1 y1 x2 y2 (начало в левом верхнем углу, с нуля)')
    parser.add_argument('--out',required=True,type=type(ROOT))
    a=parser.parse_args()
    if Path(a.photo).is_file():im=np.asarray(Image.open(a.photo).convert('L'))
    else:im=photos()[0][a.photo]
    x,y,u,v=a.coords
    h,w=im.shape
    if not (2<=min(x,u)<=max(x,u)<w-2 and 2<=min(y,v)<=max(y,v)<h-2 and max(abs(x-u),abs(y-v))>=5):parser.error('Квадраты 5 на 5 должны находиться внутри снимка и не пересекаться.')
    p=predict(load('pair',41),im[None])[0]
    t=min(.05,float(p[y-2:y+3,x-2:x+3].max()),float(p[v-2:v+3,u-2:u+3].max()))
    a.out.mkdir(parents=True,exist_ok=False)
    for fname,threshold in [('initial',.05),('local',t)]:
        m=p>=threshold
        ans=compare(nd.label(m,np.ones((3,3)))[0],SimpleNamespace(x1=x,y1=y,x2=u,y2=v))
        Image.fromarray(m.astype('uint8')*255).save(a.out/(fname+'.png'))
        print(fname,threshold,ans)
    if t<.05:print('Порог снижен. Требуется визуальная проверка.')
if __name__=='__main__':main()
