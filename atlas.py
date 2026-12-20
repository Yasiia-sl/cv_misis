"""Private inspection atlas. Run after make_pilot.py and expert.py."""
import base64, csv, io, json
from pathlib import Path
from PIL import Image,ImageOps
from matplotlib import get_data_path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

font_dir=Path(get_data_path())/'fonts/ttf'
for nm,file in [('R','DejaVuSans.ttf'),('B','DejaVuSans-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(nm,str(font_dir/file)))
with open('results/expert/regions.csv',encoding='utf8') as f:
    rows=list(csv.DictReader(f))
items=json.JSONDecoder().raw_decode(Path('run/pilot.html').read_text(encoding='utf8').split('const data=',1)[1])[0]
with open('results/expert/summary.csv',encoding='utf8') as f:
    summary=list(csv.DictReader(f))
c=Canvas('run/atlas.pdf',pagesize=(620,848))
c.setTitle('Форма областей дефектов проката | Пилотная разметка')
c.setAuthor('Я. Ю. Слижевская')
ink='#123345'
teal='#006F71'
gray='#455F70'
def tx(x,y,s,size=10,b=False,col=ink):
    c.setFont('B' if b else 'R',size)
    c.setFillColor(HexColor(col))
    c.drawString(x,848-y,str(s))
def box(x,y,w,h,col):
    c.setFillColor(HexColor(col))
    c.rect(x,848-y-h,w,h,fill=1,stroke=0)
def fmt(x):
    return f'{float(x):.4f}'.replace('.',',')
def frame(title,num):
    box(28,26,34,4,teal)
    tx(28,50,'МИСИС   /   КОМПЬЮТЕРНОЕ ЗРЕНИЕ                               Я. Ю. СЛИЖЕВСКАЯ',10,True,teal)
    tx(28,85,title,21,True)
    box(28,804,564,1,'#C9DADC')
    tx(28,823,'Severstal    /    Дополнительная морфологическая разметка',9,False,gray)
    tx(552,823,f'{num} / 5',9,True,teal)
frame('Форма области и направление сдвига',1)
for j,t in enumerate(['Из 100 разных кадров выбрано по 25 на каждый класс. Для каждой маски показана','крупнейшая восьмисвязная область. Форму оценивала Я. Ю. Слижевская. При разметке','номер исходного класса был скрыт. Силуэты приведены без фотографий поверхности.']):
    tx(28,116+16*j,t,10.6)
tx(28,189,'Распределение авторских меток',14,True)
xs=[39,214,287,360,433,520]
for i,r in enumerate([['Форма','Кл. 1','Кл. 2','Кл. 3','Кл. 4','Всего']]+[[s['shape']]+[sum(r['class_id']==k and r['expert_shape']==s['shape'] for r in rows) for k in '1234']+[s['n']] for s in summary[:4]]+[['Всего',25,25,25,25,100]]):
    box(28,204+i*23,564,22,ink if not i else ('#E4F2F1' if i==5 else '#F0F5F6'))
    for x,v in zip(xs,r):
        tx(x,219+i*23,v,10,i in (0,5),'#FFFFFF' if not i else ink)
tx(28,376,'Как сравнивались области',14,True)
for j,t in enumerate(['Копию каждой области сдвигали на один пиксель вниз и отдельно вправо. Для каждого','направления считали коэффициент Дайса относительно исходной области. Чем больше','модуль разности этих оценок (Δ), тем сильнее результат зависит от направления сдвига.']):
    tx(28,399+j*16,t,10.5)
c.drawImage('figures/expert.png',87,848-683,446,240,preserveAspectRatio=True)
for j,t in enumerate(['Знак показывает медиану Δ, отрезок охватывает средние 50 % значений. Числа рядом','с отрезками обозначают размер группы. В классе 2 все 25 областей отнесены к вытянутым.','В классе 4 вытянутых областей только пять. Доли форм в пилотной выборке нельзя','переносить на весь набор. Оценки описывают сдвиг разметки, а не прогноз нейросети.']):
    tx(28,713+j*17,t,10.4)
c.showPage()
for k in '1234':
    frame('Класс '+k+'   /   25 размеченных областей',int(k)+1)
    tx(28,109,'Номер соответствует порядку в приложении. Под силуэтом указаны форма и модуль разности Δ.',9.8)
    tx(28,126,'Масштаб подобран для каждой области отдельно. Пропорции сохранены.',9.8)
    n=0
    for i,(r,d) in enumerate(zip(rows,items,strict=True)):
        if r['class_id']!=k:continue
        assert (r['image'],int(r['class_id']),int(r['component']))==(d['image'],d['class_id'],d['component'])
        x=28+114*(n%5)
        y=145+129*(n//5)
        box(x,y,108,122,'#F0F5F6')
        tx(x+5,y+13,f'{i+1:03d}   '+r['image'][:-4],8,True,gray)
        m=Image.open(io.BytesIO(base64.b64decode(d['png']))).convert('L')
        m=m.crop(m.getbbox())
        m=ImageOps.colorize(m,'#F0F5F6',ink)
        scale=min(96/m.width,62/m.height)
        w,h=m.width*scale,m.height*scale
        c.drawImage(ImageReader(m),x+(108-w)/2,848-y-52-h/2,w,h)
        tx(x+5,y+98,r['expert_shape'],8.5,True,teal)
        tx(x+5,y+113,'Δ '+fmt(r['gap']),8.5)
        n+=1
    assert n==25
    c.showPage()
c.save()
