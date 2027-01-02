"""Локальная выборка NEU, подготовленная командой python steelpairs/download.py neu."""
from pathlib import Path
import base64,csv,hashlib
REPO=Path(__file__).resolve().parents[2]

def local_images():
    data=[]
    with (REPO/'steelpairs/sources.csv').open(encoding='utf-8-sig') as source:
        for record in csv.DictReader(source):
            name=record['name']
            if not name.startswith('scratches_'):
                continue
            path=REPO/'neu/img'/(name+'.jpg')
            if not path.exists():
                raise FileNotFoundError('Запустите из корня проекта python steelpairs/download.py neu')
            raw=path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=record['image_sha256']:
                raise ValueError(f'Контрольная сумма файла {name} не совпала.')
            data.append(('NEU/'+name+'.jpg','data:image/jpeg;base64,'+base64.b64encode(raw).decode('ascii')))
    if len(data)!=200:
        raise ValueError('Ожидалось 200 кадров царапин NEU')
    return data
