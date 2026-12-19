"""Reproduce the paired gradient study from the original presentation or a folder."""
import argparse, csv, hashlib, io, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, sobel


def inputs(path):
    if path.is_dir():
        for f in sorted(path.iterdir()):
            if f.suffix.lower() in {'.png','.jpg','.jpeg'}:
                yield f.name, f.read_bytes()
    else:
        with zipfile.ZipFile(path) as z:
            for i in [39,40,41]:
                name = f'image{i}.jpg'
                yield name, z.read('ppt/media/' + name)


def edges(x, sigma):
    if sigma:
        x = gaussian_filter(x, sigma)
    g = np.hypot(sobel(x, 0), sobel(x, 1)).ravel()
    if g.max() == 0:
        raise ValueError('No gradients')
    k = max(1, g.size // 10)
    # Stable tie breaking by pixel position.
    return np.argsort(-g, kind='stable')[:k]


def run(path, out):
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for i, (name, data) in enumerate(inputs(path)):
        x = np.asarray(Image.open(io.BytesIO(data)).convert('L'), dtype=float)
        noise = np.random.default_rng(42+i).standard_normal(x.shape)
        variants = {'noise15': np.clip(x+15*noise,0,255),
                    'blur2': gaussian_filter(x,2),
                    'bright40': np.minimum(255,x+40),
                    'contrast1.5': np.clip(128+1.5*(x-128),0,255)}
        for smooth in (0,1):
            a = edges(x,smooth)
            for condition, y in variants.items():
                b = edges(y,smooth)
                common = np.intersect1d(a,b,assume_unique=True).size
                records.append(dict(image=name,sha256=hashlib.sha256(data).hexdigest(),
                    seed=42+i,condition=condition,sigma=smooth,
                    common=common,k=len(a),jaccard=common/(2*len(a)-common)))
    if not records:
        raise ValueError('No images')
    with (out/'edges.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    for c in variants:
        for s in (0,1):
            v=[r['jaccard'] for r in records if r['condition']==c and r['sigma']==s]
            print(c,s,np.round(v,4),round(np.mean(v),5))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('--out',type=Path,default=Path('run'))
    args=parser.parse_args()
    run(args.source,args.out)
