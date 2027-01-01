"""Формирование сопоставимых пар без просмотра предсказаний."""

from pathlib import Path
import numpy as np, pandas as pd, scipy.ndimage as ndi
from scipy.spatial.distance import cdist
from skimage.morphology import skeletonize
import sys, hashlib, random, json, base64
from PIL import Image

root = Path(__file__).resolve().parent
folder = Path(sys.argv[1])
rng = random.Random(2743)
data = []
images = {}
info = []
for row in pd.read_csv(root / "sources.csv").itertuples(index=False):
    if not row.name.startswith("scratches_"):
        continue
    f = folder / "ann" / (row.name + ".png")
    photo = folder / "img" / (row.name + ".jpg")
    assert hashlib.sha256(f.read_bytes()).hexdigest() == row.annotation_sha256
    assert hashlib.sha256(photo.read_bytes()).hexdigest() == row.image_sha256
    mask = np.array(Image.open(f)) == 6
    lab, n = ndi.label(mask, np.ones((3, 3)))
    pts = []
    for i, box in enumerate(ndi.find_objects(lab), 1):
        if max(x.stop - x.start for x in box) < 24:
            continue
        sk = np.argwhere(skeletonize(lab == i))
        if len(sk) >= 20:
            pts.extend(sk[((sk >= 5) & (sk < 195)).all(axis=1)].tolist())
    pool = []
    if pts:
        x = np.array(pts)
        labels = lab[tuple(x.T)]
        D = cdist(x, x)
        for j in range(len(x)):
            dist = D[j]
            same = np.where((labels == labels[j]) & (dist >= 9) & (dist <= 60))[0]
            other = np.where((labels != labels[j]) & (dist >= 9) & (dist <= 60))[0]
            if not len(same) or not len(other):
                continue
            k = other[dist[other].argmin()]
            candidates = same[(abs(dist[same] - dist[k]) <= 1) & (D[k, same] >= 9)]
            if len(candidates):
                b = candidates[abs(dist[candidates] - dist[k]).argmin()]
                pool.append((dist[k], j, b, k))
    info.append([row.id, len(pool)])
    if not pool:
        continue
    d, j, b, k = min(pool)
    images[str(row.id)] = (
        "data:image/jpeg;base64," + base64.b64encode(photo.read_bytes()).decode()
    )
    for target in [b, k]:
        y1, x1 = x[j]
        y2, x2 = x[target]
        data.append([row.id, x1, y1, x2, y2, D[j, target], int(target == b)])
rng.shuffle(data)
df = pd.DataFrame(data, columns="frame x1 y1 x2 y2 distance proxy".split())
df.insert(0, "task", range(1, len(df) + 1))
df.to_csv(root / "pairs.csv", index=False)
pd.DataFrame(info, columns=["frame", "eligible_anchors"]).to_csv(
    root / "selection.csv", index=False
)
print(df.shape, df.groupby(df.frame <= 120).size(), df.distance.describe())
if (root / "template.html").exists():
    view = df.drop(columns=["proxy", "distance"]).to_dict("records")
    (root / "SteelPairs.html").write_text(
        (root / "template.html")
        .read_text()
        .replace("/*TASKS*/null", json.dumps(view))
        .replace("/*IMAGES*/null", json.dumps(images))
    )
