"""Проверка локального пути на полученной маске. Таблица ответов при прогнозе не используется."""

import numpy as np, pandas as pd, sys
from scipy import ndimage as ndi
from pathlib import Path
from PIL import Image
from surface import response, detect
from link import join, options, closing
from windows import shorter
from skimage.filters import frangi

r = Path(__file__).resolve().parent
folder = Path(sys.argv[1])
photos = pd.read_csv(r / "sources.csv").set_index("id")
pairs = pd.read_csv(r / "pairs.csv").drop(columns=["proxy"])
y, x = np.indices((200, 200))
rows = []
bg = np.load(r / "bg_masks.npz")
for i, group in pairs.groupby("frame"):
    stem = photos.loc[i, "name"]
    im = np.asarray(Image.open(folder / "img" / (stem + ".jpg")).convert("L"))
    gt = np.asarray(Image.open(folder / "ann" / (stem + ".png"))) == 6
    s = response(im)
    v = detect(s["along"], 6.5)
    masks = {
        "BGCrack": bg[str(i)],
        "mean": detect(s["mean"], 15),
        "sides": detect(s["sides"], 10),
        "W9": v,
        "W3": shorter(im, 3),
        "close": closing(v),
        "contrast": join(v, options(v, s["sides"]), 7),
        "Frangi": detect(
            np.maximum(
                *[
                    frangi(
                        im.astype(np.float32),
                        sigmas=[1, 2],
                        beta=0.5,
                        gamma=10,
                        black_ridges=b,
                    )
                    for b in (True, False)
                ]
            ),
            0.2219,
        ),
    }
    for t in group.itertuples():
        assert abs(np.hypot(t.x2 - t.x1, t.y2 - t.y1) - t.distance) < 1e-6
        dx = t.x2 - t.x1
        dy = t.y2 - t.y1
        z = np.clip(((x - t.x1) * dx + (y - t.y1) * dy) / (dx**2 + dy**2), 0, 1)
        dist = np.hypot(x - t.x1 - dx * z, y - t.y1 - dy * z)
        a = (abs(x - t.x1) <= 2) & (abs(y - t.y1) <= 2)
        b = (abs(x - t.x2) <= 2) & (abs(y - t.y2) <= 2)
        for method, m in masks.items():
            dice = 2 * (m & gt).sum() / (m.sum() + gt.sum())
            for radius in (0, 4, 8):
                lab, _ = ndi.label(
                    m if radius == 0 else m & (dist <= radius), np.ones((3, 3))
                )
                A = set(lab[a]) - {0}
                B = set(lab[b]) - {0}
                pred = "missing" if not (A and B) else ("join" if A & B else "separate")
                rows.append([t.task, i, method, radius, pred, dice])
pd.DataFrame(rows, columns="task frame method radius pred dice".split()).to_csv(
    r / "predictions.csv", index=False
)
