"""Расчетная иллюстрация к рис. 2. Бинарные маски задаются до визуализации."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, label
from scipy.ndimage import gaussian_filter as smooth

root = Path(__file__).resolve().parents[1] / "figures"
rng = np.random.default_rng(42)
h, w = 276, 960
y, x = np.indices((h, w))


def field(r):
    z = smooth(rng.normal(size=x.shape), r)
    return z / z.std()


r = np.hypot((x - 238) / 163, (y - 143) / 100)
spot = r + 0.095 * field(16) + 0.02 * field(4) + 0.007 * field(1) < 1
img = Image.new("L", (w, h))
pen = ImageDraw.Draw(img)


def path(points, t):
    for (a, b), (c, d) in zip(points, points[1:]):
        p = np.linspace([a, b], [c, d], max(abs(a - c), abs(b - d)) // 4 + 1)
        p[1:-1] += rng.normal(0, 1.3, size=p[1:-1].shape)
        pen.line([tuple(map(round, pt)) for pt in p], fill=255, width=t)


path(
    [
        (508, 230),
        (549, 215),
        (571, 191),
        (612, 187),
        (624, 170),
        (668, 158),
        (680, 136),
        (719, 131),
        (735, 104),
        (798, 88),
        (817, 61),
        (882, 36),
    ],
    4,
)
path([(680, 136), (660, 112), (669, 99), (641, 62), (643, 37)], 2)
path([(571, 191), (564, 161), (542, 142)], 2)
path([(735, 104), (762, 134), (805, 143), (833, 167)], 2)
crack = np.array(img) > 0
ids, _ = label(spot, np.ones((3, 3)))
spot = ids == ids[143, 238]
ids, _ = label(crack, np.ones((3, 3)))
crack = ids == np.bincount(ids.ravel())[1:].argmax() + 1
assert label(spot | crack, np.ones((3, 3)))[1] == 2
steel = (
    157
    + 14 * np.cos(y / 45)
    + 10 * np.sin(x / 210)
    + field((0.4, 18)) * 8
    + field((3, 70)) * 7
    + field(0.35) * 10
)
steel = steel - (53 + 13 * field(8) + 8 * field(3)) * smooth(spot.astype(float), 1)
steel = steel + 30 * smooth(np.roll(crack, 3, axis=0).astype(float), 1)
steel[crack] = 16
base = np.stack([steel * 0.97, steel, steel * 1.03], -1)


def render(mask):
    z = base.copy()
    z[mask] = 0.48 * z[mask] + 0.52 * np.array([248, 83, 3])
    z[binary_dilation(mask, iterations=3) ^ mask] = [183, 39, 5]
    return Image.fromarray(z.clip(0, 255).astype("uint8"))


for name, mask in [("miss", spot), ("both", spot | crack)]:
    render(mask).save(root / (name + ".png"))
    Image.fromarray(mask).save(root / (name + "_mask.png"))
    print(name, int(mask.sum()), 2 * mask.sum() / (mask.sum() + (spot | crack).sum()))
print("Площадь трещины", crack.sum())
