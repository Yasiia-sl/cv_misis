"""Детерминированный синтетический эксперимент. Каждый код определяет одну независимую текстуру."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

ROOT = Path(__file__).resolve().parents[1]
H, W = 128, 192
Y, X = np.indices((H, W))
CASES = ("clean", "spot", "line", "mixed", "cross", "cross_control")


def design(i):
    # Отдельные последовательности для настройки и проверки.
    j = i % 24
    return dict(
        seed=i,
        split="dev" if i < 240 else "test",
        kind=["crack", "scratch"][j % 2],
        amplitude=[12, 24, 48][j // 2 % 3],
        width=[1, 3][j // 6 % 2],
        noise=[3, 8][j // 12],
    )


def scene(i, extra_masks=False, *, straighten=False, bends=None):
    """Дополнительно можно выпрямить ось или получить маску вершин излома.

    Параметр bends принимает словарь для сбора разметки после поворота.
    Без этих параметров генератор создает исходные изображения статьи.
    """
    d = design(i)
    rng = np.random.default_rng(391014 + i)

    def field(scale):
        v = nd.gaussian_filter(rng.normal(size=(H, W)), scale)
        return v / v.std()

    bg = 155 + 5 * field(10) + 2 * field((0.45, 7)) + rng.normal(0, d["noise"], (H, W))
    side = rng.integers(2)
    cy = 36 if side else 92
    axis = 92 if side else 36
    cx = rng.integers(66, 126)
    spot = (
        np.hypot((X - cx) / rng.uniform(34, 54), (Y - cy) / rng.uniform(19, 28))
        + 0.065 * field(5)
        < 1
    )
    shade = nd.gaussian_filter(spot.astype(float), rng.uniform(0.8, 2.1)) * rng.uniform(
        32, 56
    )
    xx = np.arange(18, 175, 4)
    yy = axis + np.linspace(-1, 1, len(xx)) * rng.uniform(-13, 13)
    if d["kind"] == "crack":
        yy += np.interp(xx, xx[::3], rng.uniform(-9, 9, len(xx[::3]))) + rng.normal(
            0, 1.6, len(xx)
        )
    else:
        yy += rng.uniform(-2, 2) * np.sin(xx / 32)
    pts = list(zip(xx.tolist(), np.rint(yy).astype(int).tolist()))

    if straighten:
        pts = [pts[0], pts[-1]]

    def stroke(w):
        a = Image.new("L", (W, H))
        ImageDraw.Draw(a).line(pts, 1, width=w, joint="curve")
        return np.asarray(a).astype(bool)

    axis_mask = stroke(1)
    line = stroke(d["width"]) | axis_mask
    assert not np.any(line & spot)
    signal = nd.gaussian_filter(line.astype(float), 0.5) * d["amplitude"]
    if d["kind"] == "scratch" and rng.random() < 0.5:
        signal = -signal
    overlap = np.roll(shade, axis - cy, axis=0)
    arrays = [
        bg,
        bg - shade,
        bg - signal,
        bg - shade - signal,
        bg - overlap - signal,
        bg - overlap,
    ]
    flip = rng.integers(2)
    vert = rng.integers(2)
    quarter = rng.integers(2)

    def transform(a):
        return np.ascontiguousarray(
            np.rot90(a[:: 1 - 2 * flip, :: 1 - 2 * vert], quarter)
        )

    ims = {
        k: transform(v.clip(0, 255).round().astype("uint8"))
        for k, v in zip(CASES, arrays)
    }
    if bends is not None:
        # Шаг по x одинаков, поэтому смена наклона равносильна ненулевой
        # второй разности ординат. Крайние две точки не являются изломами.
        corners = np.zeros_like(axis_mask)
        points = np.asarray(pts)
        vertices = points[1:-1][np.diff(points[:, 1], n=2) != 0]
        corners[vertices[:, 1], vertices[:, 0]] = True
        bends["vertices"] = transform(corners)
    if extra_masks:
        return (
            ims,
            transform(axis_mask),
            transform(line),
            transform(spot),
            transform(np.roll(spot, axis - cy, axis=0)),
        )
    return ims, transform(axis_mask), transform(line), transform(spot)


DIRECTIONS = ((0, 4), (3, 3), (4, 0), (3, -3))


def response(gray, *, return_orientation=False):
    """Вход ограничен яркостью. Ни ось, ни тип дефекта детектору не передаются."""
    a = nd.gaussian_filter(gray.astype(np.float32), 0.75)
    base = np.abs(a - nd.uniform_filter(a, size=11))
    p = np.pad(a, 4, mode="reflect")
    score = np.zeros_like(a)
    h, w = a.shape
    along = np.zeros_like(a)
    if return_orientation:
        direction = np.zeros_like(a, dtype=np.uint8)
    for k, (dy, dx) in enumerate(DIRECTIONS):
        u = p[4 + dy : 4 + dy + h, 4 + dx : 4 + dx + w] - a
        v = p[4 - dy : 4 - dy + h, 4 - dx : 4 - dx + w] - a
        score = np.maximum(score, np.maximum(np.minimum(u, v), np.minimum(-u, -v)))
        # Усреднение яркости вдоль касательной перед оценкой поперечного перепада.
        r, c = int(np.sign(dx)), int(-np.sign(dy))
        kernel = np.zeros((9, 9), dtype=np.float32)
        for t in range(-4, 5):
            kernel[4 + r * t, 4 + c * t] = 1 / 9
        avg = nd.convolve(a, kernel, mode="mirror")
        m = np.pad(avg, 4, mode="reflect")
        left = m[4 + dy : 4 + dy + h, 4 + dx : 4 + dx + w] - avg
        right = m[4 - dy : 4 - dy + h, 4 - dx : 4 - dx + w] - avg
        candidate = np.maximum(np.minimum(left, right), np.minimum(-left, -right))
        if return_orientation:
            # При равенстве неотрицательных откликов сохраняется первый.
            direction[candidate > along] = k
        along = np.maximum(along, candidate)
    scores = {"mean": base, "sides": score, "along": along}
    return (scores, direction) if return_orientation else scores


def detect(score, t):
    # Дилатация нужна лишь для группировки, выход содержит исходные пиксели.
    raw = score >= t
    lab, n = nd.label(nd.maximum_filter(raw, size=3), np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    for j, (r, c) in enumerate(nd.find_objects(lab), 1):
        keep[j] = max(r.stop - r.start, c.stop - c.start) >= 24
    return raw & keep[lab]


def coverage(pred, axis):
    return float(nd.maximum_filter(pred, size=5)[axis].mean())


def export(i, folder):
    ims, ax, ln, spot, cross = scene(i, extra_masks=True)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for key, v in {
        **ims,
        "axis": ax,
        "truth_line": ln,
        "truth_spot": spot,
        "truth_cross_spot": cross,
    }.items():
        Image.fromarray(v).save(folder / f"{i:03d}_{key}.png")
