"""Парные проверки чувствительности для раздела IV статьи."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as nd

from surface import DIRECTIONS, ROOT, coverage, design, detect, response, scene

OUT = ROOT / "results"
THRESHOLD = json.loads((OUT / "thresholds.json").read_text())["along"]


def transitions():
    """Проверяем только оси, обнаруженные в обоих вариантах."""
    df = pd.read_csv(OUT / "continuity.csv").query("method == 'along'")
    w = df.pivot(index="seed", columns="case", values=["cover", "best"])
    eligible = (w.cover.line >= 0.8) & (w.cover.cross >= 0.8)
    g = w.best[eligible] >= 0.8
    print("Один фрагмент покрывает не менее 80 % оси (строки до, столбцы после)")
    print(pd.crosstab(g.line, g.cross))


def window_counts(truth, vertices, direction):
    """Число окон и пикселей, выходящих за номинальную маску линии."""
    y, x = np.where(vertices)
    dy, dx = np.sign(np.asarray(DIRECTIONS)[direction[y, x]]).T
    # Центральная полоса перпендикулярна направлению поперечного профиля.
    steps = np.arange(-4, 5)
    yy = y[:, None] + dx[:, None] * steps
    xx = x[:, None] - dy[:, None] * steps
    assert np.all((0 <= yy) & (yy < truth.shape[0]))
    assert np.all((0 <= xx) & (xx < truth.shape[1]))
    counts = (~truth[yy, xx]).sum(axis=1)
    return dict(vertices=len(y), mixed=int((counts > 0).sum()),
                off_line=int(counts.sum()))


def synthetic():
    controls, bends = [], []
    for seed in range(240, 720):
        meta = {}
        images, axis, truth, _, cross = scene(seed, extra_masks=True, bends=meta)
        scores, direction = response(images["cross"], return_orientation=True)
        empty = response(images["cross_control"])["along"]
        for threshold in (2.0, THRESHOLD):
            # Одна и та же ось на двух изображениях. Пиксели линии во втором
            # отсутствуют, но положение крупного дефекта и шум сохранены.
            line_hits = nd.maximum_filter(detect(scores["along"], threshold), 5)[axis]
            bg_hits = nd.maximum_filter(detect(empty, threshold), 5)[axis]
            controls.append(dict(seed=seed, threshold=threshold, n=int(axis.sum()),
                                 hits=int(line_hits.sum()), background=int(bg_hits.sum()),
                                 common=int((line_hits & bg_hits).sum())))
        if design(seed)["kind"] == "crack":
            vertices = meta["vertices"]
            assert np.all(axis[vertices]) and np.any(vertices)
            counts = window_counts(truth, vertices, direction)
            linear, ax2, _, _, area = scene(seed, extra_masks=True, straighten=True)
            assert np.array_equal(linear["cross_control"], images["cross_control"])
            assert np.array_equal(area, cross) and (ax2 & area).any()
            original = detect(scores["along"], THRESHOLD)
            straight = detect(response(linear["cross"])["along"], THRESHOLD)
            bends.append(dict(seed=seed, **counts, cover=coverage(original, axis),
                              straight_cover=coverage(straight, ax2)))
    c = pd.DataFrame(controls)
    b = pd.DataFrame(bends)
    c.to_csv(OUT / "background.csv", index=False)
    b.to_csv(OUT / "bends.csv", index=False)
    for value, a in c.groupby("threshold"):
        positive = a.hits / a.n >= 0.8
        control = a.background / a.n >= 0.8
        print("Порог", value, "контролей с попаданием", (a.background > 0).sum(),
              "среднее покрытие на контроле", (a.background / a.n).mean())
        print(pd.crosstab(positive, control))
        print("Критерий выполнен только при наличии линии", (positive & ~control).sum())
    print(b[["vertices", "mixed", "off_line"]].sum())
    print("Доля окон с фоном", b.mixed.sum() / b.vertices.sum())
    totals = b.groupby(b.cover >= 0.8)[["mixed", "vertices"]].sum()
    print("Доля окон с фоном по исходному результату", totals.mixed / totals.vertices)
    print(pd.crosstab(b.cover >= 0.8, b.straight_cover >= 0.8))


def shifted_annotations(folder):
    """Сдвигается только разметка, а детектор запускается один раз на снимок."""
    output = []
    for row in (ROOT / "cracklink/lines.txt").read_text().splitlines():
        _, img_id, *coords = row.split()
        xy = np.array([a.split(",") for a in coords], float) * 2.56
        with Image.open(next(folder.glob(f"{int(img_id):06d}.*"))) as photo:
            frame = np.array(photo.convert("L"))
        mask = Image.new("L", frame.shape[::-1])
        ImageDraw.Draw(mask).line(list(map(tuple, np.rint(xy).astype(int))), 1)
        y, x = np.nonzero(np.asarray(mask))
        prediction = detect(response(frame)["along"], THRESHOLD)
        near = nd.maximum_filter(prediction, 3)  # допуск один пиксель
        for dx, dy in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]:
            assert np.all((0 <= y + dy) & (y + dy < frame.shape[0]))
            assert np.all((0 <= x + dx) & (x + dx < frame.shape[1]))
            hits = near[y + dy, x + dx].sum()
            output.append(dict(image=int(img_id), dx=dx, dy=dy, n=len(x), hits=hits))
    pd.DataFrame(output).to_csv(OUT / "axis_offsets.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, help="Папка с 18 исходными фотографиями")
    args = parser.parse_args()
    transitions()
    if args.photos:
        shifted_annotations(args.photos)
    offsets = pd.read_csv(OUT / "axis_offsets.csv")
    print("Медианы при допуске в один пиксель")
    print((offsets.hits / offsets.n).groupby([offsets.dx, offsets.dy]).median())
    synthetic()


if __name__ == "__main__":
    main()
