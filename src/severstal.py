"""Исключение наименьшей компоненты в масках одного класса из разметки Severstal."""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[1]


def masks(path):
    with open(path, encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            code = row["EncodedPixels"].strip()
            if code in ("", "-1"):
                continue
            if "ImageId_ClassId" in row:
                name, cl = row["ImageId_ClassId"].rsplit("_", 1)
            else:
                name, cl = row["ImageId"], row["ClassId"]
            runs = np.fromstring(code, sep=" ", dtype=int).reshape(-1, 2)
            start = runs[:, 0] - 1
            stop = start + runs[:, 1]
            assert start[0] >= 0 and stop[-1] <= 256 * 1600
            assert np.all(stop > start) and np.all(start[1:] >= stop[:-1])
            delta = np.zeros(256 * 1600 + 1, dtype=np.int8)
            delta[start] = 1
            delta[stop] -= 1
            yield (
                name,
                int(cl),
                np.cumsum(delta[:-1], dtype=np.int8).reshape(1600, 256).T.copy(),
            )


def run(path):
    rows = []
    for name, cl, m in masks(path):
        labels, n = label(m, np.ones((3, 3)))
        sizes = np.bincount(labels.ravel())[1:]
        area = int(sizes.sum())
        lost = score = ""
        if n >= 2:
            lost = int(sizes.min())
            score = 2 * (area - lost) / (2 * area - lost)
        rows.append((name, cl, n, area, lost, score))
    with open(ROOT / "results/severstal.csv", "w", encoding="utf-8", newline="") as dst:
        w = csv.writer(dst, lineterminator="\n")
        w.writerow(["image", "class_id", "components", "area", "lost", "dice"])
        w.writerows(rows)
    print(
        len(rows),
        sum(r[2] >= 2 for r in rows),
        sum(r[2] >= 2 and r[-1] > 0.95 for r in rows),
    )


if __name__ == "__main__":
    run(sys.argv[1])
