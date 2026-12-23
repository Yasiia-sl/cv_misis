"""Проверка связей между заданными фрагментами. Использованы снимки без добавленного шума."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "cracklink"
norm = np.linalg.norm


def unit(x):
    return x / max(1e-10, norm(x))


def pathlength(p):
    return norm(np.diff(p, axis=0), axis=1).sum()


def geo(a, b):
    v = b[0] - a[-1]
    u = unit(v)
    l, h = map(pathlength, [a, b])
    x = unit(a[-1] - a[-12])
    y = unit(b[11] - b[0])
    return [
        norm(v),
        2 * norm(v) / (l + h),
        min(l, h) / max(l, h),
        min(x @ u, y @ u),
        max(x @ u, y @ u),
        x @ y,
    ]


def visual(img, a, b):
    v = b - a
    u = unit(v)
    n = np.array([-u[1], u[0]])
    grid = (
        a
        + np.linspace(0.1, 0.9, 24)[:, None, None] * v
        + np.arange(-10, 11)[None, :, None] * n
    )
    z = map_coordinates(
        img, grid[:, :, ::-1].transpose(2, 0, 1), order=1, mode="reflect"
    )
    c = (z[:, :4].mean(1) + z[:, -4:].mean(1)) / 2 - z[:, 7:14].min(1)
    return [c.mean(), np.median(c), np.mean(c > 5), z[:, 7:14].mean(), z.std()]


def extract():
    rows = []
    for line in (DATA / "lines.txt").read_text().splitlines():
        g, i, *coords = line.split()
        i = int(i)
        g = int(g)
        p = np.array([v.split(",") for v in coords], float) * 2.56
        s = np.r_[0, np.cumsum(norm(np.diff(p, axis=0), axis=1))]
        p = np.column_stack([np.interp(np.arange(0, s[-1], 1), s, v) for v in p.T])
        img = np.array(
            Image.open(next((DATA / "photos").glob("%06d.*" % i))).convert("L"), float
        )
        rng = np.random.default_rng(i)
        rng.normal(
            size=img.shape
        )  # Сохранить последовательность исходного эксперимента.
        m = gaussian_filter(img, 1)
        for j in range(60):
            gap = int(rng.choice([10, 20, 40, 60]))
            k = rng.integers(25, len(p) - gap - 25)
            a = p[: k + 1]
            b = p[k + gap :]
            u = unit(b[0] - a[-1])
            off = np.array([-u[1], u[0]]) * rng.choice([-1, 1]) * rng.uniform(6, 16)
            for kind, x, y in [
                ("true", a, b),
                ("end", a, b + off),
                ("both", a + off, b + off),
            ]:
                rows.append(
                    [
                        g,
                        i,
                        j,
                        gap,
                        kind,
                        *np.round(geo(x, y), 8),
                        *visual(m, x[-1], y[0]),
                    ]
                )
    D = pd.DataFrame(
        rows,
        columns="fold id trial gap kind d r q low high align contrast median fraction intensity sd".split(),
    )
    return D


def classify(frame):
    geometry = list(frame.columns[5:11])
    both = list(frame.columns[5:])
    predictions = []
    for group in range(3):
        train = frame[frame.fold == (group + 1) % 3]
        test = frame[frame.fold == group].copy()
        assert set(train.id).isdisjoint(test.id)
        test["mean"] = test.r < 1
        for key, features in [("RF", geometry), ("Photo", both)]:
            model = RandomForestClassifier(
                n_estimators=150, max_depth=6, random_state=42
            )
            model.fit(train[features], train.kind == "true")
            test[key] = model.predict(test[features])
        predictions.append(
            test[["fold", "id", "trial", "gap", "kind", "mean", "RF", "Photo"]]
        )
    return pd.concat(predictions, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Заново вычислить признаки при наличии оригинальных фотографий",
    )
    args = parser.parse_args()
    file = DATA / "pairs.csv"
    if args.extract:
        extract().to_csv(file, index=False)
    pairs = pd.read_csv(file, float_precision="round_trip")
    result = classify(pairs)
    result.to_csv(ROOT / "results/links.csv", index=False)
    print(result.groupby("kind")[["mean", "RF", "Photo"]].sum())


if __name__ == "__main__":
    main()
