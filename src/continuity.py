"""Сравнение покрытия всей маской и одной связной компонентой ее исходных пикселей."""

import json

import numpy as np
import pandas as pd
from scipy import ndimage as nd

from surface import ROOT, coverage, detect, response, scene


def best_component(mask, axis):
    labels, n = nd.label(mask, np.ones((3, 3)))
    if not n:
        return 0.0
    # Для каждой точки оси учитываем каждую метку из квадрата 5 x 5 только один раз.
    neighbors = np.lib.stride_tricks.sliding_window_view(np.pad(labels, 2), (5, 5))[
        axis
    ]
    ids = np.sort(neighbors.reshape(len(neighbors), 25), axis=1)
    hits = ids[np.diff(ids, axis=1, prepend=0) > 0]
    return np.bincount(hits, minlength=n + 1)[1:].max() / len(ids)


def main():
    thresholds = json.loads((ROOT / "results/thresholds.json").read_text())
    rows = []
    for i in range(240, 720):
        ims, axis, *_ = scene(i)
        for key in ("line", "cross"):
            for method, r in response(ims[key]).items():
                det = detect(r, thresholds[method])
                rows.append(
                    [i, key, method, coverage(det, axis), best_component(det, axis)]
                )
    d = pd.DataFrame(rows, columns=["seed", "case", "method", "cover", "best"])
    d.to_csv(ROOT / "results/continuity.csv", index=False)
    print(
        d.assign(full=d.cover >= 0.8, one=d.best >= 0.8)
        .groupby(["method", "case"])[["full", "one"]]
        .sum()
    )


if __name__ == "__main__":
    main()
