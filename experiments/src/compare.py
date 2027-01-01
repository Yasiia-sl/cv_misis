"""Одинаковая калибровка порогов и оценка на одних и тех же фонах."""

import json, sys
import numpy as np
from PIL import Image
import pandas as pd
from skimage.filters import frangi
from surface import ROOT, detect, scene, response, coverage
from metric import best_component
from link import join, options

OUT = ROOT / "results"
CACHE = ROOT / "cache"
MASK = OUT / "masks"


def classic(im):
    x = im.astype(np.float32)
    return np.maximum(
        *[
            frangi(x, sigmas=[1, 2], beta=0.5, gamma=10, black_ridges=v)
            for v in (True, False)
        ]
    )


def score(name, img, i, key):
    if name == "frangi":
        return classic(img)
    if name == "bg":
        return np.load(CACHE / f"{i}_{key}.npy")
    return response(img)[name]


def calibrate(name):
    # Максимальный порог сетки с шагом 0.0001, при котором еще есть отклик.
    out = []
    for i in range(240):
        imgs = scene(i)[0]
        for k in ("clean", "spot"):
            z = score(name, imgs[k], i, k)
            lo = 0
            hi = 10001
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if detect(z, mid / 10000).any():
                    lo = mid
                else:
                    hi = mid
            out.append((i, k, lo))
    df = pd.DataFrame(out, columns=["seed", "case", "last_index"])
    df.to_csv(OUT / f"calibration_{name}.csv", index=False)
    t = max(np.sort(g.last_index)[-13] + 1 for _, g in df.groupby("case")) / 10000
    print(name, "порог", t, flush=True)
    return float(t)


def compare(name):
    t = {"mean": 15.0, "sides": 10.0, "along": 6.5}.get(name)
    if t is None:
        t = calibrate(name)
    (OUT / f"t_{name}.json").write_text(json.dumps({name: t}) + "\n")
    rows = []
    for i in range(240, 720):
        images, ax, ln, _ = scene(i)
        z = detect(score(name, images["cross"], i, "cross"), t)
        control = detect(score(name, images["cross_control"], i, "cross_control"), t)
        dice = 2 * (ln & z).sum() / (ln.sum() + z.sum())
        rows.append(
            (i, name, coverage(z, ax), best_component(z, ax), int(control.any()), dice)
        )
    d = pd.DataFrame(rows, columns=["seed", "method", "coverage", "best", "fp", "dice"])
    d.to_csv(OUT / f"test_{name}.csv", index=False)
    print(
        name,
        (d.coverage >= 0.8).sum(),
        (d.best >= 0.8).sum(),
        d.fp.sum(),
        d.dice.mean(),
        flush=True,
    )


def all_results(folder):
    ts = {}
    parts = []
    for name in ["mean", "sides", "along", "frangi", "bg"]:
        ts.update(json.loads((OUT / f"t_{name}.json").read_text()))
        parts.append(pd.read_csv(OUT / f"test_{name}.csv"))
    rows = []
    for p in parts:
        rows.append(
            [
                p.method[0],
                ts[p.method[0]],
                (p.coverage >= 0.8).sum(),
                (p.best >= 0.8).sum(),
                p.fp.sum(),
                p.dice.mean(),
            ]
        )
    d = pd.DataFrame(
        rows,
        columns=["method", "threshold", "axis80", "one80", "control_fp", "dice_mean"],
    )
    print(d.to_string(index=False))
    d.to_csv(OUT / "comparison.csv", index=False)
    threshold = json.loads((OUT / "link.json").read_text())["min_contrast"]
    MASK.mkdir(exist_ok=True)
    real = []
    for path in sorted(folder.glob("*.webp")):
        img = np.asarray(Image.open(path).convert("L"))
        scores = response(img)
        scores["frangi"] = classic(img)
        scores["bg"] = np.load(CACHE / (path.stem + ".npy"))
        pred = {name: detect(z, ts[name]) for name, z in scores.items()}
        pred["contrast"] = join(
            pred["along"], options(pred["along"], scores["sides"]), threshold
        )
        np.savez_compressed(MASK / (path.stem + ".npz"), **pred)
        real.append(dict(image=path.stem, **{a: b.sum() for a, b in pred.items()}))
        print(path.stem, flush=True)
    pd.DataFrame(real).to_csv(OUT / "severstal_pixels.csv", index=False)


if __name__ == "__main__":
    from pathlib import Path

    if sys.argv[1] == "all":
        all_results(Path(sys.argv[2]))
    else:
        for name in sys.argv[1:]:
            compare(name)
