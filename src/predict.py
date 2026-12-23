"""Запуск на одном снимке без разметки и обучения."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from surface import ROOT, detect, response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path, help="Новый каталог результатов")
    parser.add_argument("--method", choices=["mean", "sides", "along"], default="along")
    args = parser.parse_args()
    threshold = json.loads((ROOT / "results/thresholds.json").read_text())[args.method]
    with Image.open(args.image) as f:
        gray = np.asarray(ImageOps.exif_transpose(f).convert("L"))
    mask = detect(response(gray)[args.method], threshold)
    preview = np.stack([gray] * 3, axis=-1)
    preview[mask] = [255, 65, 0]
    args.output.mkdir(parents=True, exist_ok=False)
    Image.fromarray(mask).save(args.output / "mask.png")
    Image.fromarray(preview).save(args.output / "overlay.png")
    report = dict(
        method=args.method,
        threshold=threshold,
        pixels=int(mask.sum()),
        rows=gray.shape[0],
        columns=gray.shape[1],
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
