"""Полная выборка для скачивания. Каждая группа содержит 10 массивов без потерь."""

import csv
import io
import zipfile

import numpy as np

from surface import CASES, ROOT, design, scene

MASKS = ("axis", "truth_line", "truth_spot", "truth_cross_spot")
BASE = ROOT / "data"


def read_scene(seed):
    if not 0 <= seed < 720:
        raise ValueError(seed)
    start = seed // 24 * 24
    filename = BASE / f"{start:03d}-{start + 23:03d}.npz"
    with np.load(filename, allow_pickle=False) as archive:
        values = archive[f"{seed:03d}"]
    return dict(zip(CASES + MASKS, values, strict=True))


def main():
    with (BASE / "manifest.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=[
                *design(0),
                "archive",
                "rows",
                "columns",
                "overlap_axis_pixels",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        for start in range(0, 720, 24):
            file = BASE / f"{start:03d}-{start + 23:03d}.npz"
            with zipfile.ZipFile(file, "w", compression=zipfile.ZIP_LZMA) as archive:
                for seed in range(start, start + 24):
                    ims, axis, line, area, cross = scene(seed, extra_masks=True)
                    images = np.stack(
                        [*(ims[k] for k in CASES), axis, line, area, cross]
                    )
                    buf = io.BytesIO()
                    np.save(buf, images, allow_pickle=False)
                    item = zipfile.ZipInfo(f"{seed:03d}.npy")
                    item.compress_type = zipfile.ZIP_LZMA
                    archive.writestr(item, buf.getvalue())
                    writer.writerow(
                        dict(
                            **design(seed),
                            archive=file.name,
                            rows=axis.shape[0],
                            columns=axis.shape[1],
                            overlap_axis_pixels=(axis & cross).sum(),
                        )
                    )
            print(file.name, file.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
