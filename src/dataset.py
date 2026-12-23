"""Экспорт 720 согласованных групп в PNG. По умолчанию в data/SteelLines_Dataset.zip."""

import csv
import io
import sys
import zipfile
from pathlib import Path

from surface import ROOT, Image, design, np, scene


def main(dest):
    manifest = io.StringIO()
    writer = csv.DictWriter(
        manifest,
        fieldnames=[*design(0), "folder", "rows", "columns", "overlap_axis_pixels"],
    )
    writer.writeheader()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "x") as out:
        out.write(ROOT / "data/README.md", "README.md")
        for i in range(720):
            imgs, ax, line, spot, cross_spot = scene(i, extra_masks=True)
            assert np.any(ax & cross_spot) and not (line & spot).any()
            meta = design(i)
            name = f"{meta['split']}/{i:03d}"
            writer.writerow(
                dict(
                    **meta,
                    folder=name,
                    rows=ax.shape[0],
                    columns=ax.shape[1],
                    overlap_axis_pixels=(ax & cross_spot).sum(),
                )
            )
            for k, v in dict(
                **imgs,
                axis=ax,
                truth_line=line,
                truth_spot=spot,
                truth_cross_spot=cross_spot,
            ).items():
                buf = io.BytesIO()
                Image.fromarray(v).save(buf, format="PNG", compress_level=2)
                out.writestr(f"{name}/{k}.png", buf.getvalue())
        out.writestr("manifest.csv", manifest.getvalue())
    print(dest, dest.stat().st_size)


if __name__ == "__main__":
    main(
        Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/SteelLines_Dataset.zip"
    )
