"""Иллюстрации статьи из исходных фотографий и рассчитанных масок."""

import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from surface import response, detect
from link import closing

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments/results"
F = ROOT / "figures"
F.mkdir(exist_ok=True, parents=True)
plt.rcParams.update(
    {
        "font.size": 8,
        "font.family": "DejaVu Sans",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "pdf.fonttype": 42,
        "axes.labelcolor": "#152b38",
        "xtick.color": "#122e3e",
        "ytick.color": "#122e3e",
        "axes.edgecolor": "#758886",
    }
)


def save(f, name):
    f.savefig(
        F / (name + ".pdf"),
        dpi=325,
        bbox_inches="tight",
        pad_inches=0.024,
        metadata={"Creator": "SteelLines"},
    )
    plt.close(f)


def shot(ax, img, mask=None):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="none")
    if mask is not None:
        z = np.zeros((*mask.shape, 4))
        z[mask] = [0.0, 0.78, 0.86, 0.92]
        ax.imshow(z, interpolation="none")
    ax.axis("off")


def severstal(path):
    f, axes = plt.subplots(
        3, 2, figsize=(3.45, 2.38), gridspec_kw={"wspace": 0.025, "hspace": 0.045}
    )
    for j, (fn, sl) in enumerate(
        [
            ("2cd524ca5", np.s_[108:248, 908:1223]),
            ("2cdb702b8", np.s_[112:252, 998:1313]),
        ]
    ):
        im = np.asarray(Image.open(path / (fn + ".webp")).convert("L"))
        with np.load(RES / "masks" / f"{fn}.npz") as ar:
            for i, k in enumerate([None, "along", "bg"]):
                shot(axes[i, j], im[sl], ar[k][sl] if k else None)
    for i, typ in enumerate(["Снимок", "Способ В", "BGCrack"]):
        axes[i, 0].text(
            -0.04,
            0.5,
            typ,
            fontsize=7.6,
            va="center",
            ha="right",
            rotation=90,
            transform=axes[i, 0].transAxes,
        )
    save(f, "severstal")


def show(id, folder):
    rows = pd.read_csv(ROOT / "steelpairs/human_labels.csv").query("frame==@id")
    a = rows.query("human=='join'").iloc[0]
    b = rows.query("human=='separate'").iloc[0]
    pts = np.array([(a.x1, a.y1), (a.x2, a.y2), (b.x2, b.y2)], int)
    width = int(max(52, np.ptp(pts, axis=0).max() + 24))
    x, y = np.clip((pts.max(axis=0) + pts.min(axis=0) - width) // 2, 0, 200 - width)
    sl = np.s_[y : y + width, x : x + width]
    im = np.asarray(Image.open(folder / "img" / (a["name"] + ".jpg")).convert("L"))
    m = detect(response(im)["along"], 6.5)
    add = closing(m) & ~m
    f, axes = plt.subplots(1, 3, figsize=(3.47, 1.35), gridspec_kw={"wspace": 0.03})
    for j, ax in enumerate(axes):
        shot(ax, im[sl], m[sl] if j else None)
        if j == 2:
            color = np.zeros((width, width, 4))
            color[add[sl]] = [1, 0.27, 0.03, 1]
            ax.imshow(color, interpolation="none")
        for k, (u, v) in enumerate(pts):
            ax.plot(
                u - x,
                v - y,
                marker=["o", "s", "^"][k],
                ms=4.4,
                mec="black",
                mew=1.6,
                mfc="none",
            )
            ax.plot(
                u - x,
                v - y,
                marker=["o", "s", "^"][k],
                ms=4.4,
                mec="#fff362",
                mew=0.85,
                mfc="none",
            )
        ax.set_title(["Снимок", "Способ В", "Замыкание"][j], fontsize=7.6, pad=3)
    save(f, "case" + str(id))


if __name__ == "__main__":
    severstal(Path(sys.argv[1]))
    for id in map(int, sys.argv[3:] or [45, 49]):
        show(id, Path(sys.argv[2]))
