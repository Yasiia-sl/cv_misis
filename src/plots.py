import matplotlib

from surface import ROOT, coverage, detect, nd, np, response, scene

matplotlib.use("Agg")
import json

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
out = ROOT / "figures"
results = ROOT / "results"
t = json.loads((results / "thresholds.json").read_text())
s = pd.read_csv(results / "scenes.csv")
navy = "#163e56"
teal = "#007765"
red = "#b74b1e"


def save(name):
    plt.savefig(
        out / (name + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.035,
        dpi=240,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close()


fig, axs = plt.subplots(2, 3, figsize=(5.1, 2.38))
for j, i in enumerate([508, 507]):
    ims, ax, ln, sp = scene(i)
    for k, key in enumerate(["line", "mixed", "cross"]):
        z = ims[key]
        m = detect(response(z)["along"], t["along"])
        u = axs[j, k]
        if z.shape[0] > z.shape[1]:
            z, m = z.T, m.T
        rgb = np.stack([z] * 3, axis=-1)
        ids, n = nd.label(m, np.ones((3, 3)))
        axis = ax.T if ax.shape[0] > ax.shape[1] else ax
        parts = [coverage(ids == v, axis) for v in range(1, n + 1)]
        rgb[m] = [255, 90, 8]
        rgb[ids == 1 + np.argmax(parts)] = [0, 58, 140]
        u.imshow(rgb, interpolation="nearest")
        c = float(s.query("seed==@i and method=='along' and case==@key").cover.iloc[0])
        u.set_title(
            f"{100 * c:.1f} / {100 * max(parts):.1f} %".replace(".", ","),
            pad=2,
            fontsize=9,
        )
        u.axis("off")
        if not k:
            u.text(-0.025, 0.5, "аб"[j], va="center", ha="right", transform=u.transAxes)
        print(i, key, c)
fig.subplots_adjust(left=0.04, right=1, top=0.95, bottom=0, hspace=0.24, wspace=0.04)
fig.savefig(out / "comparison.png", dpi=212, bbox_inches="tight", pad_inches=0.05)
save("paired")
fig, axs = plt.subplots(1, 2, figsize=(5, 1.8))
for i, (label, kind) in enumerate(
    [("Граница области", "edge"), ("Темная линия", "axis")]
):
    u = axs[i]
    xx = np.arange(-7, 8)
    yy = 165 - 65 * (xx >= 0) if not i else 165 - 65 * (abs(xx) <= 1)
    u.step(xx, yy, where="mid", color=navy, lw=1.6)
    u.scatter([-4, 0, 4], yy[[3, 7, 11]], c=[teal, red, teal], s=22, zorder=3)
    u.set_xticks([-4, 0, 4])
    u.set_yticks([100, 165])
    u.set_ylim(84, 186)
    u.set_title(label, fontsize=10, pad=1)
    if not i:
        u.set_ylabel("Яркость")
    u.set_xlabel("Смещение, пикс.")
fig.subplots_adjust(wspace=0.29)
save("profiles")
fig, ax = plt.subplots(figsize=(4.95, 2.24))
for method, offset, color, l, hatch in [
    ("mean", -0.245, navy, "А", ""),
    ("sides", 0, teal, "Б", "///"),
    ("along", 0.245, red, "В", ".."),
]:
    rows = s.query("case=='cross' and method==@method")
    v = rows.assign(ok=rows.cover >= 0.8).groupby("amplitude").ok.sum()
    bars = ax.bar(
        np.arange(3) + offset,
        v,
        width=0.22,
        color=color,
        hatch=hatch,
        edgecolor="white",
        label=l,
    )
    ax.bar_label(bars, padding=1, fontsize=8)
ax.set_xticks([0, 1, 2], ["12", "24", "48"])
ax.set_ylim(0, 187)
ax.set_yticks([0, 40, 80, 120, 160])
ax.set_ylabel("Линий из 160")
ax.set_xlabel("Заданная разность яркостей")
ax.legend(ncol=3, loc="upper left", frameon=False, borderpad=0, handlelength=1)
save("contrast")
fig, ax = plt.subplots(figsize=(5.1, 2.52))
data = (
    pd.read_csv(results / "photos.csv")
    .pivot(index="image", columns="method", values="cover")
    .sort_values("along")
)
for x, (_, r) in enumerate(data.iterrows()):
    ax.plot([x, x], [r.min() * 100, r.max() * 100], lw=1, color="#96a5ac")
for meth, col, mark, lab in [
    ("mean", navy, "x", "А"),
    ("sides", teal, "^", "Б"),
    ("along", red, "o", "В"),
]:
    ax.scatter(range(18), data[meth] * 100, color=col, s=18, marker=mark, label=lab)
ax.axhline(80, c="#555", ls="--", lw=0.8)
ax.set_xticks(np.arange(18), data.index.astype(str), rotation=90, fontsize=8)
ax.set_xlabel("Номер фотографии")
ax.set_ylabel("Покрытие оси, %")
ax.set_yticks(range(0, 101, 20))
ax.set_ylim(0, 105)
ax.legend(ncol=3, loc="lower right", frameon=False, handlelength=0.7, columnspacing=1.1)
save("photos")

# Два исходных варианта из тех же групп, что и на рисунке 4.
fig, axes = plt.subplots(2, 2, figsize=(5.1, 3.48))
for row, seed in enumerate([508, 507]):
    images, *_ = scene(seed)
    for col, case in enumerate(("mixed", "cross")):
        ax = axes[row, col]
        gray = images[case]
        if gray.shape[0] > gray.shape[1]:
            gray = gray.T
        ax.imshow(gray, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.axis("off")
        if not col:
            ax.text(
                -0.025,
                0.5,
                "аб"[row],
                va="center",
                ha="right",
                transform=ax.transAxes,
                fontsize=11,
            )
fig.subplots_adjust(left=0.04, right=1, top=1, bottom=0, hspace=0.02, wspace=0.03)
save("inputs")
