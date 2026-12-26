"""Проверка арифметики статьи и примеров, без загрузки обученных моделей."""

import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from continuity import best_component
from pack import read_scene
from surface import coverage, detect, nd, response, scene

out = root / "results"


def read(name):
    return pd.read_csv(out / (name + ".csv"))


t = json.loads((out / "thresholds.json").read_text())
s = read("scenes")
c = read("calibration")
assert set(c.seed) == set(range(240)) and set(s.seed) == set(range(240, 720))
assert len(s) == 8640 and not s.duplicated(["seed", "method", "case"]).any()
for name, g in c.groupby("method"):

    def valid(h):
        return all((d.last_alert >= h).mean() <= 0.05 for _, d in g.groupby("case"))

    assert valid(t[name]) and not valid(t[name] - 0.5)
for method, l, m, k, fp in [
    ("mean", 106, 106, 104, 51),
    ("sides", 247, 247, 244, 28),
    ("along", 281, 281, 265, 39),
]:
    rows = s[s.method == method]
    assert rows[rows.cover.isna()].alert.sum() == fp
    a = rows.pivot(index="seed", columns="case", values="cover")
    assert np.allclose(a.line, a.mixed)
    assert list((a[["line", "mixed", "cross"]] >= 0.8).sum()) == [l, m, k]
assert ((a.line >= 0.8) & (a.cross < 0.8)).sum() == 17 and (
    (a.line < 0.8) & (a.cross >= 0.8)
).sum() == 1
q = read("tradeoff")
assert list(q[q.cover.isna()].groupby("threshold").alert.sum()) == [
    1440,
    1440,
    1421,
    1238,
    1009,
    744,
    402,
    147,
    76,
    39,
]
assert list(q[q.cover >= 0.8].groupby("threshold").size()) == [
    458,
    447,
    430,
    396,
    374,
    353,
    324,
    300,
    284,
    265,
]
z = read("zones")
j = z[z.method == "along"].groupby(["zone", "case"]).cover.mean().unstack()
assert np.allclose(100 * (j.cross - j.line), [-8.3441, -0.7737, -2.0586], atol=0.0001)
sums = (
    z[z.case != "cross_control"]
    .groupby(["method", "case", "seed"])[["hits", "pixels"]]
    .sum()
)
assert np.allclose(
    sums.hits / sums.pixels,
    s.set_index(["method", "case", "seed"]).loc[sums.index, "cover"],
)
p = read("photos")
assert (p.cover >= 0.8).groupby(p.method).sum().to_dict() == {
    "along": 11,
    "sides": 8,
    "mean": 5,
}
f = read("links")
for m, yes, no in [("mean", 1072, 2144), ("RF", 261, 261), ("Photo", 731, 163)]:
    assert f[f.kind == "true"][m].sum() == yes and f[f.kind != "true"][m].sum() == no
fig = root / "figures"
assert np.asarray(Image.open(fig / "miss_mask.png")).sum() == 51323
assert np.asarray(Image.open(fig / "both_mask.png")).sum() == 53653
mask = np.zeros((32, 40), float)
mask[14, 4:15] = 1
mask[14, 17:28] = 1
assert np.array_equal(detect(mask, 0.5), mask.astype(bool))
for i in [241, 250, 262, 283, 508, 507]:
    ims, ax, *_ = scene(i)
    for case in ("line", "mixed", "cross"):
        for method, r in response(ims[case]).items():
            hit = detect(r, t[method])
            row = s[(s.seed == i) & (s.case == case) & (s.method == method)].iloc[0]
            assert np.isclose(coverage(hit, ax), row.cover) and hit.sum() == row.pixels
            # Пересчет покрытия для каждого отдельного фрагмента без оптимизации.
            if case != "mixed":
                labels, n = nd.label(hit, np.ones((3, 3)))
                best = max([0] + [coverage(labels == k, ax) for k in range(1, n + 1)])
                assert np.isclose(best_component(hit, ax), best)
sev = read("severstal")
assert len(sev) == 7095 and sev.image.nunique() == 6666
multi = sev.query("components>1")
assert len(multi) == 4620 and (multi.dice > 0.95).sum() == 1777
assert np.allclose(
    multi.dice, 2 * (multi.area - multi.lost) / (2 * multi.area - multi.lost)
)
assert sev.query("components==1").dice.isna().all()
h = read("continuity")
assert len(h) == 2880 and (h.best <= h.cover).all()
idx = ["seed", "case", "method"]
assert not h.duplicated(idx).any()
assert np.allclose(h.cover, s.set_index(idx).loc[h.set_index(idx).index].cover)
for method, l, k in [("mean", 78, 60), ("sides", 203, 149), ("along", 221, 182)]:
    w = h[h.method == method].pivot(
        index="seed", columns="case", values=["cover", "best"]
    )
    assert list((w.best[["line", "cross"]] >= 0.8).sum()) == [l, k]
common = w[w.cover.min(axis=1) >= 0.8]
assert (
    len(common) == 264
    and ((common.best.line >= 0.8) & (common.best.cross < 0.8)).sum() == 38
)
# На каком числе пар покрытие одним фрагментом выросло до порога?
assert ((common.best.line < 0.8) & (common.best.cross >= 0.8)).sum() == 0
assert ((w.cover.cross >= 0.8) & (w.best.cross < 0.8)).sum() == 83
assert (
    w.cover.loc[508, "cross"] == 1 and round(w.best.loc[508, "cross"] * 100, 1) == 53.3
)
assert round(w.cover.loc[507, "cross"] * 100, 1) == 72
assert list(q[q.cover.ge(0.8) & q.amplitude.eq(12)].groupby("threshold").size()) == [
    139,
    128,
    113,
    87,
    77,
    73,
    56,
    41,
    28,
    16,
]
cross = s.query("case=='cross'")
assert cross.query("cover>=.9").groupby("method").size().loc[
    ["along", "sides"]
].tolist() == [238, 238]
assert cross.query("method=='along' and cover>=.8").groupby("kind").size().tolist() == [
    122,
    143,
]
assert read("intervals").query("effect=='edge'")[["delta_pp", "lower", "upper"]].round(
    2
).values.tolist() == [[-8.34, -10.03, -6.62]]
pp = read("paired_photos").query("case=='original' and method=='along'")
assert (100 * pp.groupby("radius").cover.median().loc[[1, 2]]).round(1).tolist() == [
    70.8,
    87.3,
]
pairs = pd.read_csv(root / "cracklink/pairs.csv")
assert len(pairs) == len(f) == 3240 and pairs.groupby("fold").id.nunique().tolist() == [
    6,
    6,
    6,
]
assert pairs.groupby("id").fold.nunique().max() == 1
assert (f.groupby(["id", "trial"]).kind.nunique() == 3).all()
g = ["d", "r", "q", "low", "high", "align"]
assert np.array_equal(
    pairs.query("kind=='true'")[g].values, pairs.query("kind=='both'")[g].values
)
assert (100 * f.query("kind=='true'").groupby("gap").Photo.mean()).round(
    1
).tolist() == [74.0, 73.7, 63.9, 60.0]
assert list(f.query("kind=='true'").groupby("gap").size()) == [250, 274, 266, 290]
assert f.query("kind=='end'").RF.sum() == 0 and f.query("kind=='both'").RF.sum() == 261
if "--data" in sys.argv:
    manifest = pd.read_csv(root / "data/manifest.csv")
    assert manifest.seed.tolist() == list(range(720))
    for row in manifest.itertuples():
        ims, ax, ln, spot, cross_area = scene(row.seed, extra_masks=True)
        assert (
            ax.shape == (row.rows, row.columns)
            and (ax & cross_area).sum() == row.overlap_axis_pixels
        )
        stored = read_scene(row.seed)
        for k, img in dict(
            **ims, axis=ax, truth_line=ln, truth_spot=spot, truth_cross_spot=cross_area
        ).items():
            assert np.array_equal(stored[k], img), (row.seed, k)
    print("4320 изображений и 2880 масок совпадают с генератором")
if len(sys.argv) > 1 and sys.argv[1] != "--data":
    with zipfile.ZipFile(sys.argv[1]) as archive:
        assert archive.testzip() is None
        index = pd.read_csv(archive.open("manifest.csv"))
        assert len(index) == 720 and len(archive.namelist()) == 7202
        for item in index.itertuples():
            imgs, ax, line, spot, cross = scene(item.seed, extra_masks=True)
            for key, im in dict(
                **imgs,
                axis=ax,
                truth_line=line,
                truth_spot=spot,
                truth_cross_spot=cross,
            ).items():
                assert np.array_equal(
                    im,
                    np.asarray(
                        Image.open(io.BytesIO(archive.read(f"{item.folder}/{key}.png")))
                    ),
                )
        print("7200 PNG OK")
false_pairs = f[f.kind != "true"]
assert false_pairs.groupby("gap").Photo.sum().tolist() == [43, 44, 40, 36]
assert (~f[f.kind == "both"].Photo).sum() == 943
assert round(100 * (1 - 163 / 261), 1) == 37.5 and round(731 / 261, 1) == 2.8
# В заключении приведены доли по каждому виду пары, а не по всей выборке.
assert len(f.query("kind=='true'")) == 1080 and len(false_pairs) == 2160
for rows, rates in [(f[f.kind == "true"], [24.2, 67.7]), (false_pairs, [12.1, 7.5])]:
    assert (100 * rows[["RF", "Photo"]].mean()).round(1).tolist() == rates
decisions = f.pivot(index=["id", "trial"], columns="kind", values="RF")
assert (decisions["true"] == decisions["both"]).all()

# Связность сравнивается только для линий, найденных на обоих изображениях.
before = common.best.line >= 0.8
after = common.best.cross >= 0.8
assert pd.crosstab(before, after).values.tolist() == [[44, 0], [38, 182]]

# Сравнение покрытия на одной и той же оси с линией и без нее.
bg = read("background")
assert not bg.duplicated(["seed", "threshold"]).any() and len(bg) == 960
assert (bg.common.between(0, bg.background) & (bg.common <= bg.hits)).all()
assert (bg.hits + bg.background - bg.common <= bg.n).all()
for level, near, total, on_both, only in [(2, 479, 458, 238, 220), (6.5, 3, 265, 0, 265)]:
    group = bg[bg.threshold == level].set_index("seed").sort_index()
    ref = q[(q.threshold == level) & (q.case == "cross")].set_index("seed").sort_index()
    assert group.index.tolist() == ref.index.tolist() == list(range(240, 720))
    assert np.allclose(group.hits / group.n, ref.cover)
    line = group.hits / group.n >= 0.8
    control = group.background / group.n >= 0.8
    assert (group.background > 0).sum() == near and line.sum() == total
    assert control.sum() == (line & control).sum() == on_both
    assert (line & ~control).sum() == only

# Каждая модельная трещина сравнивается с отрезком на том же фоне.
b = read("bends").set_index("seed").sort_index()
ref = cross.query("method=='along' and kind=='crack'").set_index("seed").sort_index()
assert len(b) == 240 and b.index.equals(ref.index) and np.allclose(b.cover, ref.cover)
assert (b.mixed.between(0, b.vertices) & b.off_line.between(b.mixed, 8 * b.mixed)).all()
assert b.mixed.sum() == 7588 and b.vertices.sum() == 8286
totals = b.groupby(b.cover >= 0.8)[["mixed", "vertices"]].sum()
assert (100 * totals.mixed / totals.vertices).round(1).tolist() == [94.9, 88.4]
assert pd.crosstab(b.cover >= 0.8, b.straight_cover >= 0.8).values.tolist() == [
    [94, 24], [2, 120]
]
# Для каждого снимка сохранены исходное положение оси и четыре сдвига.
off = read("axis_offsets")
assert not off.duplicated(["image", "dx", "dy"]).any()
assert len(off) == 90 and off.hits.between(0, off.n).all()
assert (off.groupby("image").n.nunique() == 1).all()
cov = (off.hits / off.n).groupby([off.dx, off.dy])
assert (cov.size() == 18).all()
assert (100 * cov.median()).round(1).to_dict() == {
    (-1, 0): 67.2, (0, -1): 72.4, (0, 0): 70.8, (0, 1): 68.8, (1, 0): 68.5
}
zero = off.query("dx == 0 and dy == 0").set_index("image").sort_index()
ref = pp[pp.radius == 1].set_index("image").sort_index()
assert zero.index.equals(ref.index) and np.allclose(zero.hits / zero.n, ref.cover)
assert round(100 * (cov.median() - cov.median().loc[0, 0]).abs().max(), 1) == 3.6

# Рисунки статьи и исходные снимки должны соответствовать описанию в README.
tex = (root / "article.tex").read_text(encoding="utf-8")
files = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", tex)
assert files and all((root / file).is_file() for file in files)
assert files[0] == "figures/severstal_details.png"
assert {"2e2f5467c.jpg", "2d61e4f9f.jpg", "2cfa58247.jpg", "2cd524ca5.jpg"} <= set(sev.image)
citations = re.findall(r"\\cite\{([^}]+)\}", tex)
assert list(dict.fromkeys(citations)) == re.findall(r"\\bibitem\{([^}]+)\}", tex)
print("SteelLines OK")
