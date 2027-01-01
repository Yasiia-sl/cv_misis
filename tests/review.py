"""Проверка результатов исправленной статьи по отдельным сценам, заданиям и маскам."""

from pathlib import Path
import numpy as np
import pandas as pd
import json

root = Path(__file__).resolve().parents[1]
s = root / "steelpairs"
e = root / "experiments/results"


def read(p):
    return pd.read_csv(p)


t = read(e / "links.csv")
assert len(t) == 9600 and not t.duplicated(["seed", "method", "gap"]).any()


def pivot(gap, key):
    return t[t.gap == gap].pivot(index="seed", columns="method", values=key)


one = pivot(0, "best") >= 0.8
found = pivot(0, "coverage") >= 0.8
failed = found.raw & ~one.raw
assert [found.raw.sum(), one.raw.sum(), failed.sum()] == [265, 182, 83]
for name, row in read(e / "link_summary.csv").set_index("method").iterrows():
    assert [found[name].sum(), one[name].sum(), one.loc[failed, name].sum()] == [
        row.coverage80,
        row.one,
        row.recovered83,
    ]
    for g in [3, 6, 10]:
        m = pivot(g, "span")
        assert [m[name].sum(), m[m.raw == 0][name].sum()] == [
            row["gap" + str(g)],
            row["new" + str(g)],
        ]
assert [one.loc[failed, c].sum() for c in ["distance", "close", "contrast"]] == [
    56,
    24,
    23,
]
for name, row in read(e / "comparison.csv").set_index("method").iterrows():
    d = read(e / ("test_" + name + ".csv"))
    assert len(d) == 480 and [
        (d.coverage >= 0.8).sum(),
        (d.best >= 0.8).sum(),
        d.fp.sum(),
    ] == [row.axis80, row.one80, row.control_fp]
    assert np.isclose(d.dice.mean(), row.dice_mean)
for n, row in read(e / "severstal_pixels.csv").set_index("image").iterrows():
    with np.load(e / "masks" / f"{n}.npz") as ar:
        assert set(ar.files) == set(row.index)
        for k in row.index:
            assert ar[k].shape == (256, 1600) and ar[k].sum() == row[k]
p = read(s / "human_labels.csv")
a = json.loads((s / "SteelPairs_232.json").read_text())["answers"]
assert len(p) == len(a) == p.task.nunique() == 232 and p.frame.nunique() == 116
assert (p.task.astype(str).map(a) == p.human).all()
assert p.comparison.value_counts().to_dict() == {
    "agree": 210,
    "disagree": 21,
    "excluded": 1,
}
assert p[p.human == "invalid"].task.tolist() == [207]
for _, g in p.groupby("frame"):
    assert len(g) == 2 and g.x1.nunique() == g.y1.nunique() == 1
    assert set(g.proxy) == {0, 1} and np.ptp(g.distance.to_numpy()) <= 1
    assert np.allclose(g.distance, np.hypot(g.x1 - g.x2, g.y1 - g.y2))
with np.load(s / "bg_masks.npz") as masks:
    assert set(masks.files) == set(p.frame.astype(str))
d = read(s / "predictions.csv").merge(
    p[["task", "frame", "human"]], on=["task", "frame"], validate="many_to_one"
)
assert len(d) == 232 * 8 * 3 and not d.duplicated(["task", "method", "radius"]).any()
d = d[d.human != "invalid"].copy()
d["ok"] = d.human == d.pred
res = read(s / "scores.csv").query("series=='full'").set_index("method")
for name, row in res.iterrows():
    q = d[(d.method == name) & (d.radius == 0)]
    assert len(q) == 231
    assert [
        q.ok.sum(),
        ((q.pred == "join") & ~q.ok).sum(),
        ((q.pred == "separate") & ~q.ok).sum(),
        (q.pred == "missing").sum(),
    ] == [row.correct, row.false_join, row.false_break, row.missing]
    assert (q.groupby("frame").ok.sum() == 2).sum() == row.both_ok
assert res.loc[
    ["mean", "sides", "W9", "close", "contrast", "W3", "Frangi", "BGCrack"], "correct"
].tolist() == [87, 153, 161, 149, 162, 171, 102, 111]
assert d[d.method == "W3"].groupby("radius").ok.sum().to_dict() == {
    0: 171,
    4: 177,
    8: 173,
}
f = read(s / "frames.csv").query("n==2")
assert len(f) == 115 and (f.before == 2).sum() == 58 and (f.after == 2).sum() == 47
assert (f.before.eq(2) & f.after.lt(2) & f.dice_after.gt(f.dice_before)).sum() == 11
assert f[["dice_before", "dice_after"]].mean().round(3).tolist() == [0.555, 0.597]
print(
    "OK. 480 сцен, 7 кадров Северстали, 116 кадров NEU, 232 ручных ответа, 8 вариантов обработки."
)
