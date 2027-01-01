"""Итоги по ручным ответам и отдельное сравнение с готовыми масками BGCrack."""

from pathlib import Path
import numpy as np, pandas as pd, json
from scipy import ndimage as ndi
from scipy.stats import binomtest

r = Path(__file__).resolve().parent


def read(n):
    return pd.read_csv(r / (n + ".csv"))


def unique(pairs):
    assert len(dict(pairs)) == len(pairs)
    return dict(pairs)


d = json.loads((r / "SteelPairs_232.json").read_text(), object_pairs_hook=unique)
a = d["answers"]
assert d["dataset"] == "SteelPairs-v1" and set(a) == set(map(str, range(1, 233)))
p = (
    read("pairs")
    .merge(
        read("sources")[["id", "name"]],
        left_on="frame",
        right_on="id",
        validate="many_to_one",
    )
    .drop(columns="id")
)
p["human"] = p.task.astype(str).map(a)
assert p.human.value_counts().to_dict() == {"join": 129, "separate": 102, "invalid": 1}
p["mask_label"] = p.proxy.map({1: "join", 0: "separate"})
p["comparison"] = np.where(
    p.human == "invalid",
    "excluded",
    np.where(p.human == p.mask_label, "agree", "disagree"),
)
p.to_csv(r / "human_labels.csv", index=False)
p[p.comparison != "agree"].to_csv(r / "review.csv", index=False)
v = p[p.human != "invalid"]
t = read("predictions").query("radius==0").copy()
assert not t.duplicated(["task", "method"]).any()
print(pd.crosstab(p.human, p.mask_label))
m = t.merge(v, on=["frame", "task"], validate="many_to_one")
m["ok"] = m.human == m.pred
m["error"] = np.select(
    [m.ok, m.pred == "missing", m.pred == "join"],
    ["correct", "missing", "false_join"],
    "false_break",
)
m.to_csv(r / "decisions.csv", index=False)
rows = []
for sub, df in [("full", m), ("common", m[m.frame <= 120])]:
    for k, g in df.groupby("method"):
        f = g.groupby("frame").agg(
            n=("ok", "size"), ok=("ok", "all"), distinct=("human", "nunique")
        )
        rows.append(
            [
                sub,
                k,
                len(g),
                g.ok.sum(),
                100 * g.ok.mean(),
                (g.error == "false_join").sum(),
                (g.error == "false_break").sum(),
                (g.error == "missing").sum(),
                (f.n == 2).sum(),
                ((f.n == 2) & f.ok).sum(),
                (f.distinct == 2).sum(),
                ((f.distinct == 2) & f.ok).sum(),
            ]
        )
s = pd.DataFrame(
    rows,
    columns="series method n correct percent false_join false_break missing frames_two both_ok frames_opposite both_ok_opposite".split(),
)
assert (s.correct + s.false_join + s.false_break + s.missing == s.n).all()
s.to_csv(r / "scores.csv", index=False)
print(s.round(2).to_string(index=False))
z = m[m.method.isin(["W9", "close"])].pivot(
    index=["frame", "task"], columns="method", values=["ok", "dice"]
)
f = z.ok.groupby("frame").sum().astype(int)
f.columns = ["before", "after"]
f["n"] = z.groupby("frame").size()
f["dice_before"] = z.dice.W9.groupby("frame").first().astype(float)
f["dice_after"] = z.dice.close.groupby("frame").first().astype(float)
f["conflict"] = (f.before == 2) & (f.after < 2) & (f.dice_before < f.dice_after)
assert f.conflict.sum() == 11
f.to_csv(r / "frames.csv")
g = f[f.n == 2]
print(pd.crosstab(g.before, g.after))
win = ((g.before < 2) & (g.after == 2)).sum()
loss = ((g.before == 2) & (g.after < 2)).sum()
print("Точный критерий Мак-Немара", binomtest(win, win + loss).pvalue)
for k in ["W9", "close", "W3"]:
    print(k, pd.crosstab(m[m.method == k].human, m[m.method == k].pred))
print(
    "valid groups",
    v.groupby("frame").human.apply(lambda x: " ".join(sorted(x))).value_counts(),
)
