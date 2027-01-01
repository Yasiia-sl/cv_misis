"""Подсчет по техническим меткам либо по отдельному файлу наблюдателя."""

from pathlib import Path
import pandas as pd, sys, json

r = Path(__file__).resolve().parent
p = pd.read_csv(r / "pairs.csv")
human = len(sys.argv) > 1
if human:
    d = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    assert d["dataset"] == "SteelPairs-v1"
    p["label"] = p.task.astype(str).map(d["answers"])
    print(p.label.fillna("pending").value_counts())
    p = p[p.label.isin(["join", "separate"])]
else:
    p["label"] = p.proxy.map({1: "join", 0: "separate"})
data = pd.read_csv(r / "predictions.csv").merge(
    p, on=["frame", "task"], validate="many_to_one"
)
rows = []
for (method, radius), f in data.groupby(["method", "radius"]):
    yes = f.label == "join"
    link = f.pred == "join"
    sep = f.pred == "separate"
    ok = f.label == f.pred
    g = (
        f.assign(ok=ok)
        .groupby("frame")
        .agg(
            n=("task", "size"),
            different=("label", "nunique"),
            correct=("ok", "sum"),
            dice=("dice", "first"),
        )
    )
    matched = g[g.different == 2]
    rows.append(
        [
            method,
            radius,
            len(f),
            yes.sum(),
            (link & yes).sum(),
            (~yes).sum(),
            (link & ~yes).sum(),
            (sep & ~yes).sum(),
            (~(link | sep)).sum(),
            len(matched),
            (matched.correct == 2).sum(),
            g.dice.mean(),
        ]
    )
out = pd.DataFrame(
    rows,
    columns="method radius total same correct_same different false_join correct_different missing matched both_correct mean_dice_vs_source".split(),
)
print(out.round(3).to_string(index=False))
out.to_csv(
    Path(sys.argv[1]).with_suffix(".scores.csv") if human else r / "proxy_scores.csv",
    index=False,
)
