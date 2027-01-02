import json
import numpy as np
import pandas as pd
from scipy import ndimage as nd
from surface import ROOT, scene, coverage, detect, response, design
from metric import best_component
from link import options, join, closing

OUT = ROOT / "results"


def controls(i):
    ims, ax, ln, _ = scene(i)
    img = ims["cross"]
    blank = ims["cross_control"]
    # Для заданного участка по длинной стороне заменяем только след линии.
    u = np.indices(ax.shape)[int(ax.shape[1] > ax.shape[0])]
    for length in [0, 6, 3, 10]:
        lo = 96 - length // 2
        hi = lo + length
        obs = np.where((u >= lo) & (u < hi), blank, img)
        left = nd.maximum_filter(ax & (u >= lo - 7) & (u < lo - 4), 5)
        right = nd.maximum_filter(ax & (u >= hi + 4) & (u < hi + 7), 5)
        yield length, obs, left, right, ax


def spans(m, left, right):
    labs, _ = nd.label(m, np.ones((3, 3)))
    a = set(labs[left])
    b = set(labs[right])
    return int(bool((a & b) - {0}))


def samples(i, dev, t=None):
    rows = []
    for gap, img, l, r, ax in controls(i):
        if dev and gap not in [0, 6]:
            continue
        s = response(img)
        m = detect(s["along"], 6.5)
        opts = options(m, s["sides"])
        maps = {"raw": m, "close": closing(m), "distance": join(m, opts, 0)}
        if dev:
            maps.update({f"t{a}": join(m, opts, a) for a in range(1, 11)})
        else:
            maps["contrast"] = join(m, opts, t)
            # Дополнительная проверка при таком же ограничении риска по расстоянию.
            maps["short"] = join(m, opts, 0, dmax=4)
        covered = nd.maximum_filter(ax, 5)
        for key, z in maps.items():
            add = z & ~m
            rows.append(
                dict(
                    **design(i),
                    gap=gap,
                    method=key,
                    span=spans(z, l, r),
                    added=add.sum(),
                    outside=(add & ~covered).sum() if not gap else None,
                    coverage=coverage(z, ax) if not gap else None,
                    best=best_component(z, ax) if not gap else None,
                )
            )
    return rows


def select():
    df = pd.DataFrame([row for i in range(240) for row in samples(i, True)])
    df.to_csv(OUT / "calibration_links.csv", index=False)
    b = df.pivot(index="seed", columns=["gap", "method"], values="span")[6]
    c = df.query("gap==0").pivot(index="seed", columns="method", values="best")
    summary = pd.DataFrame(
        {"one": (c >= 0.8).sum(), "false": b.sum(), "new_false": b[b.raw == 0].sum()}
    )
    print("Настройка", summary, flush=True)
    # Ограничение на ошибочные соединения на всех 240 фонах с разрывом 6 пикселей.
    eligible = [
        (int(summary.loc[f"t{v}", "one"]), v)
        for v in range(1, 11)
        if summary.loc[f"t{v}", "new_false"] <= 0.05 * 240
    ]
    t = max(eligible)[1] if eligible else float("inf")
    assert np.isfinite(t)
    (OUT / "link.json").write_text(
        json.dumps({"min_contrast": t, "limit_new_false": 0.05, "max_distance": 9})
        + "\n"
    )
    return t


def evaluate(t):
    df = pd.DataFrame([row for i in range(240, 720) for row in samples(i, False, t)])
    df.to_csv(OUT / "links.csv", index=False)
    p = df[df.gap == 0]
    c = p.pivot(index="seed", columns="method", values="best")
    d = p.pivot(index="seed", columns="method", values="coverage")
    initial = (c.raw < 0.8) & (d.raw >= 0.8)
    assert (initial.sum(), (c.raw >= 0.8).sum(), (d.raw >= 0.8).sum()) == (83, 182, 265)
    print("Контроль", t, p.groupby("method")[["added", "outside"]].sum())
    table = pd.DataFrame(
        {
            "coverage80": (d >= 0.8).sum(),
            "one": (c >= 0.8).sum(),
            "recovered83": (c[initial] >= 0.8).sum(),
            "from_below": (c[d.raw < 0.8] >= 0.8).sum(),
        }
    )
    for gap in [3, 6, 10]:
        m = df[df.gap == gap].pivot(index="seed", columns="method", values="span")
        table["gap" + str(gap)] = m.sum()
        table["new" + str(gap)] = m[m.raw == 0].sum()
    print(table.to_string())
    table.to_csv(OUT / "link_summary.csv")
    a = initial & (c.contrast >= 0.8)
    print("Оси", list(a.index[a])[:16])
    # Интервал доли восстановлений с перевыборкой исходных фонов и сохранением сочетаний.
    rng = np.random.default_rng(1082)
    d = np.arange(480).reshape(20, 24)
    vals = []
    for i in range(20):
        idx = d[rng.integers(20, size=(500, 20, 24)), np.arange(24)].reshape(500, 480)
        vals.extend(a.to_numpy()[idx].sum(1) / initial.to_numpy()[idx].sum(1))
    print("95%", np.quantile(vals, [0.025, 0.975]))
    np.savetxt(
        OUT / "interval.csv",
        [np.quantile(vals, [0.025, 0.975])],
        delimiter=",",
        header="lo,hi",
        comments="",
    )


if __name__ == "__main__":
    evaluate(select())
