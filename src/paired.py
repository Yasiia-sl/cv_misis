"""Интервалы по парным разностям. Перевыборка фонов в пределах 24 сочетаний условий."""

import pandas as pd

from surface import ROOT, np


def main():
    out = ROOT / "results"
    z = pd.read_csv(out / "zones.csv")
    s = pd.read_csv(out / "scenes.csv")
    a = s.query("method=='along' and case=='cross'")
    b = s.query("method=='sides' and case=='cross'")
    x = z.query("method=='along'").pivot(
        index="seed", columns=["case", "zone"], values="cover"
    )
    rng = np.random.default_rng(1082)
    groups = np.arange(480).reshape(20, 24)
    assert np.array_equal(x.index, np.arange(240, 720))
    results = []
    for name, d in [
        (zone, (x["cross", zone] - x["line", zone]).values)
        for zone in ("edge", "inside", "outside")
    ] + [
        (
            "along_minus_sides",
            (a.cover.to_numpy() >= 0.8) * 1 - (b.cover.to_numpy() >= 0.8) * 1,
        )
    ]:
        dif = d[groups]
        stats = np.empty(10000)
        for j in range(0, 10000, 500):
            stats[j : j + 500] = dif[
                rng.integers(20, size=(500, 20, 24)), np.arange(24)
            ].mean(axis=(1, 2))
        lo, hi = np.percentile(stats, [2.5, 97.5])
        results.append([name, d.mean() * 100, lo * 100, hi * 100])
    df = pd.DataFrame(results, columns=["effect", "delta_pp", "lower", "upper"])
    df.to_csv(out / "intervals.csv", index=False)
    print(df)


if __name__ == "__main__":
    main()
