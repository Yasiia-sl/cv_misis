"""Как меняется покрытие при снижении порога способа В. Разведочный анализ."""

import pandas as pd

from surface import ROOT, coverage, design, detect, response, scene


def main():
    rows = []
    for i in range(240, 720):
        ims, ax, *_ = scene(i)
        for key in ("cross", "clean", "spot", "cross_control"):
            r = response(ims[key])["along"]
            for threshold in (6.5, 6, 5.5, 5, 4.5, 4, 3.5, 3, 2.5, 2):
                det = detect(r, threshold)
                rows.append(
                    dict(
                        **design(i),
                        case=key,
                        threshold=threshold,
                        cover=coverage(det, ax) if key == "cross" else None,
                        alert=int(det.any()),
                        density=det.mean(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/tradeoff.csv", index=False)
    print(
        df.query("case=='cross'")
        .assign(ok=lambda x: x.cover >= 0.8)
        .groupby(["threshold", "amplitude"])
        .ok.sum()
        .unstack()
    )
    print(
        df.query("case!='cross'")
        .groupby("threshold")
        .agg({"alert": "sum", "density": "mean"})
    )


if __name__ == "__main__":
    main()
