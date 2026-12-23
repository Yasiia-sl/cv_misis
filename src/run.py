import json

import pandas as pd

from surface import (
    ROOT,
    Image,
    ImageDraw,
    coverage,
    design,
    detect,
    export,
    nd,
    np,
    response,
    scene,
)

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def calibrate():
    control = []
    for i in range(240):
        ims, *_ = scene(i)
        for key in ("clean", "spot"):
            scores = response(ims[key])
            for name, r in scores.items():
                lo, hi = 0, 161
                while hi - lo > 1:
                    mid = (hi + lo) // 2
                    if detect(r, mid / 2).any():
                        lo = mid
                    else:
                        hi = mid
                control.append([i, key, name, lo / 2])
    c = pd.DataFrame(control, columns=["seed", "case", "method", "last_alert"])
    c.to_csv(OUT / "calibration.csv", index=False)
    t = {}
    for name, g in c.groupby("method"):
        t[name] = next(
            float(x)
            for x in np.arange(0.5, 81, 0.5)
            if all(
                (part.last_alert >= x).mean() <= 0.05 for _, part in g.groupby("case")
            )
        )
    (OUT / "thresholds.json").write_text(json.dumps(t, indent=2))
    return t


def evaluate(t):
    out = []
    for i in range(240, 720):
        ims, ax, ln, sp = scene(i)
        for key, im in ims.items():
            for name, r in response(im).items():
                det = detect(r, t[name])
                positive = key in ("line", "mixed", "cross")
                out.append(
                    dict(
                        **design(i),
                        case=key,
                        method=name,
                        alert=int(det.any()),
                        pixels=int(det.sum()),
                        cover=coverage(det, ax) if positive else None,
                        outside=int((det & ~nd.maximum_filter(ax, 5)).sum())
                        if positive
                        else None,
                        spot_only_dice=2 * sp.sum() / (2 * sp.sum() + ln.sum())
                        if key == "mixed"
                        else None,
                    )
                )
    df = pd.DataFrame(out)
    df.to_csv(OUT / "scenes.csv", index=False)
    print(t)
    print(
        df.groupby(["method", "case"]).agg(
            {"alert": "sum", "pixels": "mean", "cover": "mean", "outside": "mean"}
        )
    )
    p = df[df.cover.notna()].copy()
    p["ok"] = p.cover >= 0.8
    for col in ["kind", "amplitude", "noise", "width"]:
        print(p.groupby(["method", "case", col]).ok.sum().unstack())
    print(
        "spot-only",
        p[p.method.eq("sides") & p.case.eq("mixed")].spot_only_dice.describe(),
    )
    for i in (250,):
        export(i, ROOT / "data" / "samples")


def photos(t):
    out = []
    folder = ROOT / "cracklink"
    for row in (folder / "lines.txt").read_text().splitlines():
        fold, i, *xy = row.split()
        xy = np.array([v.split(",") for v in xy], float) * 2.56
        im = Image.open(next((folder / "photos").glob(f"{int(i):06d}.*"))).convert("L")
        assert im.size == (512, 512)
        mask = Image.new("L", im.size)
        ImageDraw.Draw(mask).line(list(map(tuple, np.rint(xy).astype(int))), 1)
        ax = np.array(mask) > 0
        for name, r in response(np.asarray(im)).items():
            det = detect(r, t[name])
            out.append(
                dict(image=i, method=name, cover=coverage(det, ax), density=det.mean())
            )
    df = pd.DataFrame(out)
    df.to_csv(OUT / "photos.csv", index=False)
    print(df.groupby("method").median(numeric_only=True))


if __name__ == "__main__":
    t = calibrate()
    evaluate(t)
    if (ROOT / "cracklink" / "photos").is_dir():
        photos(t)
    else:
        print("Фотографии отсутствуют. Выполнена только синтетическая часть.")
