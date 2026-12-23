"""Проверка влияния положения крупного дефекта на одной и той же фотографии и чувствительности критерия."""

import json

import pandas as pd

from surface import ROOT, Image, ImageDraw, detect, nd, np, response

out = ROOT / "results"
thresholds = json.loads((out / "thresholds.json").read_text())


def photo(i, xy):
    im = np.asarray(
        Image.open(next((ROOT / "cracklink/photos").glob(f"{int(i):06d}.*"))).convert(
            "L"
        )
    )
    arr = Image.new("L", im.shape[::-1])
    ImageDraw.Draw(arr).line(list(map(tuple, np.rint(xy).astype(int))), 1)
    axis = np.asarray(arr) > 0
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    x, y = [np.interp(d[-1] / 2, d, v) for v in xy.T]
    ys, xs = np.indices(im.shape)
    shade = nd.gaussian_filter(
        (((xs - x) / 45) ** 2 + ((ys - y) / 35) ** 2 <= 1).astype(float), 1.5
    )
    altered = (im - 40 * shade).clip(0, 255).round().astype("uint8")
    return im, altered, axis


def main():
    rows = []
    for row in (ROOT / "cracklink/lines.txt").read_text().splitlines():
        _, i, *x = row.split()
        img, altered, axis = photo(i, np.array([a.split(",") for a in x], float) * 2.56)
        for tag, z in [("original", img), ("added_spot", altered)]:
            for name, r in response(z).items():
                det = detect(r, thresholds[name])
                for rad in [1, 2, 4]:
                    cover = nd.maximum_filter(det, 2 * rad + 1)[axis].mean()
                    rows.append(
                        dict(
                            image=i,
                            method=name,
                            case=tag,
                            radius=rad,
                            cover=cover,
                            density=det.mean(),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(out / "paired_photos.csv", index=False)
    print(df.groupby(["case", "method", "radius"]).cover.median())
    d = df[df.radius == 2].copy()
    print(d.assign(ok=d.cover >= 0.8).groupby(["case", "method"]).ok.sum())
    s = pd.read_csv(out / "scenes.csv")
    g = s.query('case=="cross" or case=="mixed"').copy()
    for c in [0.5, 0.8, 0.9]:
        print(c, g.assign(ok=g.cover >= c).groupby(["method", "case"]).ok.sum())
    neg = s[s.case.str.contains("clean|spot|control")].copy()
    print(neg.groupby("method").alert.sum())
    base = df.query('case=="original" and radius==2')
    assert np.allclose(base.cover, pd.read_csv(out / "photos.csv").cover)


if __name__ == "__main__":
    main()
