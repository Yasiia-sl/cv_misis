"""Парная проверка в трех непересекающихся зонах одной и той же оси."""

import json

import pandas as pd

from surface import ROOT, design, detect, nd, response, scene


def main():
    rows = []
    thresholds = json.loads((ROOT / "results/thresholds.json").read_text())
    for i in range(240, 720):
        ims, ax, _, _, spot = scene(i, extra_masks=True)
        inside = nd.minimum_filter(spot, 9)
        outside = ~nd.maximum_filter(spot, 9)
        zones = {
            "edge": ax & ~(inside | outside),
            "inside": ax & inside,
            "outside": ax & outside,
        }
        assert sum(z.sum() for z in zones.values()) == ax.sum() and all(
            z.any() for z in zones.values()
        )
        for key in ("line", "cross", "cross_control"):
            for method, r in response(ims[key]).items():
                near = nd.maximum_filter(detect(r, thresholds[method]), 5)
                for name, z in zones.items():
                    rows.append(
                        dict(
                            **design(i),
                            case=key,
                            method=method,
                            zone=name,
                            pixels=z.sum(),
                            hits=near[z].sum(),
                            cover=near[z].mean(),
                        )
                    )
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "results/zones.csv", index=False)
    print(100 * d.groupby(["method", "case", "zone"]).cover.mean().unstack())
    print(
        d.query("case=='cross_control' and zone=='edge' and hits>0")
        .groupby("method")
        .size()
    )


if __name__ == "__main__":
    main()
