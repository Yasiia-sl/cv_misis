"""Прогноз без использования ручных ответов. Один вызов сети на снимок с разбиением на окна."""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from surface import ROOT, detect
from bg import restore, masks

r = ROOT.parent / "steelpairs"
net = restore()
files = pd.read_csv(r / "sources.csv").set_index("id")
pred = {}
for i in sorted(pd.read_csv(r / "pairs.csv").frame.unique()):
    im = np.asarray(
        Image.open(Path(sys.argv[1]) / "img" / (files.loc[i, "name"] + ".jpg")).convert(
            "L"
        )
    )
    pred[str(i)] = detect(masks(net, [im])[0], 0.839)
    if len(pred) % 20 == 0:
        print(len(pred), flush=True)
np.savez_compressed(r / "bg_masks.npz", **pred)
