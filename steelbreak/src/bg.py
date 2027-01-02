"""Пилотное обучение BGCrack на синтетических полях и получение вероятностей.
Перед запуском подготовьте BGCrack по README. Используется только процессор.
"""

import sys, time, os
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
import torch
import torch.nn.functional as F
from PIL import Image
from surface import scene, ROOT

sys.path.insert(0, str(Path(os.environ.get("BG_DIR", ROOT.parent / "experiments/engine")).resolve()))
from Model.BGCrack import BGCrack

torch.set_num_threads(3)
torch.manual_seed(504)
torch.use_deterministic_algorithms(True)
CK = ROOT.parent / "experiments/weights/bg_64.npz"
OUT = ROOT / "results"


def inputs(img):
    g = img.astype(np.float32)
    detail = g - nd.gaussian_filter(g, 3)
    return (
        np.stack([(g - 150) / 30, detail / 12, abs(detail) / 12])
        .clip(-4, 4)
        .astype("float32")
    )


def training():
    rng = np.random.default_rng(504)
    X, Y = [], []
    for i in range(720, 1200):
        ims, ax, mask, _ = scene(i)
        for k in ("line", "cross", "cross", "cross_control"):
            if k != "cross_control":
                y, x = np.argwhere(ax)[rng.integers(ax.sum())]
                y, x = [
                    int(np.clip(a - rng.integers(10, 55), 0, d - 64))
                    for a, d in zip((y, x), mask.shape)
                ]
            else:
                y, x = [rng.integers(0, d - 63) for d in mask.shape]
            X.append(inputs(ims[k])[:, y : y + 64, x : x + 64])
            Y.append(
                mask[y : y + 64, x : x + 64]
                if k != "cross_control"
                else np.zeros((64, 64), bool)
            )
    x = torch.from_numpy(np.stack(X))
    y = torch.from_numpy(np.stack(Y)[:, None]).float()
    edge = F.max_pool2d(y, 3, 1, 1) + F.max_pool2d(-y, 3, 1, 1)
    net = BGCrack().train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    total = 480
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total, eta_min=0.00005)

    def loss(p, t):
        dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
        return dice + F.binary_cross_entropy(p, t, weight=1 + 5 * t)

    start = time.time()
    log = []
    for step in range(1, total + 1):
        ids = rng.integers(0, len(y), size=8)
        opt.zero_grad(set_to_none=True)
        a, b, g = net(x[ids])
        err = loss(a, y[ids]) + 0.35 * loss(b, edge[ids])
        assert torch.isfinite(err)
        err.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        scheduler.step()
        log.append(err.item())
        if step % 40 == 0:
            print(step, round(time.time() - start), np.mean(log[-40:]), flush=True)
    np.savetxt(
        OUT / "loss.csv",
        np.c_[np.arange(1, total + 1), log],
        delimiter=",",
        header="step,loss",
        comments="",
        fmt=["%d", "%.8g"],
    )
    np.savez_compressed(
        CK, **{k: v.detach().numpy() for k, v in net.state_dict().items()}
    )


def restore():
    net = BGCrack()
    with np.load(CK) as w:
        net.load_state_dict({k: torch.from_numpy(w[k]) for k in w.files})
    return net.eval()


@torch.inference_mode()
def masks(net, ims):
    # Перекрывающиеся окна с меньшим весом граничных пикселей
    rects = []
    tiles = []
    res = []
    dens = []
    u = np.minimum(1, np.minimum(np.arange(1, 65), np.arange(64, 0, -1)) / 10)
    wt = u[:, None] * u[None, :]
    for n, im in enumerate(ims):
        z = inputs(im)
        res.append(np.zeros_like(im, float))
        dens.append(np.zeros_like(im, float))
        ys, xs = [
            np.linspace(0, d - 64, int(np.ceil((d - 64) / 48)) + 1).round().astype(int)
            for d in im.shape
        ]
        for y in ys:
            for x in xs:
                tiles.append(z[:, y : y + 64, x : x + 64])
                rects.append((n, y, x))
    a = torch.from_numpy(np.stack(tiles))
    p = torch.cat([net(piece)[0][:, 0] for piece in a.split(24)]).numpy()
    for v, (n, y, x) in zip(p, rects):
        res[n][y : y + 64, x : x + 64] += v * wt
        dens[n][y : y + 64, x : x + 64] += wt
    return [(v / c).astype("float32") for v, c in zip(res, dens)]


def predict(folder):
    cache = ROOT / "cache"
    cache.mkdir(exist_ok=True)
    net = restore()
    files = sorted(Path(folder).glob("*.webp"))
    for f in files:
        a = np.array(Image.open(f).convert("L"))
        np.save(cache / (f.stem + ".npy"), masks(net, [a])[0])
    t = time.time()
    for start in range(0, 720, 12):
        data = []
        keys = []
        for i in range(start, start + 12):
            ims = scene(i)[0]
            for k in (("clean", "spot") if i < 240 else ("cross", "cross_control")):
                keys.append((i, k))
                data.append(ims[k])
        for (i, k), m in zip(keys, masks(net, data)):
            np.save(cache / f"{i}_{k}.npy", m)
        if start % 60 == 0:
            print("Прогноз", start, round(time.time() - t), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        training()
    if sys.argv[1] == "predict":
        predict(sys.argv[2])
