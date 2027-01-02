"""Соединение компонент по изображению без доступа к контрольной оси."""

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from skimage.draw import line
from surface import detect, response


def paths(mask, maximum=9):
    # Для каждой пары компонент сохраняется один кратчайший отрезок.
    lab, n = nd.label(mask, np.ones((3, 3)))
    if n < 2:
        return []
    border = mask & ~nd.binary_erosion(mask, np.ones((3, 3)))
    pts = np.argwhere(border)
    val = lab[tuple(pts.T)]
    tree = cKDTree(pts)
    out = {}
    for start in range(0, len(pts), 768):
        for a, v in enumerate(
            tree.query_ball_point(pts[start : start + 768], maximum), start
        ):
            v = np.asarray(v)
            v = v[val[v] > val[a]]
            if not len(v):
                continue
            dist = np.sum((pts[v] - pts[a]) ** 2, axis=1)
            for b, d in zip(v, dist):
                pair = val[a], val[b]
                item = (int(d), a, int(b))
                if pair not in out or item < out[pair]:
                    out[pair] = item
    result = []
    for d, a, b in sorted(out.values()):
        y, x = line(*pts[a], *pts[b])
        use = ~mask[y, x]
        if use.any():
            result.append((y[use], x[use], d))
    return result


def options(mask, sides):
    proposals = paths(mask)
    # Нижний квартиль поперечного перепада на пропущенных пикселях.
    return [(y, x, d, float(np.quantile(sides[y, x], 0.25))) for y, x, d in proposals]


def join(mask, items, threshold, dmax=9):
    res = mask.copy()
    for y, x, d, c in items:
        if c >= threshold and d <= dmax * dmax:
            res[y, x] = True
    return res


def repair(image, t):
    scores = response(image)
    mask = detect(scores["along"], 6.5)
    return join(mask, options(mask, scores["sides"]), t)


def closing(m):
    return nd.binary_closing(m, np.ones((5, 5))) | m
