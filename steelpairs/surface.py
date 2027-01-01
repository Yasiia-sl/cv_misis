"""Расчет локального контраста и отбор связных групп."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

ROOT = Path(__file__).resolve().parents[1]
H, W = 128, 192
Y, X = np.indices((H, W))
CASES = ("clean", "spot", "line", "mixed", "cross", "cross_control")


def response(gray, *, return_orientation=False):
    """Вход ограничен яркостью. Ни ось, ни тип дефекта детектору не передаются."""
    a = nd.gaussian_filter(gray.astype(np.float32), 0.75)
    base = np.abs(a - nd.uniform_filter(a, size=11))
    p = np.pad(a, 4, mode="reflect")
    score = np.zeros_like(a)
    h, w = a.shape
    along = np.zeros_like(a)
    if return_orientation:
        direction = np.zeros_like(a, dtype=np.uint8)
    for k, (dy, dx) in enumerate(DIRECTIONS):
        u = p[4 + dy : 4 + dy + h, 4 + dx : 4 + dx + w] - a
        v = p[4 - dy : 4 - dy + h, 4 - dx : 4 - dx + w] - a
        score = np.maximum(score, np.maximum(np.minimum(u, v), np.minimum(-u, -v)))
        # Усреднение яркости вдоль касательной перед оценкой поперечного перепада.
        r, c = int(np.sign(dx)), int(-np.sign(dy))
        kernel = np.zeros((9, 9), dtype=np.float32)
        for t in range(-4, 5):
            kernel[4 + r * t, 4 + c * t] = 1 / 9
        avg = nd.convolve(a, kernel, mode="mirror")
        m = np.pad(avg, 4, mode="reflect")
        left = m[4 + dy : 4 + dy + h, 4 + dx : 4 + dx + w] - avg
        right = m[4 - dy : 4 - dy + h, 4 - dx : 4 - dx + w] - avg
        candidate = np.maximum(np.minimum(left, right), np.minimum(-left, -right))
        if return_orientation:
            # При равенстве неотрицательных откликов сохраняется первый.
            direction[candidate > along] = k
        along = np.maximum(along, candidate)
    scores = {"mean": base, "sides": score, "along": along}
    return (scores, direction) if return_orientation else scores


def detect(score, t):
    # Дилатация нужна лишь для группировки, выход содержит исходные пиксели.
    raw = score >= t
    lab, n = nd.label(nd.maximum_filter(raw, size=3), np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    for j, (r, c) in enumerate(nd.find_objects(lab), 1):
        keep[j] = max(r.stop - r.start, c.stop - c.start) >= 24
    return raw & keep[lab]


DIRECTIONS = ((0, 4), (3, 3), (4, 0), (3, -3))
