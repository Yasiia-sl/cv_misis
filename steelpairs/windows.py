import numpy as np
from scipy import ndimage as ndi
from surface import DIRECTIONS, ROOT, detect, response


def shorter(img, w):
    a = ndi.gaussian_filter(img.astype(np.float32), 0.75)
    h, n = a.shape
    m = np.zeros_like(a)
    for dy, dx in DIRECTIONS:
        dr, dc = int(np.sign(dx)), int(-np.sign(dy))
        k = np.zeros((w, w), dtype=np.float32)
        t = np.arange(-(w // 2), w // 2 + 1)
        k[w // 2 + dr * t, w // 2 + dc * t] = 1 / w
        z = ndi.convolve(a, k, mode="mirror")
        p = np.pad(z, 4, mode="reflect")
        u = p[4 + dy : 4 + dy + h, 4 + dx : 4 + dx + n] - z
        v = p[4 - dy : 4 - dy + h, 4 - dx : 4 - dx + n] - z
        m = np.maximum(m, np.maximum(np.minimum(u, v), np.minimum(-u, -v)))
    return detect(m, 6.5)
