import numpy as np
from scipy import ndimage as nd


def best_component(mask, axis):
    labels, n = nd.label(mask, np.ones((3, 3)))
    if not n:
        return 0.0
    # Для каждой точки оси учитываем каждую метку из квадрата 5 x 5 только один раз.
    neighbors = np.lib.stride_tricks.sliding_window_view(np.pad(labels, 2), (5, 5))[
        axis
    ]
    ids = np.sort(neighbors.reshape(len(neighbors), 25), axis=1)
    hits = ids[np.diff(ids, axis=1, prepend=0) > 0]
    return np.bincount(hits, minlength=n + 1)[1:].max() / len(ids)
