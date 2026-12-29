"""Portable CPU inference for the small fixed-shape surface refiner.

Inputs are float32 NHWC arrays with 64x64 samples and 32 channels. Model files
are plain arrays with a strictly specified layout, without executable objects.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def layout(width):
    keys = {}

    def conv(name, inc, o):
        keys[name + ".0.weight"] = (o, inc, 3, 3)
        keys[name + ".1.weight"] = (o,)
        keys[name + ".1.bias"] = (o,)

    def pair(name, inc, o):
        conv(name + ".a", inc, o)
        conv(name + ".b.0", o, o)
        conv(name + ".b.1", o, o)

    w = width
    pair("fine", 32, w)
    pair("inner", w, 2 * w)
    pair("center", 2 * w, 3 * w)
    conv("raise1.0", 5 * w, 2 * w)
    conv("raise1.1", 2 * w, 2 * w)
    conv("raise0.0", 3 * w, w)
    conv("raise0.1", w, w)
    keys["end.weight"] = (2, w, 1, 1)
    keys["end.bias"] = (2,)
    return keys


def double(x):
    # Half-pixel centers, same endpoint extension as align_corners=False.
    for axis in (1, 2):
        n = x.shape[axis]
        b = np.repeat(x, 2, axis)
        j = np.arange(2 * n)
        idx = (j // 2) + np.where(j % 2 == 0, -1, 1)
        other = x.take(idx.clip(0, n - 1), axis=axis)
        x = b * 0.75 + other * 0.25
    return x


class NumpyModel:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as raw:
            w = raw["fine.a.0.weight"].shape[0]
            if w not in (8, 16, 24, 32):
                raise ValueError("Unknown model width")
            spec = layout(w)
            if set(raw.files) != set(spec):
                raise ValueError("Unexpected model keys")
            self.arr = {}
            for k, shape in spec.items():
                a = raw[k]
                if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                    raise ValueError("Invalid layer " + k)
                self.arr[k] = (
                    np.ascontiguousarray(a.transpose(0, 2, 3, 1).reshape(len(a), -1).T)
                    if a.ndim == 4
                    else a
                )

    def block(self, p, x, stride=1):
        w = self.arr[p + ".0.weight"]
        u = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
        windows = sliding_window_view(u, (3, 3), axis=(1, 2))[:, ::stride, ::stride]
        rows = windows.transpose(0, 1, 2, 4, 5, 3).reshape(-1, len(w))
        n, h, b = windows.shape[:3]
        z = (rows @ w).reshape(n, h, b, -1, 8)
        # Normalize groups of eight channels over the spatial extent too.
        # Sum over the innermost dimension first for stable FP32 statistics.
        z = z - z.mean(4, keepdims=True).mean((1, 2), keepdims=True)
        var = (z * z).mean(4, keepdims=True).mean((1, 2), keepdims=True)
        z = (z / np.sqrt(var + 1e-5)).reshape(n, h, b, -1)
        r = z * self.arr[p + ".1.weight"] + self.arr[p + ".1.bias"]
        return r / (1.0 + np.exp(-np.clip(r, -70.0, 70.0)))

    def pair(self, p, x, stride=1):
        h = self.block(p + ".a", x, stride)
        return h + self.block(p + ".b.1", self.block(p + ".b.0", h))

    def merge(self, p, a, b):
        v = np.concatenate([double(a), b], axis=-1)
        return self.block(p + ".1", self.block(p + ".0", v))

    def __call__(self, a):
        if a.ndim != 4 or a.shape[1:] != (64, 64, 32) or a.dtype != np.float32:
            raise ValueError("Expected a float32 NHWC batch of 64x64x32 crops")
        z = self.pair("fine", a)
        y = self.pair("inner", z, 2)
        h = self.pair("center", y, 2)
        k = self.merge("raise1", h, y)
        r = self.merge("raise0", k, z)
        q = r @ self.arr["end.weight"] + self.arr["end.bias"]
        q[..., 0] += a[..., 29] * 2
        q[..., 1] = 0.015 + np.logaddexp(0, q[..., 1])
        return q * a[..., 27:28]
