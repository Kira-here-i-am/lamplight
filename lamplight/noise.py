"""Noise: smooth, seeded, layered, and loopable in time. Texture for grass, swell, haze and cloud.

Gradient noise (Perlin's improved form) in three dimensions, written per point in numba so a
full-size frame's worth costs no big temporaries. Values are roughly in [-1, 1], centred on 0.

    n = Noise(seed=7)
    n(x, y)                       # one octave at (x, y); z defaults to 0
    n.fbm(x, y, octaves=4)        # layered: each octave finer and fainter
    n.loop(x, y, t, T, speed=0.3) # changes with t and comes back to itself at t = T

x, y, z may be arrays of any matching (broadcastable) shape; the scale is yours, so divide pixel
coordinates by the feature size you want.

How `loop` closes: it crossfades the noise at time t with the noise one period earlier, so it's
exactly the same field at t = 0 and t = T. A plain crossfade of two unrelated fields is flatter in
the middle (their average has less variance), so the blend is divided by the square root of the
weights' sum of squares, which keeps the contrast even across the loop.
"""
import numpy as np
from numba import njit, prange

_G = np.array([[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, 1], [1, 0, -1],
               [-1, 0, -1], [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1], [1, 1, 0], [0, -1, 1],
               [-1, 1, 0], [0, -1, -1]], dtype=np.float64)


@njit(cache=True, fastmath=True)
def _fade(t):
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


@njit(cache=True, fastmath=True)
def _grad(h, x, y, z, G):
    k = h & 15
    return G[k, 0] * x + G[k, 1] * y + G[k, 2] * z


@njit(cache=True, fastmath=True)
def _one(x, y, z, p, G):
    fx = np.floor(x); fy = np.floor(y); fz = np.floor(z)
    X = int(fx) & 255; Y = int(fy) & 255; Z = int(fz) & 255
    x -= fx; y -= fy; z -= fz
    u = _fade(x); v = _fade(y); w = _fade(z)
    A = p[X] + Y; AA = p[A] + Z; AB = p[A + 1] + Z
    B = p[X + 1] + Y; BA = p[B] + Z; BB = p[B + 1] + Z
    x1 = _grad(p[AA], x, y, z, G) + u * (_grad(p[BA], x - 1, y, z, G) - _grad(p[AA], x, y, z, G))
    x2 = _grad(p[AB], x, y - 1, z, G) + u * (_grad(p[BB], x - 1, y - 1, z, G) - _grad(p[AB], x, y - 1, z, G))
    y1 = x1 + v * (x2 - x1)
    x3 = _grad(p[AA + 1], x, y, z - 1, G) + u * (_grad(p[BA + 1], x - 1, y, z - 1, G) - _grad(p[AA + 1], x, y, z - 1, G))
    x4 = _grad(p[AB + 1], x, y - 1, z - 1, G) + u * (_grad(p[BB + 1], x - 1, y - 1, z - 1, G)
                                                   - _grad(p[AB + 1], x, y - 1, z - 1, G))
    y2 = x3 + v * (x4 - x3)
    return y1 + w * (y2 - y1)


@njit(cache=True, fastmath=True, parallel=True)
def _fbm(x, y, z, p, G, octaves, lac, gain, out):
    n = x.shape[0]
    norm = 0.0
    amp = 1.0
    for o in range(octaves):
        norm += amp
        amp *= gain
    for i in prange(n):
        s = 0.0
        a = 1.0
        f = 1.0
        for o in range(octaves):
            s += a * _one(x[i] * f + 17.3 * o, y[i] * f + 5.1 * o, z[i] * f + 11.7 * o, p, G)
            a *= gain
            f *= lac
        out[i] = s / norm


class Noise:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(256)
        self.p = np.concatenate([perm, perm, perm[:2]]).astype(np.int64)

    def fbm(self, x, y, z=0.0, octaves=4, lacunarity=2.0, gain=0.5):
        x, y, z = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64),
                                      np.asarray(z, np.float64))
        shape = x.shape
        out = np.empty(x.size, dtype=np.float64)
        _fbm(np.ascontiguousarray(x).ravel(), np.ascontiguousarray(y).ravel(),
             np.ascontiguousarray(z).ravel(), self.p, _G, int(octaves), float(lacunarity),
             float(gain), out)
        return out.reshape(shape)

    def __call__(self, x, y, z=0.0):
        return self.fbm(x, y, z, octaves=1)

    def loop(self, x, y, t, T, speed=1.0, **kw):
        """Noise that moves with t (z advances at `speed` per second) and is identical at t = 0
        and t = T, with even contrast throughout."""
        w = (t % T) / T
        a = self.fbm(x, y, w * T * speed, **kw)
        b = self.fbm(x, y, (w * T - T) * speed, **kw)
        return ((1 - w) * a + w * b) / np.sqrt((1 - w) ** 2 + w ** 2)
