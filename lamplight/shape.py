"""Filled shapes: anti-aliased polygons, coloured by anything.

The rasterizer in `raster` draws rounded boxes and capsules: marks. This draws areas: land, water,
a cliff face, a sky band. A polygon is rasterized to a coverage mask over its bounding box (each
pixel row is cut into `ss` sub-rows; along a sub-row the polygon's spans are found from its edge
crossings and accumulated with exact fractional ends, so the edge is smooth in both directions and
the cost grows with the polygon's height and edge count, not its area). Then any colour is
composited through the mask: a flat colour, an array, or a function of pixel position, which is
how a shape gets a gradient, haze by distance, or a texture.

    fill(buf, xs, ys, (0.1, 0.1, 0.12))
    fill(buf, xs, ys, lambda X, Y: base + (Y - y0)[..., None] * step)   # shaded by position

Even-odd filling: a polygon that crosses itself has holes where it crosses.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _coverage(xs, ys, x0, y0, w, h, ss, out):
    n = xs.shape[0]
    inter = np.empty(n)
    acc = np.zeros(w + 1)
    for row in range(h):
        for q in range(w + 1):
            acc[q] = 0.0
        for s in range(ss):
            yy = y0 + row + (s + 0.5) / ss
            m = 0
            for i in range(n):
                j = i + 1
                if j == n:
                    j = 0
                ya = ys[i]
                yb = ys[j]
                if (ya <= yy < yb) or (yb <= yy < ya):
                    inter[m] = xs[i] + (yy - ya) / (yb - ya) * (xs[j] - xs[i])
                    m += 1
            if m < 2:
                continue
            srt = np.sort(inter[:m])
            for k in range(0, m - 1, 2):
                a = srt[k] - x0
                b = srt[k + 1] - x0
                if b <= 0.0 or a >= w:
                    continue
                if a < 0.0:
                    a = 0.0
                if b > w:
                    b = float(w)
                ia = int(a)
                ib = int(b)
                if ia == ib:
                    acc[ia] += b - a
                else:
                    acc[ia] += (ia + 1) - a
                    for q in range(ia + 1, ib):
                        acc[q] += 1.0
                    if ib < w:
                        acc[ib] += b - ib
        for x in range(w):
            v = acc[x] / ss
            out[row, x] = 1.0 if v > 1.0 else v


def mask(xs, ys, H, W, ss=5):
    """Coverage of the polygon (xs, ys), in screen pixels, clipped to an H x W frame.
    Returns (cov, y0, x0): cov is a float32 array over the clipped bounding box, or None if the
    polygon misses the frame."""
    xs = np.ascontiguousarray(xs, dtype=np.float64)
    ys = np.ascontiguousarray(ys, dtype=np.float64)
    x0 = max(0, int(np.floor(xs.min())))
    x1 = min(W, int(np.ceil(xs.max())) + 1)
    y0 = max(0, int(np.floor(ys.min())))
    y1 = min(H, int(np.ceil(ys.max())) + 1)
    if x1 <= x0 or y1 <= y0:
        return None, 0, 0
    cov = np.empty((y1 - y0, x1 - x0), dtype=np.float32)
    _coverage(xs, ys, x0, y0, x1 - x0, y1 - y0, int(ss), cov)
    return cov, y0, x0


def coords(y0, x0, h, w):
    """Pixel-centre coordinates (X, Y) over a region, for colour functions."""
    X = np.arange(x0, x0 + w, dtype=np.float32) + 0.5
    Y = np.arange(y0, y0 + h, dtype=np.float32) + 0.5
    return np.broadcast_to(X[None, :], (h, w)), np.broadcast_to(Y[:, None], (h, w))


def fill(buf, xs, ys, color, a=1.0, ss=5):
    """Composite `color` into `buf` through the polygon's coverage, in painter's order.

    color: an RGB triple; an (h, w, 3) array the size of the bounding box; or a function
    f(X, Y) -> (h, w, 3) or (3,) of pixel-centre coordinates over the bounding box.
    a: opacity, a number or an (h, w) array over the bounding box.
    Returns the (cov, y0, x0) mask, so the same shape can be used again (a rim, a glow)."""
    H, W, _ = buf.shape
    cov, y0, x0 = mask(xs, ys, H, W, ss)
    if cov is None:
        return None, 0, 0
    h, w = cov.shape
    if callable(color):
        X, Y = coords(y0, x0, h, w)
        col = np.asarray(color(X, Y), dtype=buf.dtype)
    else:
        col = np.asarray(color, dtype=buf.dtype)
    al = (cov * np.asarray(a, dtype=np.float32))[..., None].astype(buf.dtype)
    region = buf[y0:y0 + h, x0:x0 + w]
    region *= 1 - al
    region += col * al
    return cov, y0, x0


def add(buf, cov, y0, x0, color, a=1.0):
    """Add light through a mask from `mask` or `fill`: for a lit rim, a glow inside a shape.
    color as in `fill`."""
    if cov is None:
        return
    h, w = cov.shape
    if callable(color):
        X, Y = coords(y0, x0, h, w)
        col = np.asarray(color(X, Y), dtype=buf.dtype)
    else:
        col = np.asarray(color, dtype=buf.dtype)
    buf[y0:y0 + h, x0:x0 + w] += col * (cov * np.asarray(a, dtype=np.float32))[..., None]


class Shape:
    """A shape that doesn't change from frame to frame, with its coverage and colour computed once.

    Land, sea, a cliff: build it in a scene's __init__ and `paint` it each frame for the cost of one
    multiply-add over its bounding box. color is as in `fill`; a colour function is evaluated once,
    so put anything static (gradients, haze, a noise texture) in it and keep what moves elsewhere.

        self.land = Shape(xs, ys, land_colour, H, W)
        ...
        self.land.paint(buf)
    """

    def __init__(self, xs, ys, color, H, W, ss=5, dtype=np.float32):
        self.cov, self.y0, self.x0 = mask(xs, ys, H, W, ss)
        if self.cov is None:
            return
        h, w = self.cov.shape
        if callable(color):
            X, Y = coords(self.y0, self.x0, h, w)
            col = np.asarray(color(X, Y), dtype=dtype)
        else:
            col = np.asarray(color, dtype=dtype)
        self.col = np.broadcast_to(col, (h, w, 3)).astype(dtype)
        self.al = self.cov[..., None].astype(dtype)

    def paint(self, buf, a=1.0):
        if self.cov is None:
            return
        h, w = self.cov.shape
        al = self.al if (np.isscalar(a) and a == 1.0) else self.al * np.asarray(a, dtype=self.al.dtype)
        region = buf[self.y0:self.y0 + h, self.x0:self.x0 + w]
        region *= 1 - al
        region += self.col * al

    def light(self, buf, color, a=1.0):
        """Add light through this shape's coverage (color an RGB or an (h, w, 3) array)."""
        if self.cov is None:
            return
        h, w = self.cov.shape
        buf[self.y0:self.y0 + h, self.x0:self.x0 + w] += np.asarray(color, dtype=buf.dtype) * (self.al * a)
