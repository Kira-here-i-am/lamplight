"""Light as a field: a beam that widens as it goes, added to whatever it passes over.

A lighthouse beam, a torch, a shaft through a window: light that fills a cone of air. Stacked soft
boxes can fake one, but their joins show. This is the real shape: every pixel gets light by where
it sits in the cone, along and across.

    cone(buf, x0, y0, angle, length, w0, w1, rgb, a)

- (x0, y0): the source. angle: the direction, in radians, screen coordinates (y down).
- length: how far the light reaches. w0, w1: the half-width (a gaussian's sigma) at the source
  and at the far end; the cone widens linearly between them.
- Across the beam the light falls off as a gaussian; along it, as (1 - u/length) ** falloff, so it
  thins to nothing at the far end. A short soft start (`start`, in pixels) keeps the apex from being
  a hard point; the source's own glow is yours to draw.
- `spread`: as a beam widens its light is shared over a wider cross-section, so it dims. 1.0 is
  physical (intensity ~ w0 / w), 0.0 keeps it at full strength all the way.
- The light is ADDED (haze lit from inside), so it never darkens what's underneath. Draw it before
  anything that should stand in front of it.
"""
import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def _cone(buf, x0, y0, ux, uy, L, w0, w1, r, g, b, a, falloff, start, spread, xa, xb, ya, yb):
    for y in range(ya, yb):
        dy = y + 0.5 - y0
        for x in range(xa, xb):
            dx = x + 0.5 - x0
            u = dx * ux + dy * uy
            if u <= 0.0 or u >= L:
                continue
            v = -dx * uy + dy * ux
            f = u / L
            wid = w0 + (w1 - w0) * f
            q = v / wid
            if q > 4.0 or q < -4.0:
                continue
            k = a * np.exp(-0.5 * q * q) * (1.0 - f) ** falloff
            if start > 0.0:
                k *= 1.0 - np.exp(-u / start)
            if spread > 0.0:
                k *= (w0 / wid) ** spread
            buf[y, x, 0] += r * k
            buf[y, x, 1] += g * k
            buf[y, x, 2] += b * k


def cone(buf, x0, y0, angle, length, w0, w1, rgb, a, falloff=1.2, start=6.0, spread=0.5):
    H, W, _ = buf.shape
    ux, uy = np.cos(angle), np.sin(angle)
    x1, y1 = x0 + ux * length, y0 + uy * length
    m = 4.0 * max(w0, w1) + 2
    xa = max(0, int(min(x0, x1) - m)); xb = min(W, int(max(x0, x1) + m) + 1)
    ya = max(0, int(min(y0, y1) - m)); yb = min(H, int(max(y0, y1) + m) + 1)
    if xb <= xa or yb <= ya or length <= 0 or a <= 0:
        return
    r, g, b = (float(c) for c in rgb)
    _cone(buf, float(x0), float(y0), float(ux), float(uy), float(length), float(w0), float(w1),
          r, g, b, float(a), float(falloff), float(start), float(spread), xa, xb, ya, yb)
