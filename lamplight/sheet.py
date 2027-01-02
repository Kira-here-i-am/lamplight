"""Looking at a loop without playing it.

    python -m lamplight.sheet SCENE.py sheet T0 T1 N COLS [--scale 0.25] [--name NAME]
        N frames across [T0, T1), tiled, each labelled with its time. The whole loop at a glance.
    python -m lamplight.sheet SCENE.py strip T0 N [--fps 15] [--crop X0 Y0 X1 Y1] [--cols 3]
        N CONSECUTIVE frames at the delivery fps, optionally cropped. A contact sheet can't show a
        step that exists only between frames; a strip of neighbours can.
    python -m lamplight.sheet SCENE.py still T [T ...]
        Full-size stills.
    python -m lamplight.sheet SCENE.py look T --crop X0 Y0 X1 Y1 [--crop ...] [--zoom 1] [--overview 0.25]
                                              [--against OLD.png]
        One render, looked at closely: an overview with each region boxed and numbered, and each
        region at actual pixels (--zoom 2 or more shows the pixels themselves, unsmoothed). With
        --against, each region sits beside the same region of an earlier render, labelled, so two
        versions can be compared where it matters. A big frame (a 3072 x 1920 wallpaper) can't be
        judged from a thumbnail, and its faults live in regions.

Output goes to out/ beside the scene file. Open the images and look: judging by eye is the method.
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import scene
from .post import to_srgb8


def _setup(path):
    mod = scene.load(path)
    out = os.path.join(os.path.dirname(os.path.abspath(path)), 'out')
    os.makedirs(out, exist_ok=True)
    return mod, mod.make(), out


def _label_font():
    try:
        return ImageFont.truetype('C:/Windows/Fonts/consola.ttf', 13)
    except OSError:
        return ImageFont.load_default()


def sheet(path, t0, t1, n, cols, scale=0.25, name=None):
    mod, obj, out = _setup(path)
    ts = np.linspace(t0, t1, n, endpoint=False)
    w, h = int(mod.W * scale), int(mod.H * scale)
    rows = (n + cols - 1) // cols
    im_out = Image.new('RGB', (cols * (w + 6) + 6, rows * (h + 22) + 6), (30, 30, 34))
    d = ImageDraw.Draw(im_out)
    f = _label_font()
    for i, t in enumerate(ts):
        im = Image.fromarray(to_srgb8(obj.frame(t), scene.dither_of(mod))).resize((w, h), Image.LANCZOS)
        x, y = 6 + (i % cols) * (w + 6), 6 + (i // cols) * (h + 22)
        im_out.paste(im, (x, y + 16))
        d.text((x, y), f't={t:6.2f}s', fill=(200, 200, 200), font=f)
    p = os.path.join(out, name or f'sheet_{t0:05.2f}_{t1:05.2f}.png')
    im_out.save(p)
    print(p)


def strip(path, t0, n, fps=15, crop=None, cols=3, name=None):
    mod, obj, out = _setup(path)
    f = _label_font()
    tiles = []
    for k in range(n):
        t = t0 + k / fps
        im = Image.fromarray(to_srgb8(obj.frame(t), scene.dither_of(mod)))
        if crop:
            im = im.crop(tuple(crop))
        ImageDraw.Draw(im).text((6, 4), f'{t:.3f}', fill=(255, 120, 120), font=f)
        tiles.append(im)
    w, h = tiles[0].size
    rows = (n + cols - 1) // cols
    im_out = Image.new('RGB', (w * cols, h * rows))
    for i, im in enumerate(tiles):
        im_out.paste(im, ((i % cols) * w, (i // cols) * h))
    p = os.path.join(out, name or f'strip_{t0:05.2f}.png')
    im_out.save(p)
    print(p)


def stills(path, ts):
    mod, obj, out = _setup(path)
    for t in ts:
        p = os.path.join(out, f'still_{t:05.2f}.png')
        Image.fromarray(to_srgb8(obj.frame(t), scene.dither_of(mod))).save(p)
        print(p)


def look(path, t, crops, zoom=1.0, overview=0.25, against=None, name=None):
    mod, obj, out = _setup(path)
    im = Image.fromarray(to_srgb8(obj.frame(t), scene.dither_of(mod)))
    old = Image.open(against).convert('RGB') if against else None
    if old is not None and old.size != im.size:
        old = old.resize(im.size, Image.LANCZOS)
    f = _label_font()
    stem = name or f'look_{t:05.2f}'
    ov = im.resize((int(im.width * overview), int(im.height * overview)), Image.LANCZOS)
    d = ImageDraw.Draw(ov)
    for i, (x0, y0, x1, y1) in enumerate(crops, 1):
        b = [int(v * overview) for v in (x0, y0, x1, y1)]
        d.rectangle(b, outline=(255, 120, 120))
        d.text((b[0] + 3, b[1] + 2), str(i), fill=(255, 120, 120), font=f)
    p = os.path.join(out, f'{stem}_overview.png'); ov.save(p); print(p)
    resample = Image.NEAREST if zoom >= 2 else Image.LANCZOS
    for i, box in enumerate(crops, 1):
        tiles = [('now', im.crop(tuple(box)))]
        if old is not None:
            tiles.append(('before', old.crop(tuple(box))))
        w, h = tiles[0][1].size
        w, h = int(w * zoom), int(h * zoom)
        sheet_im = Image.new('RGB', (len(tiles) * (w + 6) + 6, h + 28), (30, 30, 34))
        dd = ImageDraw.Draw(sheet_im)
        for k, (label, tile) in enumerate(tiles):
            x = 6 + k * (w + 6)
            sheet_im.paste(tile.resize((w, h), resample), (x, 22))
            dd.text((x, 4), f'{i}  {label}  {box}', fill=(200, 200, 200), font=f)
        p = os.path.join(out, f'{stem}_crop{i}.png'); sheet_im.save(p); print(p)


def main():
    ap = argparse.ArgumentParser(prog='python -m lamplight.sheet')
    ap.add_argument('scene')
    sub = ap.add_subparsers(dest='what', required=True)
    s = sub.add_parser('sheet')
    s.add_argument('t0', type=float); s.add_argument('t1', type=float)
    s.add_argument('n', type=int); s.add_argument('cols', type=int)
    s.add_argument('--scale', type=float, default=0.25); s.add_argument('--name')
    s = sub.add_parser('strip')
    s.add_argument('t0', type=float); s.add_argument('n', type=int)
    s.add_argument('--fps', type=float, default=15); s.add_argument('--crop', type=int, nargs=4)
    s.add_argument('--cols', type=int, default=3); s.add_argument('--name')
    s = sub.add_parser('still')
    s.add_argument('t', type=float, nargs='+')
    s = sub.add_parser('look')
    s.add_argument('t', type=float)
    s.add_argument('--crop', type=int, nargs=4, action='append', required=True)
    s.add_argument('--zoom', type=float, default=1.0); s.add_argument('--overview', type=float, default=0.25)
    s.add_argument('--against'); s.add_argument('--name')
    a = ap.parse_args()
    if a.what == 'sheet':
        sheet(a.scene, a.t0, a.t1, a.n, a.cols, a.scale, a.name)
    elif a.what == 'strip':
        strip(a.scene, a.t0, a.n, a.fps, a.crop, a.cols, a.name)
    elif a.what == 'look':
        look(a.scene, a.t, a.crop, a.zoom, a.overview, a.against, a.name)
    else:
        stills(a.scene, a.t)


if __name__ == '__main__':
    main()
