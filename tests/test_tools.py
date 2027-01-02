"""Tests for the area tools: shapes, noise, light, and drawing into single-precision frames.

    .venv/bin/python -m pytest tests
"""
import numpy as np
import pytest

from lamplight import Batch, Noise, bloom, cone, fill, mask


# shapes ----------------------------------------------------------------------------------------

def test_rect_coverage_is_its_area():
    # a rectangle at fractional position: total coverage equals its area, edges are fractional
    xs = np.array([10.3, 30.8, 30.8, 10.3]); ys = np.array([5.25, 5.25, 17.75, 17.75])
    cov, y0, x0 = mask(xs, ys, 40, 40, ss=8)
    assert cov.sum() == pytest.approx(20.5 * 12.5, rel=1e-3)
    assert cov.max() == pytest.approx(1.0)
    assert 0.0 < cov[5 - y0, 10 - x0] < 1.0          # corner pixel partly covered


def test_triangle_and_concave_areas():
    tri = (np.array([2.0, 22.0, 2.0]), np.array([2.0, 2.0, 18.0]))
    cov, _, _ = mask(*tri, 30, 30, ss=16)
    assert cov.sum() == pytest.approx(0.5 * 20 * 16, rel=5e-3)
    # an L shape: a 20x20 square with a 10x10 bite out of a corner
    L = (np.array([0.0, 20, 20, 10, 10, 0]), np.array([0.0, 0, 10, 10, 20, 20]))
    cov, _, _ = mask(*L, 30, 30, ss=8)
    assert cov.sum() == pytest.approx(300.0, rel=1e-3)


def test_polygon_outside_frame():
    cov, _, _ = mask(np.array([-50.0, -40, -40]), np.array([0.0, 0, 10]), 20, 20)
    assert cov is None


def test_clipped_polygon_counts_only_inside():
    cov, y0, x0 = mask(np.array([-10.0, 10, 10, -10]), np.array([0.0, 0, 10, 10]), 20, 20, ss=8)
    assert (y0, x0) == (0, 0)
    assert cov.sum() == pytest.approx(100.0, rel=1e-3)


def test_fill_with_colour_function_and_opacity():
    buf = np.zeros((20, 20, 3))
    xs = np.array([0.0, 20, 20, 0]); ys = np.array([0.0, 0, 20, 20])
    fill(buf, xs, ys, lambda X, Y: np.stack([X / 20, Y / 20, np.zeros_like(X)], -1), a=0.5)
    assert buf[0, 19, 0] == pytest.approx(0.5 * 19.5 / 20, rel=1e-5)   # red follows x
    assert buf[19, 0, 1] == pytest.approx(0.5 * 19.5 / 20, rel=1e-5)   # green follows y
    fill(buf, xs, ys, (1.0, 1.0, 1.0), a=1.0)
    assert np.allclose(buf, 1.0)


# noise -----------------------------------------------------------------------------------------

def test_noise_is_seeded_bounded_and_smooth():
    x, y = np.meshgrid(np.linspace(0, 8, 200), np.linspace(0, 8, 200))
    a = Noise(3).fbm(x, y, octaves=4)
    assert np.array_equal(a, Noise(3).fbm(x, y, octaves=4))
    assert not np.allclose(a, Noise(4).fbm(x, y, octaves=4))
    assert np.abs(a).max() < 1.2 and a.std() > 0.05
    assert np.abs(np.diff(a, axis=1)).max() < 0.25       # neighbours 0.04 apart stay close


def test_noise_loop_closes_and_keeps_contrast():
    n = Noise(5)
    x, y = np.meshgrid(np.linspace(0, 6, 120), np.linspace(0, 6, 120))
    T = 8.0
    assert np.allclose(n.loop(x, y, 0.0, T), n.loop(x, y, T, T))
    near = n.loop(x, y, T - 1e-3, T)
    assert np.abs(near - n.loop(x, y, 0.0, T)).max() < 0.02      # no jump at the seam
    s0 = n.loop(x, y, 0.0, T).std(); smid = n.loop(x, y, T / 2, T).std()
    assert smid == pytest.approx(s0, rel=0.35)                    # not flat halfway through


# light -----------------------------------------------------------------------------------------

def test_cone_is_symmetric_additive_and_one_sided():
    buf = np.full((80, 160, 3), 0.1)
    cone(buf, 20, 40, 0.0, 120, 3, 15, (1, 1, 1), 0.8)
    assert buf.min() >= 0.1 - 1e-12                                # adds, never darkens
    assert np.allclose(buf[40 - 10], buf[40 + 9])                  # mirror across the axis (rows 30, 49)
    assert np.allclose(buf[:, :19], 0.1)                           # nothing behind the source
    assert buf[40, 60, 0] > buf[20, 60, 0] > 0.1                   # brightest on the axis
    assert buf[40, 40, 0] > buf[40, 130, 0]                        # fades along its length


# single precision ------------------------------------------------------------------------------

def test_float32_frames_draw_and_bloom():
    buf = np.zeros((60, 60, 3), dtype=np.float32)
    ref = np.zeros((60, 60, 3))
    for b in (buf, ref):
        B = Batch()
        B.box(30, 30, 10, 6, 0.3, 2, (1.0, 0.8, 0.5), 1.0, glow_w=4, glow_a=0.3)
        B.draw(b)
    assert np.abs(buf - ref).max() < 1e-5                     # same marks, either precision
    fill(buf, np.array([0.0, 20, 20]), np.array([0.0, 0, 20]), (0.2, 0.3, 0.4))
    cone(buf, 5, 50, -0.2, 50, 2, 8, (0.5, 0.5, 0.6), 0.5)
    out = bloom(buf)
    assert buf.dtype == np.float32 and out.dtype == np.float32


def test_shape_paints_like_fill_and_caches():
    from lamplight import Shape
    xs = np.array([3.2, 27.9, 20.0, 5.0]); ys = np.array([2.5, 6.0, 25.5, 21.0])
    col = lambda X, Y: np.stack([X / 30, Y / 30, 0.5 + 0 * X], -1)
    a = np.zeros((30, 30, 3), np.float32); b = np.zeros((30, 30, 3), np.float32)
    fill(a, xs, ys, col, a=0.7)
    sh = Shape(xs, ys, col, 30, 30)
    sh.paint(b, a=0.7)
    assert np.abs(a - b).max() < 1e-6
    sh.paint(b, a=0.7)                                   # painting twice composites twice
    assert not np.allclose(a, b)


def test_shape_paints_with_an_opacity_array():
    from lamplight import Shape
    sh = Shape(np.array([0.0, 20, 20, 0]), np.array([0.0, 0, 10, 10]), (1.0, 1.0, 1.0), 10, 20)
    buf = np.zeros((10, 20, 3), np.float32)
    ramp = np.linspace(0, 1, 20, dtype=np.float32)[None, :, None]      # fade in from the left
    sh.paint(buf, ramp)
    assert buf[5, 0, 0] == pytest.approx(0.0) and buf[5, 19, 0] == pytest.approx(1.0)


def test_sheet_look_writes_overview_and_crops(tmp_path):
    from lamplight import sheet
    scene = tmp_path / 'tiny.py'
    scene.write_text(
        "import numpy as np\n"
        "W, H = 64, 40\nT = 1.0\n"
        "class S:\n"
        "    def frame(self, t):\n"
        "        b = np.zeros((H, W, 3), np.float32); b[10:20, 10:30] = 0.8; return b\n"
        "def make():\n    return S()\n")
    old = tmp_path / 'old.png'
    from PIL import Image
    Image.new('RGB', (64, 40), (20, 20, 20)).save(old)
    sheet.look(str(scene), 0.0, [(5, 5, 35, 25), (40, 0, 64, 40)], zoom=2, against=str(old))
    outs = sorted(p.name for p in (tmp_path / 'out').iterdir())
    assert outs == ['look_00.00_crop1.png', 'look_00.00_crop2.png', 'look_00.00_overview.png']
    crop = Image.open(tmp_path / 'out' / 'look_00.00_crop1.png')
    assert crop.size == (6 + 2 * (60 + 6), 40 + 28)         # two tiles, zoomed 2x, with labels


def test_dither_dissolves_bands_and_holds_still():
    from lamplight.post import to_srgb8
    H, W = 64, 512
    ramp = np.broadcast_to(np.linspace(0.03, 0.06, W, dtype=np.float32)[None, :, None], (H, W, 3)).copy()
    plain, dith = to_srgb8(ramp), to_srgb8(ramp, 1.0)
    assert np.array_equal(plain, to_srgb8(ramp, 0.0))                  # off by default
    assert np.array_equal(dith, to_srgb8(ramp, 1.0))                   # the same pattern every frame
    want = ramp[0, :, 0] * 255
    err_plain = np.abs(plain[..., 0].mean(0) - want).max()
    err_dith = np.abs(dith[..., 0].mean(0) - want).max()
    assert err_plain > 0.4                                             # bands: up to half a level off
    assert err_dith < 0.25                                             # averaged, the ramp comes back
    assert len(np.unique(plain[..., 0].mean(0))) < 10                  # eight or nine flat steps


def test_scene_encode_options_override_defaults():
    import types
    from lamplight.encode import x264_options, X264
    plain = x264_options(types.SimpleNamespace(), 18)
    assert plain == dict(X264, crf='18')
    mine = x264_options(types.SimpleNamespace(ENCODE={'tune': 'film', 'crf': 14}), 18)
    assert mine['tune'] == 'film' and mine['crf'] == '14' and mine['preset'] == X264['preset']


def test_lift_raises_darks_and_keeps_ends():
    from lamplight import lift
    x = np.array([0.0, 0.02, 0.5, 1.0], np.float32)
    y = lift(x, 0.2)
    assert y[0] == 0 and abs(y[-1] - 1) < 1e-6
    assert y[1] > 5 * x[1]                      # darks come up a lot
    gain = y[1:] / x[1:]
    assert np.all(np.diff(gain) < 0)            # the brighter a tone, the less it's lifted
    assert np.all(np.diff(y) > 0) and y.dtype == np.float32
