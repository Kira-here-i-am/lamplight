"""lamplight: small tools for looping animations made as pure functions of time, with light as
the medium. See README.md."""
from .raster import Batch
from .ease import smooth, ease, ramp, mix, level
from .post import blur, bloom, lift, to_srgb8
from .marks import cursive, polyline, soft_box, Type
from .shape import fill, mask, add, Shape
from .noise import Noise
from .light import cone

__version__ = '0.2.0'
