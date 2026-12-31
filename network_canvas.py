"""Shared drawing primitives for the GRU and MLP walkthroughs."""
import math
from functools import lru_cache
from pathlib import Path

from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont


# Draw at twice the final resolution for smooth type and diagonal connections.
S, W, H = 2, 1200, 900
BG, PANEL, LINE = (11, 18, 34), (20, 31, 50), (48, 63, 88)
WHITE, GREY = (240, 245, 255), (160, 174, 198)
BLUE, GREEN, PURPLE = (92, 190, 250), (94, 226, 190), (172, 150, 250)
ORANGE, PINK = (250, 190, 115), (250, 140, 160)


@lru_cache(maxsize=None)
def font(size, bold=False):
    # Matplotlib ships these fonts across Windows, macOS and Linux.
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts" / "ttf" / name), size * S)


def mix(c, a, bg=BG):
    """Blend a color into the background. The GIF has no partial transparency."""
    a = max(0, min(1, a))
    return tuple(round(b + (x - b) * a) for x, b in zip(c, bg))


@lru_cache(maxsize=1)
def palette():
    """Use the same color ramps on every frame to avoid flickering text."""
    colors = [BG, PANEL, LINE]
    for bg in (BG, PANEL):
        for c in (WHITE, GREY, BLUE, GREEN, PURPLE, ORANGE, PINK):
            colors += [mix(c, i / 17, bg) for i in range(1, 18)]
    image = Image.new("P", (1, 1))
    image.putpalette([v for c in list(dict.fromkeys(colors))[:255] for v in c])
    return image


class Canvas:
    """Coordinates are in final image pixels, including line widths and radii."""

    def __init__(self):
        self.im = Image.new("RGB", (W * S, H * S), BG)
        self.d = ImageDraw.Draw(self.im)

    def line(self, pts, c, w=1.):
        self.d.line([(x * S, y * S) for x, y in pts], fill=c,
                    width=max(1, round(w * S)), joint="curve")

    def arrow(self, pts, c, w=1.6, h=7):
        self.line(pts, c, w)
        (x0, y0), (x1, y1) = pts[-2:]
        a = math.atan2(y1 - y0, x1 - x0)
        corners = [((x1 - h * math.cos(a + k)) * S, (y1 - h * math.sin(a + k)) * S)
                   for k in (.5, -.5)]
        self.d.polygon([(x1 * S, y1 * S)] + corners, fill=c)

    def circ(self, x, y, r, fill, out=None, w=1.6):
        self.d.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S],
                       fill=fill, outline=out, width=round(w * S))

    def arc(self, x, y, r, start, end, color, width):
        self.d.arc([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S],
                   start, end, fill=color, width=round(width * S))

    def box(self, x0, y0, x1, y1, fill, out=None, w=1.4, r=10):
        self.d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], r * S,
                                 fill=fill, outline=out, width=round(w * S))

    def text(self, x, y, t, c=WHITE, size=13, bold=False, a="mm"):
        self.d.text((x * S, y * S), t, fill=c, font=font(size, bold), anchor=a)

    def dots(self, x, y, c):
        for k in (-6, 0, 6):
            self.circ(x, y + k, 1.6, c, c, .5)
