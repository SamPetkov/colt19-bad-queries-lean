"""Queries after fixed and harmonic steps on a noisy scalar quadratic.

Run python make_motion.py with Python 3 and Pillow installed.
The animation is saved beside this script.
"""

from functools import lru_cache
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H, S = 840, 420, 2
NAVY = "#0B192B"
WHITE, MUTED = "#F5F1E8", "#ACC1D3"
TEAL, GOLD, CORAL = "#42DFCD", "#FFC85C", "#FF8978"
GRID, GUIDE = "#213950", "#526E86"


@lru_cache(maxsize=None)
def font(size, face):
    options = {
        "text": ("segoeui.ttf", "DejaVuSans.ttf"),
        "bold": ("segoeuib.ttf", "DejaVuSans-Bold.ttf"),
        "mono": ("consola.ttf", "DejaVuSansMono.ttf"),
    }
    windows, portable = options[face]
    for name in (Path("C:/Windows/Fonts") / windows, portable,
                 Path("/usr/share/fonts/truetype/dejavu") / portable):
        try:
            return ImageFont.truetype(str(name), S * size)
        except OSError:
            pass
    return ImageFont.load_default(size=S * size)


def palette():
    # Keep the same shades on every frame, including antialiased edges.
    colors = [NAVY, GRID, GUIDE, MUTED, WHITE, GOLD, TEAL, CORAL,
              "#123F4C", "#3A2C39", "#2B455A", "#604352", "#26717C"]
    rgb = [bytes.fromhex(color[1:]) for color in colors]
    shades = list(rgb)
    for color in rgb[1:]:
        shades.extend(bytes(round(a + (b-a)*t/16) for a, b in zip(rgb[0], color))
                      for t in range(1, 16))
    result = Image.new("P", (1, 1))
    result.putpalette(b"".join(shades))
    return result


PALETTE = palette()


class Canvas:
    def __init__(self):
        self.image = Image.new("RGB", (W * S, H * S), NAVY)
        self.draw = ImageDraw.Draw(self.image)

    def label(self, x, y, value, size=18, color=WHITE, face="text", anchor="lm"):
        self.draw.text((S*x, S*y), value, font=font(size, face),
                       anchor=anchor, fill=color)

    def line(self, points, color=GRID, width=1):
        self.draw.line([(S*x, S*y) for x, y in points], fill=color,
                       width=round(S*width), joint="curve")

    def box(self, x, y, u, v, color):
        self.draw.rectangle((S*x, S*y, S*u, S*v), fill=color)

    def dot(self, x, y, radius, color):
        self.draw.ellipse((S*(x-radius), S*(y-radius), S*(x+radius),
                           S*(y+radius)), fill=color)

    def finish(self):
        image = self.image.resize((W, H), Image.Resampling.LANCZOS)
        return image.quantize(palette=PALETTE, dither=Image.Dither.NONE)


STEPS = 32
COUNT = 4 * STEPS
rng = random.Random(261201041)
NOISE = [rng.choice([-1, 1]) for _ in range(STEPS)]


def queries():
    fixed, harmonic = [], []
    w = v = 0
    for t, error in enumerate(NOISE, 1):
        w -= w + error
        v -= (v + error) / t
        fixed.append(w)
        harmonic.append(v)
        assert w == -error
        assert math.isclose(v, sum(fixed)/t, abs_tol=1e-12)
    return fixed, harmonic


FIXED, HARMONIC = queries()


def frame(i):
    c = Canvas()
    # The cursor traces the line to the next step. Markers and labels stay
    # at the discrete observations. Both algorithms see the same errors.
    t, sub = divmod(i, 4)
    t += 1
    frac = sub/4 if t < STEPS else 0
    c.label(32, 36, "Two ways to follow a noisy gradient", 25, WHITE, "bold")
    c.label(803, 38, f"Step {t:2} / {STEPS}", 21, GOLD, "mono", "rm")
    c.line([(32, 68), (808, 68)])
    c.label(32, 96, "Next query on one run", 19, WHITE, "bold")
    c.label(515, 96, "Expected loss", 19, WHITE, "bold")
    c.line([(490, 88), (490, 325)])

    def plot(left, width, values, height, marks):
        def x(j):
            return left + j * width/(STEPS-1)

        for y, mark in marks:
            c.label(left-12, y, mark, 16, MUTED, "mono", "rm")
            c.line([(left, y), (left+width, y)], GUIDE if mark == "0" else GRID)
        for step in (1, 8, 16, 24, 32):
            pos = x(step-1)
            c.line([(pos, 133), (pos, 292)])
            c.label(pos, 314, str(step), 15, MUTED, "mono", "mm")
        cursor = x(t-1+frac)
        c.line([(cursor, 124), (cursor, 301)], GOLD, 1)
        for series, color in zip(values, (CORAL, TEAL)):
            points = [(x(j), height(value)) for j, value in enumerate(series)]
            c.line(points, "#604352" if color == CORAL else "#26717C", 1.4)
            y = points[t-1][1]
            if t < STEPS:
                y += frac * (points[t][1] - y)
            c.line(points[:t] + [(cursor, y)], color, 2.5)
            for xx, yy in points[:t]:
                c.dot(xx, yy, 2.4, color)
            c.dot(*points[t-1], 7 if color == CORAL else 5, color)

    plot(72, 388, (FIXED, HARMONIC), lambda w: 212 - 79*w,
         [(133, "+1"), (212, "0"), (291, "−1")])
    # F(w) = w²/2. Independence gives E[(sum of t errors)²] = t.
    plot(563, 234, ([0.5]*STEPS, [0.5/k for k in range(1, STEPS+1)]),
         lambda loss: 291 - 316*loss, [(133, "0.5"), (212, "0.25"), (291, "0")])

    c.line([(32, 335), (808, 335)])
    for y, name, sequence, risk, color in [
        (356, "Fixed step   1", FIXED, "1 / 2", CORAL),
        (389, "Shrinking step   1 / t", HARMONIC, "1 / (2t)", TEAL),
    ]:
        c.dot(41, y+1, 5, color)
        c.label(58, y, name, 18, color, "bold")
        value = sequence[t-1]
        if abs(value) < 1e-10:
            value = 0.0
        c.label(460, y, f"w = {value: .3f}", 19, color, "mono", "rm")
        c.label(797, y, f"{risk} = {0.5 if sequence is FIXED else 0.5/t:.3f}",
                19, color, "mono", "rm")
    return c.finish()

if __name__ == "__main__":
    frames = [frame(i) for i in range(COUNT)]
    frames[0].save(Path(__file__).with_name("motion.gif"), save_all=True,
                   append_images=frames[1:], duration=80, loop=0, optimize=True)
