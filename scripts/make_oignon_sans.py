#!/usr/bin/env python3
"""Make Oignon Sans, the interface's face, from Hanken Grotesk: its sharp ends rounded as ink on paper, its dots round.

Hanken Grotesk is under the SIL Open Font License 1.1, with no reserved name; so is this face, whose licence stands
beside its files. Needs shapely, fonttools and brotli, which the application does not.

Usage: make_oignon_sans.py OUT_DIR latin=HANKEN_LATIN.woff2 latin-ext=HANKEN_LATIN_EXT.woff2
"""

import sys
from pathlib import Path

from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

WEIGHTS = (400, 500, 600)
# For 1000 units: the radius of an end, the filling of a join, the largest side of a dot, the error of an outline.
ROUND, FILL, DOT, ERROR = 31.0, 10.0, 170.0, 0.45
# A piece larger than this is a stroke and no corner. What is this deep in the drawing may lose no more than a point.
STROKE, DEEP, LOSS = 700.0, 14.0, 200.0
STEPS = 14


def parts_of(shape) -> list:
    return [one for one in getattr(shape, "geoms", [shape]) if one.area > 0]


def contours(recorded: list) -> list:
    """The glyph's outlines as points, its curves cut in short lines."""
    out, line = [], []
    for name, given in recorded:
        if name == "moveTo":
            line = [given[0]]
        elif name == "lineTo":
            line.append(given[0])
        elif name == "qCurveTo":
            points = list(given)
            for at, bend in enumerate(points[:-1]):
                after = points[at + 1]
                end = after if at == len(points) - 2 else ((bend[0] + after[0]) / 2, (bend[1] + after[1]) / 2)
                start = line[-1]
                for step in range(1, STEPS + 1):
                    t = step / STEPS
                    line.append(tuple((1 - t) ** 2 * start[i] + 2 * t * (1 - t) * bend[i] + t * t * end[i] for i in (0, 1)))
        else:
            if len(line) > 2:
                out.append(line)
            line = []
    return out


def turns(line: list) -> float:
    return sum(line[i - 1][0] * line[i][1] - line[i][0] * line[i - 1][1] for i in range(len(line)))


def drawn(lines: list):
    """What the outlines fill, the largest first: what stands in a hole, as the c of a copyright sign, is laid after it."""
    shape = Polygon()
    for line in sorted(lines, key=lambda one: -abs(turns(one))):
        one = Polygon(line).buffer(0)
        shape = shape.union(one) if turns(line) < 0 else shape.difference(one)
    return shape


def softened(lines: list, radius: float):
    """The glyph with its ends rounded and its joins filled a little; a dot is a disc."""
    made = []
    for part in parts_of(drawn(lines)):
        left, low, right, high = part.bounds
        wide, tall = right - left, high - low
        if max(wide, tall) < DOT and 0.75 < wide / tall < 1.33 and part.area > 0.9 * wide * tall:
            made.append(Point((left + right) / 2, (low + high) / 2).buffer((wide + tall) / 4 * 1.06, 32))
            continue
        kept = part.buffer(-radius, 24).buffer(radius, 24)
        # A thin join that went away touches what is left on two sides: it is given back.
        for bit in parts_of(part.difference(kept)):
            if bit.area > 20 and sum(one.area > 1 for one in parts_of(bit.buffer(1).intersection(kept))) > 1:
                kept = kept.union(bit.buffer(0.5))
        # A thin stroke, as the bar of a dollar, is narrower than the round: it is given back with a smaller one.
        for share in (0.85, 0.7, 0.5, 0.3, 0.15):
            fine = part.buffer(-radius * share, 24).buffer(radius * share, 24)
            lost = [bit for bit in parts_of(fine.difference(kept)) if bit.area > STROKE * (radius / ROUND) ** 2]
            kept = unary_union([kept, *(bit.buffer(0.5) for bit in lost)])
        made.append(kept)
    return unary_union(made).buffer(FILL, 24).buffer(-FILL, 24).simplify(ERROR)


def glyph(shape):
    pen = TTGlyphPen(None)
    for part in parts_of(shape):
        part = orient(part, -1)
        for ring in (part.exterior, *part.interiors):
            points = [(round(x), round(y)) for x, y in ring.coords[:-1]]
            points = [point for at, point in enumerate(points) if point != points[at - 1]]
            if len(points) > 2:
                pen.moveTo(points[0])
                for point in points[1:]:
                    pen.lineTo(point)
                pen.closePath()
    return pen.glyph()


def make(source: str, weight: int, out: Path) -> None:
    font = instantiateVariableFont(TTFont(source), {"wght": weight})
    glyphs, unit = font.getGlyphSet(), font["head"].unitsPerEm / 1000
    made = {}
    for name in font.getGlyphOrder():
        pen = DecomposingRecordingPen(glyphs)
        glyphs[name].draw(pen)
        lines = contours(pen.value)
        if lines:
            soft = softened(lines, ROUND * unit * (1 + (weight - 400) / 900))
            gone = max((bit.area for bit in parts_of(drawn(lines).buffer(-DEEP * unit).difference(soft))), default=0)
            if gone > LOSS * unit**2:
                sys.exit(f"{out.name}: {name} loses a stroke ({gone:.0f})")
            made[name] = glyph(soft)
    for name, one in made.items():
        font["glyf"][name] = one
        one.recalcBounds(font["glyf"])
        font["hmtx"][name] = (font["hmtx"][name][0], one.xMin)
    for table in ("fpgm", "prep", "cvt ", "gasp"):
        if table in font:
            del font[table]
    for record in font["name"].names:
        if record.nameID in (1, 3, 4, 6, 16):
            record.string = "OignonSans" if record.nameID == 6 else "Oignon Sans"
    font.flavor = "woff2"
    font.save(out)
    print(out.name, len(made), "glyphs,", out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    for given in sys.argv[2:]:
        subset, _, source = given.partition("=")
        for weight in WEIGHTS:
            make(source, weight, folder / f"oignon-sans-{subset}-{weight}.woff2")
