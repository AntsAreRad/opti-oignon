#!/usr/bin/env python3
"""A being drawn from its rules of growth, at the size Home shows it.

``draw(plan, beats)`` grows a bulb, a hat, leaves, a beard and a moustache from the rules ``growth.rules`` read in a
genome, and gives pictures of palette roles, never of colours: a painter picks those. Nothing is a pattern: a root has a
heading at each step, leans toward the bundle it belongs to, sways and turns around it, and the shape is what comes out.

What keeps it a being, by construction and with nothing drawn again or thrown away: every rule has bounds, a root always
goes down, a corridor that narrows with depth holds it, and the brim leaves the face its room.

Integers only, so that every machine draws the same dots: lengths and shares are in 1/65536, angles in 1/65536 of a turn,
and what varies beyond the rules comes from the being's own keyed stream. Pure: no clock, nothing read but the sine table,
nothing written. ``beats`` are moments of a loop of sway, in 1/65536: 0 is the pose at rest.
"""

import math
from typing import NamedTuple

from . import growth, lawfiles, rng

# Every new module hardcodes this; it is never overridable.
checkpoint_before_apply = True

ONE = 1 << 16
DOMAIN = "portrait.draw"
ROLES = ("clear", "ink", "gloss", "skin_line", "skin_dark", "skin_mid", "skin_light", "blush", "nose",
         "hat_dark", "hat_mid", "hat_light", "leaf_dry", "band", "beard_line", "beard_dark", "beard_light",
         "silver_line", "silver", "white", "bloom_dark", "bloom_mid", "bloom_light", "bloom_green")
(CLEAR, INK, GLOSS, SKIN_LINE, SKIN_DARK, SKIN_MID, SKIN_LIGHT, BLUSH, NOSE, HAT_DARK, HAT_MID, HAT_LIGHT, LEAF_DRY, BAND,
 BEARD_LINE, BEARD_DARK, BEARD_LIGHT, SILVER_LINE, SILVER, WHITE, BLOOM_DARK, BLOOM_MID, BLOOM_LIGHT,
 BLOOM_GREEN) = range(len(ROLES))
STAGES = ("mature", "bolting", "dormant")

WIDTH, HEIGHT = 250, 330
AXIS, FOOT = 124, 240
RADIAN = 10430                  # one radian, in 1/65536 of a turn
STEEP = 18350                   # a hanging lock never leaves the vertical by more than this slope (.28)
GREY_FULL = 256


class Picture(NamedTuple):
    """``width * height`` palette roles, row by row."""

    width: int
    height: int
    dots: bytes


def _k(thousandths):
    """A share in thousandths, in 1/65536."""
    return thousandths * ONE // 1000


def _mul(a, b):
    return (a * b) >> 16


def _div(a, b):
    return (a << 16) // b


def _held(value, low, high):
    return max(low, min(high, value))


def _round(value):
    """The nearest whole number of a 1/65536 length."""
    return (value + ONE // 2) >> 16


def _halvings():
    """``2 ** (2 ** -k)`` for k 1 to 16, in 1/2^30, each the square root of the one before."""
    out, held = [], 2 << 30
    for _ in range(16):
        held = math.isqrt(held << 30)
        out.append(held)
    return tuple(out)


_HALVINGS = _halvings()


def _log2(x):
    """The base-two logarithm of a positive 1/65536 number, in 1/65536."""
    top = x.bit_length() - 1
    held, out = x << 30 >> top, (top - 16) << 16
    for bit in range(15, -1, -1):
        held = held * held >> 30
        if held >= 2 << 30:
            held >>= 1
            out += 1 << bit
    return out


def _exp2(x):
    """Two to a 1/65536 power, in 1/65536."""
    whole, held = x >> 16, 1 << 30
    for at, factor in enumerate(_HALVINGS):
        if x & (1 << (15 - at)):
            held = held * factor >> 30
    return held >> 14 - whole if whole <= 14 else held << whole - 14


def _pow(x, p):
    """``x ** p`` for ``x`` from 0 to 1, both in 1/65536."""
    if x <= 0:
        return 0
    return ONE if x >= ONE else _exp2(_mul(_log2(x), p))


def _tanh(x):
    e = _exp2(_held(x * 2 * 94548 >> 16, -12 * ONE, 12 * ONE))      # 94548 is 1 / ln 2
    return _div(e - ONE, e + ONE)


def _wave(turns, sine):
    """The sine of an angle in 1/65536 of a turn, in 1/65536: the frozen table, interpolated."""
    at, rest = turns >> 6, turns & 63
    low = sine[at & 1023]
    return (low * 64 + (sine[(at + 1) & 1023] - low) * rest) >> 5


class _Sheet:
    """The dots being painted, and the few strokes everything is made of."""

    def __init__(self, dots=None):
        self.dots = bytearray(WIDTH * HEIGHT) if dots is None else bytearray(dots)
        self.sine = lawfiles.sine()

    def sin(self, turns):
        return _wave(turns, self.sine)

    def cos(self, turns):
        return _wave(turns + ONE // 4, self.sine)

    def put(self, where, role):
        for at in where:
            self.dots[at] = role

    def spot(self, x, y, role):
        if 0 <= x < WIDTH and 0 <= y < HEIGHT:
            self.dots[y * WIDTH + x] = role

    def oval(self, cx, cy, rx, ry):
        """The dots inside an ellipse; its measures in 1/65536."""
        out = []
        for y in range(max(0, (cy - ry) >> 16), min(HEIGHT, ((cy + ry) >> 16) + 2)):
            v = _div((y << 16) - cy, ry)
            for x in range(max(0, (cx - rx) >> 16), min(WIDTH, ((cx + rx) >> 16) + 2)):
                u = _div((x << 16) - cx, rx)
                if u * u + v * v < 64553 << 16:
                    out.append(y * WIDTH + x)
        return out

    def tube(self, points, widths):
        """``{dot: (side, along)}`` of a stroke whose width changes: side -1 left to 1 right, along 0 to 1."""
        best, last = {}, len(points) - 1
        for i, ((cx, cy), wide) in enumerate(zip(points, widths)):
            half = wide >> 1
            room = half * half
            for y in range(max(0, (cy - half + ONE - 1) >> 16), min(HEIGHT - 1, (cy + half) >> 16) + 1):
                dy = (y << 16) - cy
                span = math.isqrt(room - dy * dy)
                for x in range(max(0, (cx - span + ONE - 1) >> 16), min(WIDTH - 1, (cx + span) >> 16) + 1):
                    dx = (x << 16) - cx
                    depth = math.isqrt(dx * dx + dy * dy) - half
                    held = best.get(y * WIDTH + x)
                    if held is None or depth < held[0]:
                        best[y * WIDTH + x] = (depth, i)
        out, ways = {}, {}
        for at, (_depth, i) in best.items():
            way = ways.get(i)
            if way is None:
                (ax, ay), (bx, by) = points[max(0, i - 1)], points[min(last, i + 1)]
                tx, ty = bx - ax, by - ay
                way = ways[i] = (tx, ty, max(1, math.isqrt(tx * tx + ty * ty)), max(1, widths[i] >> 1), i * ONE // max(1, last))
            tx, ty, size, half, along = way
            cx, cy = points[i]
            across = (tx * ((at // WIDTH << 16) - cy) - ty * ((at % WIDTH << 16) - cx)) // size
            out[at] = (_held(_div(across, half), -ONE, ONE), along)
        return out

    def edge(self, mask, role=INK):
        """The mask's own outer dots."""
        self.put([at for at in mask if not (at % WIDTH and at - 1 in mask and at + 1 in mask
                                            and at - WIDTH in mask and at + WIDTH in mask)], role)

    def rim(self):
        """An outline around everything drawn."""
        dots, out = self.dots, []
        for y in range(HEIGHT):
            for x in range(WIDTH):
                at = y * WIDTH + x
                if not dots[at] and ((x and dots[at - 1]) or (x + 1 < WIDTH and dots[at + 1])
                                     or (y and dots[at - WIDTH]) or (y + 1 < HEIGHT and dots[at + WIDTH])):
                    out.append(at)
        self.put(out, INK)


def _around(mask):
    """The dots that touch a mask from outside."""
    return {at + step for at in mask for step in (-1, 1, -WIDTH, WIDTH)} - mask.keys()


def _widths(stops, count):
    """A width at each of ``count`` points, straight between the stops."""
    out, last = [], len(stops) - 1
    for i in range(count):
        at = i * last * ONE // (count - 1)
        k = min(last - 1, at >> 16)
        out.append(stops[k] + _mul(stops[k + 1] - stops[k], at - (k << 16)))
    return out


def _curve(points, count=90):
    """A smooth line through a few points."""
    held = [tuple(2 * a - b for a, b in zip(points[0], points[1]))] + list(points)
    held.append(tuple(2 * a - b for a, b in zip(points[-1], points[-2])))
    each, out = max(12, count // (len(points) - 1)), []
    for i in range(1, len(held) - 2):
        for step in range(each):
            t = step * ONE // each
            t2 = _mul(t, t)
            t3 = _mul(t2, t)
            out.append(tuple((2 * b * ONE + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t2 + (3 * b - a - 3 * c + d) * t3)
                             >> 17 for a, b, c, d in zip(*held[i - 1:i + 3])))
    return out + [points[-1]]


# ---------------------------------------------------------------------------
# The bulb, the hat, the leaves
# ---------------------------------------------------------------------------
def _profile(rule, tall):
    """The bulb's half-width at each row: scales laid around a belly, fuller or tighter above and below it."""
    belly, shoulder, foot, wide = _k(rule["belly"]), _k(rule["shoulder"]), _k(rule["foot"]), _k(rule["wide"])
    out = []
    for row in range(tall + 1):
        v = row * ONE // tall
        if v < belly:
            share = _pow(ONE - _pow(_div(belly - v, belly), shoulder), _div(ONE, shoulder))
        else:
            share = _pow(ONE - _pow(_div(v - belly, ONE - belly), foot), _div(ONE, _k(550) + _mul(_k(300), foot)))
        out.append(_mul(wide, share))
    return out


def _bulb(sheet, rule, top, tall, profile, brim):
    tilt = _k(rule["tilt"])
    wide, cx, cy = _k(rule["wide"]), (AXIS << 16) + 2 * tilt, (top << 16) + _k(470 * tall)
    rx, ry = _mul(wide, _k(1120)), _k(620 * tall)
    mask, axes, levels = {}, [], (SKIN_LINE, SKIN_DARK, SKIN_MID, SKIN_LIGHT)
    halves = []
    for row in range(tall + 1):
        y = top + row
        half = max(profile[row], 6 * ONE if row * 4 < tall else ONE)
        axis = (AXIS << 16) + _mul(_mul(tilt, _k(3200)), sheet.sin(row * ONE // tall // 2))
        halves.append(half)
        axes.append(axis)
        v = _div((y << 16) - cy, ry)
        shade = _mul(_k(300), _held(ONE - (y - brim - 4) * ONE // 5, 0, ONE)) if y > brim - 2 else 0
        for x in range((axis - half + ONE - 1) >> 16, ((axis + half) >> 16) + 1):
            u = _div((x << 16) - cx, rx)
            z = math.isqrt(max(0, (ONE << 16) - u * u - v * v))
            light = _held((-_k(520) * u - _k(620) * v + _k(580) * z >> 17) + ONE // 2, 0, ONE) - shade
            mask[y * WIDTH + x] = 0 if light < _k(360) else 1 if light < _k(620) else 2 if light < _k(870) else 3
    for at, level in mask.items():
        sheet.dots[at] = levels[level]
    ribs = _round(_k(rule["veins"]))
    for k in range(-ribs, ribs + 1):
        across = (2 * k + 1) * ONE // ribs
        if abs(across) >= _k(970):
            continue
        lean = sheet.sin(across // 4)
        for row in range(tall + 1):
            y = top + row
            at = y * WIDTH + _round(axes[row] + _mul(lean, halves[row]))
            if (y + k * 11 + 3) % 19 >= 4 and mask.get(at, 0):
                sheet.dots[at] = levels[mask[at] - 1]
    at = profile[_held(brim + 12 - top, 0, tall)]
    x = (AXIS << 16) + 3 * tilt
    gloss = _curve([(x - _mul(at, _k(share)), (brim + down) << 16) for share, down in ((840, 15), (840, 9), (740, 5))])
    sheet.put([dot for dot in sheet.tube(gloss, _widths((ONE, _k(2600), _k(1200)), len(gloss))) if dot in mask], GLOSS)
    sheet.edge(mask)
    return mask, axes


def _cap(sheet, points, half, brim, power, folds):
    """The sheath along its axis: broad at the brim, folded, closed at its tip."""
    last, widths = len(points) - 1, []
    for i in range(len(points)):
        q = i * ONE // last
        share = _mul(_pow(ONE - q, power), ONE - _mul(_k(200), sheet.sin(min(ONE, q * 6 // 5) // 2)))
        widths.append(2 * _mul(half, share) + ONE * 3 // 2)
    mask, brims = {}, {}
    for at, held in sheet.tube(points, widths).items():
        x, y = at % WIDTH, at // WIDTH
        if x not in brims:
            u = _div((x - AXIS) << 16, half + ONE // 2)
            brims[x] = (brim << 16) + _mul(_k(2600), math.isqrt(max(0, (ONE << 16) - u * u)))
        if y << 16 <= brims[x]:
            mask[at] = held
    for at, (side, along) in mask.items():
        role = HAT_DARK if side > _k(619) else HAT_LIGHT if side <= -_k(285) else HAT_MID
        if along < _k(840):
            q = (side + ONE) * folds // 2
            fold = _round(q)
            broad = max(2 * _mul(half, ONE - along), 3 * ONE)
            if 0 < fold < folds and _mul(abs(q - (fold << 16)), broad) < folds * ONE // 2:
                role = HAT_DARK if role == HAT_MID else HAT_MID if role == HAT_LIGHT else role
        sheet.dots[at] = role
    sheet.edge(mask)
    sheet.put([at for at, (side, _along) in mask.items() if side < _k(450)
               and brims[at % WIDTH] - _k(2200) <= at // WIDTH << 16 < brims[at % WIDTH] - ONE], HAT_LIGHT)


def _hat(sheet, rule, side, half, brim, limp, tall, power):
    """Its axis grows upward step by step and bends under its own weight, the more so toward the tip."""
    steps = _round(tall)
    x, y, heading = AXIS << 16, (brim + 3) << 16, 0
    lean = _mul(_k(100) + _mul(_k(160), _k(rule["side"])), _k(900))
    wobble = _k(rule["wobble"])
    points = [(x, y)]
    for step in range(steps + 3):
        u = step * ONE // steps
        weight = _mul(_mul(limp, _k(7400)), _exp2(_mul(_log2(u), _k(2300))) if u else 0)
        turn = side * (lean + weight) + 2 * _mul(_mul(_mul(wobble, _k(950)), sheet.cos(_mul(u, _k(1050)))), u)
        heading = _held(heading + turn // steps, -5 * ONE // 2, 5 * ONE // 2)
        angle = _mul(heading, RADIAN)
        x += sheet.sin(angle)
        y -= sheet.cos(angle)
        points.append((x, y))
    _cap(sheet, points, half, brim, power, _round(_k(rule["folds"])))
    return x, y


def _leaves(sheet, rule, side, top, limp, dry):
    """The outer leaves: each grows up and out, then its own weight bends it."""
    count = _held(_round(_k(rule["count"])), 2, 4)
    slots = ((side, 1000, 620), (-side, 920, 280), (side, 700, 220), (-side, 720, 660))[:count]
    for at in range(count - 1, -1, -1):
        way, size, lean = slots[at]
        steps = 56 * size * rule["reach"] // 1000000
        x, y, heading = (AXIS + 5 * way) << 16, (top + 10) << 16, _k(450) + _k(lean * 55 // 100)
        bend = _mul(_k(lean + 250), _k(550) + _k(rule["arch"]) + limp // 2)
        points = [(x, y)]
        for step in range(steps):
            heading = min(heading + _k(4) + _mul(_mul(_k(34), step * ONE // steps), bend), _k(2350))
            angle = _mul(heading, RADIAN)
            x += way * sheet.sin(angle)
            y -= sheet.cos(angle)
            points.append((x, y))
        broad, last = 9 * _k(700 + 300 * size // 1000), len(points) - 1
        widths = [max(_k(1450), _mul(broad, ONE - _pow(i * ONE // last, _k(2400)))) for i in range(len(points))]
        mask = sheet.tube(points, widths)
        for dot, (across, along) in mask.items():
            tip = dry and at == 0 and along > _k(860)
            sheet.dots[dot] = LEAF_DRY if tip else HAT_DARK if across > _k(575) else HAT_LIGHT if across <= -_k(425) else HAT_MID
        sheet.edge(mask)


def _bloom(sheet, cx, cy):
    """The ball of flowers at the tip of the stalk."""
    r = 15 * ONE
    for at in sheet.oval(cx, cy, r, r):
        u, v = _div((at % WIDTH << 16) - cx, r), _div((at // WIDTH << 16) - cy, r)
        z = math.isqrt(max(0, (ONE << 16) - u * u - v * v))
        light = (-_k(520) * u - _k(620) * v + _k(580) * z >> 17) + ONE // 2
        sheet.dots[at] = BLOOM_DARK if light < _k(240) else BLOOM_MID if light < _k(520) else BLOOM_LIGHT
    for i in range(34):
        angle, far = i * 24931, _mul(_mul(r, _k(900)), math.isqrt((2 * i + 1) * (ONE << 16) // 68))     # the golden angle
        x, y = _round(cx + _mul(far, sheet.cos(angle))), _round(cy + _mul(far, sheet.sin(angle)))
        lit = ((x + y) << 16) - cx - cy < _mul(r, _k(700))
        for dx, dy in ((1, 1), (0, 2)):
            sheet.spot(x + dx, y + dy, BLOOM_DARK)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sheet.spot(x + dx, y + dy, WHITE if lit else BLOOM_MID)
        sheet.spot(x, y, BLOOM_GREEN)
    sheet.edge(set(sheet.oval(cx, cy, r, r)))


# ---------------------------------------------------------------------------
# The beard, the moustache, the face
# ---------------------------------------------------------------------------
def _hang(sheet, rule, slim, half, beat):
    """How far aside a hanging thing is at each 1/50 of its length: it curves out, and gravity brings its tip back.

    What is thin and gathered gives way more than what is broad. The sway starts at the top and reaches the tip late.
    """
    lean = _k(rule["lean"])
    soft = _mul(_k(rule["supple"]), slim)
    side = (1 if lean >= 0 else -1) * (_k(300) + _mul(_k(550), abs(lean)))
    out, x = [], 0
    for i in range(66):
        z = i * ONE // 50
        arc = sheet.sin(_k(120) + _mul(_k(720), _exp2(_mul(_log2(z), _k(900))) if z else 0))
        slope = _mul(_mul(_mul(_k(800), soft), side), arc)
        if beat:
            late = -_mul(_k(420), z)
            slope += _mul(_mul(_mul(_k(180), soft), min(ONE, z * 3 // 2)), sheet.sin(beat + late) - sheet.sin(late))
        slope = _tanh(slope * 3 * half * 1000 // (2 * rule["long"] * STEEP))
        slope = _mul(_mul(slope, STEEP), _k(550) + _mul(_k(450), slim))
        x += slope * rule["long"] // 50000
        out.append(x)
    return out


def _aside(hung, depth, long):
    """The sideways place at a depth, both in 1/65536, along what ``_hang`` gave."""
    at = _held(depth * 50 * 1000 // long, 0, 65 * ONE)
    k = min(64, at >> 16)
    return hung[k] + _mul(hung[k + 1] - hung[k], at - (k << 16))


def _roots(sheet, rule, y0, half, bundles, plaited, stream):
    """The path of each root, grown one step at a time."""
    count = _round(_k(rule["roots"]))
    long, spread, sides, stiff = _k(rule["long"]), _k(rule["spread"]), _k(rule["sides"]), _k(rule["stiff"])
    waves, twist, sway = _k(rule["waves"]), _k(rule["twist"]), _k(rule["sway"])
    limit = _k(growth.PLAITS)
    late = stream.unit() * 12 // 10 - ONE * 6 // 10
    paths = []
    for i in range(count):
        a = 2 * i * ONE // (count - 1) - ONE
        far = abs(a)
        bundle = min(bundles - 1, (a + ONE) * bundles >> 17)
        centre = (2 * bundle + 1) * ONE // bundles - ONE if bundles > 1 else 0
        out = min(ONE, abs(a - centre) * bundles) if bundles > 1 and rule["gather"] > 450 else far
        share = ONE - _mul(sides, _pow(out, ONE * 3 // 2)) if sides > 0 else ONE + _mul(sides, ONE - far)
        length = max(12 * ONE, _mul(_mul(long, share), ONE - _mul(_k(rule["even"]), stream.unit())))
        x, y, speed = _mul(_mul(a, half), _k(760)), (y0 << 16) + 2 * _mul(far, far), 0
        points = [((AXIS << 16) + x, y)]
        for _ in range(max(4, length >> 16)):
            d = y - (y0 << 16)
            z = _div(d, long)
            home = _mul(_mul(a, half), _k(760) + _mul(spread - _k(760), min(ONE, d // 9)))
            turned = _mul(twist, min(ONE, z * 3))
            near = turned <= limit - _k(100)
            held = _k(rule["gather"]) if near else max(_k(rule["gather"]), _k(900))
            gather = _mul(held, _held(2 * (z - _k(120)), 0, ONE))
            inner = _mul(_mul(_mul(centre, half), _k(620)), spread)
            if bundles > 1 and not near:
                pull = min(ONE, (turned - limit + _k(100)) * 5)
                phase = _mul(_mul(_mul(waves, z), _k(1150)) + bundle * ONE // bundles, _k(1350))
                inner = _mul(ONE - pull, inner) + _mul(_mul(_mul(pull, half), _k(400) - _mul(_k(160), z)), sheet.sin(phase))
            target = _mul(home, ONE - gather) + _mul(inner + _mul(_mul(a - centre, half), _k(220) if near else _k(300)), gather)
            swing = sheet.sin(_mul(waves, z) + (late - _k(400)) * 1000 // 6283)
            target = _mul(target, ONE + _mul(_mul(_mul(_k(340), sway), swing), min(ONE, z * 4)))
            speed = _held(_mul(speed + _mul(stiff, target - x) // 2, _k(660)), -_k(850), _k(850))       # it always goes down
            x += speed
            y += math.isqrt((ONE << 16) - speed * speed)
            hold = _mul(_mul(half, _k(1320)), ONE - _mul(_k(280), min(_k(1200), d // 60)))
            x = _held(x, -hold, hold)                                                                   # the corridor
            points.append(((AXIS << 16) + x, y))
        paths.append((a, points))
    return paths


def _beard(sheet, rule, y0, half, grey, seed, beat):
    stream = rng.Stream(seed, DOMAIN, 1)
    bundles, plaited = growth.bundles(rule), growth.plaited(rule)
    paths = _roots(sheet, rule, y0, half, bundles, plaited, stream)
    turn = list(range(len(paths)))
    for i in range(len(turn) - 1, 0, -1):
        j = stream.below(i + 1)
        turn[i], turn[j] = turn[j], turn[i]
    wide = max(2 * ONE, _mul(half * 248 // (100 * len(paths)), _k(rule["thick"])))
    broad = _div(rule["spread"] - 750, 550)
    slim = ONE if plaited else _held(_k(950) - broad // 2 - _mul(_k(450), ONE - _k(rule["gather"]))
                                     - (_k(200) if bundles > 2 else 0), _k(220), _k(900))
    hung = _hang(sheet, rule, slim, half, beat)
    long, silver = rule["long"], grey >= 225
    strands = []
    for i, (a, points) in enumerate(paths):
        moved = [(x + _aside(hung, y - (y0 << 16), long), y) for x, y in points]
        strands.append((a, moved, turn[i] * GREY_FULL < grey * len(paths)))
    strands.sort(key=lambda one: -abs(one[0]))

    def paint(a, points, white, stops):
        mask = sheet.tube(points, _widths(stops, len(points)))
        dark, light = (SILVER, WHITE) if white else (BEARD_DARK, BEARD_LIGHT)
        for at, (side, _along) in mask.items():
            if at // WIDTH >= y0 - 2:                                       # the face above is kept clear
                sheet.dots[at] = dark if (side < -_k(200) if a > _k(50) else side > ONE // 2) else light
        return mask

    tapered = (wide, wide, wide * 8 // 10, _k(1450))        # any thinner, a tip falls between two dots and breaks off
    if not plaited:
        full = set()
        for _a, points, _white in strands:
            full.update(sheet.tube(points, _widths(tapered, len(points))))
        sheet.put([at for at in {at + 1 for at in full} & {at - 1 for at in full} if at not in full and at // WIDTH >= y0 - 2],
                  SILVER if silver else BEARD_DARK)
        for a, points, white in strands:
            paint(a, points, white, tapered)
        return
    # What twists: the roots start free under the cheeks, then each bundle is one cord, and at every dot the cord in front
    # is the one seen. Two cords make a rope, three a plait, four a flat one.
    top = min(16, long * 24 // 100000)
    for a, points, white in strands:
        free = _mul(top << 16, _k(1050) - _mul(_k(620), _pow(abs(a), ONE * 3 // 2))) >> 16
        paint(a, points[:max(5, free)], white, (wide, wide, wide * 7 // 10))
    tall = long // 1000
    count, room = max(10, tall - top + 8), (tall - top + 8) << 16
    turns = _k(550) + _mul(_mul(_k(rule["waves"]), _k(400)), _k(long) // 60)
    reach = _mul(half, _k(750) + _mul(_k(250), min(ONE, (_k(rule["twist"]) - _k(growth.PLAITS)) * 6)))
    cord = _mul(_mul(half, _k({2: 840, 3: 700, 4: 540}[bundles])), math.isqrt(_k(rule["thick"]) << 16))
    best = {}
    for c in range(bundles):
        points, widths, fronts = [], [], []
        for i in range(count):
            z = i * ONE // (count - 1)
            angle = _mul(turns, z) + c * ONE // bundles
            loose = _held((z - _k(820)) * 100 // 18, 0, ONE)                # the loose ends open again
            x = _mul(_mul(sheet.sin(angle), _mul(reach, _k(460) - _mul(_k(220), z))), _held(z * 5, _k(550), ONE))
            x = _mul(x, ONE - loose) + _mul(_mul(_mul((2 * c + 1) * ONE // bundles - ONE, half), _k(460)), loose)
            y = ((y0 + top - 8) << 16) + _mul(z, room)
            points.append(((AXIS << 16) + x + _aside(hung, y - (y0 << 16), long), y))
            widths.append(_mul(_mul(cord, ONE - _mul(_k(520), z)), ONE - _mul(_k(720), loose)) + _k(600))
            fronts.append(sheet.cos(angle) if bundles == 2 else sheet.sin(2 * angle + _k(48)))
        for at, (side, along) in sheet.tube(points, widths).items():
            front = fronts[along * (count - 1) + ONE // 2 >> 16]
            if at // WIDTH >= y0 + 1 and (at not in best or front > best[at][0]):
                best[at] = (front, c, side)
    white = list(range(bundles))
    for i in range(bundles - 1, 0, -1):
        j = stream.below(i + 1)
        white[i], white[j] = white[j], white[i]
    for at, (_front, c, side) in best.items():
        old = white[c] * GREY_FULL < grey * bundles
        under = [best.get(at + step * WIDTH) for step in (1, 2)]
        shade = any(at // WIDTH + step < HEIGHT and (held is None or held[1] != c) for step, held in enumerate(under, 1))
        seam = abs(side + _k(120)) < _k(100) or (not old and abs(side - _k(550)) < _k(160))
        role = (SILVER if old else BEARD_DARK) if shade or seam else (WHITE if old else BEARD_LIGHT)
        if any(best[near][1] > c for near in (at - 1, at + 1, at - WIDTH, at + WIDTH) if near in best):
            role = SILVER_LINE if silver else BEARD_LINE
        sheet.dots[at] = role


def _moustache(sheet, rule, y, grey):
    """Two locks that grow out from under the nose, each turning more and more as it goes: down, straight or up."""
    line, dark, light = (SILVER_LINE, SILVER, WHITE) if grey >= 200 else (BEARD_LINE, BEARD_DARK, BEARD_LIGHT)
    steps, body = rule["reach"] // 1000, _k(rule["body"])
    for way in (-1, 1):
        x, down, heading = ONE, y, _k(120)
        points = [((AXIS << 16) + way * x, down)]
        for step in range(steps):
            u = step * ONE // steps
            heading += -_mul(_mul(_k(rule["curl"]), _k(7800)), _mul(u, u)) // steps + (_k(40) if step < 3 else 0)
            heading = _held(heading, -_k(2400), _k(1450))                   # never back over the eye, never past straight down
            angle = _mul(heading, RADIAN)
            x += sheet.cos(angle)
            down = max(down + sheet.sin(angle), y - 5 * ONE)
            points.append(((AXIS << 16) + way * x, down))
        mask = sheet.tube(points, _widths((body, body * 105 // 100, body * 7 // 10, _k(1450)), len(points)))
        sheet.put([at for at in _around(mask) if sheet.dots[at]], line)
        for at, (side, _along) in mask.items():
            sheet.dots[at] = dark if side * way > _k(300) else light


def _face(sheet, y, apart, closed, blush):
    for way in (-1, 1):
        x = AXIS + way * apart
        if closed:
            for step in range(-2, 3):
                sheet.spot(x + step, y + 1, INK)
        else:
            sheet.put(sheet.oval(x << 16, y << 16, _k(1700), _k(2600)), INK)
            sheet.spot(x - 1, y - 1, GLOSS)
        if blush:
            sheet.put(sheet.oval((x + 3 * way) << 16, (y << 16) + _k(5600), _k(3100), _k(1600)), BLUSH)
    sheet.put(sheet.oval(AXIS << 16, (y << 16) + _k(4400), _k(2300), _k(1900)), BLUSH if blush else NOSE)
    sheet.spot(AXIS - 1, y + 3, GLOSS)


# ---------------------------------------------------------------------------
# The whole being
# ---------------------------------------------------------------------------
def draw(plan, beats=(0,)):
    """The being's pictures, one for each moment of ``beats``, all of one size.

    ``plan`` holds ``rules`` (``growth.rules``), ``seed`` (32 bytes, the being's own), ``stage`` (one of ``STAGES``),
    ``asleep``, ``side`` (-1 or 1, where it turns), ``wide_eyes``, ``strong`` (marked skin lines), ``flecks`` (0 to 2),
    ``dry`` (a dry leaf tip), ``band`` (a pale one on the hat), ``moustache`` and ``grey`` (0 to 256).
    """
    if plan["stage"] not in STAGES or plan["side"] not in (-1, 1) or not 0 <= plan["grey"] <= GREY_FULL:
        raise ValueError("not a plan of a being")
    rules, stage, side, grey = plan["rules"], plan["stage"], plan["side"], plan["grey"]
    dormant = stage == "dormant"
    bulb, hat = rules["bulb"], rules["hat"]
    sheet = _Sheet()
    tall = _round(_k(bulb["tall"]))
    top = FOOT - tall
    profile = _profile(bulb, tall)
    # The brim sits where the shoulders can carry it, and always leaves the face its room.
    needed = _mul(_mul(_k(bulb["wide"]), _k(hat["cover"])), _k(1020))
    brim = top + _held(next(row for row, half in enumerate(profile) if half >= needed), 9, tall - 50)
    cap = max(12 * ONE, min(profile[brim - top] - ONE * 3 // 2, _mul(_k(bulb["wide"]), _k(hat["cover"]))))
    limp = _k(hat["limp"])
    if not dormant:
        _leaves(sheet, rules["leaves"], side, brim - 10, limp, plan["dry"])
    mask, axes = _bulb(sheet, bulb, top, tall, profile, brim)
    if plan["strong"] and not dormant:
        for across in (-550, 100, 620):
            lean = sheet.sin(_k(across) // 4)
            for row in range(brim + 5 - top, tall + 1):
                at = (top + row) * WIDTH + _round(axes[row] + _mul(lean, profile[row]))
                if at in mask and sheet.dots[at] != INK:
                    sheet.dots[at] = SKIN_DARK
    stream = rng.Stream(plan["seed"], DOMAIN, 0)
    for _ in range(plan["flecks"] * 3):
        y = (top << 16) + tall * (_k(440) + _mul(_k(280), stream.unit()))
        x = (AXIS << 16) + _mul(_k(620) + _mul(_k(220), stream.unit()), profile[(y >> 16) - top])
        broad = stream.below(5) < 2
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))[:4 if broad else 2]:
            sheet.spot(_round(x) + dx, _round(y) + dy, SKIN_LINE)
    if dormant:                                                             # the same leaves, with no water left to hold them up
        _hat(sheet, hat, side, cap, brim, _k(1500), _k(hat["tall"] * 8 // 10), _k(850))
    elif stage == "bolting":
        x, y = _hat(sheet, hat, side, cap, brim, limp // 10, _k(hat["tall"] * 112 // 100), _k(1250))
        _bloom(sheet, x, y - 11 * ONE)
    else:
        _hat(sheet, hat, side, cap, brim, limp, _k(hat["tall"]), _k(hat["taper"]))
    if plan["band"] and not dormant:
        for x in range(AXIS - (cap >> 16) + 1, AXIS + (cap >> 16)):
            u = _div((x - AXIS) << 16, cap + ONE // 2)
            low = (brim << 16) + _mul(_k(2600), math.isqrt(max(0, (ONE << 16) - u * u)))
            for y in range(brim - 6, brim + 4):
                if low - _k(4200) <= y << 16 < low - ONE:
                    sheet.spot(x, y, BAND)
    face = brim + 13
    start = face + (14 if plan["moustache"] else 12)
    half = min((19 if plan["wide_eyes"] else 15) << 16, _mul(profile[_held(start + 4 - top, 0, tall)], _k(660)))
    out = []
    for beat in beats:
        one = _Sheet(sheet.dots)
        _beard(one, rules["beard"], start, half, grey, plan["seed"], beat % ONE)
        _face(one, face, 14 if plan["wide_eyes"] else 11, plan["asleep"] or dormant, not dormant)
        if plan["moustache"]:                                               # last: over the beard, right under the nose
            _moustache(one, rules["moustache"], (face << 16) + ONE * 19 // 2, grey)
        if grey >= 224 and not dormant:
            for way in (-1, 1):
                for step in range(-2, 3):
                    one.spot(AXIS + way * (14 if plan["wide_eyes"] else 11) + step, face - 5, WHITE)
        one.rim()
        out.append(Picture(WIDTH, HEIGHT, bytes(one.dots)))
    return _cropped(out)


def _cropped(pictures):
    """Every picture cut to the one box that holds them all."""
    rows, columns = [], []
    for one in pictures:
        for y in range(HEIGHT):
            row = one.dots[y * WIDTH:(y + 1) * WIDTH]
            if any(row):
                rows.append(y)
                columns.append(next(x for x in range(WIDTH) if row[x]))
                columns.append(WIDTH - 1 - next(x for x in range(WIDTH) if row[WIDTH - 1 - x]))
    left, right, top, foot = min(columns), max(columns) + 1, min(rows), max(rows) + 1
    return [Picture(right - left, foot - top, b"".join(one.dots[y * WIDTH + left:y * WIDTH + right] for y in range(top, foot)))
            for one in pictures]
