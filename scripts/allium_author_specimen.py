#!/usr/bin/env python3
"""Author the componion the app shows before any being is sown: one specimen, drawn by the being's own drawing.

Writes, by day and by night, ``frontend/static/garden/<part>/pepin.png`` and ``pepin_asleep.png`` (its pose at rest,
awake and asleep) and ``frontend/static/strips/<part>/gnome.png``: a row of twelve moments of its beard in a light wind
awake, and one asleep. The four pictures and every cell have one size, so nothing moves when one replaces another.

The specimen is one founder among six hundred drawn from the full law; its rules are kept here, so that a change of the
law gives other founders and leaves this one as it is. It is a drawing of the app, not a being that lives.

Usage: ``python3 scripts/allium_author_specimen.py [--check]``. ``--check`` compares with the files and writes nothing.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from opti_oignon.allium import portrait  # noqa: E402

STATIC = ROOT / "frontend" / "static"
FRAMES = 12
SPECIMEN = {
    "rules": {
        "beard": {"roots": 9636, "long": 58845, "sides": 230, "locks": 1910, "gather": 827, "spread": 1089, "stiff": 149,
                  "sway": 773, "waves": 2741, "twist": 781, "even": 218, "thick": 1164, "supple": 614, "lean": -502},
        "bulb": {"belly": 515, "shoulder": 2096, "foot": 1807, "tilt": 633, "wide": 32470, "tall": 72602, "veins": 8142},
        "hat": {"cover": 783, "taper": 1055, "side": 766, "wobble": 336, "folds": 6124, "tall": 75762, "limp": 665},
        "leaves": {"count": 3386, "reach": 879, "arch": 345},
        "moustache": {"curl": -715, "reach": 9666, "body": 3710},
    },
    "seed": (204).to_bytes(32, "big"), "stage": "mature", "asleep": False, "side": 1, "wide_eyes": False, "strong": False,
    "flecks": 1, "dry": False, "band": False, "moustache": False, "grey": 0,
}
COLOURS = {
    "ink": "#34283a", "gloss": "#fbf8ff", "skin_line": "#571b36", "skin_dark": "#842a4b", "skin_mid": "#aa4763",
    "skin_light": "#cd7f88", "blush": "#ee9a8e", "hat_dark": "#2c5236", "hat_mid": "#5a8a47", "hat_light": "#96b964",
    "beard_line": "#786447", "beard_dark": "#c8a877", "beard_light": "#f3e3b8",
}


def cells():
    """``[awake, asleep]``, twelve pictures each, all of one size."""
    beats = [at * portrait.ONE // FRAMES for at in range(FRAMES)]
    rows = [portrait.draw(dict(SPECIMEN, asleep=asleep), beats) for asleep in (False, True)]
    if len({(one.width, one.height) for row in rows for one in row}) != 1:
        raise SystemExit("the specimen changes size asleep")
    return rows


def pictures():
    """``{path under static: image}``."""
    from PIL import Image

    lut = [(0, 0, 0, 0)] * len(portrait.ROLES)
    for role, colour in COLOURS.items():
        lut[portrait.ROLES.index(role)] = tuple(int(colour[k:k + 2], 16) for k in (1, 3, 5)) + (255,)
    rows = cells()
    width, height = rows[0][0].width, rows[0][0].height

    def image(one):
        out = Image.new("RGBA", (width, height))
        out.putdata([lut[role] for role in one.dots])
        return out

    drawn = [[image(one) for one in row] for row in rows]
    strip = Image.new("RGBA", (width * FRAMES, height * len(drawn)))
    for y, row in enumerate(drawn):
        for x, one in enumerate(row):
            strip.paste(one, (x * width, y * height))
    out = {}
    for part in ("day", "night"):
        out[f"garden/{part}/pepin.png"], out[f"garden/{part}/pepin_asleep.png"] = drawn[0][0], drawn[1][0]
        out[f"strips/{part}/gnome.png"] = strip
    return out


def main(argv=None):
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare with the files on disk, write nothing")
    args = parser.parse_args(argv)
    stale = []
    for name, drawn in pictures().items():
        path = STATIC / name
        if not args.check:
            drawn.save(path, optimize=True)
            continue
        try:
            with Image.open(path) as held:
                same = held.size == drawn.size and held.convert("RGBA").tobytes() == drawn.tobytes()
        except OSError:
            same = False
        if not same:
            stale.append(name)
    if stale:
        print("not what the specimen draws:", ", ".join(stale))
        return 1
    print("checked" if args.check else "written", "six pictures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
