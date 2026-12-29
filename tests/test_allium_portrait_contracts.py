#!/usr/bin/env python3
"""Contracts for the being's drawing: grown from its rules, in integers, the same dots on every machine.

  * PO1 -- one being, one drawing: the same plan gives the same dots, pinned here by digest for the three stages and a
    plait; another seed or another rule gives others.
  * PO2 -- integers only, and nothing read but the sine table: no float, no true division, no clock, no chance of the
    system's.
  * PO3 -- a being at any corner of its rules is still a being: in one piece, inside its sheet, both eyes seen, its beard
    under its face, its moustache over its beard.
  * PO4 -- the sway is slight and only the beard's: it starts at the pose at rest and comes back to it, no other part
    moves, and few dots change from one moment to the next.
  * PO5 -- what the genome says of grey, of a dry leaf, of a band or of flecks is drawn, and nothing of it otherwise;
    dormant, the being sleeps and has no leaves left.
  * PO6 -- the app's specimen is this drawing: its pictures are what the script draws, Home plays them, holds the first
    under reduced motion, and its still pictures are the strip's first moments.

Local-only (the public distribution ships no tests).
"""

import ast
import hashlib
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_allium_genome_contracts as _gn  # noqa: E402
from _allium_window import open_allium  # noqa: E402
from _frontend import read, run_ts  # noqa: E402
from _isolation import REPO, source  # noqa: E402

BUDGET_S = {
    "test_po1_one_being_one_drawing": 4.0,
    "test_po2_integers_only_and_nothing_read_but_the_sine": 1.0,
    "test_po3_at_every_corner_of_its_rules_it_is_still_a_being": 8.0,
    "test_po4_the_sway_is_slight_and_only_the_beards": 3.0,
    "test_po5_what_the_genome_says_is_drawn_and_nothing_else": 3.0,
    "test_po6_the_apps_specimen_is_this_drawing": 5.0,
}
PINNED = {
    "mature": "776bf13ba7e5eb8cde85f5f34ecda13e211a6a8dc5971052b184284474bf064f",
    "bolting": "0fb23b2d2dbfaaf9764588676bd19e5398aaa62fb1506cd774238bd717a6b3c3",
    "dormant": "318b8b9ec091eb4f47431499fe65c54e84b386596b45e6037f79fe80a8dd548c",
    "plaited": "a2fd930994866c1f719ee551b5d9545b1f270219c12b49297d152c4935245c96",
}


@pytest.fixture
def held():
    loaded, restore = open_allium(native=False)
    try:
        yield loaded["opti_oignon.allium.growth"], loaded["opti_oignon.allium.portrait"]
    finally:
        restore()


def _plan(growth, shape=None, **said):
    plan = {"rules": growth.rules(shape or {}), "seed": bytes(range(32)), "stage": "mature", "asleep": False, "side": 1,
            "wide_eyes": False, "strong": False, "flecks": 0, "dry": False, "band": False, "moustache": False, "grey": 0}
    return {**plan, **said}


def _roles(portrait, one):
    return {portrait.ROLES[role] for role in one.dots}


def _digest(one):
    return hashlib.sha256(one.width.to_bytes(4, "big") + one.dots).hexdigest()


def test_po1_one_being_one_drawing(held):
    growth, portrait = held
    plaited = {growth.RULES["beard"]["twist"][0]: 65535, growth.RULES["beard"]["locks"][0]: 45000}
    plans = {stage: _plan(growth, stage=stage, grey=120, flecks=2, strong=True, moustache=True) for stage in portrait.STAGES}
    plans["plaited"] = _plan(growth, plaited)
    assert growth.plaited(plans["plaited"]["rules"]["beard"])
    drawn = {name: _digest(portrait.draw(plan)[0]) for name, plan in plans.items()}
    assert drawn == {name: _digest(portrait.draw(plan)[0]) for name, plan in plans.items()}
    assert drawn == PINNED, drawn
    base = _digest(portrait.draw(_plan(growth))[0])
    others = {_digest(portrait.draw(_plan(growth, seed=bytes(32)))[0])}
    for part, rule in (("beard", "long"), ("bulb", "belly"), ("hat", "taper"), ("leaves", "reach")):
        others.add(_digest(portrait.draw(_plan(growth, {growth.RULES[part][rule][0]: 60000}))[0]))
    assert len(others) == 5 and base not in others
    for wrong in ({"stage": "tree"}, {"side": 0}, {"grey": 257}):
        with pytest.raises(ValueError):
            portrait.draw(_plan(growth, **wrong))


def test_po2_integers_only_and_nothing_read_but_the_sine():
    for name in ("portrait", "growth"):
        tree = ast.parse(source("allium", f"{name}.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            assert not isinstance(node, ast.Div), (name, "a true division")
            assert not (isinstance(node, ast.Constant) and isinstance(node.value, float)), (name, node.lineno)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in ("float", "open", "print", "hash", "eval", "exec"), (name, node.lineno)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math":
                assert node.attr == "isqrt", (name, node.attr)
        taken = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import | ast.ImportFrom) for alias in node.names}
        assert taken == ({"math", "NamedTuple", "growth", "lawfiles", "rng"} if name == "portrait" else set()), (name, taken)
    text = source("allium", "portrait.py").read_text(encoding="utf-8")
    assert text.count("lawfiles.") == 1 and "lawfiles.sine()" in text


def _whole(one):
    """Whether everything drawn holds together, a dot touching the next by a side or a corner."""
    wide, on = one.width + 2, set()
    for at, role in enumerate(one.dots):
        if role:
            on.add((at // one.width + 1) * wide + at % one.width + 1)
    todo = [next(iter(on))]
    on.discard(todo[0])
    while todo:
        at = todo.pop()
        for step in (-1, 1, -wide, wide, -wide - 1, -wide + 1, wide - 1, wide + 1):
            if at + step in on:
                on.discard(at + step)
                todo.append(at + step)
    return not on


def test_po3_at_every_corner_of_its_rules_it_is_still_a_being(held):
    growth, portrait = held
    ink, gloss = portrait.ROLES.index("ink"), portrait.ROLES.index("gloss")
    beard = {portrait.ROLES.index(name) for name in ("beard_dark", "beard_light", "silver", "white")}
    seen = set()
    for i in range(40):
        chance = random.Random(i)
        shape = {trait: chance.choice((0, 65535)) if i % 2 else chance.randrange(65536) for trait in range(64)}
        if i % 5 == 0:
            shape[growth.RULES["beard"]["twist"][0]] = 65535
        stage, grey = portrait.STAGES[i % 3], (0, 120, 256)[i // 3 % 3]
        one = portrait.draw(_plan(growth, shape, stage=stage, side=chance.choice((-1, 1)), wide_eyes=i % 4 == 0,
                                  moustache=i % 2 == 1, grey=grey))[0]
        said = (i, stage)
        seen.add(one.dots)
        assert _whole(one), (said, "a piece fell off")
        assert 80 <= one.height <= 260 and 50 <= one.width <= 140, (said, one.width, one.height)
        assert not set(one.dots[:one.width]) - {0, ink} and not set(one.dots[-one.width:]) - {0, ink}, (said, "cut by its sheet")
        if stage != "dormant":
            # An eye: a glint with ink on three sides of it.
            wide = one.width
            eyes = [at for at, role in enumerate(one.dots) if role == gloss and one.dots[at + 1] == ink == one.dots[at + wide]
                    and one.dots[at + 1 + wide] == ink]
            assert len(eyes) == 2 and eyes[0] // wide == eyes[1] // wide, (said, "an eye is covered", eyes)
            if stage == "mature" and grey < 224:                            # white brows, and a flower's petals, are above
                assert not beard & set(one.dots[:eyes[0]]), (said, "the beard is over the eyes")
    assert len(seen) == 40


def test_po4_the_sway_is_slight_and_only_the_beards(held):
    growth, portrait = held
    supple = {growth.RULES["beard"]["supple"][0]: 65535, growth.RULES["beard"]["spread"][0]: 0}
    plan = _plan(growth, supple)
    beats = [at * portrait.ONE // 12 for at in range(12)]
    moments = portrait.draw(plan, beats)
    assert len({(one.width, one.height) for one in moments}) == 1, "one size, or the drawing would jump"
    rest = portrait.draw(plan)[0]
    assert sum(1 for role in rest.dots if role) == sum(1 for role in moments[0].dots if role), "it starts at rest"
    assert portrait.draw(plan, (portrait.ONE,))[0] == rest, "and comes back to it"
    eye = min(at for at, role in enumerate(moments[0].dots) if role == portrait.ROLES.index("blush")) // rest.width
    moved = []
    for one, after in zip(moments, moments[1:] + moments[:1]):
        assert one.dots[:eye * one.width] == moments[0].dots[:eye * one.width], "the hat, the leaves and the eyes are still"
        moved.append(sum(1 for a, b in zip(one.dots, after.dots) if a != b))
    # The most supple beard there is, on some eight thousand dots.
    assert 0 < max(moved) <= 240 and sum(moved) >= 60, moved


def test_po5_what_the_genome_says_is_drawn_and_nothing_else(held):
    growth, portrait = held

    def drawn(**said):
        return portrait.draw(_plan(growth, **said))[0]

    plain = _roles(portrait, drawn())
    assert not plain & {"silver", "white", "silver_line", "leaf_dry", "band", "bloom_mid", "nose"} and "hat_light" in plain
    old = _roles(portrait, drawn(grey=256))
    assert {"silver", "white"} <= old and not old & {"beard_dark", "beard_light"}, "all grey at the end"
    half = _roles(portrait, drawn(grey=128))
    assert {"white", "beard_light"} <= half
    assert _roles(portrait, drawn(dry=True)) - plain == {"leaf_dry"} and _roles(portrait, drawn(band=True)) - plain == {"band"}
    assert "bloom_green" in _roles(portrait, drawn(stage="bolting"))
    line = portrait.ROLES.index("skin_line")
    counts = [drawn(flecks=flecks).dots.count(line) for flecks in (0, 1, 2)]
    assert counts[0] < counts[1] < counts[2], counts
    dormant = drawn(stage="dormant")
    assert dormant.width < drawn().width and "blush" not in _roles(portrait, dormant), "no leaves, no blush"
    assert drawn(asleep=True).dots != drawn().dots and drawn(moustache=True).dots != drawn().dots


_DRIVER = r"""
const strips = await import(process.env.OO_STRIPS), sprites = await import(process.env.OO_SPRITES);
console.log('RESULT ' + JSON.stringify({ gnome: strips.SHEETS.gnome, still: sprites.SPRITES.pepin, asleep: sprites.SPRITES.pepin_asleep }));
console.log('PASS ' + process.argv[2]);
"""


def test_po6_the_apps_specimen_is_this_drawing(held, capsys):
    from PIL import Image

    assert held[1].ONE == 1 << 16
    author = _gn._load_script("allium_author_specimen.py", "_po6_author")
    assert author.main(["--check"]) == 0, capsys.readouterr().out
    out = run_ts({"OO_STRIPS": "frontend/src/lib/garden/strips.ts", "OO_SPRITES": "frontend/src/lib/garden/sprites.ts"},
                 _DRIVER, "specimen")
    said = json.loads(next(line for line in out.splitlines() if line.startswith("RESULT ")).removeprefix("RESULT "))
    sheet = said["gnome"]
    assert said["still"] == said["asleep"] == [sheet["w"], sheet["h"]]
    assert [row[:2] for row in sheet["rows"].values()] == [[0, author.FRAMES], [1, author.FRAMES]]
    for part in ("day", "night"):
        with Image.open(REPO / "frontend/static/strips" / part / "gnome.png") as strip:
            assert strip.size == (sheet["w"] * sheet["cols"], sheet["h"] * 2)
            for row, name in enumerate(("pepin", "pepin_asleep")):
                with Image.open(REPO / "frontend/static/garden" / part / f"{name}.png") as still:
                    first = strip.crop((0, row * sheet["h"], sheet["w"], (row + 1) * sheet["h"]))
                    assert first.convert("RGBA").tobytes() == still.convert("RGBA").tobytes(), (part, name)
    home = read("frontend/src/lib/components/sheet/HomeGarden.svelte")
    assert "<Strip played={strip('gnome', asleep ? 'sleep' : 'stand')} />" in home
    assert "button:hover .oo-strip" in home and "button:hover img" not in home, "a hover would stop the strip where it is"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
