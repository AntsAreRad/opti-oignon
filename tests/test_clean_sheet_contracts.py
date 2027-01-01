"""The clean sheet: one face made for the application, on a near-white ground ruled in squares.

CS1 -- THE FACE: every weight asked of Oignon Sans is a file served here, with its licence, in the two alphabets; no
  other face is named by the style, and none of its rules asks for a slant the face does not have.
CS2 -- THE GROUND: no picture stands behind the page; day and night are told to the browser before the first paint.
CS3 -- THE SQUARES: on Home and beside a page they carry no number; a small cross stands where they
  meet, and never takes a click.
CS4 -- THE BOXES: the composer keeps its shape and has no line around it, but in high
  contrast; the messages' margin and the sidebar's pills are those of before.
CS5 -- THE QUESTIONS OF A CHAT stay in the gutter, clear of its line and of the text.
CS6 -- THE GARDEN'S BUBBLES are on the page's own ground, over the drawing and clear of the trees (was GM6).
CS7 -- NO STROKE IS LOST to the rounding: a dollar is no S, a barred letter keeps its bar, a sign in a ring is there.
CS8 -- THE OTHER STYLE KEEPS ITS SLANT: an aside asks the style for it, and is slanted where none is named.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

BUDGET_S = {
    "test_cs1_one_face_whole_and_upright": 2.0,
    "test_cs2_no_picture_behind_the_page": 2.0,
    "test_cs3_squares_carry_no_number": 2.0,
    "test_cs4_the_boxes_are_those_of_before": 2.0,
    "test_cs5_the_questions_stay_in_the_gutter": 2.0,
    "test_cs6_the_gardens_bubbles_are_on_the_pages_ground": 2.0,
    "test_cs7_no_stroke_is_lost": 3.0,
    "test_cs8_the_other_style_keeps_its_slant": 2.0,
}
ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "frontend/src"
SHEET = WEB / "styles/style-sheet.css"
ROOT_RULE = ":root[data-oo-style='sheet'][data-oo-theme]"


def _rules(text):
    return [(" ".join(head.split()), body) for head, body in re.findall(r"([^{}]*)\{([^{}]*)\}", re.sub(r"/\*.*?\*/", "", text, flags=re.S))]


def _styled():
    yield SHEET, _rules(SHEET.read_text(encoding="utf-8"))
    for path in sorted(WEB.rglob("*.svelte")):
        text = path.read_text(encoding="utf-8")
        if "<style" in text:
            yield path, _rules(text[text.rindex("<style"):])


def test_cs1_one_face_whole_and_upright():
    faces = [body for head, body in _rules(SHEET.read_text(encoding="utf-8")) if head == "@font-face"]
    seen = {}
    for body in faces:
        name, weight, file = (re.search(pattern, body)[1] for pattern in (
            r"font-family: '([^']+)'", r"font-weight: ([\d ]+);", r"url\('/fonts/([\w.-]+)'\)"))
        assert name == "Oignon Sans" and "font-style: normal;" in body
        assert (ROOT / "frontend/static/fonts" / file).read_bytes()[:4] == b"wOF2", file
        seen.setdefault(weight, set()).add(re.search(r"latin(?:-ext)?", file)[0])
    assert seen == {weight: {"latin", "latin-ext"} for weight in ("400", "500", "600 700")}
    licence = (ROOT / "frontend/static/fonts/OFL-OignonSans.txt").read_text(encoding="utf-8")
    assert "Hanken Grotesk Project Authors" in licence and "SIL OPEN FONT LICENSE Version 1.1" in licence
    slanted = [(path.name, head) for path, rules in _styled() for head, body in rules
               if "italic" in body.replace("font-style: var(--oo-font-slant, italic);", "") and "aside" in head + body]
    thin = [(path.name, head) for path, rules in _styled() for head, body in rules if "font-weight: 300" in body]
    assert not slanted and not thin, (slanted, thin)
    root = next(body for head, body in _rules(SHEET.read_text(encoding="utf-8")) if head == "[data-oo-style='sheet']")
    assert "--oo-font-sans: 'Oignon Sans'," in root and "--oo-font-aside: var(--oo-font-sans);" in root and "--oo-font-slant: normal;" in root


def test_cs2_no_picture_behind_the_page():
    assert "url(" not in re.sub(r"url\('/fonts/[^)]*\)", "", SHEET.read_text(encoding="utf-8"))
    assert not (ROOT / "frontend/static/garden/paper.jpg").exists()
    page = (WEB / "app.html").read_text(encoding="utf-8")
    for palette in ("day", "night"):
        ground = re.search(r"--oo-role-bg: (#\w{6})", (WEB / f"styles/sheet-{palette}.css").read_text(encoding="utf-8"))[1]
        assert re.search(rf"var sheet = \{{[^}}]*{palette}: '{ground}'", page), palette


def test_cs3_squares_carry_no_number():
    for name in ("sheet/HomeGarden", "sheet/Margin", "sheet/DrawnSquare", "home/ResumeTiles"):
        text = (WEB / f"lib/components/{name}.svelte").read_text(encoding="utf-8")
        assert ".number" not in text and "number={" not in text, name
    cross = [body for head, body in _rules(SHEET.read_text(encoding="utf-8")) if "::after" in head and ".oo-square" in head]
    assert len(cross) == 1 and "pointer-events: none;" in cross[0]
    offsets = re.findall(r"(-?\d)(?:px)? (-?\d)(?:px)?(?=[,;])", cross[0])
    assert {(int(x), int(y)) for x, y in offsets} == {(n, 0) for n in range(-4, 5) if n} | {(0, n) for n in range(-4, 5) if n}


def test_cs4_the_boxes_are_those_of_before():
    rules = dict(_rules(SHEET.read_text(encoding="utf-8")))
    root = ROOT_RULE
    box = rules[f"{root} .oo-composer, {root} .oo-composer:focus-within"]
    assert "border-radius: 20px;" in box and "border-color: transparent;" in box and "box-shadow: var(--oo-shadow-" in box
    written = rules[f"{root} .oo-composer:focus-within"]
    assert "box-shadow: var(--oo-shadow-sm);" in box and "box-shadow: var(--oo-shadow-md);" in written, "deeper where one writes"
    marked = f"{root[:-1]}='high-contrast'] .oo-composer:focus-within"
    assert "border-color: var(--oo-acc-mark);" in rules[marked], "high contrast keeps its line"
    assert "background-color: var(--oo-fg-primary);" in rules[f"{root} .oo-nav-link[aria-current='page']"]
    side = (WEB / "lib/components/layout/Sidebar.svelte").read_text(encoding="utf-8")
    assert "border-radius: var(--oo-radius-full);" in dict(_rules(side[side.rindex("<style"):]))[".oo-nav-link"]
    assert "grid-template-columns: var(--oo-gutter) minmax(0, 1fr);" in rules[f"{root} .oo-message"]


def test_cs5_the_questions_stay_in_the_gutter():
    rules = dict(_rules(SHEET.read_text(encoding="utf-8")))
    short = re.search(r"max-width: calc\(var\(--oo-gutter\) - (\d+)px\);", rules[f"{ROOT_RULE} .oo-outline"])
    text = (WEB / "lib/components/chat/Outline.svelte").read_text(encoding="utf-8")
    inside = int(re.search(r"\.oo-outline \{[^}]*?\bleft: (\d+)px;", text)[1])
    assert short and int(short[1]) >= inside + 8, "its words end before the line"


def test_cs6_the_gardens_bubbles_are_on_the_pages_ground():
    page = (WEB / "routes/(app)/(use)/garden/+page.svelte").read_text(encoding="utf-8")
    wide = page[page.index("@container (min-width: 1040px)"):]
    views = re.search(r"\.oo-garden :global\(\.oo-tablist\) \{([^{}]*)\}", wide)[1]
    assert "background-color: var(--oo-bg-surface);" in views and "clip-path: inset(0 round 99px);" in views
    assert page.count("clip-path: inset(0 round ") == 5 and "border-radius" not in page, "a pale line by night"
    assert "z-index: 1;" in views and re.search(r"padding: \dpx;", views)
    shell = (WEB / "lib/components/layout/AppShell.svelte").read_text(encoding="utf-8")
    assert "background-color: var(--oo-bg-surface);" in shell.split(".oo-sheet {")[1].split("}")[0]
    assert "background-color: var(--oo-bg-base);" in shell.split(".oo-shell {")[1].split("}")[0]
    rules = dict(_rules(SHEET.read_text(encoding="utf-8")))
    of = " .oo-shell[data-phone='false'] .oo-garden :is(.oo-tablist, .oo-garden-side, .oo-garden-voice p, .oo-garden-name)"
    assert rules[ROOT_RULE + of].split() == ["background-color:", "var(--oo-bg-base);"]
    assert not [head for head in rules if head.endswith(" .oo-shell")], "nothing else is laid on the page's ground"


def _inked(face, letters):
    """The ink of a character, drawn large: (dark pixels, its box, those of the middle of its box)."""
    from PIL import Image, ImageDraw

    image = Image.new("L", (300, 320))
    ImageDraw.Draw(image).text((60, 40), letters, font=face, fill=255)
    assert image.getbbox(), f"{ascii(letters)} is not drawn"
    left, top, right, low = image.getbbox()
    wide, high = (right - left) // 4, (low - top) // 4
    middle = image.crop((left + wide, top + high, right - wide, low - high))
    return sum(image.histogram()[128:]), (left, top, right, low), sum(middle.histogram()[128:])


def test_cs7_no_stroke_is_lost():
    from PIL import ImageFont

    served = {}
    for head, body in _rules(SHEET.read_text(encoding="utf-8")):
        if head == "@font-face":  # the plain letters' file, or the others'
            file = ROOT / "frontend/static/fonts" / re.search(r"url\('/fonts/([\w.-]+)'\)", body)[1]
            served[int(re.search(r"font-weight: (\d+)", body)[1]), "U+0000-00FF" in body] = ImageFont.truetype(str(file), 160)
    for weight in (400, 500, 600):
        latin, more = served[weight, True], served[weight, False]
        for sign in "\u00a9\u00ae":
            assert _inked(latin, sign)[2] > 200, (weight, ascii(sign), "an empty ring")
        dollar, letter = _inked(latin, "$"), _inked(latin, "S")
        assert dollar[1][3] - dollar[1][1] > 1.15 * (letter[1][3] - letter[1][1]), (weight, "a dollar is an S")
        for face, struck, plain in ((latin, "\u00d8", "O"), (latin, "\u00f8", "o"), (latin, "\u00d0", "D"), (more, "\u0110", "D"), (more, "\u0111", "d"),
                                    (more, "\u0127", "h"), (more, "\u0166", "T"), (more, "\u01ea", "O"), (more, "\u0172", "U"),
                                    (more, "\u01a0", "O"), (more, "\u01b0", "u")):
            more_ink = _inked(face, struck)[0] / _inked(latin, plain)[0]
            assert more_ink > 1.045, (weight, ascii(struck), round(more_ink, 3))


def test_cs8_the_other_style_keeps_its_slant():
    asides = [(path.name, body) for path, rules in _styled() for head, body in rules
              if path.suffix == ".svelte" and "font-family: var(--oo-font-aside);" in body]
    asked = [name for name, body in asides if "font-style: var(--oo-font-slant, italic);" in body]
    assert len(asides) >= 15 and len(asked) == len(asides), sorted({name for name, _ in asides} - set(asked)) or len(asides)
    assert "--oo-font-slant" not in (WEB / "styles/style-linen.css").read_text(encoding="utf-8")
