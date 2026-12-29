"""Contracts of what a model is told when the text it wants to replace is not in the file.

* ME1 -- several lines that changed since they were read are shown as they are now, and an edit copied from them lands.
* ME2 -- where nothing is like them, the model is told so, and to read the file again; no line is offered in their place.
* ME3 -- of several places that look alike, the one shown is the nearest, whole, a line put into it since included.
* ME4 -- one line, a very long text and a very long line are answered as before; a file of many lines is no burden.
* ME6 -- a name that changed on every line, or a longer place beside it, never has the model told that nothing is like it.
* ME5 -- the search is short whatever the file holds: long lines are passed over, and few places are compared to the end.
"""
import os
import time
from types import SimpleNamespace

from opti_oignon import file_tools

FILE = '''import os


def first(path):
    """Say where it is."""
    found = os.path.join(path, "one")
    return found or None


def second(path):
    """Say where it is not."""
    found = os.path.join(path, "two")
    return found or None


def third(names):
    kept = []
    for name in names:
        if name:
            kept.append(name)
    return kept
'''
SECOND = '''def second(path):
    """Say where it is not."""
    found = os.path.join(path, "two")
    return found or None'''


def edit(place, old, new):
    fd = os.open(place, os.O_RDWR)
    try:
        return file_tools._replace_in(fd, True, str(place), place.name, old, new)
    finally:
        os.close(fd)


def shown(told):
    """The lines of the file a refusal shows."""
    head, _, rest = told.partition(" of the file are close to it, and read now:\n")
    assert rest, told
    lines, _, after = rest.rpartition("\n")
    assert after == "Call str_replace again with old_str copied from these lines."
    first, last = head.rpartition("Lines ")[2].split(" to ")
    return int(first), int(last), lines


def test_me1_lines_that_changed_are_shown_as_they_are(tmp_path):
    place = tmp_path / "a.py"
    place.write_text(FILE.replace("def second(path)", "def second(folder)").replace('join(path, "two")', 'join(folder, "two")'))
    before = place.read_text()
    told = edit(place, SECOND, SECOND + "  # said")
    assert told.startswith("Error: String not found in a.py. The file has ") and place.read_text() == before
    first, last, lines = shown(told)
    assert (first, last) == (10, 13) and lines == "\n".join(before.split("\n")[9:13])
    assert "closest lines" not in told
    assert edit(place, lines, lines + "  # said").startswith("Replacement successful")
    assert place.read_text() == before.replace(lines, lines + "  # said")


def test_me2_what_is_gone_is_said_to_be_gone(tmp_path):
    place = tmp_path / "a.py"
    place.write_text(FILE.replace(SECOND, ""))
    told = edit(place, "def fetch(url, tries=3):\n    for _ in range(tries):\n        answer = ask(url)\n    raise Lost(url)", "x")
    assert "Nothing in the file is like it" in told and "Read it again with view" in told
    assert "read now" not in told and "closest lines" not in told
    # Its neighbour looks like it, and is not it.
    told = edit(place, SECOND.replace("where it is not", "what the other one never says of a place").replace("found", "there"), "x")
    assert "Nothing in the file is like it" in told, told


def test_me3_the_nearest_place_is_shown_whole(tmp_path):
    place = tmp_path / "a.py"
    place.write_text(FILE.replace('    found = os.path.join(path, "two")\n', '    path = str(path)\n    found = os.path.join(path, "two")\n'))
    first, last, lines = shown(edit(place, SECOND, "x"))
    assert (first, last) == (10, 14) and "path = str(path)" in lines and lines.endswith("return found or None")
    # Blanks before and after what was copied do not count.
    assert shown(edit(place, "\n" * 3 + SECOND + "\n" * 5, "x"))[:2] == (10, 14)


def test_me4_the_rest_is_answered_as_before(tmp_path):
    place = tmp_path / "a.py"
    place.write_text(FILE)
    assert "\nclosest lines: " in edit(place, "    return founds or None", "x")
    long = "\n".join(f"value_{at} = {at}" for at in range(file_tools._PLACE_LINES + 1))
    assert "\nclosest lines: " in edit(place, long, "x")
    place.write_text(FILE.replace('"two"', '"' + "o" * file_tools._PLACE_CHARS + '"'))
    assert "\nclosest lines: " in edit(place, SECOND, "x")
    place.write_text(FILE * 2000)
    began = time.monotonic()
    assert "read now" in edit(place, SECOND.replace("found or", "found and"), "x")
    assert time.monotonic() - began < 3


def test_me6_a_name_changed_on_every_line(tmp_path):
    place = tmp_path / "a.py"
    old = "    ctx.open(name)\n    ctx.read(name, 4, at=0, size=None)\n    ctx.close(name)\n    return ctx.said or name"
    others = "".join(f"value_{at} = weigh({at})\n" for at in range(60))
    place.write_text(others + "def one(context, name):\n" + old.replace("ctx", "context") + "\n" + others)
    first, last, lines = shown(edit(place, old, "x"))
    assert (first, last) == (62, 65) and lines == old.replace("ctx", "context")
    # Beside a longer place that holds more of it, one word out of its order, and is not alike enough, the one that is.
    words = [f"w{at}" for at in range(20)]
    old = " ".join(words[:10]) + "\n" + " ".join(words[10:])
    longer = " ".join(words[1:10]) + " a b\n" + " ".join(words[10:19]) + " c d w0"
    alike = " ".join(words[:8]) + " e f\n" + " ".join(words[10:19]) + " g"
    place.write_text(longer + "\n" + "\n" * 5 + alike + "\n")
    assert shown(edit(place, old, "x"))[:2] == (8, 9)


def test_me5_the_search_is_short(tmp_path, monkeypatch):
    place = tmp_path / "a.py"

    def took(held, old):
        place.write_text(held)
        began = time.monotonic()
        told = edit(place, old, "x")
        return told, time.monotonic() - began

    # Eighty lines of ordinary code, one word of them changed since, among many that look like them.
    code = "".join(f"def value_{at}(names, kept):\n    kept[{at}] = sorted(names, key=lambda name: (len(name), name))\n    return kept[{at}]\n\n\n"
                   for at in range(120))
    old = "\n".join(code.split("\n")[200:278])
    told, seconds = took(code.replace("value_45(names", "value_45(words"), old)
    assert shown(told)[:2] == (201, 278) and seconds < 2, seconds
    told, seconds = took(code, "\n".join(f"    total_{at} += weigh(row[{at}], by={at}) or least({at})" for at in range(80)))
    assert "Nothing in the file is like it" in told and seconds < 2, seconds
    # A line of data as long as a book; and marks alone, which are all alike.
    split, words = [], file_tools._PLACE_WORDS
    monkeypatch.setattr(file_tools, "_PLACE_WORDS", SimpleNamespace(findall=lambda text: split.append(len(text)) or words.findall(text)))
    told, seconds = took("a = 1\nb = 2\n" + '{"k": [1, 2, 3], "of": "x y"}, ' * 12000 + "\nc = 3\n", "a = 1\nb = 3\nc = 4")
    assert "read now" not in told and seconds < 2, seconds
    assert max(split) <= 2 * file_tools._PLACE_CHARS + 100, "a line that long is not looked into"
    split.clear()
    assert "read now" in took(FILE * 100, SECOND.replace("found or", "found and"))[0]
    lines = (FILE * 100).count("\n") + 1
    assert len(split) <= lines + 2 * 5 * file_tools._PLACES_COMPARED + 2, "of the many places that are alike, a few are looked into"
    monkeypatch.undo()
    # A table of numbers, one changed on each row: every place of it is as like it as the next.
    table = lambda rows, last: "".join(f"    [0, 0, 0, {last}],\n" for _ in range(rows))  # noqa: E731
    told, seconds = took(table(234, 7), table(78, 9))
    assert "read now" in told and seconds < 3, seconds
    marks = "()" * 1400
    told, seconds = took(f"{marks}\n{marks}\n", f"{marks}[\n{marks}")
    assert "read now" not in told and seconds < 2, seconds
