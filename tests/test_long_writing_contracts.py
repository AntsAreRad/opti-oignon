#!/usr/bin/env python3
"""Contracts for long writing: the plan as a tree, each sentence tied to its source, one section written at a time.

  * WD1 -- OPERATIONS ON NAMED ELEMENTS: added, edited, moved, removed; a name is never given twice, the numbers shown
    follow the order, and the document handed in is not touched.
  * WD2 -- ALL OR NOTHING: a name that is not there, a section inside itself, one that another needs, a field out of
    bounds, a circle of needs: the whole list is refused, by the operation's number.
  * WD3 -- WHAT IS READ BACK IS CLOSED: a document through JSON is itself; one bent in any place is refused.
  * WD4 -- WRITTEN IN THE ORDER OF NEEDS, the reading order otherwise.
  * WD5 -- A SENTENCE STANDS ON A COMPLETE SOURCE SENTENCE: found in a passage, with its place; quoted in part, the
    complete one is kept; invented, it is none; the writer's own words hold no figure; what differs is said.
  * WD6 -- THE REGISTER OF LOST SOURCES: moved lines are followed, a changed sentence is lost, one that is back is found,
    a file that cannot be read says nothing; only the sections that rest on it, and those above, are named.
  * WD7 -- ONE SECTION IN A SMALL WINDOW: the passages in their envelope, the plan around it and no other text; asked
    once more for what has no source; operations given, nothing changed.
  * WD8 -- A PLAN PROPOSED is read as operations, whatever else the model said.
  * WD9 -- THE PAGE says each source whole with its place, and marks what does not stand.
  * WD10 -- HOSTILE TEXT COSTS NO TIME, and nothing is loaded at import.

Local-only (the public distribution ships no tests). No engine, no network."""
import ast
import copy
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _isolation import REPO  # noqa: E402

from opti_oignon.mycelium import passage  # noqa: E402
from opti_oignon.writing import leaf, plan, support  # noqa: E402

BUDGET_S = {
    "test_wd1_operations_on_named_elements": 2.0,
    "test_wd2_all_or_nothing": 2.0,
    "test_wd3_what_is_read_back_is_closed": 2.0,
    "test_wd4_written_in_the_order_of_needs": 2.0,
    "test_wd5_a_sentence_stands_on_a_complete_source": 2.0,
    "test_wd6_the_register_of_lost_sources": 2.0,
    "test_wd7_one_section_in_a_small_window": 2.0,
    "test_wd8_a_plan_proposed": 2.0,
    "test_wd9_the_page": 2.0,
    "test_wd10_hostile_text_and_imports": 10.0,
}
BATS = ("Bats of the valley\n\nThe roost held 54 animals in June. It was full by\nJuly. Bats may avoid the lit bridge.\n"
        "The colony fell after the works.\n")
CODE = "def cap():\n    return 4096\n"
PASSAGES = [{"name": "bats.md", "first": 1, "last": 6, "page": "", "cut": False, "text": BATS.rstrip("\n")},
            {"name": "cap.py", "first": 1, "last": 2, "page": "", "cut": False, "text": CODE.rstrip("\n")}]
DRAFT = """S: The colony counted 54 animals in June.
Q: "The roost held 54 animals in June." [bats.md, lines 3-3]
O: Another point follows.
S: It was full in summer.

S: The bridge drives bats away.
Q: "Bats avoid the lit bridge at night." [bats.md, lines 4-4]
"""


def _tree():
    return plan.apply(plan.new("Bats", "A report on one roost."), [
        {"op": "add_section", "title": "Setting", "goal": "where"},
        {"op": "add_section", "title": "Results", "goal": "what was found"},
        {"op": "add_section", "in": "@2", "title": "Counts", "points": ["June", "July"], "words": 200},
        {"op": "add_section", "in": "@2", "title": "Light"},
        {"op": "add_section", "after": None, "title": "Summary", "needs": ["@2"]}])


def _sentence(text="It is so.", supports=(), own=False):
    return {"text": text, "own": own, "supports": list(supports), "differs": []}


def _written():
    document, names = _tree()
    paragraphs, _refused = support.read(DRAFT, PASSAGES)
    document, blocks = plan.apply(document, [{"op": "add_block", "in": names[2], "sentences": one} for one in paragraphs])
    return document, names, blocks


def test_wd1_operations_on_named_elements():
    document, names = _tree()
    setting, results, counts, light, summary = names
    assert len(set(names)) == 5 and plan.numbers(document) == {
        summary: "1", setting: "2", results: "3", counts: "3.1", light: "3.2"}, plan.numbers(document)
    before = copy.deepcopy(document)
    after, made = plan.apply(document, [
        {"op": "add_block", "in": counts, "sentences": [_sentence("One.")]},
        {"op": "add_block", "in": counts, "sentences": [_sentence("Zero.")], "after": None},
        {"op": "move_block", "id": "@1", "in": light, "after": None},
        {"op": "replace_block", "id": "@2", "sentences": [_sentence("New.")]},
        {"op": "move_section", "id": light, "in": results, "after": None},
        {"op": "edit_section", "id": counts, "title": "Numbers", "words": 300},
        {"op": "remove_section", "id": setting},
        {"op": "edit_document", "title": "Bats, 2026"}])
    assert document == before, "the document handed in was changed"
    assert plan.numbers(after) == {summary: "1", results: "2", light: "2.1", counts: "2.2"}, plan.numbers(after)
    assert after["sections"][light]["blocks"] == [made[0]] and after["sections"][counts]["blocks"] == [made[1]], after
    assert after["blocks"][made[1]]["sentences"][0]["text"] == "New." and after["title"] == "Bats, 2026"
    assert (after["sections"][counts]["title"], after["sections"][counts]["points"]) == ("Numbers", ["June", "July"])
    gone, _ = plan.apply(after, [{"op": "remove_block", "id": made[0]}, {"op": "remove_section", "id": counts}])
    assert gone["blocks"] == {} and counts not in gone["sections"], gone
    _again, [name] = plan.apply(gone, [{"op": "add_section", "title": "Again"}])
    assert name not in names and name not in made, "a name given twice"


def test_wd2_all_or_nothing():
    document, (setting, results, counts, light, summary) = _tree()
    good = {"op": "add_section", "title": "Fine"}
    before = copy.deepcopy(document)
    for bad, why in (
            ({"op": "remove_block", "id": "b99"}, "no block is named 'b99'"),
            ({"op": "edit_section", "id": "s9", "title": "x"}, "no section is named 's9'"),
            ({"op": "edit_section", "id": ["s1"], "title": "x"}, "no section is named"),
            ({"op": "move_section", "id": results, "in": light}, "inside itself"),
            ({"op": "move_section", "id": light, "in": results, "after": light}, "after itself"),
            ({"op": "remove_section", "id": results}, f"{summary} needs {results}"),
            ({"op": "add_section", "title": "x", "after": counts}, "no section of that place"),
            ({"op": "add_section", "title": " "}, "no title"),
            ({"op": "add_section", "title": "x" * 301}, "over 300"),
            ({"op": "add_section", "title": "x", "words": True}, "whole number"),
            ({"op": "add_section", "title": "x", "in": "@7"}, "names no operation"),
            ({"op": "add_section", "title": "x", "colour": "red"}, "takes no 'colour'"),
            ({"op": "add_block", "in": light, "sentences": []}, "no sentence"),
            ({"op": "burn", "id": light}, "no such operation"), ("text", "no such operation")):
        with pytest.raises(plan.Refused) as said:
            plan.apply(document, [good, bad, good])
        assert str(said.value).startswith("operation 2: ") and why in str(said.value), (bad, str(said.value))
    for bad, why in (([{"op": "edit_section", "id": results, "needs": [summary]}], "need each other"),
                     ([{"op": "edit_section", "id": light, "needs": [light]}], "needs itself"),
                     ([{"op": "add_section", "title": "x", "in": f"@{n}" if n else None} for n in range(7)], "levels deep")):
        with pytest.raises(plan.Refused, match=why):
            plan.apply(document, bad)
    assert document == before


def test_wd3_what_is_read_back_is_closed():
    document, names, blocks = _written()
    assert plan.checked(json.loads(json.dumps(document))) == document
    s, b = document["sections"], document["blocks"]
    first = b[blocks[0]]["sentences"][0]

    def bent(*keys, to):
        out = copy.deepcopy(document)
        at = out
        for key in keys[:-1]:
            at = at[key]
        at[keys[-1]] = to
        return out

    for wrong in (
            [], {}, bent("v", to=2), bent("v", to=True), bent("extra", to=1), bent("next", to=2), bent("roots", to=names[:1]),
            bent("sections", names[1], "children", to=[names[2], names[2], names[3]]),
            bent("sections", names[3], "children", to=[names[1]]), bent("sections", names[2], "blocks", to=blocks[:1]),
            bent("sections", names[2], "needs", to=["s8"]), bent("sections", names[2], "words", to=-1),
            bent("sections", names[2], "note", to="x"), bent("blocks", blocks[0], "sentences", to=[]),
            bent("blocks", blocks[0], "sentences", 0, "own", to=True),
            bent("blocks", blocks[0], "sentences", 0, "text", to=""),
            bent("blocks", blocks[0], "sentences", 0, "supports", 0, "last", to=0),
            bent("blocks", blocks[0], "sentences", 0, "supports", 0, "lost", to="no"),
            bent("blocks", blocks[0], "sentences", 0, "supports", 0, "said", to="")):
        with pytest.raises(plan.Refused):
            plan.checked(wrong)
    loop = bent("roots", to=[names[4], names[0]])
    loop["sections"][names[3]]["children"] = [names[1]]
    with pytest.raises(plan.Refused, match="inside itself"):
        plan.checked(loop)
    assert first["supports"] and s and document["next"] > 5


def test_wd4_written_in_the_order_of_needs():
    document, (setting, results, counts, light, summary) = _tree()
    assert plan.order(document) == [counts, light, summary, setting], plan.order(document)
    after, _ = plan.apply(document, [{"op": "edit_section", "id": counts, "needs": [light, setting]}])
    assert plan.order(after) == [light, setting, counts, summary], plan.order(after)
    assert plan.path(document, light) == [results, light] and plan.order(plan.new()) == []


def test_wd5_a_sentence_stands_on_a_complete_source():
    paragraphs, refused = support.read(DRAFT, PASSAGES)
    assert [[plan.state(one) for one in some] for some in paragraphs] == [["sourced", "link", "bare"], ["bare"]], paragraphs
    assert refused == 1, "an invented sentence was kept, or not counted"
    assert paragraphs[0][0]["supports"] == [
        {"file": "bats.md", "first": 3, "last": 3, "page": "", "said": "The roost held 54 animals in June.", "lost": False}]

    def one(draft):
        [[found]], _refused = support.read(draft, PASSAGES)
        return found

    part = one('S: It filled up.\nQ: "It was full by" [bats.md, lines 3-4]')
    assert (part["supports"][0]["said"], part["supports"][0]["first"], part["supports"][0]["last"]) == (
        "It was full by July.", 3, 4), part
    for loose in ('**S:** It is 4096.\n- **Q:** `return 4096` [cap.py, line 2]', '1. S : It is 4096.\nQ : return 4096 [cap.py]',
                  "It is 4096.\nQ: " + chr(0xAB) + " return 4096 " + chr(0xBB) + " [cap.py, lines 2-2]"):
        assert one(loose)["supports"][0]["file"] == "cap.py", loose
    assert plan.state(one("O: There were 54 of them.")) == "bare", "a figure passed for the writer's own words"
    assert plan.state(one("S: Sixty.\nQ: The roost was empty. [bats.md]")) == "bare"
    # A real model named a file it was not given, its words in none: refused as any other, the section is not lost.
    for cited in ("[bat.md, lines 3-4]", "[PMC9165840.pdf, lines 90-125, page 2]", "[]"):
        assert support.read(f'S: Sixty.\nQ: "No such sentence stands here." {cited}', PASSAGES) == (
            [[_sentence("Sixty.")]], 1), cited
    wrong = one('S: The colony counted 60 animals in June.\nQ: "The roost held 54 animals in June." [bats.md]')
    assert plan.state(wrong) == "differs" and wrong["differs"][0]["kind"] == "number", wrong
    two, _refused = support.read('S: It was full. The colony fell.\nQ: "The colony fell after the works." [bats.md]', PASSAGES)
    assert [plan.state(x) for x in two[0]] == ["bare", "sourced"], "a source shared between two sentences"
    assert support.read('Q: "The colony fell after the works." [bats.md]\n# Title\n---\n', PASSAGES) == ([], 0)

    asked = support.ask(paragraphs)
    assert "1. It was full in summer." in asked and "2. The bridge drives bats away." in asked and "3." not in asked
    after, given = support.completed(paragraphs, '1. "It was full by July." [bats.md]\n2. NONE\n9. "It was full by July."',
                                     PASSAGES)
    assert given == 1 and [[plan.state(x) for x in some] for some in after] == [["sourced", "link", "sourced"], ["bare"]]
    assert plan.state(paragraphs[0][2]) == "bare", "the draft handed in was changed"
    assert support.ask([[_sentence("Mine.", own=True), _sentence("And so.", own="link")]]) == ""
    # What the model wrote may repeat a file's own words: they go back to it as data.
    before, _, data = asked.partition("<untrusted_data")
    assert "Write nothing else." in before and "It was full" not in before and "It was full" in data, asked


def test_wd6_the_register_of_lost_sources():
    document, names, blocks = _written()
    document, [light] = plan.apply(document, [{"op": "add_block", "in": names[3], "sentences": support.read(
        'S: The works harmed it.\nQ: "The colony fell after the works." [bats.md]', PASSAGES)[0][0]}])
    same, report = support.follow(document, {"bats.md": BATS}.get)
    assert same == document and report == {"checked": 2, "gone": 0, "moved": [], "lost": [], "found": [], "unread": []}, report

    moved, report = support.follow(document, {"bats.md": "New line.\n\n" + BATS}.get)
    assert [one[0] for one in report["moved"]] == [blocks[0], light] and not report["lost"], report
    assert moved["blocks"][light]["sentences"][0]["supports"][0]["first"] == 7, moved["blocks"][light]
    assert plan.counts(moved) == plan.counts(document)

    # Its words are not all of a sentence: its sign, its unit and its end are too; its emphasis and its quotes are not.
    def follows(was, now):
        source = {"file": "a.md", "first": 1, "last": 1, "page": "", "said": was, "lost": False}
        held, _names = plan.apply(document, [{"op": "add_block", "in": names[0], "sentences": [_sentence(was, [source])]}])
        return support.follow(held, {"a.md": now + "\n"}.get)[1]["gone"] == 0

    for was, now in (("It rose by 5.", "It rose by 5%."), ("5 degrees were measured.", "-5 degrees were measured."),
                     ("It works in adults.", "It works in adults?"), ("The dose is 1.5 mg.", "The dose is 15 mg."),
                     ("The dose is 5 mg.", "The dose is <5 mg."), ("It is a <= b.", "It is a >= b."),
                     ("The wall is 6' high.", 'The wall is 6" high.'),
                     ("The value is 2*3 here.", "The value is 23 here.")):
        assert not follows(was, now), f"{now!r} taken for {was!r}"
    for now in ("- It *rose* by 5.", "> It rose  by 5.", "Before. It rose\nby 5. After.", '"It rose by 5."', "3. It rose by 5.", "It rose by **5**."):
        assert follows("It rose by 5.", now), f"the same sentence lost in {now!r}"
    assert follows("The bat's roost - an old one.", "The bat" + chr(0x2019) + "s roost " + chr(0x2013) + " an old one.")

    for changed in (BATS.replace("54 animals", "45 animals"), BATS.replace("The roost held", "It is false that the roost held"),
                    BATS.replace("in June.", "in June, they say.")):
        after, report = support.follow(document, {"bats.md": changed}.get)
        assert report["lost"] == [(blocks[0], 0, "bats.md", "The roost held 54 animals in June.")], (changed, report)
        assert plan.state(after["blocks"][blocks[0]]["sentences"][0]) == "lost" and plan.counts(after)["lost"] == 1
        assert plan.checked(after) == after
        assert support.touched(after, [one[0] for one in report["lost"]]) == ([names[2]], [names[1]]), "too wide"
        back, report = support.follow(after, {"bats.md": BATS}.get)
        assert back == document and len(report["found"]) == 1 and not report["lost"], report
        again = support.follow(after, {"bats.md": changed}.get)[1]
        assert (again["gone"], again["lost"]) == (1, []), "lost before, and no longer said"
    assert support.follow(document, {"bats.md": ""}.get)[1]["gone"] == 2, "a file taken out keeps its sentences"

    def broken(name):
        raise OSError("no")

    for read_file in (lambda name: None, broken):
        after, report = support.follow(document, read_file)
        assert after == document and report["unread"] == ["bats.md"] and report["checked"] == 0, report
    # A line of a long block of code in a document stands alone, wherever its fence was opened.
    line = '"message": "The root filesystem is not encrypted",'
    many = "".join(f'  "field{n}": "value number {n}",\n' for n in range(300))
    fenced = f"# Setup\n\nIt answers this.\n\n```json\n{many}  {line}\n{many}```\n"
    held = [_sentence(supports=[{"file": "bats.md", "first": 306, "last": 306, "page": "", "said": line, "lost": False}])]
    coded, [_block] = plan.apply(document, [{"op": "add_block", "in": names[0], "sentences": held}])
    for text, moved in ((fenced, 0), ("Before.\n\n" + fenced, 1)):
        after, report = support.follow(coded, {"bats.md": text}.get)
        at = after["blocks"][_block]["sentences"][0]["supports"][0]
        assert (at["lost"], at["first"], at["last"]) == (False, 306 + 2 * moved, 306 + 2 * moved), at
    # The same of a part of the text that is no sentence of the whole file's own cutting.
    assert passage.judged(fenced, line, True, fenced.index(line))[0] == "whole", "a line of code read as prose"
    again = "The colony fell after the works.\n" * 2
    assert passage.judged(again, "The colony fell after the works.", True, 33)[1] == 33, "the first place, not the nearest"
    # Said twice in the file, the place kept is the nearest to where it was.
    twice = BATS + "\n" * 40 + "The colony fell after the works.\n"
    assert support.follow(document, {"bats.md": twice}.get)[1]["moved"] == []
    second = copy.deepcopy(document)
    second["blocks"][light]["sentences"][0]["supports"][0].update(first=46, last=46)
    assert support.follow(second, {"bats.md": twice}.get)[1]["moved"] == [], "another place than its own"


def test_wd7_one_section_in_a_small_window():
    document, names, _blocks = _written()
    document, _ = plan.apply(document, [{"op": "add_block", "in": names[0], "sentences": [_sentence("FAR AWAY text.")]}])
    before, sent = copy.deepcopy(document), []
    replies = ['S: Bats keep off the bridge.\n\nS: It fell.\nQ: "The colony fell after the works." [bats.md]',
               '1. "Bats may avoid the lit bridge." [bats.md]']

    def say(messages):
        sent.append(copy.deepcopy(messages))
        return replies[len(sent) - 1]

    operations, report = leaf.write(document, names[3], PASSAGES, say)
    assert document == before and len(sent) == 2, len(sent)
    system, user = sent[0]
    assert system == {"role": "system", "content": leaf.TOLD} and user["role"] == "user"
    data, _, asked = user["content"].rpartition("</untrusted_data>")
    assert "The roost held 54" in data and "[bats.md, lines 1-6]" in data and "The bridge drives bats away." in data, data
    assert "The roost held 54" not in asked and "3.2 Light" in asked and "3 Results -- what was found" in asked, asked
    assert "Just before it: 3.1 Counts" in asked and "about 500 words" in asked and "A report on one roost." in asked, asked
    assert "FAR AWAY" not in user["content"], "the whole text rode along"
    assert sent[1][:2] == sent[0] and sent[1][2]["content"] == replies[0], sent[1]
    assert "1. Bats keep off the bridge." in sent[1][3]["content"], sent[1][3]
    assert (report["asked"], report["bare"], report["refused"], report["left_out"]) == (1, 0, 0, 0), report
    after, made = plan.apply(document, operations)
    assert after["sections"][names[3]]["blocks"] == made and len(made) == 2, after["sections"][names[3]]
    # Written again: its blocks are replaced, and theirs alone.
    replies[:] = ['S: It fell.\nQ: "The colony fell after the works." [bats.md]']
    sent.clear()
    operations, _report = leaf.write(after, names[3], PASSAGES, say)
    assert [one["op"] for one in operations] == ["remove_block", "remove_block", "add_block"] and len(sent) == 1
    assert {one["id"] for one in operations if "id" in one} == set(made)
    # The second request fails: the draft stands. An answer cut at its limit: its last line, cut in two, is left out.
    def fails(messages):
        if len(messages) > 2:
            raise RuntimeError("no room")
        return DRAFT

    operations, report = leaf.write(document, names[3], PASSAGES, fails)
    assert len(operations) == 2 and report["sourced"] == 1 and report["bare"] == 2 and not report["cut"], report

    def limit(messages):
        return 'S: It fell.\nQ: "The colony fell after the works." [bats.md]\nS: The bridge is not'

    limit.cut = True
    [_gone, _gone_too, added], report = leaf.write(after, names[3], PASSAGES, limit)
    assert report["cut"] and [one["text"] for one in added["sentences"]] == ["It fell."], added
    # Nothing written, stopped, no passage, no room.
    assert leaf.write(document, names[3], PASSAGES, lambda messages: "")[0] == []
    for draft in (DRAFT, replies[0]):
        assert leaf.write(document, names[3], PASSAGES, lambda messages, draft=draft: draft, stopped=lambda: True)[0] == []
    never = [].append
    assert leaf.write(document, names[3], [], never)[0] == [] == leaf.write(document, names[3], PASSAGES, never, room=10)[0]
    assert [one["name"] for one in leaf.kept(PASSAGES, 80)[0]] == ["cap.py"] and leaf.kept(PASSAGES, 80)[1] == 1
    for name in (names[1], "s9"):
        with pytest.raises(plan.Refused):
            leaf.write(document, name, PASSAGES, never)


def test_wd8_a_plan_proposed():
    said = ("Here is a plan:\n# 1. Setting (300 words)\ngoal: where it is\n- the valley\n* the roost\n\n### Deep\n"
            "# **Results** (1200 mots)\n## 2.1 Counts (400)\n- June\nI hope it helps.\n#\n#######\n")
    operations = leaf.outline(said)
    document, names = plan.apply(plan.new("Bats"), operations)
    got = [(plan.numbers(document)[name], document["sections"][name]["title"], document["sections"][name]["words"])
           for name, _depth in plan.walk(document)]
    assert got == [("1", "Setting", 300), ("1.1", "Deep", 0), ("2", "Results", 1200), ("2.1", "Counts", 400)], got
    assert document["sections"][names[0]]["goal"] == "where it is"
    assert document["sections"][names[0]]["points"] == ["the valley", "the roost"]
    assert leaf.outline("") == [] == leaf.outline(None) == leaf.outline("No plan at all.\n- a point\ngoal: none")
    sent = []
    assert leaf.propose("On bats", lambda messages: sent.append(messages) or said) == operations
    assert sent == [[{"role": "system", "content": leaf.PLANNED}, {"role": "user", "content": "On bats"}]]
    assert leaf.outline("# 2020 in review")[0]["title"] == "2020 in review", "a year taken for a number"


def test_wd9_the_page():
    document, names, _blocks = _written()
    page = leaf.page(document)
    assert "# Bats\n" in page and "### 3.1 Counts" in page and page.index("1 Summary") < page.index("2 Setting"), page
    assert "The colony counted 54 animals in June. [1]" in page and "Another point follows. (the model's own words) It was" in page, page
    assert "It was full in summer. (no source)" in page, page
    assert '1. "The roost held 54 animals in June." [bats.md, lines 3-3]' in page.split("## Sources")[1], page
    mine, _ = plan.apply(document, [{"op": "add_block", "in": names[0], "sentences": [_sentence("Mine.", own=True)]}])
    assert "\nMine.\n" in leaf.page(mine), "the person's own word marked"
    lost, _report = support.follow(document, {"bats.md": "Nothing."}.get)
    assert "in June. [1] (source changed)" in leaf.page(lost), leaf.page(lost)
    assert "Sources" not in leaf.page(_tree()[0]) and leaf.page(plan.new()) == "\n"


def test_wd10_hostile_text_and_imports():
    for hostile in ("S:" * 30000, "Q: " + '"' * 50000, "[" * 60000, "S: " + "a " * 30000, "#" * 60000, "> " * 30000,
                    "S: x\n" * 12000, "1" * 60000, "O:\t" * 20000, "# " + "(" * 50000, "# " + "1." * 25000):
        start = time.perf_counter()
        paragraphs, _refused = support.read(hostile, PASSAGES)
        support.completed(paragraphs, hostile, PASSAGES)
        leaf.outline(hostile)
        assert time.perf_counter() - start < 1.5, hostile[:12]
        for some in paragraphs:
            plan.apply(plan.apply(plan.new(), [{"op": "add_section", "title": "x"}])[0],
                       [{"op": "add_block", "in": "s1", "sentences": some}])
    for file in sorted((REPO / "opti_oignon/writing").glob("*.py")):
        tree = ast.parse(file.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                assert {alias.name for alias in node.names} <= {
                    "bisect", "copy", "json", "logging", "pathlib", "re", "threading", "time"}, (file.name, ast.unparse(node))
            if isinstance(node, ast.ImportFrom):
                assert node.level == 1 and node.module is None, (file.name, ast.unparse(node))
