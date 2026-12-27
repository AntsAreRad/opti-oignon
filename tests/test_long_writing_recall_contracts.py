#!/usr/bin/env python3
"""Contracts for what a long document already says: found for the section being written, and set against itself.

  * SX1 -- FOUND: the paragraphs that bear on a section, wherever they are, whole, in reading order, within their
    room; never its own, and nothing kept beside the document.
  * SX2 -- GIVEN TO THE MODEL apart from the passages, as data, with the section each is in; one of its own sentences
    is no source.
  * SX3 -- SAID TWO WAYS: another figure, a denial, a rise for a fall, wherever the two stand; two subjects, places,
    groups or years, two wordings of one figure or a sentence said twice are none.
  * SX4 -- A LONG ONE is searched and compared in a bounded time.
  * SX5 -- SERVED at the revision read, signed in only; shown side by side, the one gone meanwhile left out.

Local-only (the public distribution ships no tests). No engine, no network."""
import copy
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_long_writing_contracts as wd  # noqa: E402
import test_long_writing_store_contracts as wk  # noqa: E402

from opti_oignon.writing import desk, leaf, plan, recall  # noqa: E402

store = wk.store

BUDGET_S = {
    "test_sx1_found_wherever_it_is": 1.0,
    "test_sx2_given_apart_and_no_source": 2.0,
    "test_sx3_said_two_ways": 1.0,
    "test_sx4_a_long_one": 12.0,
    "test_sx5_served_and_shown": 10.0,
}


def _document(*sections):
    """A document of sections one after the other, each given as its paragraphs, each of these as its sentences."""
    asked, at = [], None
    for number, paragraphs in enumerate(sections):
        asked.append({"op": "add_section", "title": f"Part {number}", "after": at})
        at = f"@{len(asked)}"
        asked += [{"op": "add_block", "in": at, "sentences": [wd._sentence(one) for one in some]} for some in paragraphs]
    document, _made = plan.apply(plan.new("Bats"), asked)
    return document, document["roots"]


def _pairs(*sentences):
    document, _names = _document(*[[[one]] for one in sentences])
    return [one["differs"][0]["kind"] for one in recall.clashes(document)[0]]


def test_sx1_found_wherever_it_is():
    document, names = _document([["The roost held 54 animals.", "It was warm."], ["The road is wide."]],
                                [["A bridge was built."]], [["The roosts are counted in June."]], [])
    held = copy.deepcopy(document)
    found = recall.earlier(document, names[3], "How the roost was counted")
    assert [one["section"] for one in found] == [names[0], names[2]], found
    assert found[0]["text"] == "The roost held 54 animals. It was warm.", "a paragraph cut"
    assert [one["section"] for one in recall.earlier(document, names[0], "How the roost was counted")] == [names[2]], "its own"
    assert [one["section"] for one in recall.earlier(document, names[3], "How the roost was counted", room=42)] == [names[2]]
    assert [one["section"] for one in recall.earlier(document, names[3], "one roost")] == [names[0], names[2]], "a plural"
    assert recall.earlier(document, names[3], "") == [] == recall.earlier(plan.new(), "", "roost")
    assert recall.earlier(document, names[3], 'roost" OR body: NEAR(') and document == held, "a question read as a command"
    # What was just written is found at once, what was taken away at once is not.
    after, [made] = plan.apply(document, [{"op": "add_block", "in": names[1], "sentences": [wd._sentence("The roost fell silent.")]}])
    assert names[1] in {one["section"] for one in recall.earlier(after, names[3], "the roost")}
    assert names[1] not in {one["section"] for one in recall.earlier(plan.apply(after, [{"op": "remove_block", "id": made}])[0],
                                                                    names[3], "the roost")}


def test_sx2_given_apart_and_no_source():
    document, names, _blocks = wd._written()
    document, _made = plan.apply(document, [{"op": "add_block", "in": names[0], "sentences": [
        wd._sentence("The light of the bridge was measured at 12 lux.")]}])
    document, _made = plan.apply(document, [{"op": "edit_section", "id": names[3], "goal": "what the light of the bridge does"}])
    sent = []
    own = 'S: The bridge is lit.\nQ: "The light of the bridge was measured at 12 lux." [bats.md, lines 1-6]'
    operations, report = leaf.write(document, names[3], wd.PASSAGES, lambda messages: sent.append(messages) or own)
    system, user = sent[0]
    data, _, asked = user["content"].rpartition("</untrusted_data>")
    apart = data.split("What the document says already, elsewhere:")
    assert len(apart) == 2 and "12 lux" in apart[1] and "[section 2 Setting]" in apart[1] and "12 lux" not in apart[0], data
    assert "12 lux" not in asked and "proves nothing" in system["content"], asked
    assert report["refused"] == 1 and report["sourced"] == 0 and report["bare"] == 1, (report, operations)
    # The paragraph just before is sent once, however long; titles and goals take no more than their room.
    before = "The bridge drives bats away."
    assert before in data and data.count(before) == 1, data
    long = [f"The roost {chr(97 + n) * 3} stands under the bridge near the river and its old mill." for n in range(30)]
    after, [first, second] = _document([long], [])
    after, _made = plan.apply(after, [{"op": "edit_section", "id": second, "goal": "the roost and the bridge"}])
    assert leaf.messages(after, second, [])[1]["content"].count(long[-1]) == 1 and first
    asked = [{"op": "add_section", "title": "The roost"}]
    for n in range(150):
        asked += [{"op": "add_section", "title": f"Part {n} " + "t" * 60, "goal": "g" * 300},
                  {"op": "add_block", "in": f"@{len(asked) + 1}", "sentences": [wd._sentence(f"The roost held {n} bats.")]}]
    wide, _made = plan.apply(plan.new("Bats"), asked)
    data = leaf.messages(wide, wide["roots"][0], [])[1]["content"].split("elsewhere:")[1].split("</untrusted")[0]
    assert 1000 < len(data) < 1.3 * recall.ROOM, len(data)
    blank = leaf.messages(wd._tree()[0], names[3], wd.PASSAGES)[1]["content"]
    assert "says already, elsewhere" not in blank


# Of two things, two places, two years, two groups: never set against each other.
PARALLEL = (
    ("The Lyon site produced 30 tonnes of steel.", "The Paris site produced 45 tonnes of steel."),
    ("In 2023, the revenue of the company was 10 million euros.", "In 2024, the revenue of the company was 14 million euros."),
    ("The revenue of the company was 10 million euros in 2023.", "The revenue of the company was 14 million euros in 2024."),
    ("In 2023, the revenue of the company was 10 million euros.", "The revenue of the company was 14 million euros."),
    ("The patients of group A received 5 mg of the drug.", "The patients of group B received 10 mg of the drug."),
    ("The patients of Group 1 received 5 mg of the drug.", "The patients of Group 2 received 10 mg of the drug."),
    ("The price of wheat rose in France in 2022.", "The price of barley fell in France in 2022."),
    ("Women were not included in the first trial.", "Men were included in the first trial."),
    ("Le site de Lyon a produit 30 tonnes d'acier.", "Le site de Paris a produit 45 tonnes d'acier."),
    ("En 2021, la colonie comptait 54 animaux adultes.", "En 2022, la colonie comptait 60 animaux adultes."),
    ("Table 1 gives the counts of the colonies by month.", "Table 2 gives the counts of the colonies by month."),
    ("The first survey of the colony took place on 3 June 2021.", "The second survey of the colony took place on 9 July 2022."),
    ("The colony of the mill counted 54 animals in June.", "The colony of the mill counted 60 animals in July."),
    ("The model B12 weighs 40 kg without its case.", "The model B14 weighs 52 kg without its case."),
    ("The young bats weigh 5 g at birth.", "The adult bats weigh 9 g at birth."),
    ("The north wall is 12 m long and dry.", "The south wall is 15 m long and dry."),
)


def test_sx3_said_two_ways():
    first = "The colony of the old mill counted 54 animals in June."
    for other, kinds in (("The colony of the old mill counted 60 animals in June.", ["number"]),
                         ("The colony of the mill counted 56 animals in June.", ["number"]),
                         ("The colony of the old mill never counted 54 animals in June.", ["negation"]),
                         ("The colony of the old mill counted fifty-four animals in June.", []),
                         ("The colony of the old mill counted about 55 animals in June.", []),
                         ("The colony of the old mill counted animals in June.", []), (first, [])):
        assert _pairs(first, "The road is wide.", other) == kinds == _pairs(other, "The road is wide.", first), other
    for one, other, kind in (
            ("The number of bats rose sharply after the works.", "The number of bats fell sharply after the works.", "direction"),
            ("La colonie du moulin comptait 54 animaux en juin.", "La colonie du moulin comptait 60 animaux en juin.", "number"),
            ("The study enrolled 412 patients in three hospitals.", "The study enrolled 421 patients in three hospitals.", "number"),
            ("Costs fell by 10 %.", "Costs fell by 30 %.", "number"),
            ("The museum opened in 2019 after two years of works.", "The museum opened in 2021 after two years of works.", "number"),
            ("The budget of the project is 3 million euros.", "The budget of the project is 3 billion euros.", "number")):
        assert _pairs(one, other) == [kind], (one, other)
    for one, other in PARALLEL:
        assert _pairs(one, other) == [] == _pairs(other, one), (one, other)
    # Once each, the later first, whatever stands between them; and the document as it was.
    document, names = _document([[first, "Another."]], [["The colony of the old mill counted 60 animals in June."]],
                                [["The colony of the old mill counted 70 animals in June."]])
    held, blocks = copy.deepcopy(document), [document["sections"][name]["blocks"][0] for name in names]
    found, whole = recall.clashes(document)
    assert whole and document == held
    assert [(one["there"], one["here"]) for one in found] == [
        ((blocks[0], 0), (blocks[1], 0)), ((blocks[0], 0), (blocks[2], 0)), ((blocks[1], 0), (blocks[2], 0))], found
    assert {(one["differs"][0]["statement"], one["differs"][0]["sentence"]) for one in found} == {("60", "54"), ("70", "54"), ("70", "60")}
    # Said with more figures still, it is a series; with an address, a line of a list of links.
    for more in ("90", "12"):
        document, _made = plan.apply(document, [{"op": "add_block", "in": names[0], "sentences": [
            wd._sentence(f"The colony of the old mill counted {more} animals in June.")]}])
    assert recall.clashes(document) == ([], True)
    assert _pairs("Fixed the colony page (see https://a.b/12).", "Fixed the colony page (see https://a.b/15).") == []
    between = [[f"{word} stands beside {chr(97 + n % 26) * 3}{chr(97 + n // 26) * 2}."] for n in range(400)
               for word in ("The old colony", "The old mill", "Each animal counted")[n % 3:][:1]]
    found, whole = recall.clashes(_document([[first]] + between + [["The colony of the old mill counted 60 animals in June."]])[0])
    assert len(found) == 1 and whole, "a pair missed for what stands between"


def test_sx4_a_long_one():
    # Alike sentences by thousands, and as many of other words: some 200 pages.
    many = [[[f"The colony of the mill number {n} is quiet in the summer night." for n in range(at, at + 40)]
             + [f"Word{n}a word{n}b word{n}c stands beside word{n}d." for n in range(at, at + 40)]] for at in range(0, 4000, 40)]
    document, names = _document(*many)
    start = time.perf_counter()
    assert recall.earlier(document, names[0], "the quiet colony of the mill") and time.perf_counter() - start < 1.5
    start = time.perf_counter()
    found, whole = recall.clashes(document)
    assert found == [] and not whole and time.perf_counter() - start < 4, "a log's lines, one number each"
    pairs = [[[f"The mill of {chr(97 + n % 26) * 4}{chr(97 + n // 26) * 2} is {high} m high."]] for n in range(60) for high in (12, 15)]
    found, whole = recall.clashes(_document(*pairs)[0])
    assert len(found) == recall.MAX_CLASHES and not whole, len(found)
    # As many alike that agree: the look ends, says that it did, and leaves its share to the others.
    same = [[[f"The colony of the mill is quiet in the summer night{'.' * (at + 1)}"]] for at in range(150)]
    last = [[["The bridge is 12 m high."]], [["The bridge is 15 m high."]]]
    start = time.perf_counter()
    found, whole = recall.clashes(_document(*same, *last)[0])
    assert len(found) == 1 and not whole and time.perf_counter() - start < 4, (len(found), whole)
    # One sentence said again thousands of times is one.
    start = time.perf_counter()
    assert recall.clashes(_document([["Not applicable to the present site."] * 100] * 60)[0]) == ([], True)
    assert time.perf_counter() - start < 2


STORY = """
const one = (here: any, there: any) => ({ here, there, differs: [] }) as any;
const now = { document: { sections: { s1: { blocks: ['b1', 'b2'] } }, blocks: {
  b1: { sentences: [{ text: 'It is 5.' }] }, b2: { sentences: [{ text: 'It is 6.' }] } } } } as any;
out(pairsOf(now, [one(['b2', 0], ['b1', 0]), one(['b2', 3], ['b1', 0]), one(['b9', 0], ['b1', 0])])
  .map((x: any) => x.sides.map((y: any) => y.home + ' ' + y.text)));
const shown = () => still(held as any, clashes).map((x: any) => x.sides.map((y: any) => y.text));
const pause = () => new Promise((y) => setTimeout(y, 5));
const pair = one(['b2', 0], ['b1', 0]);
let two = 'It is 6.', asked = 0, answer: any = { revision: 3, clashes: [pair], whole: false };
api.readLongDocument = async () => ({ revision: server.revision, job: null, document: { title: '', brief: '',
  sections: { s1: { blocks: ['b1', 'b2'] } }, blocks: { b1: { sentences: [{ text: 'It is 5.' }] }, b2: { sentences: [{ text: two }] } } } }) as any;
api.readClashes = async () => { asked += 1; if (!answer) throw new Error('down'); return answer; };
server.revision = 3; await read(); await pause(); out([shown(), whole]);
two = 'It is 5, as counted.'; server.revision = 5; answer = { revision: 5, clashes: [], whole: true };
show({ ...(await api.readLongDocument()), revision: 4 }); out(shown());
await pause(); out([shown(), whole, asked, held?.revision]);
answer = null; server.revision = 6; await read(); await pause(); out([shown(), compared]);
"""


def test_sx5_served_and_shown(store, tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from opti_oignon.api import routes_writing as rw

    monkeypatch.setattr(rw, "_store", lambda: store)
    document, names = _document([["The colony of the mill counted 54 animals."]], [["The colony of the mill counted 60 animals."]])
    project, name = wk._kept(store, document)
    app = FastAPI()
    app.include_router(rw.router)
    app.dependency_overrides[rw._get_current_user] = lambda: {"id": 1}
    client = TestClient(app)
    got = client.get(f"/api/projects/{project}/documents/{name}/clashes").json()
    assert got["revision"] == store.get_document(name)["revision"] and len(got["clashes"]) == 1, got
    assert got["clashes"][0]["here"] == [document["sections"][names[1]]["blocks"][0], 0] and got["whole"], got
    assert client.get(f"/api/projects/other/documents/{name}/clashes").status_code == 404
    assert desk.clashes(store, project, name)["clashes"][0]["differs"][0]["kind"] == "number"

    monkeypatch.setattr(wk, "PAGE", wk.PAGE.replace("import { foundSaid,", "import { foundSaid, still,"))
    assert wk._page("LongDocument.svelte", STORY, tmp_path) == [
        [["s1 It is 5.", "s1 It is 6."]], [[["It is 5.", "It is 6."]], False], [], [[], True, 3, 5], [[], 0]], (
        "what went, was corrected or was not compared, still shown")
    assert json.dumps(got).count("animals") == 0, "the document's words sent twice"
