#!/usr/bin/env python3
"""Contracts for the long documents of a project, kept in the projects' store.

  * WK1 -- KEPT WITH ITS PROJECT: made, listed without their text, read, saved only over the revision that was read,
    each change undone and redone; bounded.
  * WK2 -- FORGOTTEN WITH IT: a document deleted, or its project, leaves no word in the store's files; counted before a
    wipe, and a change of documents alone changes the code the wipe asks for; exported whole.
  * WK3 -- A PERSON'S WORDS keep the sources of the sentences they leave or reword, compared again; new ones have none;
    a sentence of their own is said so; what is too long is refused, never cut.
  * WK4 -- ONE JOB AT A TIME writes each empty section with its own passages, saved as it comes; what the person
    changed meanwhile stays; a stop, the emergency stop or a failure loses nothing and is said.
    An emergency stop resumed before the engine answers, and a project deleted, end it; words put in a section that
    waited its turn are the person's.
  * WK5 -- FOLLOWED IN THE PROJECT'S FILES: a file changed, gone, there twice, or of another reader.
  * WK6 -- A PLAN PROPOSED is given back, applied by nobody.
  * WK7 -- THE MODEL is asked in a context that holds the whole request, without thinking, and stopped at once.
  * WK8 -- THE ROUTES: each refusal is the answer it is (404, 409, 422, 503) and changes nothing; signed in only.
  * WK9 -- WHAT THE SEARCH GIVES is what a section may use; a search that could not look is no search with no result.
  * WK10 -- THE PAGE'S OWN CODE, run as written: what is typed is saved, kept in its field or handed back, never
    dropped; what was changed elsewhere is not written over; a lost source is said at every look.
  * WK11 -- WHAT MOVES WHILE A SECTION IS WRITTEN: a look at the files is no change of the person's, an undo gives no
    name twice and brings no lost source back as found.

Local-only (the public distribution ships no tests). No engine, no network."""
import json
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_long_writing_contracts as wd  # noqa: E402

from opti_oignon import projects  # noqa: E402
from opti_oignon.writing import desk, plan, proofs, support  # noqa: E402

BUDGET_S = {
    "test_wk1_kept_with_its_project": 4.0,
    "test_wk2_forgotten_with_it": 6.0,
    "test_wk3_a_persons_words": 2.0,
    "test_wk4_one_job_at_a_time": 8.0,
    "test_wk5_followed_in_the_projects_files": 4.0,
    "test_wk6_a_plan_proposed": 4.0,
    "test_wk7_the_model": 4.0,
    "test_wk8_the_routes": 8.0,
    "test_wk9_what_the_search_gives": 2.0,
    "test_wk10_the_pages_own_code": 20.0,
    "test_wk11_what_moves_while_it_is_written": 3.0,
}
SECRET = "the heron nests in the third willow"


@pytest.fixture
def store(tmp_path, monkeypatch):
    # No cached answer, no index and no conversation of anyone is reached from here.
    monkeypatch.setattr(projects, "_forget_cached_answers", lambda data: [])
    monkeypatch.setattr(projects.ProjectStore, "_forget_index", lambda self, project_id: [])
    monkeypatch.setattr(projects.ProjectStore, "_sweep_index", lambda self, live: [])
    return projects.ProjectStore(db_path=tmp_path / "projects.db", storage_base=tmp_path / "files")


def _body(words=SECRET):
    return json.dumps(plan.new("Birds", words))


def test_wk1_kept_with_its_project(store, monkeypatch):
    one, two = store.create_project("One"), store.create_project("Two")
    made = store.add_document(one.id, "Birds", _body())
    assert made["revision"] == 1 and made["project_id"] == one.id and not made["undo"], made
    store.add_document(two.id, "Other", _body())
    [listed] = store.list_documents(one.id)
    assert (listed["id"], listed["title"], listed["revision"]) == (made["id"], "Birds", 1) and "body" not in listed, listed
    assert store.get_document(made["id"])["body"] == _body() and store.get_document("nothing") is None

    assert store.save_document(made["id"], 1, "Birds, 2026", _body("second")) == 2
    for old in (1, 3, 0):
        assert store.save_document(made["id"], old, "Lost", _body("lost")) is None, "saved over what was not read"
    assert store.save_document("nothing", 1, "x", _body()) is None
    now = store.get_document(made["id"])
    assert (now["body"], now["title"], now["revision"], now["undo"]) == (_body("second"), "Birds, 2026", 2, True), now

    # Each change can be undone, the last first, and done again until another is made.
    def step(by):
        held, version = store.get_document(made["id"]), store.document_version(made["id"], by)
        if version is None:
            assert store.step_document(made["id"], held["revision"], by, "x", "{}") is None
            return None
        assert store.step_document(made["id"], held["revision"] - 1, by, "x", "{}") is None, "from what was not read"
        assert store.step_document(made["id"], held["revision"], by, **version) == held["revision"] + 1
        now = store.get_document(made["id"])
        return now["title"], json.loads(now["body"])["brief"], now["undo"], now["redo"]

    assert store.save_document(made["id"], 2, "Birds, 2026", _body("third")) == 3
    assert [step(-1), step(-1), step(-1)] == [("Birds, 2026", "second", True, True), ("Birds", SECRET, False, True), None]
    assert [step(1), step(1), step(1)] == [("Birds, 2026", "second", True, True), ("Birds, 2026", "third", True, False), None]
    step(-1)
    held = store.get_document(made["id"])
    assert store.save_document(made["id"], held["revision"], "Birds, 2026", _body("beside"), change=False)
    beside = store.get_document(made["id"])
    assert beside["undo"] and beside["redo"] and beside["body"] == _body("beside"), "a look at the files took an undo"
    assert store.save_document(made["id"], beside["revision"], "Birds, 2026", _body("fourth"))
    assert step(1) is None and step(-1)[1] == "beside", "a change undone put back over another"
    step(-1)
    held = store.get_document(made["id"])
    assert store.save_document(made["id"], held["revision"], "Birds, 2026", _body("fifth"))
    assert not store.get_document(made["id"])["redo"] and step(1) is None, "a change undone twice put back over another"
    monkeypatch.setattr(projects, "MAX_VERSIONS", 3)
    for number in range(6):
        assert store.save_document(made["id"], store.get_document(made["id"])["revision"], "t", _body(f"n{number}"))
    assert [step(-1)[1] for _ in range(3)] == ["n4", "n3", "n2"] and step(-1) is None, "the versions kept"
    monkeypatch.setattr(projects, "VERSIONS_BYTES", 10)
    assert store.save_document(made["id"], store.get_document(made["id"])["revision"], "t", _body("last"))
    assert step(-1)[1] == "n2" and step(-1) is None, "one is always kept"

    fresh = store.add_document(one.id, "New", _body())
    assert store.document_version(fresh["id"], -1) is None and not fresh["undo"], "nothing to undo"

    with pytest.raises(ValueError, match="No project"):
        store.add_document("nothing", "x", _body())
    with pytest.raises(ValueError, match="larger"):
        store.add_document(one.id, "x", "a" * (projects.MAX_DOCUMENT_BYTES + 1))
    with pytest.raises(ValueError, match="larger"):
        store.save_document(fresh["id"], 1, "x", "a" * (projects.MAX_DOCUMENT_BYTES + 1))
    for _ in range(projects.MAX_DOCUMENTS - 2):
        store.add_document(one.id, "x", "{}")
    with pytest.raises(ValueError, match=str(projects.MAX_DOCUMENTS)):
        store.add_document(one.id, "x", "{}")


def test_wk2_forgotten_with_it(store, tmp_path, monkeypatch):
    def held():
        return sorted(p.name for p in tmp_path.rglob("*") if p.is_file() and SECRET.encode() in p.read_bytes())

    project = store.create_project("One")
    empty = store.fingerprint()
    kept = store.add_document(project.id, "Birds", _body())
    code = store.fingerprint()
    assert code != empty and store.document_count() == 1, "a wipe confirmed before the document was made takes it"
    store.save_document(kept["id"], 1, "Birds", _body("no more"))
    assert store.fingerprint() == code
    assert held(), "the witness: the words are in the store's files"
    other = store._get_conn()       # another reader of the store: the log does not go by itself with the last one
    try:
        other.execute("SELECT COUNT(*) FROM projects").fetchone()
        assert store.forget_document(kept["id"]) == (True, []) and held() == [], held()
    finally:
        other.close()
    assert store.forget_document(kept["id"]) == (False, []) and store.document_count() == 0

    gone = store.add_document(project.id, "Birds", _body())
    from opti_oignon import user_data_manager as udm

    monkeypatch.setattr(udm, "_get_project_store", lambda: store)
    [exported] = udm.UserDataExporter._export_projects(failed := [])
    assert failed == [] and [(one["title"], one["document"]["brief"]) for one in exported["documents"]] == [
        ("Birds", SECRET)], exported
    assert store.delete_project(project.id) and store.get_document(gone["id"]) is None and held() == [], held()
    assert projects.ProjectStore(db_path=tmp_path / "none.db", storage_base=tmp_path / "n").document_count() == 0


def test_wk3_a_persons_words():
    document, _names, blocks = wd._written()
    first = document["blocks"][blocks[0]]["sentences"]
    said = " ".join(one["text"] for one in first)
    assert desk.retold(document, blocks[0], said) == document, "a paragraph left as it was"
    after = desk.retold(document, blocks[0], "New first. The colony counted 70 animals in June, then none. "
                                             "Another point follows.\nIt was full in summer.")
    got = after["blocks"][blocks[0]]["sentences"]
    assert [(one["text"][:12], plan.state(one)) for one in got] == [
        ("New first.", "bare"), ("The colony c", "differs"), ("Another poin", "link"), ("It was full ", "bare")], got
    assert got[1]["supports"] == first[0]["supports"] and got[1]["differs"][0]["kind"] == "number", got[1]
    assert plan.state(desk.retold(document, blocks[0], "Another point 7 follows.")["blocks"][blocks[0]]["sentences"][0]) == "bare"
    assert blocks[0] not in desk.retold(document, blocks[0], " \n ")["blocks"]
    # Every word of theirs is kept, a list's number too; what an empty line parts, or a list, is a paragraph each.
    for text, count in (("3. The third point.", 1), ("One.\n\nTwo.\n \nThree.", 3), ("- first\n- second", 2), ("1. 2. 3.", 1),
                        ("# no title", 1), ("Two\nlines.", 1), ("...", 1)):
        for after in (desk.told(document, "s1", text), desk.retold(document, blocks[0], text)):
            new = [block for block in after["blocks"] if after["blocks"][block] != document["blocks"].get(block)]
            assert " ".join(one["text"] for block in new for one in after["blocks"][block]["sentences"]).split() == text.split()
            assert len(new) == count, (text, new)
    apart = desk.retold(document, blocks[0], said.replace(" Another", "\n\nAnother"))
    home = apart["sections"][plan.homes(document)[blocks[0]]]["blocks"]
    assert home[0] == blocks[0] and home[2] == blocks[1] and len(home) == 3 and plan.counts(apart) == plan.counts(document), home
    # A sentence with no last mark, or followed by a small letter, keeps its own source when another is reworded.
    def rests(text, source):
        return wd._sentence(text, [{"file": "bats.md", "first": 1, "last": 1, "page": "", "said": source, "lost": False}])

    for one in ("The roost held many animals", "The roost held many animals.", "The roost was seen by Smith et al."):
        for two in ("The road is wide.", "the road is wide."):
            [after] = support.retold([rests(one, "A."), rests(two, "B.")], f"{one} {two.replace('wide', 'very wide')}")
            assert [[x["said"] for x in some["supports"]] for some in after] == [["A."], ["B."]], (one, two, after)
    for longer in ("Now It fell quickly.", "It fell quickly."):
        [after] = support.retold([rests("It fell", "A.")], longer)
        assert [some["text"] for some in after] == [longer], after
    for long in ("word " * 20000, "One. " * 300, "a" * 5000):
        with pytest.raises(plan.Refused, match="too long"):
            desk.retold(document, blocks[0], long)
    mine = desk.owned(document, blocks[0], 2, True)
    assert plan.state(mine["blocks"][blocks[0]]["sentences"][2]) == "own" and desk.owned(mine, blocks[0], 2, False) == document
    for block, at in ((blocks[0], 0), (blocks[0], 9), (blocks[0], -1), ("b77", 0)):
        with pytest.raises(plan.Refused, match="without a source"):
            desk.owned(document, block, at, True)


def _kept(store, document):
    project = store.create_project("One")
    return project.id, store.add_document(project.id, document["title"], json.dumps(document))["id"]


REPLY = "It fell."


def _asks(say):
    """A model's part in a section: yes to what speaks of the colony, and ``say`` for each sentence to write."""
    def answer(messages, tokens=None):
        if messages[0]["content"] == proofs.LETTER:
            # The section asked for last: the one the plan's list says in the same words.
            return next(line[0] for line in messages[1]["content"].split("\n")
                        if line[1:3] == ". " and line[3:].split(":")[0] == answer.section)
        if messages[0]["content"] not in (proofs.JUDGE, proofs.WORD):
            return say(messages)
        user = messages[1]["content"]
        if user.startswith("Question: "):
            answer.section = user.split("\n")[0].removeprefix("Question: ").rpartition(". ")[2].split(":")[0]
        return "yes" if proofs.HOLDS in user or "colony" in user.partition("<untrusted_data")[2] else "no"
    return answer


def _near(query):
    """One sentence for a question, its own: a source is not used twice in a document."""
    return [] if "Setting" in query or "July" in query else [
        {**wd.PASSAGES[0], "first": 1, "last": 1, "text": f"The colony fell after the works of {query.split()[-1]}."}]


def test_wk4_one_job_at_a_time(store, monkeypatch):
    document, (setting, results, counts, light, summary) = wd._tree()
    project, name = _kept(store, document)
    asked, gate, halted, last = [], threading.Event(), [], [None]

    def find(project_id, query):
        asked.append((project_id, query))
        return _near(query)

    def worker(say):
        return desk.Desk(find=find, speak=lambda model, stopped: _asks(lambda messages: say(messages, stopped)),
                         halted=lambda: (bool(halted), *last))

    # Each leaf with no text, in the order they need each other; one with no passage is left empty, and said.
    one = worker(lambda messages, stopped: gate.wait(5) and REPLY)
    one.write(store, project, name, "m")
    assert one.busy() and one.job(name)["state"] == "running" and one.job("other") is None
    for again in (lambda: one.write(store, project, name, "m"), lambda: one.propose(store, project, name, "m")):
        with pytest.raises(desk.Busy):
            again()
    gate.set()
    one.wait(5)
    job = one.job(name)
    assert (job["state"], job["done"], job["total"], job["said"]) == ("done", 4, 4, ""), job
    assert {key: report["said"] for key, report in job["reports"].items()} == {
        counts: "", light: "", summary: "", setting: "no_passage"} and job["reports"][light]["sourced"] == 1, job
    assert job["reports"][counts]["silent"] == ["July"] and job["reports"][counts]["quoted"] == 0, job["reports"][counts]
    assert asked[:2] == [(project, "Results. Counts: June"), (project, "Results. Counts: July")], asked
    shown = desk.view(store, project, name)
    assert shown["revision"] == 4 and shown["counts"]["sourced"] == 3 and shown["numbers"][light] == "3.2", shown
    assert [shown["states"][block] for block in shown["document"]["sections"][light]["blocks"]] == [["sourced"]]
    one.write(store, project, name, "m")
    one.wait(5)
    assert one.job(name)["total"] == 1 and set(one.job(name)["reports"]) == {setting}, "written again unasked"
    with pytest.raises(plan.Refused, match="no section"):
        one.write(store, project, name, "m", section=results)
    with pytest.raises(desk.Missing):
        one.write(store, "elsewhere", name, "m")

    # What the person changes meanwhile: another section's words stay with the new text; this one's own are kept.
    def meddles(section, words):
        def say(messages, stopped):
            now = desk.view(store, project, name)
            [block] = now["document"]["sections"][section]["blocks"]
            desk.changed(store, project, name, now["revision"], lambda held: desk.retold(held, block, words))
            return REPLY.replace("It fell", "It fell again")
        return say

    def text(section):
        now = desk.view(store, project, name)["document"]
        return [s["text"] for b in now["sections"][section]["blocks"] for s in now["blocks"][b]["sentences"]]

    two = worker(meddles(counts, "Mine now."))
    two.write(store, project, name, "m", section=light)
    two.wait(5)
    assert two.job(name)["reports"][light]["said"] == "" and text(light) == ["It fell again."] and text(counts) == ["Mine now."]
    three = worker(meddles(light, "Kept."))
    three.write(store, project, name, "m", section=light)
    three.wait(5)
    assert three.job(name)["reports"][light]["said"] == "changed" and text(light) == ["Kept."], three.job(name)

    # Words put in a section that waits its turn, while another is written.
    blank, (_setting, _results, first, second, last_one) = wd._tree()
    project_too, waiting = _kept(store, blank)

    def early(messages, stopped):
        now = desk.view(store, project_too, waiting)
        if not now["document"]["blocks"]:
            desk.changed(store, project_too, waiting, now["revision"], lambda held: desk.told(held, last_one, "Mine first."))
        return REPLY

    busy = worker(early)
    busy.write(store, project_too, waiting, "m")
    busy.wait(5)
    now = desk.view(store, project_too, waiting)
    kept = [one["text"] for block in now["document"]["sections"][last_one]["blocks"]
            for one in now["document"]["blocks"][block]["sentences"]]
    assert kept == ["Mine first."] and busy.job(waiting)["reports"][last_one] == {"said": "changed"}, (kept, busy.job(waiting))
    assert busy.job(waiting)["reports"][second]["said"] == ""

    # A stop, the emergency stop, an engine that fails, a document deleted.
    before = store.get_document(name)["body"]
    for stop in (lambda: four.stop(name), lambda: last.__setitem__(0, object()), lambda: halted.append(1)):
        entered, leave = threading.Event(), threading.Event()
        four = worker(lambda messages, stopped: (entered.set(), leave.wait(5), REPLY)[2])
        four.write(store, project, name, "m", section=light)
        entered.wait(5)
        stop()
        leave.set()
        four.wait(5)
        assert four.job(name)["state"] == "stopped" and store.get_document(name)["body"] == before, four.job(name)
        assert four.stop(name) is False
    halted.clear()

    def broken(messages, stopped):
        raise RuntimeError("the engine went away")

    five = worker(broken)
    five.write(store, project, name, "m", section=light)
    five.wait(5)
    assert five.job(name)["state"] == "failed" and "the engine went away" in five.job(name)["said"]
    assert store.get_document(name)["body"] == before
    five.forget(name)
    assert five.job(name) is None and five.job("") is None

    # Its project deleted while the engine answers: it is told to stop, nothing comes back, another may write.
    monkeypatch.setattr(desk, "LOOK_S", 0)
    entered, leave, told = threading.Event(), threading.Event(), []
    six = worker(lambda messages, stopped: (entered.set(), leave.wait(5), told.append(stopped()), REPLY)[3])
    six.write(store, project_too, waiting, "m", section=first)
    entered.wait(5)
    assert store.delete_project(project_too)
    leave.set()
    six.wait(5)
    assert told == [True] and six.job(waiting) is None and not six.busy() and store.get_document(waiting) is None


def test_wk5_followed_in_the_projects_files(store, monkeypatch):
    document, names, blocks = wd._written()
    project, name = _kept(store, document)

    def followed():
        report = desk.followed(store, project, name)
        return report["checked"], report["lost"], report["unread"], report["sections"], report["above"]

    assert desk.reader(store, project, document)("bats.md") == "", "a file the project no longer has"
    file = store.add_file(project, "bats.md", wd.BATS.encode())
    revision = store.get_document(name)["revision"]
    assert followed() == (1, 0, [], [], []) and store.get_document(name)["revision"] == revision, "saved for nothing"
    store.remove_file(file.id)
    file = store.add_file(project, "bats.md", wd.BATS.replace("54 animals", "45 animals").encode())
    assert followed() == (1, 1, [], [names[2]], [names[1]])
    assert desk.view(store, project, name)["states"][blocks[0]][0] == "lost"
    assert followed() == (1, 0, [], [], []), "said once"
    again = desk.followed(store, project, name)
    assert (again["gone"], again["absent"]) == (1, []), again
    # What was found of the files is no change to undo, and an undo brings no source back.
    now = desk.view(store, project, name)
    assert not now["undo"]
    desk.changed(store, project, name, now["revision"], lambda held: desk.told(held, names[0], "A slip."))
    slip = desk.view(store, project, name)
    store.remove_file(file.id)
    file = store.add_file(project, "bats.md", wd.BATS.encode())
    desk.followed(store, project, name)
    assert desk.view(store, project, name)["states"][blocks[0]][0] == "sourced"
    with pytest.raises(desk.Moved):
        desk.stepped(store, project, name, slip["revision"], -1)
    assert desk.stepped(store, project, name, slip["revision"] + 1, -1)
    back = desk.view(store, project, name)
    assert back["states"][blocks[0]][0] == "sourced" and "A slip." not in json.dumps(back["document"]) and back["redo"]
    store.remove_file(file.id)
    gone = desk.followed(store, project, name)
    assert (gone["gone"], gone["absent"], gone["unread"]) == (1, ["bats.md"], []), gone
    assert desk.stepped(store, project, name, back["revision"] + 1, 1), "the slip again"
    assert desk.view(store, project, name)["states"][blocks[0]][0] == "lost", "a change done again hid a lost source"
    assert not desk.stepped(store, project, name, back["revision"] + 2, 1)
    file = store.add_file(project, "bats.md", wd.BATS.encode())
    assert desk.reader(store, project, document)(Path(file.file_path).name) == wd.BATS, "the name the knowledge base gives"
    store.add_file(project, "bats.md", wd.BATS.encode())
    assert followed()[2] == ["bats.md"], "two files of one name"
    # A PDF is read as its passages are; one whose passages had no lines was read by another reader.
    from opti_oignon.mycelium import pages

    monkeypatch.setattr(pages, "text_of", lambda data, kind: "[Page 1]\n" + data.decode())
    paper = store.add_file(project, "paper.pdf", b"It is so.")
    sources = [{"file": "paper.pdf", "first": first, "last": first, "page": "", "said": "It is so.", "lost": False}
               for first in (2, 0)]
    for source, want in zip(sources, ("[Page 1]\nIt is so.", None)):
        held, _ = plan.apply(document, [{"op": "add_block", "in": names[0], "sentences": [wd._sentence(supports=[source])]}])
        assert desk.reader(store, project, held)("paper.pdf") == want, source
    assert paper.id and desk.reader(store, project, document)("none.md") == ""


def test_wk11_what_moves_while_it_is_written(store):
    """A look at the files, an undo: neither is the person's words, and no name comes back for another section."""
    document, _names = plan.apply(plan.new("Bats"), [{"op": "add_section", "title": "Counts"}, {"op": "add_block", "in": "@1", "sentences": [
        wd._sentence("It fell.", [{"file": "bats.md", "first": 1, "last": 1, "page": "", "said": "The colony fell after the works.",
                                   "lost": False}])]}])
    [counts], [block] = document["roots"], document["blocks"]
    project, name = _kept(store, document)

    def now():
        return store.get_document(name)["revision"]

    def run(section, meanwhile):
        def say(messages):
            meanwhile()
            return REPLY.replace("It fell", "It fell again")

        busy = desk.Desk(find=lambda project_id, query: _near(query), speak=lambda model, stopped: _asks(say), halted=lambda: (False,))
        busy.write(store, project, name, "m", section=section)
        busy.wait(5)
        return busy.job(name)["reports"][section]["said"]

    assert run(counts, lambda: desk.followed(store, project, name)) == "", "a look at the files said to be the person's change"
    assert "It fell again." in json.dumps(desk.view(store, project, name)["document"])
    # A section taken away, its file gone, the files looked at: what the undo brings back is looked for.
    desk.changed(store, project, name, now(), lambda held: plan.apply(held, [{"op": "remove_section", "id": counts}])[0])
    desk.followed(store, project, name)
    assert desk.stepped(store, project, name, now(), -1)
    back = desk.view(store, project, name)
    assert back["counts"]["sourced"] == 0 and back["counts"]["lost"] == 1, back["counts"]
    # A section undone while it is written, another made: it is not given the text of the first.
    desk.changed(store, project, name, now(), lambda held: plan.apply(held, [{"op": "add_section", "title": "Costs"}])[0])
    made = desk.view(store, project, name)["document"]["roots"][-1]

    def undone():
        desk.stepped(store, project, name, now(), -1)
        desk.changed(store, project, name, now(), lambda held: plan.apply(held, [{"op": "add_section", "title": "Benefits"}])[0])

    assert run(made, undone) == "gone"
    assert all(not one["blocks"] for one in desk.view(store, project, name)["document"]["sections"].values() if one["title"] == "Benefits")
    assert block


def test_wk6_a_plan_proposed(store):
    project, name = _kept(store, plan.new("Bats", "A report."))
    for said, count in (("# One\ngoal: x\n## Two", 2), ("I cannot.", 0)):
        heard = []
        worker = desk.Desk(find=lambda _project, _query: [], speak=lambda model, stopped: lambda messages: heard.append(messages) or said,
                           halted=lambda: (False,))
        worker.propose(store, project, name, "m")
        worker.wait(5)
        job = worker.job(name)
        assert (job["kind"], job["state"], len(job["operations"]), bool(job["said"])) == ("plan", "done", count, not count), job
        assert heard[0][1]["content"] == "Bats\n\nA report." and store.get_document(name)["revision"] == 1
        worker.used(name, [])
        worker.used(name, [{"op": "other"}])
        assert len(worker.job(name)["operations"]) == count
        worker.used(name, job["operations"])
        assert worker.job(name)["operations"] == [], "a plan used is proposed again"
    # The search asks its own questions of the model that writes, held loaded, and of its own again after.
    from opti_oignon.mycelium import bridge
    held = []
    worker = desk.Desk(find=lambda _project, _query: held.append(list(bridge._working)) or [], speak=lambda model, stopped: lambda messages: "# One",
                       halted=lambda: (False,))
    worker.propose(store, project, name, "m")
    worker.wait(5)
    assert held == [["m"]] and bridge._working == [], held
    # Beside what the project's files say of it; files that cannot be searched stop no plan.
    for found, shown in ((lambda _project, query: _near(query), True), (lambda _project, _query: (_ for _ in ()).throw(desk.Unsearched("no")), False)):
        heard = []
        worker = desk.Desk(find=found, speak=lambda model, stopped: lambda messages: heard.append(messages) or "# One", halted=lambda: (False,))
        worker.propose(store, project, name, "m")
        worker.wait(5)
        assert len(worker.job(name)["operations"]) == 1 and ("The colony fell" in heard[0][1]["content"]) is shown, heard
    with pytest.raises(plan.Refused, match="no section to write"):
        worker.write(store, project, name, "m")


def test_wk7_the_model(monkeypatch):
    from contextlib import contextmanager

    from opti_oignon import inference_backend, registry_clients, tool_executor

    seen, room, stop, ended = {}, [16384], [], {}

    class Engine:
        def stream(self, **asked):
            seen.update(asked, call=inference_backend._TURN_CALL.get())
            for word in ("One ", "two ", "three"):
                yield SimpleNamespace(content=word, extra=ended if word == "three" else {})
                stop.append(word)

    @contextmanager
    def admitted(model, messages, options):
        yield {**options, "num_ctx": room[0]} if room[0] else options

    monkeypatch.setattr(registry_clients, "backend_for", lambda model: Engine() if model == "m" else None)
    monkeypatch.setattr(tool_executor, "_with_context", admitted)
    sent = [{"role": "user", "content": "x" * 3000}]
    assert desk.speaker("m", lambda: False)(sent) == "One two three"
    assert seen["options"]["num_ctx"] == 16384 and seen["options"]["num_predict"] == desk.ANSWER_TOKENS, seen
    assert seen["call"].think is False and callable(seen["call"].stopped) and seen["messages"] == sent
    for end, cut in (({}, False), ({"eval_count": 12}, False), ({"done_reason": "length"}, True),
                     ({"eval_count": desk.ANSWER_TOKENS}, True)):
        ended.clear()
        ended.update(end)
        say = desk.speaker("m", lambda: False)
        assert say(sent) and say.cut is cut, end
    room[0] = 0
    assert desk.speaker("m", lambda: False)(sent)
    assert seen["options"]["num_ctx"] >= 1000 + desk.ANSWER_TOKENS, "the engine left to drop the start of the request"
    stop.clear()
    assert desk.speaker("m", lambda: bool(stop))(sent) == "One ", "read on after the stop"
    room[0] = 1500
    with pytest.raises(RuntimeError, match="1500 tokens of context"):
        desk.speaker("m", lambda: False)(sent)
    with pytest.raises(RuntimeError, match="no engine"):
        desk.speaker("gone", lambda: False)(sent)


def test_wk8_the_routes(store, monkeypatch):
    from fastapi import FastAPI, HTTPException
    from fastapi.testclient import TestClient

    from opti_oignon import emergency_stop
    from opti_oignon.api import routes_writing as rw

    said, stopped = ["# One\ngoal: x\n# Two"], []
    monkeypatch.setattr(projects, "project_store", store)
    monkeypatch.setattr(emergency_stop, "is_stopped", lambda: bool(stopped))
    monkeypatch.setattr(desk, "desk", desk.Desk(find=lambda project, query: wd.PASSAGES,
                                                speak=lambda model, stop: _asks(lambda messages: said[0]),
                                                halted=lambda: (bool(stopped),)))
    app = FastAPI()
    app.include_router(rw.router)
    project, other = store.create_project("One").id, store.create_project("Two").id

    def nobody():
        raise HTTPException(status_code=401)

    app.dependency_overrides[rw._get_current_user] = nobody
    for route in rw.router.routes:
        for method in route.methods:
            got = TestClient(app).request(method, route.path.format(project_id=project, document_id="x"), json={})
            assert got.status_code == 401, (method, route.path, "served without the user it asks")
    app.dependency_overrides[rw._get_current_user] = lambda: {"id": "u"}
    client, base = TestClient(app), f"/api/projects/{project}/documents"

    def ask(path, status=200, method="post", **body):
        got = client.request(method, base + path, **({"json": body} if method == "post" else {}))
        assert got.status_code == status, (path, got.status_code, got.text)
        return got.json()

    ask("", 422, title="", brief="x")
    ask("", 422, title="  ", brief="x")
    made = ask("", 201, title="Birds", brief=SECRET)
    one = f"/{made['id']}"
    assert (made["revision"], made["job"], made["document"]["brief"], "body" in made) == (1, None, SECRET, False), made
    assert client.get(f"/api/projects/{other}/documents{one}").status_code == 404
    assert client.get(f"/api/projects/{other}/documents").json() == []
    for path, method in (("", "get"), ("/job", "get"), ("", "delete"), ("/page", "get")):
        ask("/none" + path, 404, method)

    ask(f"{one}/plan", 202, model="m")
    desk.desk.wait(5)
    job = ask(f"{one}/job", method="get")
    assert job["revision"] == 1 and job["job"]["state"] == "done" and len(job["job"]["operations"]) == 2, job
    now = ask(f"{one}/change", revision=1, operations=job["job"]["operations"])
    assert now["revision"] == 2 and len(now["order"]) == 2 and now["job"]["operations"] == [], now
    ask(f"{one}/change", 409, revision=1, operations=job["job"]["operations"])
    ask(f"{one}/change", 422, revision=2, operations=[{"op": "eat"}])
    ask(f"{one}/change", 422, revision=2, operations=[])

    said[0] = REPLY
    first = now["order"][0]
    ask(f"{one}/write", 422, model="m", section="s9")
    ask(f"{one}/write", 202, model="m", section=first)
    desk.desk.wait(5)
    now = ask(one, method="get")
    [block] = now["document"]["sections"][first]["blocks"]
    assert now["states"][block] == ["sourced"] and now["job"]["state"] == "done", now
    now = ask(f"{one}/text", revision=now["revision"], block=block, text="It fell. Plain words.")
    assert now["states"][block] == ["sourced", "bare"], now
    now = ask(f"{one}/own", revision=now["revision"], block=block, at=1, own=True)
    assert now["states"][block] == ["sourced", "own"]
    ask(f"{one}/own", 422, revision=now["revision"], block=block, at=0, own=True)
    now = ask(f"{one}/text", revision=now["revision"], block=block, text="It fell. Mine.")
    assert now["states"][block] == ["sourced", "bare"]
    ask(f"{one}/text", 409, revision=1, block=block, text="Lost.")
    more = ask(f"{one}/text", revision=now["revision"], section=first, text="My own words. Two of them.")
    assert [more["states"][name] for name in more["document"]["sections"][first]["blocks"]] == [
        ["sourced", "bare"], ["bare", "bare"]], more
    for wrong in ({"section": first, "text": " "}, {"section": "s9", "text": "x"}, {"text": "x"}):
        ask(f"{one}/text", 422, revision=more["revision"], **wrong)
    now = ask(f"{one}/undo", revision=more["revision"])
    now = ask(f"{one}/text", revision=now["revision"], block=block, text="It fell. Mine, again.")
    back = ask(f"{one}/undo", revision=now["revision"])
    back = ask(f"{one}/own", revision=back["revision"], block=block, at=1, own=True)
    assert back["states"][block] == ["sourced", "own"] and back["undo"]
    ask(f"{one}/undo", 409, revision=1)
    assert back["redo"] is False
    undone = ask(f"{one}/undo", revision=back["revision"])
    assert undone["states"][block] == ["sourced", "bare"] and undone["redo"], undone["states"]
    back = ask(f"{one}/undo", revision=undone["revision"], redo=True)
    assert back["states"][block] == ["sourced", "own"] and not back["redo"], back["states"]
    ask(f"{one}/undo", 409, revision=back["revision"], redo=True)
    assert ask(f"{one}/sources")["found"]["absent"] == ["bats.md"]
    page = client.get(f"{base}{one}/page")
    assert page.text.startswith("# Birds") and "It fell." in page.text and "Birds.md" in page.headers["content-disposition"]
    assert ask(f"{one}/stop") == {"stopping": False}

    stopped.append(1)
    ask(f"{one}/write", 503, model="m")
    ask(f"{one}/plan", 503, model="m")
    assert ask(one, 200, "delete") == {"status": "deleted", "failed": []}
    ask(one, 404, "get")
    fresh = ask("", 201, title="New", brief="")
    ask(f"/{fresh['id']}/undo", 409, revision=1)
    assert [each["title"] for each in ask("", method="get")] == ["New"]


def test_wk9_what_the_search_gives(monkeypatch):
    from opti_oignon import project_context, quotations

    text = quotations._OPENS + "\n\n[bats.md (lines 1-2)]\nThe roost held 54 animals.\nIt fell.\n\n--- End ---"
    found = SimpleNamespace(context_text=text, passage_starts=[text.index("The roost")], said="")
    asked = []
    monkeypatch.setattr(project_context, "project_context_builder", SimpleNamespace(
        build_context=lambda project, query, budget_tokens: asked.append((project, query, budget_tokens)) or found))
    [passage] = desk.passages("p", "how many")
    assert (passage["name"], passage["first"], passage["last"]) == ("bats.md", 1, 2) and "54 animals" in passage["text"], passage
    assert asked == [("p", "how many", desk.PASSAGE_TOKENS)]
    found.context_text, found.passage_starts = "", []
    assert desk.passages("p", "how many") == []
    found.said = "the project's index is being updated"
    with pytest.raises(desk.Unsearched, match="being updated"):
        desk.passages("p", "how many")


WRITING = Path(__file__).resolve().parents[1] / "frontend/src/lib/components/writing"
WORDS = Path(__file__).resolve().parents[1] / "frontend/src/lib/writing/words.ts"

SECTION = """
import { typed } from 'WORDS';
const tick = async () => {};
const $isPhone = false; const MARK = {}, kindOf = 0, placeOf = 0, whyNot = 0; const moved = () => null;
let destroy: any; const onDestroy = (f: any) => { destroy = f; };
let section: any, leaf: any, words: any, up: any, down: any, orphan: any;
SCRIPT
held = { document: { sections: { s1: { title: 't', goal: 'g', points: [], words: 0, blocks: ['b1', 'b2'], children: [] } },
  blocks: { b1: { sentences: [{ text: 'One.' }] }, b2: { sentences: [{ text: 'Two.' }] } } }, numbers: {}, states: {} } as any;
name = 's1'; section = held.document.sections.s1;
words = (b: string) => (held.document.blocks as any)[b].sentences.map((o: any) => o.text).join(' ');
const sent: any[] = []; let refusal = '';
changeText = async (...a) => { sent.push(['text', ...a]); return refusal; };
addText = async (t) => { sent.push(['add', t]); return refusal; };
change = async (o) => { sent.push(o); return refusal; };
left = (t) => { sent.push(['left', t]); };
const out = (value: any) => console.log(JSON.stringify(value));
"""

PAGE = """
import { foundSaid, pairsOf, typed, unreadFiles, untouched, whyNot } from 'WORDS';
const $style = '', $isPhone = false, $activeProjectDetail: any = null, $selectedModel = 'm', $selectedPreset = '',
  $availableModels: any = [], $effectiveModel = '';
const BESIDE: any = {}; const seasonOf = () => ''; const loadOptions = () => {}, selectProject = () => {};
const gone_to: any[] = []; const goto = async (to: any) => { gone_to.push(String(to)); };
let leave: any; const beforeNavigate = (f: any) => { leave = f; };
const automaticModel = () => 'm', titleParts = () => ['', ''], reading = () => [], proposed = () => [], standing = 0;
const httpRefusal = (e: any) => (e?.status ? { status: e.status, detail: e.detail } : null);
const onMount = (_: any) => {}, onDestroy = (_: any) => {};
type LongDocument = any; type Operation = any; type WritingJob = any; type SectionText = any;
let sheet, detail, model, named, aside, sections: any, empty, working, offered;
const server: any = { revision: 1, title: 'T', brief: '', section: { title: 'Old', goal: 'old goal', blocks: ['b1'], children: [] }, b1: 'As it was.' };
const doc = () => structuredClone({ revision: server.revision, job: null, order: [], document: { title: server.title, brief: server.brief,
  sections: { s1: server.section }, blocks: { b1: { sentences: [{ text: server.b1 }] } } } });
const at = (r: number) => { if (r !== server.revision) throw { status: 409, detail: 'moved' }; server.revision += 1; };
const api: any = {
  readLongDocument: async () => doc(),
  changeLongDocument: async (_p: any, _i: any, r: number, ops: any[]) => { at(r);
    for (const { op, id, ...rest } of ops) Object.assign(op === 'edit_document' ? server : server.section, rest); return doc(); },
  changeParagraph: async (_p: any, _i: any, r: number, _b: any, text: string) => { at(r); server.b1 = text; return doc(); }
};
SCRIPT
const out = (value: any) => console.log(JSON.stringify(value));
"""


def _page(name, story, tmp_path):
    """What ``story`` prints, run after the script of the component ``name`` as it is written, in Node."""
    if shutil.which("node") is None:
        pytest.skip("no node here")
    body = re.search(r'<script lang="ts">\n(.*?)</script>', (WRITING / name).read_text(encoding="utf-8"), re.DOTALL).group(1)
    body = re.sub(r"^\timport .*?;\n", "", body, flags=re.MULTILINE)
    body = re.sub(r"^\t\$: .*\n", "", body, flags=re.MULTILINE)
    # What is handed to the component is set by the story: declared, not exported.
    body = re.sub(r"^\texport (let|const|async|function)", r"\t\1", body, flags=re.MULTILINE)
    head = (SECTION if name == "SectionText.svelte" else PAGE).replace("WORDS", str(WORDS)).replace("SCRIPT", body)
    path = tmp_path / "story.mts"
    path.write_text(head + story, encoding="utf-8")
    got = subprocess.run(["node", "--experimental-strip-types", "--no-warnings", str(path)], capture_output=True, text=True,
                         timeout=30, check=False)
    assert got.returncode == 0, got.stderr[-1500:]
    return [json.loads(line) for line in got.stdout.splitlines()]


def test_wk10_the_pages_own_code(tmp_path):
    section = lambda story: _page("SectionText.svelte", story, tmp_path)  # noqa: E731
    page = lambda story: _page("LongDocument.svelte", story, tmp_path)  # noqa: E731

    # Another paragraph opened: the words typed in the first are saved, or stay in their field.
    assert section("""
await edit('b1'); draft = 'An hour.'; await edit('b2'); out([sent, editing, draft]);
sent.length = 0; refusal = 'No.'; draft = 'Two hours.'; await edit('b1'); out([sent.length, editing, draft, failure]);
""") == [[[["text", "b1", "An hour.", "One."]], "b2", "Two."], [1, "b2", "Two hours.", "No."]]
    # Its paragraph replaced: the words are saved as a new one. Its section gone: they are handed back.
    assert section("""
await edit('b1'); draft = 'An hour.'; section.blocks = ['b9']; await save(); out([sent, editing]);
sent.length = 0; await edit('+'); draft = 'Mine.'; destroy(); out(sent);
sent.length = 0; draft = ''; destroy(); out(sent);
""") == [[[["add", "An hour."]], ""], [["left", "Mine."]], []]
    # Its words changed elsewhere: shown beside what is typed, replaced by the person's own Save and by nothing else.
    assert section("""
await edit('b1'); draft = 'Mine.'; refusal = 'Moved.';
changeText = async (...a) => { sent.push(a); if (refusal) (held.document.blocks as any).b1.sentences = [{ text: 'Theirs.' }]; return refusal; };
await save(); out([theirs, draft, editing]); refusal = ''; out([await flush(), sent.length]); await save(); out([sent[1], editing]);
""") == [["Theirs.", "Mine.", "b1"], [False, 1], [["b1", "Mine.", "Theirs."], ""]]
    # ... not by a click on another pencil, nor on the way out.
    assert section("""
await edit('b1'); draft = 'Mine.'; refusal = 'Moved.';
changeText = async (...a) => { sent.push(a); if (refusal) (held.document.blocks as any).b1.sentences = [{ text: 'Theirs.' }]; return refusal; };
await edit('b2'); refusal = ''; await edit('b2'); out([sent.length, editing, draft]);
""") == [[1, "b1", "Mine."]]
    # The plan's form: opened twice, it is the same one; its section gone, what was typed in it is handed back.
    assert section("""
plan(); fields.goal = 'Typed.'; fields.points = 'one\\ntwo'; plan(); out(fields.goal); destroy(); out(sent);
""") == ["Typed.", [["left", "Typed.\none\ntwo"]]]
    # The page left while a save is on its way: sent once. Then the plan's form: only what was changed, and never over
    # what another page wrote.
    assert section("""
addText = async (t) => { sent.push(['add', t]); await new Promise((y) => setTimeout(y, 20)); return refusal; };
await edit('+'); draft = 'Mine.'; void save(); out([await flush(), sent.length, dirty()]); sent.length = 0;
plan(); fields.title = 'T2'; section = { ...section, goal: 'theirs' }; out([dirty(), await flush(), sent]); sent.length = 0;
plan(); fields.goal = 'mine'; section = { ...section, goal: 'theirs again' }; out([await flush(), sent, planning, failure !== '']);
""") == [[True, 1, False], [True, True, [[{"op": "edit_section", "id": "s1", "title": "T2"}]]], [False, [], True, True]]
    # A paragraph or a plan another page changed is not written over, whether the page knows it or not; another part
    # of the document changed is no reason to refuse.
    moved, kept, over, done = page("""
await read(); server.revision = 2; server.section.goal = 'theirs';
out([await change([{ op: 'edit_section', id: 's1', title: 'Mine' }]), server.section]);
server.revision = 5; server.b1 = 'Theirs.'; show(await api.readLongDocument());
out([await changeText('b1', 'As it was, mine.', 'As it was.'), server.b1]);
server.revision = 7; server.b1 = 'Theirs again.'; out([await changeText('b1', 'Mine.', 'Theirs.'), server.b1]);
server.revision = 9; server.title = 'Theirs'; out([await changeText('b1', 'Mine.', 'Theirs again.'), server.b1]);
""")
    assert moved[0] and moved[1]["goal"] == "theirs" and moved[1]["title"] == "Old", moved
    assert kept[0] and kept[1] == "Theirs." and over[0] and over[1] == "Theirs again.", (kept, over)
    assert done == ["", "Mine."], done
    # The page is left once what is typed is saved, and not when it cannot be.
    assert page("""
let cancelled = 0, saved = false; const cancel = () => { cancelled += 1; };
parts.s1 = { dirty: () => !saved, flush: async () => saved } as any;
const leaving_to = { cancel, type: 'link', willUnload: false, to: { url: '/projects' } };
leave(leaving_to); await new Promise((y) => setTimeout(y, 5)); out([cancelled, gone_to]);
parts.s1 = { dirty: () => !saved, flush: async () => (saved = true) } as any;
leave(leaving_to); await new Promise((y) => setTimeout(y, 5)); out([cancelled, gone_to]);
leave(leaving_to); out(cancelled);
""") == [[1, []], [2, ["/projects"]], 2]
    # Words handed back hold the page too, until they are copied or forgotten; the form of the document is not reset.
    assert page("""
await read(); leftWords = ['An hour of work.']; let cancelled = 0;
leave({ cancel: () => { cancelled += 1; }, type: 'leave', willUnload: true, to: null });
leave({ cancel: () => { cancelled += 1; }, type: 'link', willUnload: false, to: { url: '/x' } });
await new Promise((y) => setTimeout(y, 5)); out([cancelled, gone_to, refused !== '']); leftWords = [];
await choose({ detail: 'about' } as any); fields.brief = 'Typed.'; await choose({ detail: 'about' } as any); out(fields.brief);
""") == [[2, [], True], "Typed."]
    # What the files do not answer is said, and which files were not read.
    said = page("""
out([{ said: 'no_answer', silent: ['June'], absent: ['whales', 'winter'], again: ['May'], blank: ['July'] }, { said: '', silent: ['June', 'July'] }, { said: '', silent: [] }, undefined].map((one: any) => whyNot(one)));
out([unreadFiles(0), unreadFiles(1), unreadFiles(3)]);
""")
    assert said[0][0].startswith("Not written. Nothing in the project's files was found to answer: June. ") and said[0][0].endswith("Found in no file: whales, winter. Already answered in another paragraph: May. No complete sentence could be read in what was found for: July.") and said[0][1].endswith("June; July.") and said[0][2:] == ["", ""], said
    assert said[1][0] == "" and said[1][1].startswith("1 file of") and said[1][2].startswith("3 files of"), said
    said = page("""
const found = { checked: 3, gone: 0, moved: 0, lost: 0, found: 0, unread: [], absent: [], sections: [], above: [] };
out([found, { ...found, gone: 2 }, { ...found, gone: 2, lost: 1, absent: ['a.md'] }, { ...found, checked: 0, unread: ['b.pdf'] }].map(foundSaid));
""")[0]
    assert "all still in the files" in said[0] and "2 no longer" in said[1] and "1 of them since" in said[2], said
    assert "a.md" in said[2] and said[3] == "No source could be checked. Not read: b.pdf.", said
