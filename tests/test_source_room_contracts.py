"""Contracts of the room the sources of a turn have in the onion's window.

  * SR1 -- the kinds a turn brings share, in their proportion, what the configuration holds for the kinds it does not;
    never more than the tail in all, and nothing is lent twice: neither to the documents that borrowed it nor to the
    memory;
  * SR2 -- a project's passages alone are laid past their own share, and the line that says how to cite them with them;
  * SR9 -- a model held to 8192 tokens has its project's passages too, which were left out whole;
  * SR3 -- the room a caller is told before it fetches is the one the window then gives.

Five contracts of other suites held each kind to its own share whatever the turn brought. Theirs are given way to here,
whole but for that: SR4 supersedes MR1, SR5 MR5, SR6 IR5, SR7 JW27 and SR8 PJR2.
"""
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _onion_journal as oj  # noqa: E402
import _onion_window_world as onion  # noqa: E402
import test_executor_onion_window_contracts as window  # noqa: E402
import test_project_facts_journal_contracts as facts  # noqa: E402

from opti_oignon.memory import composer, librarian  # noqa: E402

BUDGET_S = {
    "test_sr1_what_is_not_there_holds_no_room": 4.0,
    "test_sr2_a_projects_passages_alone_have_the_room_and_their_line": 4.0,
    "test_sr3_the_room_told_is_the_room_given": 4.0,
    "test_sr9_a_small_window_has_its_passages_too": 4.0,
    "test_sr4_the_memory_takes_the_shares_of_a_turn_that_brings_nothing": 4.0,
    "test_sr5_the_composer_lends_the_memory_what_the_cap_says": 4.0,
    "test_sr6_the_idle_room_is_the_memorys_alone": 4.0,
    "test_sr7_the_retrieval_is_asked_for_in_the_builders_units_and_lands_whole_or_is_said_left_out": 4.0,
    "test_sr8_a_retrieval_the_window_lets_go_is_kept_left_out": 4.0,
}
SHARES = {"memory": 0.35, "rag": 0.25, "web": 0.1, "tool": 0.1, "document": 0.2}


def test_sr1_what_is_not_there_holds_no_room():
    given = composer.source_shares
    assert given(SHARES, ()) == SHARES and given(SHARES, {"document"}) == SHARES
    for brought in ({"rag"}, {"web"}, {"tool"}, {"rag", "web"}, {"rag", "web", "tool"}, {"web", "document"}):
        held = given(SHARES, brought)
        assert sum(held[kind] for kind in brought) + (0 if "document" in brought else 0) == pytest.approx(
            0.65), brought
        assert held["memory"] == 0.35 and held["document"] == 0.2
    both = given(SHARES, {"rag", "web"})
    assert both["rag"] / both["web"] == pytest.approx(2.5), "in the proportion the configuration set"
    assert given(SHARES, {"web", "document"}, borrowed={"rag", "tool"}) == SHARES, "the documents took it already"
    assert given({**SHARES, "web": 0}, {"web"})["web"] == 0, "a kind the configuration keeps out stays out"
    budget = composer.load_budgets().at(16384)
    alone, lent = composer.memory_cap(budget, SHARES, (), 0), composer.memory_cap(budget, SHARES, {"web"}, 0)
    assert alone[0] == lent[0] and alone[1] - lent[1] == int(0.45 * budget.tail)


def test_sr2_a_projects_passages_alone_have_the_room_and_their_line(monkeypatch):
    text = "--- Project Context ---\n\n[notes.md (lines 1-40)]\n" + " ".join(f"word{i}" for i in range(600))
    world, close = onion.open_real(projects=True, project_text=text)
    try:
        hub = world.executor_module
        monkeypatch.setattr(hub, "_project_citation", lambda laid: "CITE THE WHOLE SENTENCE" if laid else "")
        record = onion.run_turns(world, [("c1", "What do my notes say?", {})])[0]
        assert record["returned"]
        last = onion.sent(world)[-1]["messages"][-1]["content"]
        assert "word0 " in last and "word599" in last, "the passages are laid whole"
        assert world.executor_module.Executor()._estimate_tokens(text, onion.MODEL) > 768, "more than their own share"
        assert last.index("</untrusted_data>", last.index("word599")) < last.index("CITE THE WHOLE SENTENCE") < last.index("What do my notes say?")
    finally:
        close()


def test_sr3_the_room_told_is_the_room_given():
    assert librarian.tail_room()["rag"] == 768 and librarian.tail_room(brought={"rag"})["rag"] == int(0.65 * 3072)
    told = librarian.tail_room(brought={"rag", "web"})
    given = composer.source_shares(composer.load_journal().shares(), {"rag", "web"})
    assert told == {kind: int(share * 3072) for kind, share in given.items()} and told["rag"] + told["web"] <= 0.66 * 3072


def test_sr9_a_small_window_has_its_passages_too():
    asked = []
    world, close = onion.open_real(gov={}, projects=True, limits=(8192, 4096))
    try:
        window._filling(world, asked)
        (record,) = onion.run_turns(world, (("conv-1", onion.FIRST, {}),))
    finally:
        close()
    assert asked and asked[0] > 200 and not [line for line in record["statuses"] if "left out" in line]
    assert window._in_file_envelope(onion.sent(world)[0]["messages"], window._RAG)


def test_sr4_the_memory_takes_the_shares_of_a_turn_that_brings_nothing():
    """SR4: own share; whole with the shares of a turn that brings none and the region's spare room; none with no share."""
    loaded, restore = oj.open_window()
    composer = loaded[oj.COMPOSER]
    try:
        budget = composer.load_budgets().at(4096)
        shares = composer.load_journal().shares()
        assert (budget.tail, budget.peels) == (192, 256), ("control: the shipped table at 4096", budget)
        spare = budget.peels - 100
        assert composer.memory_cap(budget, shares, set(), 100) == (67, int(0.8 * 192) + spare), (
            "its own share; the retrieval's, the web's and the tool's shares, and the room the region leaves")
        assert composer.memory_cap(budget, shares, {"rag"}, 100) == (67, int(0.35 * 192) + spare), (
            "what the others leave is the kind's the turn brings")
        assert composer.memory_cap(budget, shares, {"rag", "web", "tool"}, budget.peels) == (67, 67), (
            "every kind brought and the region full: its own share alone")
        assert composer.memory_cap(budget, shares, set(), budget.peels + 50) == (67, int(0.8 * 192)), (
            "a region past the peels' cap leaves no room, never a negative one")
        assert composer.memory_cap(budget, dict(shares, memory=0.0), set(), 0) == (0, 0), "no share keeps it out"
        assert composer.memory_cap(replace(budget, tail=0), shares, set(), 0) == (0, 0), "no tail keeps it out"
        region = (("p1", "Alice reviewed the gateway.", "peel:1", None), ("p2", "Bob reviewed the queue.", "peel:2", None))
        assert composer.memory_room(budget, shares, set(), region, oj.count) == composer.memory_cap(
            budget, shares, set(), oj.count("Alice reviewed the gateway.") + oj.count("Bob reviewed the queue.")), (
            "the region counted as the journal lays it")
        long = " ".join(["Alice reviewed the gateway."] * 12)
        crowded = tuple((f"p{n}", long, f"peel:{n}", None) for n in range(3))
        each = oj.count(long)
        assert 2 * each <= budget.peels < 3 * each and composer.region_cut(crowded, budget, oj.count) == 1, (
            "control: the oldest peel falls out of the peels' cap", each)
        assert composer.memory_room(budget, shares, set(), crowded, oj.count) == composer.memory_cap(
            budget, shares, set(), 2 * each), "the region counted as laid, its oldest peel cut out"
    finally:
        restore()


def test_sr5_the_composer_lends_the_memory_what_the_cap_says():
    """SR5: no region room: fourteen items laid on the lent shares, its own holding four; a brought kind takes them."""
    loaded, restore = oj.open_window()
    lib, composer = loaded[oj.LIBRARIAN], loaded[oj.COMPOSER]
    try:
        wrap = loaded[oj.WRAPPER].wrap
        held = oj.plan(lib, None, "Where did Alice move the builds?", wrap=wrap)._held
        # The parts laid whole fill their caps (``_onion_journal.snug``): the shares bind as written.
        budget = replace(oj.snug(loaded, "Where did Alice move the builds?").at(8192), peels=0)
        shares = held.shares
        items = tuple(("memory", f"m{n}", f"Alice moved build {n} to Lisbon on 2026-03-{n:02d}, said the user.",
                       ("peels", f"anchor:{n:012d}:t{n:04d}"), (("typed",), ())) for n in range(1, 15))

        def laid(tail, **extra):
            journal = composer.compose_journal(system=oj.SYSTEM, pinned=held.pinned, region=(), digest="",
                                               flesh=(), tail=tail, turn=held.turn, budget=budget, count=oj.count,
                                               overhead=held.overhead, wrap=wrap, shares=shares, **extra)
            return sum(1 for item in items if item[2] in journal.messages[-1].content), dict(journal.cut), journal

        own = int(shares["memory"] * budget.tail)
        envelope = oj.count(wrap(".", source="memory", frames=True)) - oj.count(".")
        each = oj.count(items[0][2] + " [data layer=peels provenance=anchor:x:t0001] [/data]")
        assert (own - envelope) // each <= 4, ("control: the memory's own share holds four items at most", own)
        count, cut, journal = laid(items)
        assert count == 14 and cut["memory"] == 0, ("fourteen laid on the shares the turn leaves", count, cut)
        assert journal.lent > 0, ("what it borrowed past its own share is said", journal.lent)
        alone, _cut, held_back = laid(items, lend=0)
        assert alone <= 4 and held_back.lent == 0, ("lend 0: its own share alone", alone, held_back.lent)
        rag = (("rag", "rag:0", "Section A: the build farm runs in Lisbon.", None, (("file",), ("file:a",))),)
        brought, cut, _journal = laid(items + rag)
        assert 0 < brought <= 4 and cut["memory"] == 14 - brought, ("the shares are the retrieval's to take", brought, cut)

        def flip(text):
            """A count an item can lower: raised a fifth by a code word, unless a query line comes with it."""
            base = oj.count(text)
            return base + base // 5 if "package " in text and "SELECT " not in text else base

        code = (("memory", "c1", "The build moved in package main to Lisbon.", ("peels", "anchor:c1"), (("typed",), ())),
                ("memory", "c2", "SELECT id FROM builds WHERE city = 'Lisbon';", ("peels", "anchor:c2"),
                 (("typed",), ())))
        trials = []
        composer.fit_kind("memory", code, 10 ** 6, wrap, flip, trials=trials)
        assert trials[0] > trials[1], ("control: the count falls as the query line is added", trials)
        flipped = dict(shares, memory=(trials[1] - 5) / budget.tail)
        own = int(flipped["memory"] * budget.tail)
        wants = composer.memory_wants(code, own, wrap, flip)
        assert wants == trials[0] - own, ("the heaviest try, not the last", wants, trials, own)

        def code_laid(lend):
            return composer.compose_journal(system=oj.SYSTEM, pinned=held.pinned, region=(), digest="", flesh=(),
                                            tail=code, turn=held.turn, budget=budget, count=flip,
                                            overhead=held.overhead, wrap=wrap, shares=flipped, lend=lend).messages

        assert code_laid(wants) == code_laid(None) != code_laid(wants - 1), "from what it wants on, all; below, not"
    finally:
        restore()


def test_sr6_the_idle_room_is_the_memorys_alone():
    """SR6: a retrieval the turn brings laid to the sources' shares; the memory laid to its whole cap, the room among it,
    no further."""
    loaded, restore = oj.open_window()
    lib, composer = loaded[oj.LIBRARIAN], loaded[oj.COMPOSER]
    try:
        wrap = loaded[oj.WRAPPER].wrap
        held = oj.plan(lib, None, "Where did Alice move the builds?", wrap=wrap)._held
        budget = replace(composer.load_budgets().at(8192), peels=0)
        items = tuple(("memory", f"m{n}", f"Alice moved build {n} to Lisbon on 2026-03-{n:02d}, said the user.",
                       ("peels", f"anchor:{n:012d}:t{n:04d}"), (("typed",), ())) for n in range(1, 121))
        rag = tuple(("rag", f"rag:{n}", f"Section {n}: the build farm {n} runs in Lisbon.", None,
                     (("file",), (f"file:{n}",))) for n in range(60))
        journal = composer.compose_journal(system=oj.SYSTEM, pinned=held.pinned, region=(), digest="", flesh=(),
                                           tail=items + rag, turn=held.turn, budget=budget, count=oj.count,
                                           overhead=held.overhead, wrap=wrap, shares=held.shares)
        content = journal.messages[-1].content
        share = int(composer.source_shares(held.shares, {"rag"})["rag"] * budget.tail)
        fits = composer.fit_kind("rag", rag, share, wrap, oj.count)[0]
        assert 0 < len(fits) < len(rag), ("control: the retrieval's share holds some of it", len(fits))
        assert [n for n, item in enumerate(rag) if item[2] in content] == fits, "the retrieval laid to what the sources share"
        idle = composer.idle_room(budget, oj.SYSTEM, held.pinned, held.turn, oj.count, wrap)
        _own, whole = composer.memory_cap(budget, held.shares, {"rag"}, 0, idle)
        _own, lent = composer.memory_cap(budget, held.shares, {"rag"}, 0)
        capped = composer.fit_kind("memory", items, whole, wrap, oj.count)[0]
        assert len(composer.fit_kind("memory", items, lent, wrap, oj.count)[0]) < len(capped) < len(items), (
            "control: the whole cap binds, past what the shares lend", len(capped))
        assert [n for n, item in enumerate(items) if item[2] in content] == capped, (
            "the memory laid to its whole cap, the room among it, no further")
    finally:
        restore()


def test_sr7_the_retrieval_is_asked_for_in_the_builders_units_and_lands_whole_or_is_said_left_out():
    # Prose: the room the builder is handed is one its fill fits once wrapped.
    world, close = onion.open_real(gov={}, projects=True)
    try:
        asked = []
        window._filling(world, asked)
        share = world.librarian.tail_room(32768, brought={"rag"})["rag"]
        (record,) = onion.run_turns(world, (("conv-1", onion.FIRST, {}),))
        filled = world.wrapper.wrap("y" * 4 * (asked or [0])[0], source=world.wrapper.SOURCE_FILE)
        counted = world.executor._estimate_tokens(filled, onion.MODEL)
    finally:
        close()
    assert len(asked) == 1 and type(asked[0]) is int and asked[0] > 0, asked
    assert counted <= share, ("what the builder fills at four characters a token fits its share once wrapped",
                              asked, counted, share)
    assert window._in_file_envelope(onion.sent(world)[0]["messages"], window._RAG), "the retrieval lands whole, in its file envelope"
    assert [line for line in record["statuses"] if "left out" in line] == [], record["statuses"]
    assert world.rows[-1]["win_cut"].get("rag") == 0, world.rows[-1]["win_cut"]

    # Code, counted as the application counts it: what the builder returned is fitted to the share.
    world, close = onion.open_real(gov={}, projects=True, estimate=window._calibrated())
    try:
        asked = []
        world.projects.build_context = window._code_builder(asked)
        (record,) = onion.run_turns(world, (("conv-1", onion.FIRST, {"model": "qwen3:8b"}),))
    finally:
        close()
    assert len(asked) == 1 and asked[0] > 0, asked
    assert window._in_file_envelope(onion.sent(world)[0]["messages"], window._RAG), (
        "a retrieval of code lands in its file envelope", world.rows[-1]["win_cut"])
    assert world.rows[-1]["win_cut"].get("rag") == 0, world.rows[-1]["win_cut"]

    # A share that holds no chunk: neither the trigger nor the builder is asked, and the turn says so.
    world, close = onion.open_real(gov={}, projects=True, limits=(4096, 2048))
    try:
        asked = []
        window._filling(world, asked)
        (record,) = onion.run_turns(world, (("conv-1", onion.FIRST, {}),))
    finally:
        close()
    kinds = onion.kinds(record)
    assert asked == [] and "project.detect" not in kinds, (asked, kinds)
    assert "project.lookup" in kinds, "control: the conversation's project was looked up"
    assert [line for line in record["statuses"] if "left out" in line] == [
        "[!] Project context left out: its share of the window holds no chunk"], record["statuses"]

    # A retrieval the window let go is said so, and counted in the roonion.
    for cut, said in (((("rag", 1), ("web", 0)), ["[!] Project context left out: over its share of the window"]),
                      ((), [])):
        world, close = onion.open_world(gov={}, projects=True, journal={"cut": cut})
        try:
            (record,) = onion.run_turns(world, (("conv-1", onion.FIRST, {}),))
        finally:
            close()
        assert [line for line in record["statuses"] if "left out" in line] == said, record["statuses"]
        assert world.rows[-1]["win_cut"] == dict(cut), world.rows[-1]["win_cut"]


def test_sr8_a_retrieval_the_window_lets_go_is_kept_left_out():
    kept = {}
    for name, cut in (("cut", (("rag", 1), ("web", 0))), ("whole", ()), ("memory", (("memory", 2), ("rag", 0)))):
        world, close = onion.open_world(gov={}, projects=True, journal={"cut": cut})
        try:
            world.executor_module._project_facts = facts.PF
            facts._builder(world)
            (record,) = onion.run_turns(world, (("conv-1", onion.FIRST, {}),))
        finally:
            close()
        kept[name] = record
    cut, whole = kept["cut"], kept["whole"]
    assert "[!] Project context left out: over its share of the window" in cut["statuses"], cut["statuses"]
    want = facts.PF.facts("left_out", 0, facts._SAID)
    assert cut["results"].get("project_context") == want, cut["results"]
    assert facts._saved_answers(cut) == [facts.golden.shape({"m": {"project_context": want}})["m"]], facts._saved_answers(cut)
    assert whole["results"].get("project_context") == facts.PF.facts("mycelium", 2, facts._SAID), whole["results"]
    other = kept["memory"]
    assert other["results"].get("project_context") == facts.PF.facts("mycelium", 2, facts._SAID), (
        "a window that cuts another kind keeps the project's facts", other["results"])
    world, close = onion.open_real(gov={}, projects=True, limits=(4096, 2048))
    try:
        world.executor_module._project_facts = facts.PF
        facts._builder(world)
        (floor,) = onion.run_turns(world, (("conv-1", onion.FIRST, {}),))
    finally:
        close()
    assert "[!] Project context left out: its share of the window holds no chunk" in floor["statuses"], (
        "control: the share holds no chunk", floor["statuses"])
    assert floor["results"].get("project_context") == facts.PF.facts("left_out", 0), floor["results"]
