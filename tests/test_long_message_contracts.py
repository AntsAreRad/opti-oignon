"""Contracts of a message longer than its cap in the onion's window: what the user writes comes first.

  * LG1 -- a message over its cap is sent whole, at the same context while half the Flesh's room can hold the rest;
  * LG2 -- where the conversation may not grow, it takes what was said before, not the system prompt, the Core or the answer's floor;
  * LG3 -- a longer one climbs to the rung that holds it, and only one no rung holds is refused, by its name;
  * LG4 -- a message within its cap changes no table;
  * LG5 -- the turn after a long message is composed again, at the rung it needs;
  * LG9 -- a message too long to stay whole is laid at the next turn by its two ends and the parts the new question
    finds, with its answer, in every window; one that can stay is laid whole;
  * LG10 -- a long message is taken in a conversation that holds something as in an empty one.

Four contracts of ``tests/test_pasted_excerpts_contracts.py`` held that words typed over their cap are refused, or climb
a rung at once. Theirs are given way to here, whole but for that: LG3 supersedes PX6, LG6 PX18, LG7 PX22 and LG8 PX23.
"""
import dataclasses
import hashlib
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _onion_journal as oj  # noqa: E402
import test_growing_window_contracts as growing  # noqa: E402
import test_onion_journal_epoch_contracts as je  # noqa: E402
import test_pasted_excerpts_contracts as px  # noqa: E402

BUDGET_S = {
    "test_lg1_a_long_message_is_sent_whole_at_the_same_context": 6.0,
    "test_lg2_what_was_said_before_gives_the_room": 6.0,
    "test_lg3_a_longer_one_climbs_and_past_every_rung_is_refused": 6.0,
    "test_lg4_a_message_within_its_cap_changes_no_table": 4.0,
    "test_lg5_the_turn_after_is_composed_as_before": 6.0,
    "test_lg6_the_rung_the_turn_takes_without_the_document": 6.0,
    "test_lg7_a_plan_and_a_composition_refuse_by_value_and_never_raise": 8.0,
    "test_lg9_a_long_message_is_still_there_at_the_next_turn": 12.0,
    "test_lg10_it_is_taken_whatever_was_said_before": 12.0,
    "test_lg8_each_event_begins_one_epoch_with_its_motive_and_an_append_begins_none": 10.0,
}


@pytest.fixture
def onion():
    loaded, restore = oj.open_window()
    try:
        yield loaded
    finally:
        restore()


def _words(tokens, first=0):
    """A message of about ``tokens`` tokens, no word of it twice: a cut anywhere would show."""
    words, n = [], first
    while oj.count(" ".join(words)) < tokens:
        words += [f"w{i}" for i in range(n, n + 20)]
        n += 20
    return " ".join(words)


def _last(win):
    return win.messages[-1][1]


def test_lg1_a_long_message_is_sent_whole_at_the_same_context(onion):
    table = onion[oj.COMPOSER].load_budgets().at(16384)
    for tokens in (table.turn + 60, 1200, 2900):
        ask = _words(tokens)
        assert oj.count(ask) > table.turn, "control: over its cap"
        win = oj.window(onion, None, ask)
        assert win.refusal is None and win.rung == 16384, (tokens, win.refusal, win.rung)
        assert ask in _last(win), "every word of it, once"


def test_lg2_what_was_said_before_gives_the_room(monkeypatch):
    with growing.at_home(monkeypatch):
        onion, restore = oj.open_window()
    try:
        _what_was_said_gives(onion)
    finally:
        restore()


def _what_was_said_gives(onion):
    lib, composer = onion[oj.LIBRARIAN], onion[oj.COMPOSER]
    cfg, said = oj.config(lib), oj.conversation(260)
    short = oj.window(onion, "c1", "And now?", messages=said, config=cfg)
    long = oj.window(onion, "c2", _words(2600), messages=said, config=cfg)
    assert short.refusal is None and long.refusal is None, (short.refusal, long.refusal)
    assert short.rung == long.rung == 16384
    before, after = dict(short.layers), dict(long.layers)
    table, journal = composer.load_budgets().at(16384), composer.load_journal()
    assert before["flesh"] > table.flesh - 2200, "control: the conversation fills its room"
    assert after["flesh"] < before["flesh"] and after["flesh"] <= table.flesh - (2600 - table.turn)
    assert after["system"] == before["system"], "the system prompt gives nothing"
    assert composer.accounted(long.tokens, journal.margin) + journal.answer_floor <= 16384, "nor does the answer"


def test_lg3_a_longer_one_climbs_and_past_every_rung_is_refused(onion):
    climbed = oj.window(onion, None, _words(6000))
    assert climbed.refusal is None and climbed.rung == 32768, (climbed.refusal, climbed.rung)
    wide = oj.window(onion, None, _words(15000))
    assert wide.refusal is None and wide.rung == 32768, ("the last rung lends all it has", wide.refusal)
    small = oj.window(onion, None, _words(3000), model_window=8192)
    assert small.refusal is None and small.rung == 8192, ("so does the last a small model holds", small.refusal)
    for tokens, held in ((40000, None), (7000, 8192)):
        ask = _words(tokens)
        win = oj.window(onion, None, ask, model_window=held)
        assert win.refusal is not None and win.refusal.motive == "turn", (tokens, win.refusal)
        assert win.refusal.figures[0] == oj.count(ask), "the count it is refused for"


def test_lg4_a_message_within_its_cap_changes_no_table(onion):
    composer = onion[oj.COMPOSER]
    budgets, journal = composer.load_budgets(), composer.load_journal()
    for words in (0, 1, 256):
        assert composer.turn_tables(budgets, words, None, journal.margin, journal.answer_floor) == (budgets, budgets)
    for words in (300, 2000, 9000, 16000):
        for tables in composer.turn_tables(budgets, words, None, journal.margin, journal.answer_floor):
            for rung, table in tables.tables:
                assert table.validate() == [], (words, rung, table.validate())
                shipped = budgets.at(rung)
                assert (table.system, table.core, table.receipts) == (shipped.system, shipped.core, shipped.receipts)


def test_lg5_the_turn_after_is_composed_as_before(onion):
    lib = onion[oj.LIBRARIAN]
    cfg, said = oj.config(lib), oj.conversation(6)
    ask = _words(6000)
    first = oj.window(onion, "c1", ask, messages=said, config=cfg)
    assert first.refusal is None and first.rung == 32768
    after = oj.window(onion, "c1", "And in short?", messages=said + [oj.typed(ask), oj.answer("It is a list.")],
                      config=cfg)
    assert after.refusal is None, after.refusal
    assert "It is a list." in "\n".join(str(m[1]) for m in after.messages), "the last answer is there"


def test_lg6_the_rung_the_turn_takes_without_the_document(monkeypatch):
    with growing.at_home(monkeypatch):
        onion, restore = oj.open_window()
    try:
        _rung_without_the_document(onion)
    finally:
        restore()


def _rung_without_the_document(onion):
    composer = onion[oj.COMPOSER]
    shares = composer.load_journal().shares()
    above = int(shares["document"] * composer.load_budgets().at(32768).tail)
    room, own = px._room(onion)
    held = px._sized(onion, above)
    assert own < px._cost(onion, held) <= above, "control: a rung up holds it in its share, the turn's rung does not"
    win = oj.window(onion, None, oj.pasted("Read this. ", held))
    assert win.refusal is None and win.rung == 16384 and px._files(win) == [held], (win.refusal, win.rung)
    doc = px._report()
    assert px._cost(onion, doc) > room
    reduced = oj.window(onion, None, oj.pasted(f"Where is the {px._mark(57)} valve? ", doc))
    assert reduced.refusal is None and reduced.rung == 16384, (reduced.refusal, reduced.rung)
    assert px._files(reduced)[0].startswith("Excerpts of the pasted document")
    words = " ".join(["word"] * 2000)
    climbed = oj.window(onion, None, oj.pasted(words, px._report(140)))
    assert climbed.refusal is None and climbed.rung == 32768, "the words raise the rung, the paste never does"
    assert px._files(climbed) == [px._report(140)], "at the words' rung, a room that holds the paste lays it whole"


def test_lg7_a_plan_and_a_composition_refuse_by_value_and_never_raise(monkeypatch):
    with growing.at_home(monkeypatch):
        loaded, restore = oj.open_window()
    try:
        lib = loaded[oj.LIBRARIAN]
        composer = loaded[oj.COMPOSER]
        wrap = loaded[oj.WRAPPER].wrap
        cfg = oj.config(lib)
        journal = composer.load_journal()
        ask = f"What did Alice review? {px._SENTINEL}"
        msgs = oj.conversation(4)
        expected = []

        def _refused(win, motive, figures=None, remedy=""):
            px._refused_as(win, motive, figures, remedy)
            expected.append(motive)

        _refused(lib.compose_window(lib.plan_window("c0", model="m", count=None, system=oj.SYSTEM,
                                                    turn=oj.typed(ask), wrap=wrap)), "count")
        _refused(oj.window(loaded, "c0", ask, model_window=1000, config=cfg), "model", (1000,))
        _refused(oj.window(loaded, None, oj.with_document(ask, " ".join(["word"] * 800)), wrap=None), "wrap")
        # The system prompt raises the rung, and so does a turn the Flesh of a rung cannot lend half of itself to;
        # past every rung, refused.
        long_ask = " ".join([ask] * 2400)
        _refused(oj.window(loaded, None, long_ask), "turn", (oj.count(long_ask), 1024))
        words = oj.window(loaded, None, " ".join(["word"] * 2000))
        assert words.refusal is None and words.rung == 32768, ("the turn's words raise the rung", words.refusal, words.rung)
        system = oj.window(loaded, None, "Hello.", system=(" ".join(["rule"] * 520),))
        assert system.refusal is None and system.rung == 32768, ("the system prompt raises the rung", system.refusal)
        # 279b: a document over every rung is reduced to excerpts at the turn's rung, never refused.
        reduced = oj.window(loaded, None, oj.with_document(ask, " ".join(["word"] * 1000)))
        assert reduced.refusal is None and reduced.rung == 16384, (reduced.refusal, reduced.rung)
        assert px.FILE.findall(reduced.messages[-1][1])[0].startswith("Excerpts of the attached document: ")
        # A document at exactly its share is laid; one character over, at the same rung (279b: it borrows the
        # shares of the kinds the turn does not bring), whole.
        apart = replace(journal, tail_shares=(("memory", 0.35), ("rag", 0.25), ("web", 0.05), ("document", 0.35)))
        envelope = len(wrap("x", source="file")) - 1
        share = int(0.35 * composer.load_budgets().at(16384).tail)
        for extra, rung in ((0, 16384), (1, 16384)):
            document = "d" * (share - envelope + extra)
            sized = oj.window(loaded, None, oj.with_document("Read this.", document), journal=apart, counter=len)
            assert sized.refusal is None and sized.rung == rung, (extra, sized.refusal, sized.rung)
            assert px.FILE.findall(sized.messages[-1][1]) == [document], extra
        for tail in (({"kind": "video", "items": [(ask, None)]},), ({"kind": "rag", "items": [ask]},),
                     (oj.rag(ask, label=(["file"], [7])),), ({"kind": "rag", "items": [], "suffix": ask},),
                     (oj.web(ask, suffix="Sources: [1]"), oj.web(ask, suffix="Sources: [2]")),
                     ({"kind": "rag", "items": [], "depth": 2},), ({"kind": "web", "items": [], "suffix": 5},),
                     ({"kind": "rag", "items": [(ask, None, "extra")]},), 5):
            _refused(oj.window(loaded, None, ask, tail=tail), "tail")
        empty = oj.window(loaded, None, {"role": "user", "content": "", "origin": "document"}, wrap=None)
        assert empty.refusal is None, ("an empty document asks no envelope", empty.refusal)
        given = oj.window(loaded, None, "Which services stay?",
                          tail=(oj.rag("Section A: it stays.", label=(["file"], ["file:abc"])),))
        assert (given.refusal is None and "file" in given.messages[-1][2][0]
                and "file:abc" in given.messages[-1][2][1]), (
            "a label given with a source is the one it is laid with", given.messages[-1][2])
        state = lib.state_for("c1", cfg)
        state.mirror(msgs)
        lib.pin("c1", " ".join(["alpha"] * 319), actor="user", config=cfg)
        core = oj.window(loaded, "c1", ask, messages=msgs, config=cfg, counter=px._heavy)
        _refused(core, "core", remedy="supersede")
        assert core.refusal.figures[0] > core.refusal.figures[1] == 1024, core.refusal
        # A Core at its cap, its header counted, is laid; one character over, refused at the plan.
        for cid, extra in (("c9a", ""), ("c9b", "x")):
            lib.state_for(cid, cfg)
            lib.pin(cid, "a" * (1024 - 43) + extra, actor="user", config=cfg)
        at_cap = oj.window(loaded, "c9a", "Hello.", config=cfg, counter=len)
        assert at_cap.refusal is None and dict(at_cap.layers)["core"] == 1024, (at_cap.refusal, at_cap.layers)
        over = oj.plan(lib, "c9b", "Hello.", wrap=wrap, config=cfg, counter=len)
        assert over.refusal == lib.Refusal("core", (1025, 1024), "supersede"), over.refusal
        expected.append("core")
        plan = oj.plan(lib, "c3", ask, wrap=wrap, messages=msgs, config=cfg)
        _refused(lib.compose_window(plan, num_ctx="16384"), "rung")
        wide = composer.Budget(window=4096, reserve=0, system=256, core=256, receipts=64, peels=64, flesh=128, tail=256,
                               turn=3000)
        budgets = composer.Budgets(reserve=0, home=4096, tables=((4096, wide),))
        # About 2,770 tokens: within the turn's cap of 3,000, past the 2,671 the floor leaves.
        full = oj.window(loaded, "c4", ask + " " + " ".join(["alpha"] * 1280), config=cfg, budgets=budgets,
                         model_window=4096)
        _refused(full, "count")
        assert full.refusal.figures[0] > full.refusal.figures[1] == 2671, full.refusal
        # A source the counter refuses, read at the composition alone: the count's, with no figures.
        _refused(oj.window(loaded, None, ask, counter=lambda text: -1 if "poison" in text else oj.count(text),
                           tail=(oj.rag("A poison source."),)), "count", ())
        _refused(oj.window(loaded, None, ask, journal=replace(journal, message_overhead=2 ** 32)), "config")
        real_journal, real_state, real_read, real_save = (composer.load_journal, lib.state_for, lib._read,
                                                          lib._save_state)
        composer.load_journal = lambda path=None: (_ for _ in ()).throw(OSError(px._SENTINEL))
        try:
            _refused(oj.window(loaded, "c5", ask, config=cfg), "config")
        finally:
            composer.load_journal = real_journal
        lib.state_for = lambda *args, **kwargs: (_ for _ in ()).throw(OSError(px._SENTINEL))
        try:
            _refused(oj.window(loaded, "c6", ask, config=cfg), "store")
        finally:
            lib.state_for = real_state
        lib._read = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError(px._SENTINEL))
        try:
            _refused(oj.window(loaded, "c7", ask, config=cfg), "raised")
        finally:
            lib._read = real_read
        lib._save_state = lambda *args, **kwargs: (_ for _ in ()).throw(OSError(px._SENTINEL))
        try:
            _refused(oj.window(loaded, "c10", ask, messages=msgs, config=cfg), "store")
        finally:
            lib._save_state = real_save
        # No composer: neither a plan nor a composition raises, and a plan's refusal is counted once.
        ready = oj.plan(lib, "c11", ask, wrap=wrap, config=cfg)
        held_composer = sys.modules[oj.COMPOSER]
        sys.modules[oj.COMPOSER] = None
        try:
            _refused(oj.window(loaded, "c12", ask, config=cfg), "raised")
            _refused(lib.compose_window(ready), "raised")
        finally:
            sys.modules[oj.COMPOSER] = held_composer
        # A conversation the process forgot between the plan and the composition: laid, its record kept nowhere.
        drifted = oj.plan(lib, "c13", ask, wrap=wrap, messages=msgs, config=cfg)
        with lib._lock:
            forgotten = lib._states.pop("c13")
        try:
            assert lib.compose_window(drifted).refusal is None, "a composition does not need the state it was read from"
        finally:
            with lib._lock:
                lib._states["c13"] = forgotten
        done = oj.window(loaded, "c8", ask, messages=msgs, config=cfg)
        assert done.refusal is None, "control: a window composes"
        # A refusal of the composer as a value: its motive and its whole-number figures, nothing else.
        assert lib._refusal_of(composer.BudgetError("words", motive="turn", figures=(5, "6", 7))) == lib.Refusal(
            "turn", (5, 7))
        # The budgets refuse a context under their smallest rung, and one that is no whole number, by name.
        shipped = composer.load_budgets()
        with pytest.raises(composer.BudgetError) as caught:
            shipped.at(100)
        assert (caught.value.motive, caught.value.figures, str(caught.value)) == (
            "rung", (100, 4096), "num_ctx 100 is under the smallest rung 4096: no table holds there"), caught.value
        with pytest.raises(composer.BudgetError) as caught:
            shipped.at("16384")
        assert (caught.value.motive, str(caught.value)) == ("rung", "num_ctx '16384' is not a whole number of tokens")
        # Plans, windows, refusals and records are values.
        for value, name in ((plan, "rung"), (done, "tokens"), (core.refusal, "motive"),
                            (lib.state_for("c8", cfg).journal, "epoch")):
            with pytest.raises(dataclasses.FrozenInstanceError):
                setattr(value, name, 1)
        tally = {name[len("refused_"):]: n for name, n in lib.counters().get("journal", {}).items()
                 if name.startswith("refused_")}
        assert tally == {motive: expected.count(motive) for motive in expected}, ("each refusal counted once", tally)
        # 279b: JW8a's 26 less the document's refusal, which is a reduction now.
        assert len(expected) == 25, ("control: every refusal above was seen", len(expected))
    finally:
        restore()


def test_lg8_each_event_begins_one_epoch_with_its_motive_and_an_append_begins_none(monkeypatch):
    with growing.at_home(monkeypatch):
        loaded, restore = oj.open_window()
    try:
        lib, cfg, msgs, state, held, pid, document = je._start(loaded)
        stored = msgs[:12]
        asked = {"system": oj.SYSTEM, "model": "model-a", "withdrawn": (), "question": "What did Alice review?"}
        seen, epochs, colds = [], [0], []

        def turn(expected):
            question = asked["question"]
            win = oj.window(loaded, "c1", question, messages=list(stored), config=cfg, system=asked["system"],
                            model=asked["model"], withdrawn=asked["withdrawn"])
            assert win.refusal is None, (expected, win.refusal)
            assert win.motive == expected, (expected, win.motive)
            assert win.epoch == epochs[-1] + (expected is not None), (expected, win.epoch, epochs[-1])
            if expected is not None:
                assert win.chain == hashlib.sha256(
                    hashlib.sha256(oj.canonical(win)[: state.journal.stable_end]).digest()).hexdigest(), (
                    "an epoch begins its chain again from its own prefix", expected)
            epochs.append(win.epoch)
            seen.append(win.motive)
            colds.append((win.motive, win.cold, win.first_diff))
            stored.extend([oj.typed(question), oj.answer(f"An answer to: {question}")])
            return win

        turn("first")
        turn(None)
        asked["system"] = ("You are a terse assistant.",)
        turn("system")
        asked["system"] = ("You are a terse assistant.", oj.MANIFEST)
        turn("system")
        turn(None)
        lib.pin("c1", "Answers cite their source.", actor="user", config=cfg)
        turn("core")
        lib.accept_proposal("c1", pid, actor="user", config=cfg)
        turn("proposal")
        oj.accept(loaded, state, 2, "Alice reviewed service 5; it stays.")
        turn("eviction")
        resolved = dict(state.journal.causes)["resolved"]
        lib.resolve_receipt("c1", held.key, actor="user", config=cfg)
        turn("receipt")
        assert dict(state.journal.causes)["resolved"] == resolved + 1, "a resolved receipt moves its count by one"
        turn(None)
        # The region past its cap before any withdrawal: once a source is withdrawn, a peel over an answer, whose
        # lineage was never recorded, is laid as a note, and a note does not fill the region.
        long = " ".join(["Alice reviewed the service and it stays on the new cluster."] * 40)
        while True:
            oj.accept(loaded, state, 2, long + f" Span {len(state.tree.all())}.")
            # The region the next window lays, read by a plan that composes nothing.
            probe = oj.plan(lib, "c1", asked["question"], wrap=loaded[oj.WRAPPER].wrap, messages=list(stored),
                            config=cfg, system=asked["system"], model=asked["model"], withdrawn=asked["withdrawn"])
            if loaded[oj.COMPOSER].region_cut(probe._held.region, probe._held.budget, oj.count) > 0:
                break
            turn("eviction")
        turn("peels_full")
        turn(None)
        lineage = [entry for turn_ in state.cellar.get(document.key)
                   for entry in loaded[oj.PEELS].turn_label(turn_, state.lineage)[1] if entry.startswith("document:")]
        assert lineage, "control: the span holds a document's turn"
        asked["withdrawn"] = tuple(lineage[:1])
        turn("withdrawn")
        # The last pair the window mirrored, asked and answered again; the pair after it was never mirrored.
        stored[-4:-2] = [oj.typed("Asked again: what did Alice review?"), oj.answer("Answered again.")]
        turn("take_back")
        asked["model"] = "model-b"
        turn("model")
        # 279b: a document no longer climbs a rung (it is reduced, or borrows, at the rung the turn takes without
        # it); the turn's words over their cap do.
        asked["question"] = " ".join(["cluster"] * 2000)
        turn("rung")
        asked["question"] = "And service 9?"
        turn("rung")
        # A turn under a receipt asked again: the receipt superseded, the region it laid gone.
        stored[4] = oj.typed("Turn 5, asked again: did Alice review service 5?")
        turn("take_back")
        turn(None)
        # A withdrawal that reaches nothing laid, with a take-back in the same turn: the take-back's motive.
        asked["withdrawn"] = asked["withdrawn"] + ("document:" + "0" * 64,)
        stored[-4:-2] = [oj.typed("Asked once more: what did Alice review?"), oj.answer("Answered once more.")]
        turn("take_back")
        # A turn the last window laid, mirrored again under a new id with the same bytes -- a withdrawal that
        # reached only its context -- keeps the prefix: no epoch, the first change past the last window's prefix.
        prefix, mirrored = state.journal.stable_end, [t["turn_id"] for t in state.flesh.turns()]
        stored[-3] = dict(stored[-3], context=["withdrawn"])
        assert turn(None).first_diff >= prefix, "the same bytes keep the prefix"
        assert [t["turn_id"] for t in state.flesh.turns()][:len(mirrored) - 1] == mirrored[:-1] and (
            [t["turn_id"] for t in state.flesh.turns()][len(mirrored) - 1] != mirrored[-1]), (
            "control: the answer was mirrored again under a new id")
        motives = {motive for motive in seen if motive is not None}
        assert motives == set(loaded[oj.LIBRARIAN].EPOCH_MOTIVES), sorted(motives)
        assert "unexplained" not in lib.counters().get("journal", {}), lib.counters().get("journal")
        # The witness: an item of the region changed behind the librarian's back, by no cause it reads, begins an
        # epoch counted unexplained -- the count of none above can say otherwise.
        other = lib.state_for("c2", cfg)
        story = oj.conversation(6)
        other.mirror(story)
        oj.accept(loaded, other, 2, "Alice reviewed service 1; it stays.")
        oj.window(loaded, "c2", "What did Alice review?", messages=story, config=cfg)
        peel = other.tree.all()[0]
        other.tree.add(replace(peel, text="Alice reviewed service 1; it moved."))
        odd = oj.window(loaded, "c2", "What did Alice review?", messages=story, config=cfg)
        assert odd.motive == "unexplained" and lib.counters()["journal"].get("unexplained") == 1, (
            odd.motive, lib.counters()["journal"])
        assert all(cold == (first_diff == 0) for _motive, cold, first_diff in colds), colds
        assert [motive for motive, cold, _diff in colds if cold] == ["first", "system"], colds
        assert sum(1 for motive, _cold, _diff in colds if motive == "system") == 2, "control: a warm system epoch"
        assert not any(cold for motive, cold, _diff in colds if motive is None), "an append is never cold"
    finally:
        restore()


def test_lg9_a_long_message_is_still_there_at_the_next_turn(onion):
    cfg = oj.config(onion[oj.LIBRARIAN])
    short = oj.conversation(20)
    for n, (tokens, held, before) in enumerate((
            (13600, None, []), (12600, None, short), (9000, 16384, []), (5300, 16384, short), (3500, 8192, []))):
        body = _words(tokens)
        cut = body.index(" ", len(body) // 2)
        ask = f"Read this plan.\n{body[:cut]}\nThe harbour crane is called Ondine.\n{body[cut:]}\nWhat do you think of it?"
        said, name = before + [oj.typed(ask), oj.answer("A sound plan, all told.")], f"c{n}"
        first = oj.window(onion, name, ask, messages=before, config=cfg, model_window=held)
        assert first.refusal is None and ask in _last(first), (tokens, held, first.refusal)
        after = oj.window(onion, name, "What is the harbour crane called?", messages=said, config=cfg, model_window=held)
        assert after.refusal is None, (tokens, held, after.refusal)
        laid = "\n".join(part[1] for part in after.messages)
        for words in ("Read this plan.", "What do you think of it?", "A sound plan, all told.", "called Ondine"):
            assert words in laid, (tokens, held, words)
        assert "Excerpts of this message: " in laid and ask not in laid, "and it says it is not whole"
        flesh = onion[oj.LIBRARIAN].state_for(name, cfg).flesh.turns()
        assert ask in [turn["text"] for turn in flesh], "its words are kept"
    ask = _words(7000)
    said = [oj.typed(ask), oj.answer("Noted.")]
    assert ask in "\n".join(part[1] for part in oj.window(onion, "w", "And?", messages=said, config=cfg).messages)


def test_lg10_it_is_taken_whatever_was_said_before(onion):
    cfg = oj.config(onion[oj.LIBRARIAN])
    for n, (tokens, held) in enumerate(((15000, None), (18000, None), (5500, 16384), (8800, 16384), (3000, 8192), (3800, 8192))):
        for said in ([], oj.conversation(4), oj.conversation(120)):
            ask = _words(tokens)
            win = oj.window(onion, f"c{n}-{len(said)}", ask, messages=said, config=cfg, model_window=held)
            assert win.refusal is None and ask in _last(win), (tokens, held, len(said), win.refusal)
