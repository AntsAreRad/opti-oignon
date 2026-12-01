#!/usr/bin/env python3
"""A statement the model draws replaces a fact it drew only when a number it brings was said after: each fact
carries when it was said.

A capture re-reads the last turns of its conversation: the last written is not the last said, so a write the model
draws merged into the fact it landed on, and an update ("completed 30 videos" after "completed 20 videos") was never
written. Each fact now carries a moment (``said_at``): the user's act, its own; a statement the model drew, the last
typed turn of the window the extraction showed -- an upper bound, never the turn that seems to say it. A statement the
model draws replaces a fact the model drew only when it brings a number the fact lacks and a turn of that window later
than the fact's moment holds every number of the statement and two of its other words; else it merges, and moves the
fact's moment forward to its own. An error loses an update, never writes an older value over a newer one. This suite
pins:

  * DT1 -- the words: a closed list of one-word entries, the negations out of it, read composed; the proof: every
    number of the statement and two other words in one turn, the latest by its moment; a window's end;
  * DT2 -- a statement proved later replaces the fact the model drew: its text, its source, its moment;
  * DT3 -- a return to the older conversation, a restart, an extraction asked again re-read the older words: proved
    only by the older turn, they merge, the newer value kept, its moment moved forward, never back;
  * DT4 -- two values read from one window: the older never overwrites the newer; the newer said again later stands;
  * DT5 -- a number met by chance in a later turn proves nothing: the fact is kept;
  * DT6 -- a fact from before the moment was kept is bounded by its last write (an error leans to a merge);
  * DT7 -- the moments: a turn's, read naive and local, is read in UTC; a naive and an aware moment compare;
  * DT8 -- a peer: the moment travels with the fact; one that does not send it, or sends one unreadable or after its
    version, keeps this device's for the same text and takes its version's time for another; a key no reader knows
    changes nothing;
  * DT9 -- a store from before the column gains it, its rows kept, each one's moment its last write, fixed once;
  * DT10 -- a detail added from the same turn merges: no number changed, nothing proved;
  * DT11 -- an insertion and a replacement take their window's last turn; an act of the user, its moment;
  * DT12 -- the wiring: the capture and the extraction route hand the window's moments to the store;
  * DT13 -- a negation never yields, nor enters, by a re-reading of the same turn;
  * DT14 -- an elision is no other word of a statement;
  * DT15 -- a turn before the last the model read never proves: the extraction hands the store that slice;
  * DT16 -- a statement the model drew that replaced a fact takes it to its conversation: that one's deletion erases it;
  * DT17 -- a writer with no window: an insertion dated by its write, a landing a merge;
  * DT18 -- the moment fixed at the migration does not slide: a fact used since is replaced all the same;
  * DT19 -- an insertion is dated by its window's last turn: a value said in between, re-read, never overwrites it,
    however tersely the last turn said it;
  * DT20 -- a turn proving a new number holds every number of the statement: a number the fact holds in another
    place never rides along unproved;
  * DT21 -- a store that gained the column but not the moments (an end between the two) fills them at its next opening,
    publishing nothing;
  * DT22 -- a return to the older conversation whose new turn repeats a word of the older statement dates nothing of
    its number: the newer value kept;
  * DT23 -- a statement the model draws that changes no number merges: a change in words is never proved;
  * DT24 -- a moment out of range breaks nothing: the mirror reads, a peer's fact is applied, its moment counted
    unsent, a fact whose moment does not read is merged into, never replaced;
  * DT25 -- a column another opener added first is taken as added;
  * DT26 -- a fact said again takes the later moment, never an earlier one: an older value read after merges;
  * DT27 -- an opening while another process writes, or on a store it cannot write: nothing to fill waits on nothing;
    moments to fill are filled at the next opening;
  * DT28 -- a moment moved forward is written on this device alone: nothing published, so no peer takes this device's
    version of the fact for it;
  * DT29 -- a peer's version of the same text never moves a moment back.

The stores are real (the forgotten-facts suite's world). Local-only.
"""

import logging
import sqlite3
import sys
import threading
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_facts_forgotten_contracts as ft  # noqa: E402
import test_memory_extraction_bounds_contracts as ex  # noqa: E402
import test_pending_writes_contracts as pwc  # noqa: E402
import test_users_words_replace_drawn_facts_contracts as uw  # noqa: E402

TWENTY = "The user has completed 20 videos of Corey Schafer's Python series."
THIRTY = "The user has completed 30 videos of Corey Schafer's Python series."
SAID_20 = "I have completed 20 videos of Corey Schafer's Python series so far."
SAID_30 = "Good news: I have completed 30 videos of Corey Schafer's series now."
T1, T2, T3 = "2026-01-01T10:00:00+00:00", "2026-01-02T10:00:00+00:00", "2026-01-03T10:00:00+00:00"
T4 = "2026-01-04T10:00:00+00:00"


def _at(text):
    return datetime.fromisoformat(text)


def test_dt1_the_words_and_the_proof(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        dedup = world.mod("memory.dedup")
        assert all(dedup.split_words(word) == [word] for word in dedup.STOP_WORDS), "one word of the splitting each"
        assert {"not", "no", "nor", "ne", "pas"}.isdisjoint(dedup.STOP_WORDS), "a negation is a word of the statement"
        assert {"l", "qu", "utilisateur", "the", "user"} <= dedup.STOP_WORDS
        decomposed = unicodedata.normalize("NFD", "Montr" + chr(0xE9) + "al th" + chr(0xE9))
        assert dedup.content_words(decomposed) == {"montr" + chr(0xE9) + "al", "th" + chr(0xE9)}, "read composed"
        assert dedup.content_words("L'utilisateur pr" + chr(0xE9) + "f" + chr(0xE8) + "re le th" + chr(0xE9)) == {
            "pr" + chr(0xE9) + "f" + chr(0xE8) + "re", "th" + chr(0xE9)}, "the accents kept, the elisions out"
        thirty = dedup.content_words(THIRTY)
        assert dedup.proved_at(thirty, [(T2, "I spent 30 minutes on Python today.")]) is None, (
            "a number needs two other words of the statement")
        assert dedup.proved_at(thirty, [(T2, SAID_30)]) == T2
        both = dedup.content_words("The user has 2 cats and 4 dogs.")
        assert dedup.proved_at(both, [(T2, "Update: 4 dogs now, the cats are fine.")]) is None, (
            "one turn holds every number of the statement")
        assert dedup.proved_at(both, [(T2, "We now have 2 cats and 4 dogs.")]) == T2
        local, utc = "2026-01-01T21:30:00+01:00", "2026-01-01T20:37:00+00:00"
        assert dedup.proved_at(thirty, [(local, SAID_30), (utc, SAID_30)]) == utc, (
            "the latest by its moment (20:37 UTC after 20:30 UTC), never by its spelling")
        assert dedup.window_end([(utc, "Thanks!"), (local, SAID_30), ("not a moment", "Hi.")]) == utc, (
            "a window's end: its last turn by its moment, one that does not read left out")
    finally:
        world.restore()


def _store(world):
    return world.store(), world.mod("memory.canonical_store").get_canonical_store()


def test_dt2_a_statement_proved_later_replaces_the_fact_the_model_drew(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        store, _canonical = _store(world)
        fact, first = store.add(TWENTY, "fact", source="auto-capture:a1", said=[(T1, SAID_20)])
        assert first.action == "insert" and _at(store.get(fact.id).said_at) == _at(T1)
        newer, decision = store.add(THIRTY, "fact", source="auto-capture:b2", said=[(T1, SAID_20), (T2, SAID_30)])
        assert (decision.action, newer.id, newer.text, newer.source) == ("replace", fact.id, THIRTY, "auto-capture:b2")
        assert _at(newer.said_at) == _at(T2)
    finally:
        world.restore()


def test_dt3_the_older_words_read_again_merge(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        store, _canonical = _store(world)
        fact, _ = store.add(TWENTY, "fact", source="auto-capture:a1", said=[(T1, SAID_20)])
        store.add(THIRTY, "fact", source="auto-capture:b2", said=[(T2, SAID_30)])
        for window in ([(T1, SAID_20), (T3, "Thanks, anything else for today?")],  # a return to the older one
                       [(T1, SAID_20)]):  # a restart, an extraction asked again
            kept, decision = store.add(TWENTY, "fact", source="auto-capture:a1", said=window)
            assert (decision.action, kept.text) == ("merge", THIRTY), (window, decision)
        assert _at(store.get(fact.id).said_at) == _at(T3) and store.get(fact.id).source == "auto-capture:b2", (
            "the return's merge moves its moment forward to its window's end; the restart's, earlier, never back")
    finally:
        world.restore()


def test_dt4_two_values_read_from_one_window_the_older_never_overwrites(tmp_path):
    for order in ((TWENTY, THIRTY), (THIRTY, TWENTY)):
        world = ft._world(tmp_path / str(len(order[0]) + order.index(THIRTY)), vectors=uw._Layer())
        try:
            store, _canonical = _store(world)
            window = [(T1, SAID_20), (T2, SAID_30)]
            for text in order:
                store.add(text, "fact", source="auto-capture:a1", said=window)
            assert [r.text for r in store.list()] == [order[0]], (
                "the first written takes its window's end: the other, read from the same window, merges -- an update "
                "lost when the older came first, never an older value over a newer one")
            store.add(THIRTY, "fact", source="auto-capture:a1", said=window + [(T3, SAID_30)])
            assert [r.text for r in store.list()] == [THIRTY], (order, "said again later: the newer stands")
        finally:
            world.restore()


def test_dt5_a_number_met_by_chance_proves_nothing(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        store, _canonical = _store(world)
        store.add(TWENTY, "fact", source="auto-capture:a1", said=[(T1, SAID_20)])
        kept, decision = store.add(THIRTY, "fact", source="auto-capture:a1",
                                   said=[(T1, SAID_20), (T2, "I will be back in 30 minutes.")])
        assert (decision.action, kept.text) == ("merge", TWENTY)
    finally:
        world.restore()


def test_dt6_a_fact_from_before_the_moment_is_bounded_by_its_last_write(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        store, canonical = _store(world)
        fact, _ = store.add(TWENTY, "fact", source="auto-capture:a1", said=[(T2, SAID_20)])
        with sqlite3.connect(str(world.data / "memory_facts.db")) as conn:
            conn.execute("UPDATE memory_facts SET said_at = NULL, created_at = ?, updated_at = ? WHERE id = ?",
                         (T1, T2, fact.id))
        between = "2026-01-01T12:00:00+00:00"  # after its creation, before its last write
        kept, decision = store.add(THIRTY, "fact", source="auto-capture:b2", said=[(between, SAID_30)])
        assert (decision.action, kept.text) == ("merge", TWENTY), "said before its last write: kept (an upper bound)"
        later = "2099-01-01T00:00:00+00:00"  # said after its last write (the merge above reinforced it, now)
        newer, decision = store.add(THIRTY, "fact", source="auto-capture:b2", said=[(later, SAID_30)])
        assert (decision.action, newer.text) == ("replace", THIRTY)
    finally:
        world.restore()


def test_dt7_a_turns_moment_is_read_in_utc_and_moments_compare(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        cid = world.manager.create_conversation(title="about tea").id
        world.manager.add_message(cid, "user", "I drink green tea.", origin="typed", segments=[])
        (turn,) = [m for m in world.manager.get_mirror_messages(cid) if m["role"] == "user"]
        at = datetime.fromisoformat(turn["at"])
        assert at.tzinfo is not None and at.utcoffset().total_seconds() == 0, f"read in UTC: {turn['at']}"
        assert abs((datetime.now(timezone.utc) - at).total_seconds()) < 120, "the turn's own moment, converted"
        dedup = world.mod("memory.dedup")
        words = dedup.content_words(THIRTY)
        assert dedup.proved_at(words, [("2026-01-01T10:00:00", SAID_30), (T2, SAID_30)]) == T2, (
            "a naive moment compares with an aware one")
    finally:
        world.restore()


def test_dt8_a_peer_carries_the_moment_or_is_bounded(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        store, canonical = _store(world)
        fact, _ = store.add(TWENTY, "fact", source="auto-capture:a1", said=[(T1, SAID_20)])
        published = canonical.get(fact.id)
        payload = world.mod("memory.canonical_store")._fact_payload(published)
        assert _at(payload["fact"]["said_at"]) == _at(T1), "the moment travels with the fact"

        def apply(text, said_at, updated_at, **extra):
            state = {"id": fact.id, "text": text, "category": "fact", "source": "auto-capture:a1",
                     "created_at": T1, "updated_at": updated_at, "active": True, **extra}
            if said_at is not None:
                state["said_at"] = said_at
            assert canonical.apply_synced_memory_canonical(fact.id, {"user_id": "local", "fact": state})
            return canonical.get(fact.id).said_at

        assert _at(apply(TWENTY, None, "2026-01-05T00:00:00+00:00")) == _at(T1), "the same text keeps its own"
        assert _at(apply(THIRTY, None, "2026-01-06T00:00:00+00:00")) == _at("2026-01-06T00:00:00+00:00"), (
            "another text takes its version's time, an upper bound")
        assert _at(apply(TWENTY, "2026-01-09T00:00:00+00:00", "2026-01-07T00:00:00+00:00")) == _at(
            "2026-01-07T00:00:00+00:00"), "a moment after its version counts as none sent: another text, its version's"
        assert _at(apply(TWENTY, "not a moment", "2026-01-08T00:00:00+00:00")) == _at("2026-01-07T00:00:00+00:00"), (
            "an unreadable one counts as none sent: the same text keeps this device's")
        assert _at(apply(THIRTY, T2, "2026-01-10T00:00:00+00:00", colour="blue")) == _at(T2), (
            "a key no reader knows changes nothing")
        assert canonical.get(fact.id).text == THIRTY
    finally:
        world.restore()


def test_dt9_a_store_from_before_the_column_gains_it(tmp_path):
    path = tmp_path / "data" / "memory_facts.db"
    path.parent.mkdir(parents=True)
    with sqlite3.connect(str(path)) as conn:
        conn.execute("CREATE TABLE memory_facts (id TEXT PRIMARY KEY, text TEXT NOT NULL, category TEXT NOT NULL, "
                     "source TEXT NOT NULL DEFAULT '', user_id TEXT NOT NULL, created_at TEXT NOT NULL, updated_at "
                     "TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1, use_count INTEGER NOT NULL DEFAULT 0, "
                     "endorsed TEXT)")
        conn.execute("INSERT INTO memory_facts VALUES ('f1', ?, 'fact', 'auto-capture:a1', 'local', ?, ?, 1, 0, NULL)",
                     (TWENTY, T1, T1))
    world = ft._world(tmp_path / "w", vectors=uw._Layer())
    try:
        canonical = world.mod("memory.canonical_store").CanonicalMemoryStore(path)
        record = canonical.get("f1")
        assert record is not None and record.text == TWENTY and _at(record.said_at) == _at(T1), (
            "kept, its moment its last write, fixed once when the column came")
        assert record.updated_at == T1, "the migration publishes nothing and moves no time"
        with sqlite3.connect(str(path)) as conn:
            columns = [row[1] for row in conn.execute("PRAGMA table_info(memory_facts)")]
        assert "said_at" in columns and columns[:10] == ["id", "text", "category", "source", "user_id", "created_at",
                                                          "updated_at", "active", "use_count", "endorsed"]
    finally:
        world.restore()


def test_dt10_a_detail_added_from_the_same_turn_merges(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        store, _canonical = _store(world)
        said = "I have had my Fitbit Charge 4 fitness tracker since March 15th."
        fact, _ = store.add("The user owns a Fitbit Charge 4 fitness tracker.", "fact", source="auto-capture:a1",
                            said=[(T1, said)])
        longer, decision = store.add("The user owns a Fitbit Charge 4 fitness tracker used since March 15th.",
                                     "fact", source="auto-capture:a1", said=[(T1, said)])
        assert (decision.action, longer.id, longer.text) == (
            "merge", fact.id, "The user owns a Fitbit Charge 4 fitness tracker."), "no number changed: nothing proved"
    finally:
        world.restore()


def test_dt11_an_insertion_and_a_replacement_take_their_windows_last_turn(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        store, _canonical = _store(world)
        proved, _ = store.add(TWENTY, "fact", source="auto-capture:a1", said=[(T1, SAID_20), (T2, "Thanks!")])
        assert _at(proved.said_at) == _at(T2), "its window's last turn, an upper bound, not the turn that says it"
        unproved, _ = store.add("The user keeps bees in the garden.", "fact", source="auto-capture:a1",
                                said=[(T2, "Thanks!"), (T1, "Hello.")])
        assert _at(unproved.said_at) == _at(T2), "the last by its moment"
        newer, decision = store.add(THIRTY, "fact", source="auto-capture:b2", said=[(T3, SAID_30), (T4, "Bye.")])
        assert (decision.action, newer.id) == ("replace", proved.id) and _at(newer.said_at) == _at(T4), (
            "a replacement, its window's last turn too")
        before = datetime.now(timezone.utc)
        mine, _ = store.add("The user plays the cello.", "fact", source="manual")
        assert before <= _at(mine.said_at) <= datetime.now(timezone.utc), "an act of the user: its moment"
    finally:
        world.restore()


def test_dt12_the_capture_and_the_extraction_route_hand_the_moments(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        capture = world.mod("memory.auto_capture")
        cid = world.manager.create_conversation(title="about videos").id
        for role, text in (("user", SAID_20), ("assistant", "Well done."), ("user", "Thanks!")):
            if role == "user":
                world.manager.add_message(cid, role, text, origin="typed", segments=[])
            else:
                world.manager.add_message(cid, role, text, origin="assistant", context=[], lineage=[])
        mirror = world.manager.get_mirror_messages(cid)
        handed = []
        extraction = sys.modules["opti_oignon.memory.extraction"]
        held_extract, held_threading = extraction.extract_and_store, capture.threading
        extraction.extract_and_store = lambda messages, **kwargs: handed.append((messages, kwargs)) or []

        class _Now:
            class Thread:
                def __init__(self, target, name=None, daemon=None):
                    self._target = target

                def start(self):
                    self._target()

        capture.threading = _Now
        try:
            capture._default_runner(mirror, conversation_id=cid)
        finally:
            extraction.extract_and_store, capture.threading = held_extract, held_threading
        ((messages, kwargs),) = handed
        users = [m for m in mirror if m["role"] == "user"]
        assert [text for _at_, text in kwargs["said"]] == [m["content"] for m in messages] == [SAID_20, "Thanks!"]
        assert [at for at, _text in kwargs["said"]] == [m["at"] for m in users], "each typed turn's moment"
    finally:
        world.restore()
    typed = "I adopted a second cat."
    mirror = [{"role": "user", "content": typed, "origin": "typed", "segments": [], "at": T2}]
    loaded, handed, restore = pwc._extraction_world(mirror, [], [])
    try:
        loaded[pwc._MEMORY_ROUTES].extract_facts("conv-x")
    finally:
        restore()
    assert handed["typed"][0][1].get("said") == [(T2, typed)], handed["typed"]


def test_dt13_a_negation_never_yields_nor_enters_by_the_same_turn(tmp_path):
    cases = (("The user is not a vegetarian.", "The user is a strict vegetarian.",
              "I am not a strict vegetarian, I eat fish."),
             ("The user is a vegetarian.", "The user is not a vegetarian.", "I am a vegetarian, but my wife is not."))
    for held, drawn, turn in cases:
        world = ft._world(tmp_path / str(len(held)), vectors=uw._Layer())
        try:
            store, _canonical = _store(world)
            fact, _ = store.add(held, "fact", source="auto-capture:a1", said=[(T1, turn)])
            kept, decision = store.add(drawn, "fact", source="auto-capture:a1",
                                       said=[(T1, turn), (T3, "What should I cook tonight?")])
            assert (decision.action, kept.id, kept.text) == ("merge", fact.id, held), decision
        finally:
            world.restore()


def test_dt14_an_elision_is_no_other_word(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        dedup = world.mod("memory.dedup")
        words = dedup.content_words("L'utilisateur habite Lyon depuis 2020.")
        assert words == {"habite", "lyon", "depuis", "2020"}
        assert dedup.proved_at(words, [(T1, "En 2020, l'" + chr(0xE9) + "t" + chr(0xE9) + " fut chaud.")]) \
            is None, "a number met with an elision proves nothing"
    finally:
        world.restore()


def test_dt15_a_turn_before_the_last_the_model_read_never_proves():
    mod, restore = ex._load()
    try:
        held = []

        class _Store(ex._Store):
            def add(self, text, category="fact", *, source="", user_id=None, said=None):
                held.append(said)
                return super().add(text, category, source=source, user_id=user_id)

        turns = [{"role": "user", "content": f"Turn {n}."} for n in range(mod.MAX_INPUT_MESSAGES + 1)]
        said = [(f"2026-01-01T{n // 60:02d}:{n % 60:02d}:00+00:00", turn["content"]) for n, turn in enumerate(turns)]
        reply = '[{"fact": "The user keeps bees", "category": "fact"}]'
        extractor = mod.FactExtractor(_Store(), chat_fn=ex._chat_returning(reply), model="stub")
        extractor.extract_and_store(turns, source="auto-capture:c1", min_messages=1, said=said)
        assert held == [said[1:]] and len(held[0]) == mod.MAX_INPUT_MESSAGES, "the slice the model read, no more"
        assert mod.shown(turns) == turns[1:], "the prompt's slice and the moments' are one"
    finally:
        restore()


def test_dt16_a_drawn_replacement_takes_the_fact_to_its_conversation(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        store, _canonical = _store(world)
        older, newer = ft._conversation(world, "Lyon"), ft._conversation(world, "Nice")
        fact, _ = store.add(TWENTY, "fact", source=f"auto-capture:{older}", said=[(T1, SAID_20)])
        store.add(THIRTY, "fact", source=f"auto-capture:{newer}", said=[(T2, SAID_30)])
        assert world.manager.delete_conversation(older) is True
        assert store.get(fact.id).text == THIRTY, "the older conversation's deletion takes nothing"
        assert world.manager.delete_conversation(newer) is True
        assert store.get(fact.id) is None and store.list() == [], "the newer one's erases it; the older never returns"
    finally:
        world.restore()


def test_dt17_a_writer_with_no_window(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        store, _canonical = _store(world)
        before = datetime.now(timezone.utc)
        fact, _ = store.add(TWENTY, "fact", source="auto-capture:a1")
        assert before <= _at(fact.said_at) <= datetime.now(timezone.utc), "an insertion dated by its write"
        kept, decision = store.add(THIRTY, "fact", source="auto-capture:b2")
        assert (decision.action, kept.text) == ("merge", TWENTY), "no window, no proof: a merge"
    finally:
        world.restore()


def test_dt18_the_moment_fixed_at_the_migration_does_not_slide(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    path = world.data / "memory_facts.db"  # written before the store first opens it
    with sqlite3.connect(str(path)) as conn:
        conn.execute("CREATE TABLE memory_facts (id TEXT PRIMARY KEY, text TEXT NOT NULL, category TEXT NOT NULL, "
                     "source TEXT NOT NULL DEFAULT '', user_id TEXT NOT NULL, created_at TEXT NOT NULL, updated_at "
                     "TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1, use_count INTEGER NOT NULL DEFAULT 0, "
                     "endorsed TEXT)")
        conn.execute("INSERT INTO memory_facts VALUES ('f1', ?, 'fact', 'auto-capture:a1', 'local', ?, ?, 1, 0, NULL)",
                     (TWENTY, T1, T1))
    try:
        store, canonical = _store(world)
        assert canonical.db_path == path, "control: the world's store is the old file"
        assert canonical.touch("f1"), "the fact is used: retrieval touches it after the turn that said 30"
        newer, decision = store.add(THIRTY, "fact", source="auto-capture:b2", said=[(T2, SAID_30)])
        assert (decision.action, newer.id, newer.text) == ("replace", "f1", THIRTY), (
            "its moment was fixed when the column came: a use since never moves it past the newer turn")
    finally:
        world.restore()


def test_dt19_an_insertion_is_dated_by_its_windows_last_turn(tmp_path):
    goal = "My goal is to finish 30 videos of Corey Schafer's Python series this month."
    for done in ("Done: I completed 30 videos!", "Done: 30!"):
        world = ft._world(tmp_path / str(len(done)), vectors=uw._Layer())
        try:
            store, _canonical = _store(world)
            window = [(T1, goal), (T2, "So far I have completed 20 videos."), (T3, done)]
            fact, _ = store.add(THIRTY, "fact", source="auto-capture:a1", said=window)
            assert _at(fact.said_at) == _at(T3), done
            kept, decision = store.add(TWENTY, "fact", source="auto-capture:a1", said=window)
            assert (decision.action, kept.text) == ("merge", THIRTY), (done, "the 20 said in between never overwrites")
        finally:
            world.restore()


def test_dt20_a_turn_proving_a_new_number_holds_every_number_of_the_statement(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        store, _canonical = _store(world)
        held, drawn = "The user has 3 cats and 2 dogs.", "The user has 2 cats and 4 dogs."
        store.add(held, "fact", source="auto-capture:b2", said=[(T2, "We have 3 cats and 2 dogs now.")])
        older = [(T1, "I have 2 cats and 2 dogs."), (T3, "Update: 4 dogs now, the cats are fine.")]
        kept, decision = store.add(drawn, "fact", source="auto-capture:a1", said=older)
        assert (decision.action, kept.text) == ("merge", held), "the 2 cats never said again: no proof"
        newer, decision = store.add(drawn, "fact", source="auto-capture:a1",
                                    said=older + [(T4, "Now we have 2 cats and 4 dogs.")])
        assert (decision.action, newer.text) == ("replace", drawn), "both said in one later turn"
    finally:
        world.restore()


def test_dt21_a_column_gained_without_its_moments_is_filled_at_the_next_opening(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    path = world.data / "memory_facts.db"
    with sqlite3.connect(str(path)) as conn:
        conn.execute("CREATE TABLE memory_facts (id TEXT PRIMARY KEY, text TEXT NOT NULL, category TEXT NOT NULL, "
                     "source TEXT NOT NULL DEFAULT '', user_id TEXT NOT NULL, created_at TEXT NOT NULL, updated_at "
                     "TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1, use_count INTEGER NOT NULL DEFAULT 0, "
                     "endorsed TEXT, said_at TEXT)")
        conn.execute("INSERT INTO memory_facts VALUES ('f1', ?, 'fact', 'auto-capture:a1', 'local', ?, ?, 1, 0, NULL, "
                     "NULL)", (TWENTY, T1, T1))
    try:
        _store_, canonical = _store(world)
        record = canonical.get("f1")
        assert _at(record.said_at) == _at(T1) and record.updated_at == T1, "filled with its last write, no time moved"
        assert world.feed.published == [], "nothing published"
    finally:
        world.restore()


def test_dt22_a_return_repeating_a_word_dates_nothing_of_the_older_number(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        store, _canonical = _store(world)
        thirty = "The user has completed 30 videos of the Python series."
        fact, _ = store.add(TWENTY, "fact", source="auto-capture:a1", said=[(T1, SAID_20)])
        store.add(thirty, "fact", source="auto-capture:b2",
                  said=[(T2, "Now I have completed 30 videos of the Python series.")])
        kept, decision = store.add(TWENTY, "fact", source="auto-capture:a1",
                                   said=[(T1, SAID_20), (T3, "Corey Schafer posted a new video today!")])
        assert (decision.action, kept.text) == ("merge", thirty), "the older number is proved only by its older turn"
    finally:
        world.restore()


def test_dt23_a_change_in_words_alone_merges(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        store, _canonical = _store(world)
        store.add("The user lives in Lyon with a cat.", "fact", source="auto-capture:a1",
                  said=[(T1, "I live in Lyon with a cat.")])
        kept, decision = store.add("The user lives in Nice with a cat.", "fact", source="auto-capture:b2",
                                   said=[(T2, "We moved: the user, I mean I, lives in Nice with a cat now.")])
        assert (decision.action, kept.text) == ("merge", "The user lives in Lyon with a cat."), (
            "no number changed: never proved, as the block decided")
    finally:
        world.restore()


def test_dt24_a_moment_out_of_range_breaks_nothing(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        store, canonical = _store(world)
        cid = world.manager.create_conversation(title="about time").id
        world.manager.add_message(cid, "user", "I drink green tea.", origin="typed", segments=[])
        with sqlite3.connect(str(world.data / "conversations.db")) as conn:
            conn.execute("UPDATE messages SET timestamp = '9999-12-31T23:59:59-01:00' WHERE conversation_id = ?",
                         (cid,))
        (turn,) = [m for m in world.manager.get_mirror_messages(cid) if m["role"] == "user"]
        assert turn["at"] is None, "a moment out of range reads as none"
        fact, _ = store.add(TWENTY, "fact", source="auto-capture:a1", said=[(T1, SAID_20)])
        state = {"id": fact.id, "text": THIRTY, "category": "fact", "source": "auto-capture:a1", "created_at": T1,
                 "updated_at": T2, "active": True, "said_at": "0001-01-01T00:00:00+01:00"}
        assert canonical.apply_synced_memory_canonical(fact.id, {"user_id": "local", "fact": state})
        assert _at(canonical.get(fact.id).said_at) == _at(T2), "counted unsent: another text, its version's time"
        with sqlite3.connect(str(world.data / "memory_facts.db")) as conn:
            conn.execute("UPDATE memory_facts SET said_at = ? WHERE id = ?", ("0001-01-01T00:00:00+01:00", fact.id))
        kept, decision = store.add(TWENTY, "fact", source="auto-capture:a1", said=[(T1, SAID_20)])
        assert (decision.action, kept.text) == ("merge", THIRTY), "a moment that does not read: bounded, nothing raised"
    finally:
        world.restore()


def test_dt25_a_column_another_opener_added_first_is_taken_as_added(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        module = world.mod("memory.canonical_store")
        with sqlite3.connect(str(tmp_path / "plain.db")) as conn:
            conn.execute("CREATE TABLE memory_facts (id TEXT PRIMARY KEY)")
            module._add_column(conn, "said_at")
            module._add_column(conn, "said_at")  # the other opener's, a moment later
            assert [row[1] for row in conn.execute("PRAGMA table_info(memory_facts)")] == ["id", "said_at"]
    finally:
        world.restore()


def test_dt26_a_fact_said_again_takes_the_later_moment(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        store, _canonical = _store(world)
        store.add(THIRTY, "fact", source="auto-capture:b2", said=[(T2, SAID_30)])
        again, decision = store.add(THIRTY, "fact", source="auto-capture:b2", said=[(T2, SAID_30), (T4, "Thanks!")])
        assert decision.action == "merge" and _at(again.said_at) == _at(T4), "said again: its moment moves forward"
        kept, decision = store.add(TWENTY, "fact", source="auto-capture:c3", said=[(T3, SAID_20)])
        assert (decision.action, kept.text) == ("merge", THIRTY), "a value said in between, extracted late, merges"
        back, _ = store.add(THIRTY, "fact", source="auto-capture:b2", said=[(T1, SAID_30)])
        assert _at(back.said_at) == _at(T4), "never back"
    finally:
        world.restore()


def test_dt27_an_opening_while_another_process_writes(tmp_path, caplog):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        module = world.mod("memory.canonical_store")
        path = tmp_path / "busy" / "memory_facts.db"
        path.parent.mkdir()
        module.CanonicalMemoryStore(path)
        holder = sqlite3.connect(str(path), isolation_level=None)
        try:
            holder.execute("BEGIN IMMEDIATE")
            with caplog.at_level(logging.INFO):
                module.CanonicalMemoryStore(path)
            assert not [r for r in caplog.records if "moments not filled" in r.getMessage()], (
                "nothing to fill: no write asked, none waited on")
            holder.execute("INSERT INTO memory_facts (id, text, category, source, user_id, created_at, updated_at) "
                           "VALUES ('f1', ?, 'fact', 'auto-capture:a1', 'local', ?, ?)", (TWENTY, T1, T1))
            holder.execute("COMMIT")
            holder.execute("BEGIN IMMEDIATE")
            with caplog.at_level(logging.INFO):
                busy = module.CanonicalMemoryStore(path)  # a moment to fill, the store busy: opens all the same
            assert busy.get("f1").said_at is None, "left for the next opening"
            assert [r for r in caplog.records if "moments not filled" in r.getMessage()], "and said"
        finally:
            if holder.in_transaction:
                holder.execute("COMMIT")
            holder.close()
        assert _at(module.CanonicalMemoryStore(path).get("f1").said_at) == _at(T1), "filled at the next opening"
        with sqlite3.connect(str(path)) as conn:
            conn.execute("UPDATE memory_facts SET said_at = NULL WHERE id = 'f1'")
        path.chmod(0o444)
        try:
            closed = module.CanonicalMemoryStore(path)  # a store it cannot write: opens all the same
            assert closed.get("f1").said_at is None
        finally:
            path.chmod(0o644)
    finally:
        world.restore()



def test_dt28_a_moment_moved_forward_is_written_on_this_device_alone(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        store, _canonical = _store(world)
        fact, _ = store.add(THIRTY, "fact", source="auto-capture:b2", said=[(T2, SAID_30)])
        published = len(world.feed.published)
        again, decision = store.add(THIRTY, "fact", source="auto-capture:b2", said=[(T2, SAID_30), (T4, "Thanks!")])
        assert decision.action == "merge" and _at(again.said_at) == _at(T4), "moved forward"
        assert len(world.feed.published) == published, (
            "nothing published: this device's text, maybe older than a peer's, never sent with a newer clock")
    finally:
        world.restore()


def test_dt29_a_peers_version_of_the_same_text_never_moves_a_moment_back(tmp_path):
    world = ft._world(tmp_path, vectors=uw._Layer())
    try:
        store, canonical = _store(world)
        fact, _ = store.add(THIRTY, "fact", source="auto-capture:b2", said=[(T2, SAID_30)])
        store.add(THIRTY, "fact", source="auto-capture:b2", said=[(T2, SAID_30), (T4, "Thanks!")])
        state = {"id": fact.id, "text": THIRTY, "category": "fact", "source": "auto-capture:b2", "created_at": T2,
                 "updated_at": "2026-01-05T10:00:00+00:00", "active": True, "said_at": T2}
        assert canonical.apply_synced_memory_canonical(fact.id, {"user_id": "local", "fact": state})
        assert _at(canonical.get(fact.id).said_at) == _at(T4), "the later of this device's and the one it sends"
        kept, decision = store.add(TWENTY, "fact", source="auto-capture:c3", said=[(T3, SAID_20)])
        assert (decision.action, kept.text) == ("merge", THIRTY), "a value said in between merges"
    finally:
        world.restore()
