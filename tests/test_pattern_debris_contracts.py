#!/usr/bin/env python3
"""The facts the patterns wrote, set aside by the user at the console, each one the user names.

Before a chat model answered the memory's extraction, the patterns wrote a fact at each pass ("The user likes yet",
"The user wants to know if"), and the store keeps no mark of them: a fact's form is all that tells one. The store
cannot tell such a fact from one of the same form the model wrote, or one the user corrected or adopted before such
acts made it theirs (a capture written before it named its conversation is never claimed). So the console's
``/set-aside-patterns`` lists the facts drawn from conversations whose text is exactly one of the patterns' forms,
whole, grouped by form, with the list's digest; typed back with the facts the user names -- ids, or groups less the
ids they keep -- the digest puts those facts in the trash, and nothing else. This suite pins:

  * DB1 -- the forms: every fact the patterns write is of its form, named, at each capture's limits, a capture of
    blanks alone included; a closing mark, another category, a capture outside its class, spaces the patterns never
    leave: of none;
  * DB2 -- the console lists exactly the facts drawn from a conversation (``auto-capture``, ``auto-capture:<id>``,
    ``extract:<id>``; no source near them) in service and of a form, whole, grouped by form in the order the forms
    first come, a capture from before it named its conversation marked, ids on one line and every character a
    screen hides written as its escape; a fact that is the user's, in the trash or with a closing mark is never
    listed, and the listing says the store cannot tell the user's own facts of a form;
  * DB3 -- only the facts named go: a group less the ids kept (an id named and kept stays), and ids; their vectors
    dropped; the facts not named stay, an old capture the user corrected among them; a fact restored waits for an
    adoption again;
  * DB4 -- a list changed since it was shown (a fact added, a text changed, a fact gone) is refused: nothing moves;
  * DB5 -- a short, a wrong or a mid-digest, no name, a name the list does not hold, an id kept that no group named:
    refused, nothing moves;
  * DB6 -- a store that fails midway: the facts set aside are counted, a fact found in the trash after the failure
    named as such, one whose place cannot be read named as not known, the failure named; a trash the store refuses
    leaves the fact, named;
  * DB7 -- the help names the command, and a line read from a pipe is refused;
  * DB8 -- the listing read, the digest checked and each trash run under the memory's writes' lock;
  * DB9 -- a fact another process changed, adopted (its source the user's) or put away between the list and its
    turn stays, and is named;
  * DB10 -- the act says how long the trash keeps a fact and that a fact restored waits for an adoption.

The stores are real (the canonical store and the coordinated store over a temporary folder, as the forgotten-facts
suite builds them) and the console's session module is the tree's. Local-only.
"""

import hashlib
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_facts_forgotten_contracts as ft  # noqa: E402
from _isolation import isolate, source  # noqa: E402

_SESSION = "opti_oignon.cli.session"
_EXTRACTION = "opti_oignon.memory.extraction"
_HIDDEN = chr(0x200B)


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _list_digest(listed):
    """The list's digest as the console writes it: each fact's form, id and text, in the order shown."""
    return _sha(json.dumps([[form, str(record.id), str(record.text)] for form, record in listed], ensure_ascii=True))


def _extraction():
    loaded, restore = isolate(targets={_EXTRACTION: source("memory", "extraction.py")},
                              packages=("opti_oignon.memory",))
    return loaded[_EXTRACTION], restore


def _world(tmp_path):
    """The memory's modules over ``tmp_path`` (the forgotten-facts suite's seeds), the extraction module whole, and the
    console's session module; the session's memory is the coordinated store."""
    data = tmp_path / "data"
    data.mkdir(parents=True)
    layer = ft._Vectors()
    feed = ft._Feed()
    vectors_module = ft._module("opti_oignon.memory.vector_store", _vector_store=None)

    def get_vector_store():
        vectors_module._vector_store = layer
        return layer

    vectors_module.get_vector_store = get_vector_store
    seeded = {
        "opti_oignon.db_utils": ft._module("opti_oignon.db_utils", safe_connect=ft._plain),
        "opti_oignon.db_encryption": ft._module("opti_oignon.db_encryption", get_encrypted_connection=ft._plain,
                                                SQLCIPHER_AVAILABLE=False),
        "opti_oignon.config": ft._module("opti_oignon.config", DATA_DIR=data),
        "opti_oignon.run_journal": ft._module("opti_oignon.run_journal", forget_conversation=lambda cid: None),
        "opti_oignon.veilid.guard": ft._module("opti_oignon.veilid.guard", veilid_available=lambda: True),
        "opti_oignon.veilid.records": ft._module("opti_oignon.veilid.records",
                                                 RecordKind=SimpleNamespace(MEMORY_CANONICAL="memory_canonical")),
        "opti_oignon.veilid.sync_engine": ft._module("opti_oignon.veilid.sync_engine", get_sync_engine=lambda: feed),
        "opti_oignon.memory.vector_store": vectors_module,
        "opti_oignon.memory.librarian": ft._module("opti_oignon.memory.librarian",
                                                   forget_conversation=lambda conversation_id, config=None: 0),
        "opti_oignon.user_isolation": SimpleNamespace(DEFAULT_LOCAL_USER="local",
                                                      effective_user_id=lambda u, s=True: "local"),
    }
    targets = {f"opti_oignon.memory.{name}": source("memory", f"{name}.py") for name in ft._MEMORY}
    targets[_EXTRACTION] = source("memory", "extraction.py")
    targets["opti_oignon.pending_writes"] = source("pending_writes.py")
    targets["opti_oignon.source_withdrawal"] = source("source_withdrawal.py")
    targets[_SESSION] = source("cli", "session.py")
    loaded, restore = isolate(targets=targets, seeded=seeded,
                              packages=("opti_oignon.veilid", "opti_oignon.memory", "opti_oignon.cli"))
    try:
        store = loaded["opti_oignon.memory.dedup"].get_memory_store()
        canonical = loaded["opti_oignon.memory.canonical_store"].get_canonical_store()
        session = loaded[_SESSION].ChatSession(memory=store)
    except BaseException:
        restore()
        raise
    return SimpleNamespace(loaded=loaded, restore=restore, store=store, canonical=canonical, session=session,
                           layer=layer)


def _write(world, text, category, source_name):
    """A fact written as it stands (no merge: the canonical store's own add), its vector beside it."""
    record = world.canonical.add(text, category, source=source_name)
    world.layer.items[record.id] = text
    return record


def _said(session, line):
    events = list(session.handle(line))
    return [event.kind for event in events], "\n".join(event.text for event in events)


def _active(world, fact_id):
    record = world.canonical.get(fact_id)
    return record is not None and bool(record.active)


def _pattern_world(tmp_path):
    world = _world(tmp_path)
    facts = {
        "rust": _write(world, "The user wants to learn Rust", "goal", "extract:c2"),
        "jazz": _write(world, "The user likes jazz", "preference", "auto-capture:c1"),
        "lyon": _write(world, "The user lives in Lyon", "identity", "auto-capture"),
        "hidden": _write(world, f"The user likes ja{_HIDDEN}zz bands", "preference", "auto-capture:c3"),
        "yet": _write(world, "The user likes yet", "preference", "auto-capture"),
        "tea": _write(world, "The user likes tea", "preference", "manual"),
        "agent": _write(world, "The user prefers green tea", "preference", "agent"),
        "old": _write(world, "The user is from Nantes", "identity", "legacy-import"),
        "accepted": _write(world, "The user's goal is to run", "goal", "accepted:p1"),
        "period": _write(world, "The user likes cats.", "preference", "auto-capture:c1"),
        "model": _write(world, "The user lives in Nantes near the Isle of Versailles", "identity", "auto-capture:c4"),
        "trashed": _write(world, "The user likes dogs", "preference", "auto-capture:c1"),
        "near1": _write(world, "The user likes opera", "preference", "auto-captured"),
        "near2": _write(world, "The user likes folk", "preference", "auto-capture:"),
        "near3": _write(world, "The user likes blues", "preference", "extract:"),
        "near4": _write(world, "The user likes soul", "preference", "extracted:c5"),
    }
    assert world.canonical.soft_delete(facts["trashed"].id), "control: put in the trash before any listing"
    return world, facts


_LISTED = ("rust", "jazz", "lyon", "hidden", "yet")
_FORMS = {"rust": "wants", "jazz": "likes", "lyon": "lives", "hidden": "likes", "yet": "likes"}
_NOT_LISTED = ("tea", "agent", "old", "accepted", "period", "model", "trashed", "near1", "near2", "near3", "near4")


def _shown(facts, listed=_LISTED, forms=None):
    """The list as the console shows it: grouped by form in the order each form first comes, oldest first within."""
    forms = forms or _FORMS
    order = list(dict.fromkeys(forms[name] for name in listed))
    return [(form, facts[name]) for form in order for name in listed if forms[name] == form]


def test_db1_the_forms_are_exactly_what_the_patterns_write():
    extraction, restore = _extraction()
    try:
        said = {
            "My name is Ana": ("The user's name is Ana", "identity", "name"),
            "my name is Jean-Luc O'Neil and I code": ("The user's name is Jean-Luc O'Neil", "identity", "name"),
            "Call me Zed.": ("The user's name is Zed", "identity", "name"),
            "I live in A" + "b" * 30 + ".": ("The user lives in A" + "b" * 30, "identity", "lives"),
            "I am based in New York, mostly": ("The user is from New York", "identity", "from"),
            "I really prefer " + "x" * 40: ("The user prefers " + "x" * 40, "preference", "prefers"),
            "I love " + "z" * 40: ("The user likes " + "z" * 40, "preference", "likes"),
            "I love hiking   in the Alps!": ("The user likes hiking in the Alps", "preference", "likes"),
            "My goal is to " + "y" * 50: ("The user's goal is to " + "y" * 50, "goal", "goal"),
            "I want to " + "w" * 50: ("The user wants to " + "w" * 50, "goal", "wants"),
            "I want to learn Rust...": ("The user wants to learn Rust", "goal", "wants"),
            "I like   .": ("The user likes ", "preference", "likes"),
            "i want to \t !": ("The user wants to ", "goal", "wants"),
        }
        for words, (text, category, form) in said.items():
            facts = extraction.regex_fallback([{"role": "user", "content": words}])
            assert [(f.text, f.category) for f in facts] == [(text, category)], (words, facts)
            assert extraction.pattern_form(text, category) == form, (text, category)
        outside = [
            ("The user likes jazz.", "preference"),
            ("The user likes jazz", "fact"),
            ("The user likes ", "goal"),
            ("The user lives in A" + "b" * 31, "identity"),
            ("The user prefers " + "x" * 41, "preference"),
            ("The user likes " + "z" * 41, "preference"),
            ("The user's goal is to " + "y" * 51, "goal"),
            ("The user wants to " + "w" * 51, "goal"),
            ("The user lives in zip code 23456", "identity"),
            ("The user lives in Nantes near the Isle of Versailles", "identity"),
            ("The user likes  cats", "preference"),
            (" The user likes cats", "preference"),
            ("The user likes cats ", "preference"),
            ("The user loves cats", "preference"),
            ("The user prefers tea, then coffee", "preference"),
            ("The user's name is ana", "identity"),
            ("The user's name is Ana Maria Lopez", "identity"),
            (None, "identity"),
            ("The user likes jazz", None),
        ]
        for text, category in outside:
            assert extraction.pattern_form(text, category) is None, (text, category)
    finally:
        restore()


def test_db2_the_console_lists_exactly_the_drawn_facts_of_a_form_whole_by_form(tmp_path):
    world, facts = _pattern_world(tmp_path)
    odd = f"p1{_HIDDEN}\n@goal (2):"
    facts["odd"] = world.canonical.add("The user likes swing", "preference", source="auto-capture:c6", fact_id=odd)
    try:
        kinds, text = _said(world.session, "/set-aside-patterns")
    finally:
        world.restore()
    assert kinds == ["info"], (kinds, text)
    assert odd not in text and "p1\\u200b\\n@goal (2):" in text, "an id is written on one line, escaped"
    shown = [name for name, record in facts.items() if record.text.replace(_HIDDEN, "\\u200b") in text]
    assert shown == [*_LISTED, "odd"], (shown, text)
    groups = [line.split(" ", 1)[0] for line in text.splitlines() if line.startswith("@")]
    assert groups == ["@wants", "@likes", "@lives"], ("the order the forms first come", groups, text)
    likes = text.split("@likes", 1)[1].split("\n@", 1)[0]
    escaped = {name: facts[name].text.replace(_HIDDEN, "\\u200b") for name in ("jazz", "hidden", "yet", "odd")}
    assert all(line in likes for line in escaped.values()), text
    assert _HIDDEN not in text and "ja\\u200bzz bands" in text, "a hidden character is written as its escape"
    for name in _NOT_LISTED:
        assert facts[name].text not in text, (name, text)
    for name in ("lyon", "yet"):
        line = next(line for line in text.splitlines() if facts[name].text in line)
        assert "old capture" in line, ("a capture from before it named its conversation is marked", line)
    assert "old capture" not in next(line for line in text.splitlines() if facts["jazz"].text in line)
    listed = _shown(facts, (*_LISTED, "odd"), {**_FORMS, "odd": "likes"})
    assert _list_digest(listed)[:16] in text, "the list's digest, to type back"
    assert "the store cannot tell" in text and "never becomes yours" in text, text
    assert "nothing goes that you do not name" in text.lower(), text


def test_db3_only_the_facts_named_go(tmp_path):
    world, facts = _pattern_world(tmp_path)
    try:
        # The user corrects an old capture as the edit route does: its claim takes nothing (a capture from before it
        # named its conversation is never claimed), its text changes, its source stays: it is listed, and stays
        # unless named.
        yet = facts["yet"]
        assert world.store.claim(yet.id, "manual") is False, "control: an old capture is never claimed"
        assert world.store.update(yet.id, text="The user likes swing")
        facts["yet"] = world.canonical.get(yet.id)
        assert facts["yet"].source == "auto-capture" and facts["yet"].text == "The user likes swing"
        digest = _list_digest(_shown(facts))[:16]
        line = (f"/set-aside-patterns {digest} @likes -{facts['yet'].id} {facts['jazz'].id} -{facts['jazz'].id} "
                f"{facts['rust'].id}")
        kinds, text = _said(world.session, line)
        assert kinds == ["info"] and "set aside 2 fact(s)" in text, (kinds, text)
        for name in ("hidden", "rust"):
            assert not _active(world, facts[name].id), name
            assert facts[name].id not in world.layer.items, f"{name}: its vector dropped with it"
        for name in ("yet", "jazz", "lyon", *_NOT_LISTED[:-5]):
            assert _active(world, facts[name].id), f"{name} was not named, or kept: it stays"
        assert world.store.restore(facts["hidden"].id), "each comes back from the trash"
        back = world.canonical.get(facts["hidden"].id)
        assert back.active and not back.endorsed, "restored, it waits for an adoption again"
    finally:
        world.restore()


def test_db4_a_list_changed_since_it_was_shown_is_refused(tmp_path):
    for change in ("added", "changed", "gone"):
        world, facts = _pattern_world(tmp_path / change)
        try:
            digest = _list_digest(_shown(facts))[:16]
            assert digest in _said(world.session, "/set-aside-patterns")[1], "control: the digest shown"
            if change == "added":
                _write(world, "The user likes cumbia", "preference", "auto-capture:c9")
            elif change == "changed":
                assert world.canonical.update(facts["rust"].id, text="The user wants to learn Go")
            else:
                assert world.canonical.soft_delete(facts["lyon"].id)
            kinds, text = _said(world.session, f"/set-aside-patterns {digest} @likes {facts['rust'].id}")
            assert kinds == ["refusal"] and "/set-aside-patterns" in text, (change, kinds, text)
            kept = [name for name in _LISTED if not (change == "gone" and name == "lyon")]
            assert all(_active(world, facts[name].id) for name in kept), f"{change}: nothing moves"
        finally:
            world.restore()


def test_db5_what_names_nothing_the_list_holds_is_refused(tmp_path):
    world, facts = _pattern_world(tmp_path)
    try:
        digest = _list_digest(_shown(facts))
        wrong = "0" * 16 if not digest.startswith("0" * 16) else "1" * 16
        for line in (f"/set-aside-patterns {digest[:15]} @likes",
                     f"/set-aside-patterns {wrong} @likes",
                     f"/set-aside-patterns {digest[4:20]} @likes",
                     f"/set-aside-patterns {digest[:16]}",
                     f"/set-aside-patterns {digest[:16]} @goal",
                     f"/set-aside-patterns {digest[:16]} likes",
                     f"/set-aside-patterns {digest[:16]} {facts['tea'].id}",
                     f"/set-aside-patterns {digest[:16]} {facts['rust'].id} -{facts['jazz'].id}",
                     f"/set-aside-patterns {digest[:16]} @likes -{facts['tea'].id}"):
            kinds, text = _said(world.session, line)
            assert kinds == ["refusal"], (line, kinds, text)
            assert all(_active(world, facts[name].id) for name in _LISTED + ("tea",)), f"{line}: nothing moves"
    finally:
        world.restore()


class _Seam:
    """The coordinated store as the command reads and writes it. ``fail_on`` makes that fact's trash raise -- before
    the fact goes, or after (``late``: the trash written, the vector's drop failing); ``unreadable`` makes the read
    after a failure raise; ``refuse`` makes that fact's trash answer False; ``changed`` makes ``get`` read that fact as
    another process left it (None: erased); ``on_call`` runs at each list, read and trash."""

    def __init__(self, records, *, fail_on=None, late=False, unreadable=False, refuse=None, changed=None,
                 on_call=None):
        self.records = {record.id: record for record in records}
        self.trashed = []
        self.fail_on, self.late, self.unreadable, self.refuse = fail_on, late, unreadable, refuse
        self.changed = changed or {}
        self.on_call = on_call
        self.failed = False

    def list(self, *, active_only=True, order_by="created_at", descending=False, **_kwargs):
        if self.on_call is not None:
            self.on_call("list")
        return [record for record in self.records.values() if record.id not in self.trashed]

    def get(self, fact_id, *, user_id=None):
        if self.on_call is not None:
            self.on_call("get")
        if self.failed and self.unreadable:
            raise OSError("database is locked")
        record = self.records.get(fact_id)
        if record is None:
            return None
        if fact_id in self.changed:
            change = self.changed[fact_id]
            return None if change is None else SimpleNamespace(**{**vars(record), **change})
        return SimpleNamespace(**{**vars(record), "active": fact_id not in self.trashed})

    def soft_delete(self, fact_id, *, user_id=None):
        if self.on_call is not None:
            self.on_call("trash")
        if fact_id == self.refuse:
            return False
        if fact_id == self.fail_on and not self.late:
            self.failed = True
            raise OSError("disk I/O error")
        self.trashed.append(fact_id)
        if fact_id == self.fail_on:
            self.failed = True
            raise RuntimeError("the vector layer is down")
        return True


def _record(fact_id, text, category="preference", source_name="auto-capture:c1"):
    return SimpleNamespace(id=fact_id, text=text, category=category, source=source_name, active=True)


def _seamed(memory):
    loaded, restore = isolate(
        targets={"opti_oignon.memory.canonical_store": source("memory", "canonical_store.py"),
                 "opti_oignon.memory.dedup": source("memory", "dedup.py"),
                 _EXTRACTION: source("memory", "extraction.py"),
                 "opti_oignon.source_withdrawal": source("source_withdrawal.py"),
                 _SESSION: source("cli", "session.py")},
        seeded={"opti_oignon.db_encryption": ft._module("opti_oignon.db_encryption", SQLCIPHER_AVAILABLE=False,
                                                        get_encrypted_connection=ft._plain),
                "opti_oignon.user_isolation": SimpleNamespace(DEFAULT_LOCAL_USER="local",
                                                              effective_user_id=lambda u, s=True: "local")},
        packages=("opti_oignon.cli", "opti_oignon.memory"),
    )
    return loaded, loaded[_SESSION].ChatSession(memory=memory), restore


_THREE = [_record("f1", "The user likes jazz"), _record("f2", "The user likes opera"),
          _record("f3", "The user likes folk")]


def _digest_of(records):
    return _list_digest([("likes", record) for record in records])[:16]


def test_db6_a_store_that_fails_midway_counts_what_went():
    cases = (({"late": False}, ["f1"], "OSError", None),
             ({"late": True}, ["f1", "f2"], "RuntimeError", "fact f2 is in the trash now"),
             ({"late": True, "unreadable": True}, ["f1", "f2"], "RuntimeError", "fact f2: not known whether it went"))
    for options, trashed, error, where in cases:
        memory = _Seam(_THREE, fail_on="f2", **options)
        _loaded, session, restore = _seamed(memory)
        try:
            kinds, text = _said(session, f"/set-aside-patterns {_digest_of(_THREE)} @likes")
        finally:
            restore()
        assert memory.trashed == trashed, (options, memory.trashed)
        assert kinds == ["refusal"] and "set aside 1 fact(s)" in text and error in text, (options, kinds, text)
        assert (where in text) if where else ("f2" not in text.split("failed", 1)[1].split(":")[0]), (options, text)
    memory = _Seam(_THREE[:2], refuse="f2")
    _loaded, session, restore = _seamed(memory)
    try:
        kinds, text = _said(session, f"/set-aside-patterns {_digest_of(_THREE[:2])} @likes")
    finally:
        restore()
    assert memory.trashed == ["f1"] and kinds == ["info"] and "set aside 1 fact(s)" in text and "f2" in text, text


def test_db7_the_help_names_it_and_a_piped_line_is_refused():
    memory = _Seam(_THREE)
    _loaded, session, restore = _seamed(memory)
    try:
        kinds, text = _said(session, "/help")
        assert "/set-aside-patterns" in text, text
        session.pasted_input = True
        kinds, text = _said(session, f"/set-aside-patterns {_digest_of(_THREE)} @likes")
    finally:
        restore()
    assert kinds == ["refusal"] and memory.trashed == [], "a line read from a pipe is not the user's typing"


def test_db8_the_listing_the_check_each_read_and_each_trash_run_under_the_writes_lock_as_one_act():
    held = []
    box = {}

    def other_thread_can_write(when):
        if "lock" not in box:
            return
        lock = box["lock"]
        free = []

        def attempt():
            got = lock.acquire(blocking=False)
            free.append(got)
            if got:
                lock.release()

        thread = threading.Thread(target=attempt)
        thread.start()
        thread.join(5)
        held.append((when, not free[0], box["depth"]()))

    memory = _Seam(_THREE[:2], on_call=other_thread_can_write)
    loaded, session, restore = _seamed(memory)
    dedup = loaded["opti_oignon.memory.dedup"]
    entered = []
    held_lock = dedup.write_lock()
    box["lock"] = held_lock

    class _Counting:
        def __enter__(self):
            entered.append(1)
            return held_lock.__enter__()

        def __exit__(self, *exc):
            return held_lock.__exit__(*exc)

    box["depth"] = lambda: len(entered)
    dedup.write_lock = lambda: _Counting()
    try:
        kinds, text = _said(session, f"/set-aside-patterns {_digest_of(_THREE[:2])} @likes")
    finally:
        restore()
    assert kinds == ["info"] and memory.trashed == ["f1", "f2"], (kinds, text)
    assert [(when, locked) for when, locked, _depth in held] == [
        ("list", True), ("get", True), ("trash", True), ("get", True), ("trash", True)], held
    assert {depth for _when, _locked, depth in held} == {1}, ("one act: the lock taken once for all of it", held)


def test_db9_a_fact_another_process_changed_adopted_put_away_or_erased_stays_and_is_named():
    odd = f"f{_HIDDEN}\n2"
    records = [_record("f1", "The user likes jazz"), _record(odd, "The user likes opera")]
    for change in ({"text": "The user likes opera and ballet"}, {"source": "manual"}, {"active": False},
                   {"category": "fact"}, None):
        memory = _Seam(records, changed={odd: change})
        _loaded, session, restore = _seamed(memory)
        try:
            kinds, text = _said(session, f"/set-aside-patterns {_digest_of(records)} @likes")
        finally:
            restore()
        assert memory.trashed == ["f1"], (change, memory.trashed)
        assert kinds == ["info"] and "set aside 1 fact(s)" in text, (change, kinds, text)
        assert odd not in text and "f\\u200b\\n2" in text, ("named, on one line", change, text)


def test_db10_the_act_says_how_long_the_trash_keeps_a_fact(tmp_path):
    world, facts = _pattern_world(tmp_path)
    try:
        days = world.loaded["opti_oignon.memory.trash"].trash_days()
        kinds, text = _said(world.session, f"/set-aside-patterns {_list_digest(_shown(facts))[:16]} "
                                            f"{facts['yet'].id}")
    finally:
        world.restore()
    assert kinds == ["info"] and f"in the trash for {days} days" in text, (kinds, text)
    assert "waits for your adoption again" in text, text
