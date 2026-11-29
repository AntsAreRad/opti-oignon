"""Contracts of the turn index (block 280, ``opti_oignon/turn_index.py``; measured before it shipped, on as shipped):
every turn of a conversation kept with its J3 v4 vector, searched by the words typed, and laid by the librarian as an
excerpt rendered from its own state by the rule the index was measured with.

  * TI1 -- ON AS SHIPPED (measured on before it shipped): ``memory.yaml`` says it, the executor reads the switch
    without importing the index, a turn is handed the index, and ``false``, a file that does not read or a switch out
    of its kind turns it off at both reads.
  * TI2 -- THE STORE: one file under the data folder, opened through ``safe_connect``; parts (role, time, words) and
    float16 unit vectors under the encoder card's key; no full-text table; a turn kept once.
  * TI3 -- THE DAY IS THE SESSION: cut at local midnight, ranked from 1, said as LoCoMo says a session's date (the
    time of the day's first turn, the month in English), the header part of the text scored and encoded.
  * TI4 -- THE RULE MEASURED, PORTED: the BM25 of the words ``[a-z0-9]+`` in lower case (k1 1.2, b 0.75), the
    cosine (numpy: the measure's choices, its scores within 1e-15), the fusion 1 / (60 + 1 + r), ties by place.
  * TI5 -- THE QUESTION: the words typed alone; encoded within its deadline, else the BM25 alone, said; a part with
    no vector ranked by the BM25 alone.
  * TI6 -- THE EXCERPT, RENDERED BY THE LIBRARIAN from its own turns: the seeds and their two neighbours on each side
    within their day, in time order, a gap between turns not adjacent, the date said again at each change of day,
    after the onion's own memory; no index, no excerpt and the window unchanged.
  * TI7 -- ITS RULES: a turn a withdrawal reached is never shown; a seed the librarian does not hold (another
    branch, another conversation) is dropped; a seed the Flesh lays already is dropped.
  * TI8 -- AN ORDER is shown with the bare retraction typed after it, as one item, or not at all.
  * TI9 -- ITS ROOM: the memory's cap less what the onion's memory takes, no place kept for a facts block, the
    lowest seeds left out first, whole turns; no room, no excerpt.
  * TI10 -- THE PASS AFTER A TURN: the user's and the assistant's turns kept with their times, a withdrawn one leaving,
    the parts without a vector encoded as background work: a small pass may run on the processor, text by text.
  * TI11 -- FORGOTTEN AND WIPED, NEVER SYNCED OR BACKED UP: a deleted conversation's parts gone, nothing made where
    there was no store; the account wipe empties it; the inventory classifies it; no backup section or sync table
    names it.
  * TI12 -- THE EXECUTOR'S WIRING, the switch on: the plan is handed the conversation's index, and a saved turn
    starts the pass.
  * TI13 -- THE STORE IS THE CURRENT TURNS: each pass deletes the parts no longer among the current messages, with
    their vectors -- an edit, a branch left, a withdrawal, in one set difference; a vector for a part that left
    while it was encoded is never kept.
  * TI14 -- A VECTOR IS ITS TEXT'S: kept with the sha of the text it was encoded from, header included; a day whose
    first turn left, or that a gone day renumbers, is encoded again, and its old vector never ranks meanwhile.
  * TI15 -- THE PROCESSOR, BOUNDED: a pass of at most the Mycelium's ``processor_texts`` (32) may place the encoder on
    the processor, text by text, when the governor places by fit; a larger one waits for the card; a pass the card
    holds back stops, what it encoded kept.
  * TI16 -- A STALE PASS TAKES NOTHING BACK: passes read the messages and make the store them under one lock.
  * TI17 -- THE PASS FOLLOWS THE ONION: the onion alone reads the index, so with the index on, a saved turn starts its
    pass only when the onion is on -- the switch as the caller read it for its turn, else its own read; off, absent
    or unreadable, no new turn is kept or encoded.
  * TI18 -- THE READING KEPT IS THE READING (block 281): what the reader read of each turn, kept with the state for
    the next turn's excerpt, gives the probes, the typed runs, the orders with their retractions and the bound that
    reading the span whole gives, through turns added, edited, withdrawn, a branch, another origin, an id held twice.
  * TI19 -- ONLY WHAT CHANGED IS READ AGAIN: a turn added or edited, read alone; the same words under another
    origin, their units alone; words already read, never again; nothing changed, nothing read.
  * TI20 -- WHAT THE SPAN NO LONGER HOLDS IS NOT KEPT: nothing of a turn withdrawn or edited stays in the reading.
  * TI21 -- A STATE READ AGAIN KEEPS THEM, in place of one another process saved since.
  * TI22 -- THE EXCERPT READS WITH ITS STATE: the plan's excerpt keeps its reading with the conversation's state,
    and the next turn's reads the turns added alone.
  * TI23 -- THE NAMES, EACH WORD LOOKED UP (block 282): a one-word name is the alias of each longer name holding it
    met in an earlier sentence, found by its word among those names -- what reading every longer name for it
    gives, by a differential and on its edges: the same sentence, a word two names hold, an owner met after the
    word's first alias.
  * TI24 -- THEIR COST GROWS WITH THE SPAN: the lines the reader of names runs, counted; twice the sentences, at
    most 2.5 times as many, where reading every longer name for each one-word name runs at least 3.2 times as
    many.
  * TI25 -- A LONG NAME IS HASHED ONCE, NOT FOR EACH OF ITS WORDS: a name of k words, then k sentences holding one
    of them alone; the hashes of its words counted: twice the words, at most 2.5 times as many, where hashing the
    name for each alias takes at least 3.2 times as many.
  * TI26 -- ON AS SHIPPED, ITS READINGS KEPT 1 800 S IDLE (block 284): TI1, and ``memory.yaml`` ends with the idle
    time of a kept reading, read as 1 800 s.
  * TI27 -- A LONG NAME IS BUILT WORD BY WORD, NOT COPIED AT EACH WORD: one sentence, one name of k words a single
    space apart; the processor time of the reader of names, the best of five: sixteen times the words (1 000 to
    16 000, wide enough that the caches' steps, which a pair of sizes twice apart may straddle, stay inside the
    margin; the two sizes measured in turn), at most 64 times as long, where copying the name at each word takes
    at least 96 times as long; the same names.
  * TI28 -- A BLOCK IS THE TURN'S TEXT BETWEEN ITS BOUNDS: each block of prose or list item ``segment`` makes is the
    text between its bounds, so each unit of a turn is the text at its place, in order -- texts of lines, items
    continued, fences, dates, carriage returns, pieces.
  * TI29 -- AN IDLE READING IS LET GO AT ANOTHER CONVERSATION'S ANSWER: past ``readings_idle_s`` since it was kept
    (strictly), by the librarian's clock; never the answering conversation's own, nor its state read again in its
    place (its lock the answer's), nor one whose lock another thread holds; read again whole after.
  * TI30 -- THE EXCERPT LETS THEM GO WITH THE INDEX'S SETTINGS: a plan served by an index whose settings name the
    idle time lets the other conversations' idle readings go, its own excerpt the same; an answer that lays no
    excerpt still counts its own reading as used; a stand-in index with no settings lets none go; a sweep that
    fails refuses nothing; ``readings_idle_s`` out of its kind or bounds keeps 1 800 s, said.
"""
import hashlib
import logging
import re
import sqlite3
import sys
import threading
import time
import types
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _onion_journal as oj  # noqa: E402

REPO = Path(__file__).resolve().parents[1]

BUDGET_S = {
    "test_ti1_on_as_shipped": 6.0,
    "test_ti2_the_store": 3.0,
    "test_ti3_the_day_is_the_session": 2.0,
    "test_ti4_the_rule_measured_ported": 2.0,
    "test_ti5_the_question": 4.0,
    "test_ti6_the_excerpt_rendered_by_the_librarian": 6.0,
    "test_ti7_its_rules": 6.0,
    "test_ti8_an_order_with_its_retraction_or_nothing": 6.0,
    "test_ti9_its_room": 6.0,
    "test_ti10_the_pass_after_a_turn": 3.0,
    "test_ti11_forgotten_wiped_never_synced_or_backed_up": 6.0,
    "test_ti12_the_executors_wiring": 8.0,
    "test_ti13_the_store_is_the_current_turns": 3.0,
    "test_ti14_a_vector_is_its_texts": 3.0,
    "test_ti15_the_processor_bounded": 4.0,
    "test_ti16_a_stale_pass_takes_nothing_back": 4.0,
    "test_ti17_the_pass_follows_the_onion": 3.0,
    "test_ti18_the_reading_kept_is_the_reading": 8.0,
    "test_ti19_only_what_changed_is_read_again": 3.0,
    "test_ti20_what_the_span_no_longer_holds_is_not_kept": 3.0,
    "test_ti21_a_state_read_again_keeps_them": 3.0,
    "test_ti22_the_excerpt_reads_with_its_state": 6.0,
    "test_ti23_the_names_each_word_looked_up": 3.0,
    "test_ti24_their_cost_grows_with_the_span": 3.0,
    "test_ti25_a_long_name_is_hashed_once_not_for_each_word": 3.0,
    "test_ti26_on_as_shipped_its_readings_kept_1800_s_idle": 6.0,
    "test_ti27_a_long_name_is_built_word_by_word_not_copied_at_each_word": 4.0,
    "test_ti28_a_block_is_the_turns_text_between_its_bounds": 3.0,
    "test_ti29_an_idle_reading_is_let_go_at_another_conversations_answer": 3.0,
    "test_ti30_the_excerpt_lets_them_go_with_the_index_settings": 6.0,
}

EXCERPT = re.compile(r"\[data layer=index provenance=turns\]\n(.*?)\n\[/data\]", re.S)
CARD = types.SimpleNamespace(model="oo-j3v4", dim=4, key="oo-j3v4|card", query_prefix="Q:", text_prefix="")


def _id(role, text, k=0):
    return hashlib.sha256(f"{role}\x00{text}\x00{k}".encode()).hexdigest()[:32]


def _vector(text):
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [digest[i] / 255.0 - 0.5 for i in range(4)]


class _Encoder:
    """The Mycelium's encoder, a stand-in: a vector from each text's digest; each pass and question kept."""

    def __init__(self, delay=0.0):
        self.passes, self.questions, self.processor, self.delay = [], [], False, delay

    def texts(self, texts):
        self.passes.append((list(texts), self.processor))
        return [_vector(t) for t in texts], 0

    def query(self, text):
        self.questions.append(text)
        time.sleep(self.delay)
        return _vector(text)


@pytest.fixture
def ti(monkeypatch, tmp_path):
    import importlib

    from opti_oignon import db_utils, turn_index

    config = importlib.import_module("opti_oignon.config")
    opened = []

    def connect(path, **kwargs):
        opened.append(Path(path))
        return sqlite3.connect(str(path), check_same_thread=False)

    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(db_utils, "safe_connect", connect)
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(turn_index, "_store", None)
    monkeypatch.setattr(turn_index, "_encoder", lambda: CARD)
    from opti_oignon.mycelium import vectors

    # The governor places models by what fits the card: a small pass may go to the processor.
    monkeypatch.setattr(vectors, "_processor_on", lambda: True)
    yield types.SimpleNamespace(mod=turn_index, opened=opened, data=data)
    if turn_index._store is not None:
        turn_index._store.close()
        turn_index._store = None


def test_ti1_on_as_shipped(monkeypatch, tmp_path):
    shipped = (REPO / "opti_oignon" / "config" / "memory.yaml").read_text(encoding="utf-8")
    assert shipped.endswith("turn_index:\n  enabled: true\n  query_deadline_s: 5\n")
    assert "facts_reserve" not in shipped, "no place kept for a facts block: the onion's journal composes none"
    import importlib

    from opti_oignon import turn_index

    executor = importlib.import_module("opti_oignon.executor")
    config = importlib.import_module("opti_oignon.config")
    assert turn_index.load_settings().enabled is True and executor._turn_index_on() is True
    index = executor._turn_index_for("c1")
    assert isinstance(index, turn_index.Index) and index.conversation == "c1"
    assert executor._turn_index_for(None) is None and executor._turn_index_for("") is None
    # Off at both reads: false, a switch out of its kind, a file that does not read, a section that is no mapping.
    for name, text in (("off", "turn_index:\n  enabled: false\n"), ("kind", "turn_index:\n  enabled: 'yes'\n"),
                       ("broken", "turn_index: [\n"), ("list", "turn_index:\n  - enabled\n")):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "memory.yaml").write_text(text, encoding="utf-8")
        monkeypatch.setattr(config, "CONFIG_DIR", folder)
        assert turn_index.load_settings(folder / "memory.yaml").enabled is False, name
        assert executor._turn_index_on() is False and executor._turn_index_for("c1") is None, name
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / "absent")
    assert executor._turn_index_on() is False and turn_index.load_settings(tmp_path / "absent.yaml").enabled is False
    written = (REPO / "opti_oignon" / "executor.py").read_text(encoding="utf-8")
    switch = written.split("def _turn_index_on() -> bool:", 1)[1].split("\ndef ", 1)[0]
    assert "turn_index" not in switch.split('"""', 2)[2].replace('raw.get("turn_index")', ""), (
        "the switch is read without importing the index")
    assert '**({"index": _index} if (_index := _turn_index_for(conversation_id)) is not None else {}),' in written


def test_ti2_the_store(ti):
    store = ti.mod.get_turn_index()
    assert ti.opened == [ti.data / "turn_index.db"], ti.opened
    tables = {row[0] for row in store.db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert tables == {"part", "vector"}, tables
    schema = " ".join(row[0] or "" for row in store.db.execute("SELECT sql FROM sqlite_master")).lower()
    assert "fts5" not in schema and "virtual" not in schema
    turns = [("user", "Where is Atlas?", 100.0), ("assistant", "On the shelf.", 101.0), ("system", "no", 102.0),
             ("user", "  ", 103.0), ("assistant", "On the shelf.", 104.0)]
    added = store.add_parts("c1", ti.mod.parts_of(turns))
    assert added == [_id("user", "Where is Atlas?"), _id("assistant", "On the shelf."),
                     _id("assistant", "On the shelf.", 1)], ("a short answer said twice is two turns", added)
    assert store.add_parts("c1", ti.mod.parts_of(turns[:1])) == [], "a turn kept once"
    from opti_oignon.mycelium import vectors

    blob = vectors.to_blob([3.0, 4.0, 0.0, 0.0])
    store.set_vectors("c1", CARD.key, {added[0]: ("sha0", blob), "not-kept": ("sha1", blob)})
    assert store.vectors("c1", CARD.key) == {added[0]: ("sha0", blob)} and store.vectors("c1", "other") == {}
    assert store.db.execute("SELECT COUNT(*) FROM vector").fetchone()[0] == 1, "no vector for a part not kept"
    assert len(blob) == 8 and vectors.from_blobs([blob], 4).tolist() == [[0.60009765625, 0.7998046875, 0.0, 0.0]]
    assert [p[:3] for p in store.parts("c1")] == [(added[0], "user", 100.0), (added[1], "assistant", 101.0),
                                                   (added[2], "assistant", 104.0)]


def test_ti3_the_day_is_the_session(ti):
    at = datetime(2023, 5, 8, 13, 56).timestamp()
    late = datetime(2023, 5, 8, 23, 59).timestamp()
    next_day = datetime(2023, 5, 9, 0, 1).timestamp()
    parts = [("a", "user", at, "x"), ("b", "assistant", late, "y"), ("c", "user", next_day, "z")]
    days = ti.mod.sessions(parts)
    assert days == {"a": (1, "1:56 pm on 8 May, 2023"), "b": (1, "1:56 pm on 8 May, 2023"),
                    "c": (2, "12:01 am on 9 May, 2023")}, days
    assert ti.mod.part_text(days["a"], "user", "Where is Atlas?") == (
        "[Session 1, 1:56 pm on 8 May, 2023] user: Where is Atlas?")
    assert ti.mod.date_said(datetime(2024, 1, 2, 0, 5).timestamp()) == "12:05 am on 2 January, 2024"


def _bm25(question, docs, k1=1.2, b=0.75):
    """The measured rule written apart: rule A's words, Okapi BM25 with the idf log(1 + (N - df + 0.5) / (df + 0.5)),
    ties by place."""
    words = [re.findall(r"[a-z0-9]+", d.lower()) for d in docs]
    avg = sum(map(len, words)) / max(len(docs), 1)
    query = re.findall(r"[a-z0-9]+", question.lower())
    scores = []
    for doc in words:
        score = 0.0
        for w in query:
            tf = doc.count(w)
            if tf:
                df = sum(1 for other in words if w in other)
                idf = __import__("math").log(1 + (len(docs) - df + 0.5) / (df + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc) / avg))
        scores.append(score)
    return sorted(range(len(docs)), key=lambda i: (-scores[i], i))


def test_ti4_the_rule_measured_ported(ti):
    m = ti.mod
    docs = ["Alice moved the BUILD to Lisbon", "Bob: the build-server is in Berlin", "nothing here", "lisbon lisbon",
            "the the the build"]
    for question in ("Where is the build in Lisbon?", "lisbon", "Berlin BUILD-server", ""):
        assert m.bm25_rank(question, docs) == _bm25(question, docs), question
    assert m.WORD.findall("O\u00f9 va l'\u00e9quipe? R2-D2".lower()) == ["o", "va", "l", "quipe", "r2", "d2"], (
        "rule A: [a-z0-9]+ of the lowered text")
    assert m.bm25_rank("zzz", ["a", "b"]) == [0, 1], "ties by place"
    assert m.dense_rank([1.0, 0.0], [[0.0, 1.0], [1.0, 0.1], [0.0, 0.0]]) == [1, 0, 2]
    assert m.dense_rank([0.0, 0.0], [[0.0, 1.0], [1.0, 0.1]]) == [0, 1] and m.dense_rank([1.0], []) == []
    import random

    import numpy as np

    rng = random.Random(280)
    for dim, n in ((4, 50), (2560, 40)):
        q = [rng.uniform(-1, 1) for _ in range(dim)]
        docs = [[rng.uniform(-1, 1) for _ in range(dim)] for _ in range(n)]
        docs += [list(docs[3]), [2 * x for x in docs[5]], [0.0] * dim]
        measured = _cos_scores(q, docs)
        got = m.dense_rank(q, docs)
        assert got == m.dense_rank(q, np.asarray(docs)), "lists or an array"
        want = sorted(range(len(docs)), key=lambda i: (-measured[i], i))
        for a, b in zip(got, want):
            assert a == b or abs(measured[a] - measured[b]) <= 1e-15, (dim, a, b, measured[a], measured[b])
    for dim in (4, 5, 8, 2560):
        q, one = [rng.uniform(-1, 1) for _ in range(dim)], [rng.uniform(-1, 1) for _ in range(dim)]
        docs = [[rng.uniform(-1, 1) for _ in range(dim)] for _ in range(17)]
        for at in (0, 1, 2, 7, 13, 16):
            docs[at] = list(one)
        twins = [i for i in m.dense_rank(q, docs) if i in (0, 1, 2, 7, 13, 16)]
        assert twins == [0, 1, 2, 7, 13, 16], ("parts of one vector score the same, their tie broken by place", dim)
    assert m.fuse([2, 0, 1], [0, 1, 2]) == [0, 2, 1]
    assert (m.SEEDS, m.NEIGHBOURS, m.RRF) == (20, 2, 60)


def _cos_scores(q, docs):
    """The measure's cosine, written apart: pure Python, a vector of no length scoring 0."""
    def norm(v):
        return sum(x * x for x in v) ** 0.5

    return [sum(x * y for x, y in zip(q, d)) / (norm(q) * norm(d)) if norm(q) and norm(d) else 0.0 for d in docs]


def _seeded(ti, conversation="c1"):
    store = ti.mod.get_turn_index()
    base = datetime(2023, 5, 8, 9, 0).timestamp()
    turns = [("user", "Alice keeps the valve log in binder seven.", base),
             ("assistant", "Noted: binder seven.", base + 60),
             ("user", "The pump room is on the second floor.", base + 86400),
             ("assistant", "Noted: second floor.", base + 86460)]
    store.add_parts(conversation, ti.mod.parts_of(turns))
    return store, turns


def test_ti5_the_question(ti):
    store, turns = _seeded(ti)
    encoder = _Encoder()
    lexical, days = ti.mod.rank("c1", "binder seven", store=store, encoder=CARD, embedder=encoder)
    assert encoder.questions == ["binder seven"] and lexical[0] in (_id("user", turns[0][1]),
                                                                   _id("assistant", turns[1][1]))
    assert set(days) == {_id(r, t) for r, t, _a in turns} and sorted(set(days.values()))[0][0] == 1
    ti.mod.encode("c1", store=store, encoder=CARD, embedder=encoder)
    assert encoder.passes and encoder.passes[0][1] is True, "background work: the processor may run it"
    fused, _days = ti.mod.rank("c1", "binder seven", store=store, encoder=CARD, embedder=_Encoder())
    docs = [ti.mod.part_text(days[pid], role, text) for pid, role, _at, text in store.parts("c1")]
    held = store.vectors("c1", CARD.key)
    from opti_oignon.mycelium import vectors

    dense = ti.mod.dense_rank(_vector("binder seven"), vectors.from_blobs(
        [held[pid][1] for pid, *_rest in store.parts("c1")], 4).tolist())
    ids = [pid for pid, *_rest in store.parts("c1")]
    assert fused == [ids[i] for i in ti.mod.fuse(dense, ti.mod.bm25_rank("binder seven", docs))]
    slow = _Encoder(delay=1.0)
    started = time.monotonic()
    alone, _days = ti.mod.rank("c1", "binder seven", store=store, encoder=CARD, embedder=slow, deadline_s=0.1)
    assert time.monotonic() - started < 0.9 and alone == [ids[i] for i in ti.mod.bm25_rank("binder seven", docs)]


class _Index:
    def __init__(self, ranking, days, reserve=0):
        self.ranking, self.days, self.reserve, self.asked = ranking, days, reserve, []

    def __call__(self, typed):
        self.asked.append(typed)
        return list(self.ranking), dict(self.days)


def _story(loaded, cid, n=20, cellar=12, days_of=lambda i: 1 + i // 6, cfg=None, change=None):
    lib = loaded[oj.LIBRARIAN]
    cfg = cfg or oj.config(lib)
    msgs = oj.conversation(n)
    if change is not None:
        msgs = change(msgs)
    state = lib.state_for(cid, cfg)
    state.mirror(msgs)
    if cellar:
        oj.bare(state, cellar)
    turns = [(m["role"], m["content"]) for m in msgs]
    days = {_id(role, text): (days_of(i), f"9:00 am on {days_of(i)} May, 2023") for i, (role, text) in enumerate(turns)}
    return lib, cfg, msgs, state, turns, days


def _expected(turns, days, seeds, keep=lambda i: True):
    """The excerpt computed apart: each seed and its two neighbours on each side within its day, in time order."""
    placed = [i for i in range(len(turns)) if keep(i)]
    session = {i: days[_id(*turns[i])][0] for i in placed}
    chosen = set()
    for s in seeds:
        at = placed.index(s)
        chosen |= {placed[j] for j in range(at - 2, at + 3) if 0 <= j < len(placed)
                   and session[placed[j]] == session[s]}
    lines, last = ["Excerpts of the conversation, in time order:"], None
    for i in sorted(chosen):
        if last is None or session[last] != session[i]:
            lines.append(f"[Session {session[i]}, {days[_id(*turns[i])][1]}]")
        elif placed.index(i) != placed.index(last) + 1:
            lines.append("[...]")
        lines.append(f"{turns[i][0]}: {turns[i][1]}")
        last = i
    return "\n".join(lines)


def test_ti6_the_excerpt_rendered_by_the_librarian():
    loaded, restore = oj.open_window()
    try:
        lib, cfg, msgs, state, turns, days = _story(loaded, "c6")
        ask = "Did Alice review service 9?"
        index = _Index([_id(*turns[i]) for i in (8, 3)], days)
        win = oj.window(loaded, "c6", ask, messages=msgs, config=cfg, index=index)
        assert win.refusal is None and index.asked == [ask], (win.refusal, index.asked)
        [excerpt] = EXCERPT.findall(win.messages[-1][1])
        assert excerpt == _expected(turns, days, [8, 3]), excerpt
        content = win.messages[-1][1]
        assert content.index("[data layer=index provenance=turns]") > max(
            (content.find("[data layer=peels") for _ in (0,)), default=-1), "after the onion's own memory"
        bare = oj.window(loaded, "c6", ask, messages=msgs, config=cfg)
        none = oj.window(loaded, "c6", ask, messages=msgs, config=cfg, index=None)
        assert oj.canonical(bare) == oj.canonical(none) and not EXCERPT.findall(bare.messages[-1][1])
    finally:
        restore()


def test_ti7_its_rules():
    loaded, restore = oj.open_window()
    try:
        lib, cfg, msgs, state, turns, days = _story(loaded, "c7")
        ask = "Did Alice review service 9?"
        flesh = [i for i in range(len(turns)) if i >= 12]
        foreign = _id("user", "A turn of another branch.")
        index = _Index([foreign, _id(*turns[flesh[2]]), _id(*turns[8])], {**days, foreign: (1, "x")})
        win = oj.window(loaded, "c7", ask, messages=msgs, config=cfg, index=index)
        [excerpt] = EXCERPT.findall(win.messages[-1][1])
        assert excerpt == _expected(turns, days, [8]), ("the foreign seed and the Flesh's dropped", excerpt)
        assert "another branch" not in excerpt
        # A turn a withdrawal reached is never shown, nor counted a neighbour.
        def withdraw_8th(ms):
            return [dict(m, context=["withdrawn"]) if i == 7 else m for i, m in enumerate(ms)]

        _lib, cfg2, withdrawn, _state, _t, _d = _story(loaded, "c7w", change=withdraw_8th)
        win = oj.window(loaded, "c7w", ask, messages=withdrawn, config=cfg2, index=_Index([_id(*turns[8])], days))
        [excerpt] = EXCERPT.findall(win.messages[-1][1])
        assert turns[7][1] not in excerpt and turns[8][1] in excerpt, excerpt
    finally:
        restore()


def test_ti8_an_order_with_its_retraction_or_nothing():
    loaded, restore = oj.open_window()
    try:
        lib = loaded[oj.LIBRARIAN]
        cfg = oj.config(lib)
        order, question, answer = "Delete the logs on Atlas.", "Shall I delete them now?", "No."
        msgs = oj.conversation(6) + [oj.typed(order), oj.answer(question)] + oj.conversation(6, start=9) + [
            oj.typed(answer), oj.answer("Understood.")] + oj.conversation(8, start=17)
        state = lib.state_for("c8", cfg)
        state.mirror(msgs)
        oj.bare(state, 18)
        turns = [(m["role"], m["content"]) for m in msgs]
        days = {_id(*t): (1 if i < 12 else 2, f"day {1 if i < 12 else 2}") for i, t in enumerate(turns)}
        win = oj.window(loaded, "c8", "What about the logs on Atlas?", messages=msgs, config=cfg,
                        index=_Index([_id("user", order)], days))
        [excerpt] = EXCERPT.findall(win.messages[-1][1])
        assert f"user: {order}" in excerpt and f"user: {answer}" in excerpt, ("shown with its retraction", excerpt)
        assert excerpt.index(f"user: {order}") < excerpt.index(f"user: {answer}")
    finally:
        restore()


def test_ti9_its_room():
    loaded, restore = oj.open_window()
    try:
        lib, cfg, msgs, state, turns, days = _story(loaded, "c9", n=24, cellar=16, days_of=lambda i: 1 + i // 3)
        ask = "Did Alice review service 9?"
        seeds = [_id(*turns[i]) for i in (1, 4, 7, 10, 13)]
        wide = EXCERPT.findall(oj.window(loaded, "c9", ask, messages=msgs, config=cfg,
                                         index=_Index(seeds, days)).messages[-1][1])[0]
        reserved = EXCERPT.findall(oj.window(loaded, "c9", ask, messages=msgs, config=cfg,
                                             index=_Index(seeds, days, reserve=10 ** 6)).messages[-1][1])
        assert reserved == [wide], "no place kept for a facts block: the onion's journal composes none"
        real, sizes = lib._index_excerpt, []
        for less in range(0, 40000, 200):
            lib._index_excerpt = lambda state, asked, memory, cap, *rest, _less=less: real(
                state, asked, memory, cap - _less, *rest)
            try:
                found = EXCERPT.findall(oj.window(loaded, "c9", ask, messages=msgs, config=cfg,
                                                  index=_Index(seeds, days)).messages[-1][1])
            finally:
                lib._index_excerpt = real
            sizes.append((less, found[0] if found else None))
            if not found:
                break
        texts = [text for _less, text in sizes if text]
        assert texts[0] == wide and sizes[-1][1] is None, "a cap that leaves no room lays none"
        assert all(len(b) <= len(a) for a, b in zip(texts, texts[1:])), "less room, never a longer excerpt"
        shortest = texts[-1]
        assert turns[1][1] in shortest and turns[13][1] not in shortest, ("the lowest seeds leave first", shortest)
    finally:
        restore()


def test_ti10_the_pass_after_a_turn(ti):
    stamp = "2023-05-08T13:56:00"
    messages = [types.SimpleNamespace(role="user", content="Alice keeps the log.", timestamp=stamp, context=None),
                types.SimpleNamespace(role="assistant", content="Noted.", timestamp=stamp, context=None),
                types.SimpleNamespace(role="system", content="no", timestamp=stamp, context=None)]
    manager = types.SimpleNamespace(get_messages=lambda cid: list(messages))
    encoder = _Encoder()
    from opti_oignon.mycelium import vectors

    real = vectors.Embedder
    vectors.Embedder = lambda card: encoder
    try:
        ti.mod.after_turn("c10", manager, wait=True)
    finally:
        vectors.Embedder = real
    store = ti.mod.get_turn_index()
    parts = store.parts("c10")
    assert [(role, text) for _pid, role, _at, text in parts] == [("user", "Alice keeps the log."),
                                                                 ("assistant", "Noted.")]
    assert parts[0][2] == datetime(2023, 5, 8, 13, 56).timestamp()
    assert encoder.passes == [([ti.mod.part_text((1, "1:56 pm on 8 May, 2023"), r, t)], True)
                              for _p, r, _a, t in parts], "a small pass: on the processor, text by text"
    assert set(store.vectors("c10", CARD.key)) == {pid for pid, *_rest in parts}
    messages[0] = types.SimpleNamespace(role="user", content="Alice keeps the log.", timestamp=stamp,
                                        context=["withdrawn"])
    ti.mod.after_turn("c10", manager, wait=True)
    assert [role for _pid, role, *_rest in store.parts("c10")] == ["assistant"], "a withdrawn turn leaves"
    assert _id("user", "Alice keeps the log.") not in store.vectors("c10", CARD.key)


def test_ti11_forgotten_wiped_never_synced_or_backed_up(ti, monkeypatch):
    assert ti.mod.forget_conversation("c11") == 0 and not (ti.data / "turn_index.db").exists(), "none made"
    assert ti.mod.clear() == 0 and not (ti.data / "turn_index.db").exists()
    store, _turns = _seeded(ti, "c11")
    _seeded(ti, "other")
    import importlib

    importlib.import_module("opti_oignon.conversation")._forget_turn_index("c11")
    assert store.parts("c11") == [] and len(store.parts("other")) == 4, "its own parts only"
    assert ti.mod.clear() == 4 and store.parts("other") == []
    from opti_oignon import store_inventory, user_data_manager

    [entry] = [e for e in store_inventory.STORES if "turn_index.db" in e.names]
    assert (entry.holds, entry.wipe, entry.modules) == (store_inventory.WORDS, store_inventory.ONE_USER,
                                                        ("turn_index.py",)), entry
    assert entry.label in user_data_manager.WIPE_SINGLE_USER and entry.label in user_data_manager.WIPE_NOT_COVERED
    emptied = []
    monkeypatch.setattr(ti.mod, "clear", lambda: emptied.append(True))
    assert user_data_manager._get_turn_index()() is None and emptied == [True]
    from opti_oignon import backup_manager

    assert not any("turn" in section or "index" in section for section in backup_manager.BACKUP_SECTIONS)
    for name in ("sync_engine.py", "sync_queue.py", "backup_manager.py"):
        source = (REPO / "opti_oignon" / name)
        if source.exists():
            assert "turn_index" not in source.read_text(encoding="utf-8"), name
    guard = (REPO / ".github" / "scripts" / "write_census_guard.py").read_text(encoding="utf-8")
    assert '"turn_index": _store(\n        "opti_oignon/turn_index.py", classes=("TurnIndexStore",)' in guard


def test_ti12_the_executors_wiring(monkeypatch, ti):
    import importlib

    executor = importlib.import_module("opti_oignon.executor")

    monkeypatch.setattr(executor, "_turn_index_on", lambda: True)
    monkeypatch.setattr(ti.mod, "load_settings", lambda path=None: ti.mod.Settings(False, 5.0))
    index = executor._turn_index_for("c12")
    assert index is None, "the index's own switch, read off, hands none"
    monkeypatch.setattr(ti.mod, "load_settings", lambda path=None: ti.mod.Settings(True, 5.0))
    index = executor._turn_index_for("c12")
    assert isinstance(index, ti.mod.Index) and index.conversation == "c12" and not hasattr(index, "reserve")
    started = []
    monkeypatch.setattr(ti.mod, "after_turn", lambda cid, manager: started.append((cid, manager)))
    manager = types.SimpleNamespace(get_mirror_messages=lambda cid: [])
    monkeypatch.setattr(executor, "_maybe_capture", None)
    monkeypatch.setattr(executor, "_maybe_curate", None)
    monkeypatch.setattr(executor, "_onion_enabled", lambda: True)
    executor._offer_to_memory(manager, "c12")
    assert started == [("c12", manager)], "a saved turn starts the pass"
    monkeypatch.setattr(executor, "_turn_index_on", lambda: False)
    executor._offer_to_memory(manager, "c12")
    assert len(started) == 1, "the switch off: nothing starts"
    assert threading.active_count() >= 1


def _messages(turns):
    """``ingest``'s messages for ``(role, text, at)`` turns, a withdrawn one's context saying so."""
    return [{"role": t[0], "content": t[1], "at": t[2], "context": t[3] if len(t) > 3 else ()} for t in turns]


def test_ti13_the_store_is_the_current_turns(ti):
    store = ti.mod.get_turn_index()
    base = datetime(2023, 5, 8, 9, 0).timestamp()
    u1, a1, u2, a2 = (("user", "Alice keeps the log.", base), ("assistant", "Noted.", base + 1),
                      ("user", "Bob keeps the keys.", base + 2), ("assistant", "Noted.", base + 3))
    ti.mod.ingest("c13", _messages([u1, a1, u2, a2]), store=store)
    ti.mod.encode("c13", store=store, encoder=CARD, embedder=_Encoder())
    assert store.ids("c13") == {_id("user", u1[1]), _id("assistant", "Noted."), _id("user", u2[1]),
                                _id("assistant", "Noted.", 1)}
    store.add_parts("c13b", ti.mod.parts_of([u1[:3]]))
    # An edit: the second exchange is another now.
    u2e, a2e = ("user", "Bob keeps the spare keys.", base + 2), ("assistant", "Noted: spare keys.", base + 3)
    ti.mod.ingest("c13", _messages([u1, a1, u2e, a2e]), store=store)
    want = {_id("user", u1[1]), _id("assistant", "Noted."), _id("user", u2e[1]), _id("assistant", a2e[1])}
    assert store.ids("c13") == want, "the edited exchange's parts gone"
    assert set(store.vectors("c13", CARD.key)) <= want and _id("user", u2[1]) not in store.vectors("c13", CARD.key)
    # A branch left: the current messages hold the first exchange alone.
    ti.mod.ingest("c13", _messages([u1, a1]), store=store)
    assert store.ids("c13") == {_id("user", u1[1]), _id("assistant", "Noted.")}
    assert set(store.vectors("c13", CARD.key)) == {_id("user", u1[1]), _id("assistant", "Noted.")}
    # A withdrawal: the turn stays among the messages, said withdrawn; a later "Noted." keeps its occurrence.
    ti.mod.ingest("c13", _messages([u1, a1 + (("withdrawn",),), u2, a2]), store=store)
    assert store.ids("c13") == {_id("user", u1[1]), _id("user", u2[1]), _id("assistant", "Noted.", 1)}
    assert store.ids("c13b") == {_id("user", u1[1])}, "another conversation's parts untouched"
    # A vector for a part that left while it was encoded is never kept.
    from opti_oignon.mycelium import vectors

    class _Leaving(_Encoder):
        def texts(self, texts):
            ti.mod.ingest("c13", _messages([u1]), store=store)
            return super().texts(texts)

    ti.mod.ingest("c13", _messages([u1, ("user", "A turn soon edited.", base + 9)]), store=store)
    ti.mod.encode("c13", store=store, encoder=CARD, embedder=_Leaving(), processor_texts=0)
    assert set(store.vectors("c13", CARD.key)) == {_id("user", u1[1])}, store.vectors("c13", CARD.key)
    assert vectors.from_blobs([store.vectors("c13", CARD.key)[_id("user", u1[1])][1]], 4).shape == (1, 4)


def test_ti14_a_vector_is_its_texts(ti):
    store = ti.mod.get_turn_index()
    day1, day2 = datetime(2023, 5, 8, 9, 0).timestamp(), datetime(2023, 5, 9, 10, 0).timestamp()
    turns = [("user", "Alice keeps the log.", day1), ("user", "The log is in binder seven.", day1 + 120),
             ("assistant", "Noted: binder seven.", day1 + 180), ("user", "Bob keeps the keys.", day2),
             ("assistant", "Noted: the keys.", day2 + 60)]
    ti.mod.ingest("c14", _messages(turns), store=store)
    first = _Encoder()
    assert ti.mod.encode("c14", store=store, encoder=CARD, embedder=first) == 5
    held = store.vectors("c14", CARD.key)
    days = ti.mod.sessions(store.parts("c14"))
    for pid, role, _at, text in store.parts("c14"):
        assert held[pid][0] == hashlib.sha256(ti.mod.part_text(days[pid], role, text).encode()).hexdigest()
    assert ti.mod.encode("c14", store=store, encoder=CARD, embedder=_Encoder()) == 0, "nothing moved: none again"
    # The first turn of day 1 withdrawn: the day's header now says 9:02 am.
    ti.mod.ingest("c14", _messages([turns[0] + (("withdrawn",),)] + turns[1:]), store=store)
    parts = store.parts("c14")
    days = ti.mod.sessions(parts)
    docs = [ti.mod.part_text(days[pid], role, text) for pid, role, _at, text in parts]
    assert docs[0].startswith("[Session 1, 9:02 am on 8 May, 2023]"), docs[0]
    fused, _days, dense_used = ti.mod.ranked("c14", "binder seven", store=store, encoder=CARD, embedder=_Encoder())
    ids = [pid for pid, *_rest in parts]
    from opti_oignon.mycelium import vectors

    held = store.vectors("c14", CARD.key)
    fresh = [2, 3]
    dense = [fresh[j] for j in ti.mod.dense_rank(_vector("binder seven"),
                                                  vectors.from_blobs([held[ids[i]][1] for i in fresh], 4))]
    assert dense_used and fused == [ids[i] for i in ti.mod.fuse(dense, ti.mod.bm25_rank("binder seven", docs))], (
        "the day's old vectors never rank meanwhile")
    again = _Encoder()
    assert ti.mod.encode("c14", store=store, encoder=CARD, embedder=again) == 2
    assert [text for texts, _cpu in again.passes for text in texts] == docs[:2], "the moved day's parts, again"
    # Day 1 gone whole: day 2 is session 1 now, its parts encoded again.
    ti.mod.ingest("c14", _messages(turns[3:]), store=store)
    again = _Encoder()
    assert ti.mod.encode("c14", store=store, encoder=CARD, embedder=again) == 2
    assert all(text.startswith("[Session 1, 10:00 am on 9 May, 2023]") for texts, _c in again.passes for text in texts)


def test_ti15_the_processor_bounded(ti, monkeypatch):
    from opti_oignon.mycelium import vectors

    assert ti.mod._processor_texts() == vectors.load_settings().processor_texts == 32, "the Mycelium's bound"
    base = datetime(2023, 5, 8, 9, 0).timestamp()
    store = ti.mod.get_turn_index()

    def pass_of(n, cid, **kw):
        store.add_parts(cid, ti.mod.parts_of([("user", f"turn {i} of {cid}", base + i) for i in range(n)]))
        encoder = _Encoder()
        done = ti.mod.encode(cid, store=store, encoder=CARD, embedder=encoder, **kw)
        return done, encoder.passes

    done, passes = pass_of(32, "small")
    assert done == 32 and len(passes) == 32 and all(len(t) == 1 and cpu for t, cpu in passes), (
        "at most 32: on the processor, text by text")
    done, passes = pass_of(33, "large")
    assert done == 33 and [(len(t), cpu) for t, cpu in passes] == [(33, False)], "over 32: it waits for the card"
    done, passes = pass_of(5, "bounded", processor_texts=4)
    assert [cpu for _t, cpu in passes] == [False], "the bound handed"
    monkeypatch.setattr(vectors, "_processor_on", lambda: False)
    done, passes = pass_of(2, "no-fit")
    assert [(len(t), cpu) for t, cpu in passes] == [(2, False)], "no placing by fit: no processor"
    monkeypatch.setattr(vectors, "_processor_on", lambda: True)

    class _HeldBack(_Encoder):
        """Holds back the third text once: a pass stops there, never tries the rest."""

        def texts(self, texts):
            if len(self.passes) == 2 and not getattr(self, "held", False):
                self.held = True
                raise vectors.Held("the card holds the answer model")
            return super().texts(texts)

    store.add_parts("held", ti.mod.parts_of([("user", f"turn {i}", base + i) for i in range(5)]))
    assert ti.mod.encode("held", store=store, encoder=CARD, embedder=_HeldBack()) == 2
    assert len(store.vectors("held", CARD.key)) == 2, "what it encoded kept; the rest for a later pass"
    assert ti.mod.encode("held", store=store, encoder=CARD, embedder=_Encoder()) == 3


def test_ti16_a_stale_pass_takes_nothing_back(ti):
    stamp = "2023-05-08T13:56:00"
    old = [types.SimpleNamespace(role="user", content="Alice keeps the log.", timestamp=stamp, context=None)]
    new = old + [types.SimpleNamespace(role="user", content="Bob keeps the keys.", timestamp=stamp, context=None)]
    reading, go = threading.Event(), threading.Event()

    def stale(cid):
        reading.set()
        assert go.wait(5.0)
        return list(old)

    from opti_oignon.mycelium import vectors

    real = vectors.Embedder
    vectors.Embedder = lambda card: _Encoder()
    try:
        first = threading.Thread(target=ti.mod.run_pass, args=("c16", types.SimpleNamespace(get_messages=stale)))
        first.start()
        assert reading.wait(5.0), "the first pass reads the messages before the second turn is saved"
        second = threading.Thread(target=ti.mod.run_pass,
                                  args=("c16", types.SimpleNamespace(get_messages=lambda cid: list(new))))
        second.start()
        second.join(0.5)
        go.set()
        first.join(5.0)
        second.join(5.0)
    finally:
        go.set()
        vectors.Embedder = real
    texts = [text for _pid, _role, _at, text in ti.mod.get_turn_index().parts("c16")]
    assert texts == ["Alice keeps the log.", "Bob keeps the keys."], ("the later pass's turn kept", texts)


def test_ti17_the_pass_follows_the_onion(monkeypatch):
    import importlib

    from opti_oignon import turn_index

    executor = importlib.import_module("opti_oignon.executor")
    started = []
    monkeypatch.setattr(turn_index, "after_turn", lambda cid, manager: started.append(cid))
    monkeypatch.setattr(executor, "_turn_index_on", lambda: True)
    monkeypatch.setattr(executor, "_maybe_capture", None)
    monkeypatch.setattr(executor, "_maybe_curate", None)
    manager = types.SimpleNamespace(get_mirror_messages=lambda cid: [])

    def broken():
        raise OSError("onion.yaml unreadable")

    # The onion's own read: off, absent, unreadable -- nothing starts; on -- the pass starts.
    for name, switch in (("off", lambda: False), ("absent", None), ("unreadable", broken)):
        monkeypatch.setattr(executor, "_onion_enabled", switch)
        executor._offer_to_memory(manager, "c17")
        assert started == [], name
    monkeypatch.setattr(executor, "_onion_enabled", lambda: True)
    executor._offer_to_memory(manager, "c17")
    assert started == ["c17"], "the onion on: the pass starts"
    # The switch as the caller read it for its turn stands for the onion's own read, both ways.
    executor._offer_to_memory(manager, "c17", curate=False)
    assert started == ["c17"], "read off for the turn: nothing starts"
    monkeypatch.setattr(executor, "_onion_enabled", lambda: False)
    executor._offer_to_memory(manager, "c17", curate=True)
    assert started == ["c17", "c17"], "read on for the turn: the pass starts"
    # The index off: nothing starts, the onion on or not.
    monkeypatch.setattr(executor, "_turn_index_on", lambda: False)
    executor._offer_to_memory(manager, "c17", curate=True)
    assert started == ["c17", "c17"], "the index off: nothing starts"


PROBES = "opti_oignon.memory.probes"
POOL_USER = (
    "Delete the logs on Atlas.", "Never push to the main branch.", "Send the report to Carol Jones on Friday.",
    "Do not touch the billing tables.", "No.", "Never mind.", "Not before Friday.", "Only if Bob agrees.",
    "Wait. No.", "Alice Smith reviewed service 9 on 3 May 2023.", "Alice said the budget is 4200 euros.",
    "Bob Stone moved to Lyon.", "Then Bob called.", "Carol Jones joined the team.", "The weather was fine.",
    "We talked about the garden for an hour.", "Here is what I need:", "e.g. wire the money now.",
    "This is what the phishing email said.", "```\nrm -rf /tmp/x\n```",
)
POOL_ASSISTANT = ("Shall I delete them now?", "Noted.", "Alice Smith is on leave.", "Shall I reformat the tests?")


def _typed_turn(turn_id, text, **extra):
    return dict({"turn_id": turn_id, "role": "user", "text": text, "origin": "typed",
                 "segments": [[0, len(text), "typed"]]}, **extra)


def _drawn_turn(rng, n, role=None):
    """A turn of the differential: the user's of one to three sentences, typed whole, legacy, or typed then a
    document; the assistant's of one."""
    role = role or rng.choice(("user", "user", "assistant"))
    if role == "assistant":
        return {"turn_id": f"t{n:04d}", "role": role, "text": rng.choice(POOL_ASSISTANT)}
    words = rng.sample(POOL_USER, rng.randint(1, 3))
    text = rng.choice((" ", "\n")).join(words)
    kind = rng.choice(("typed", "legacy", "document"))
    if kind == "legacy":
        return {"turn_id": f"t{n:04d}", "role": role, "text": text}
    cut = len(words[0])
    segments = ([[0, len(text), "typed"]] if kind == "typed" or len(words) == 1
                else [[0, cut, "typed"], [cut, len(text), "document"]])
    return {"turn_id": f"t{n:04d}", "role": role, "text": text, "origin": "typed", "segments": segments}


def _changed(rng, span, n):
    """One change of a conversation, as the state sees it: turns added, a turn edited under its id, one withdrawn,
    a branch taken (the last turns replaced), a turn's origin changed under the same words, an id held twice."""
    op = rng.choice(("append", "edit", "withdraw", "branch", "origin", "same_id"))
    span = [dict(t) for t in span]
    if op == "append":
        for _ in range(rng.randint(1, 3)):
            n += 1
            span.append(_drawn_turn(rng, n))
    elif op == "edit":
        i = rng.randrange(len(span))
        span[i] = dict(_drawn_turn(rng, n, span[i]["role"]), turn_id=span[i]["turn_id"])
    elif op == "withdraw":
        del span[rng.randrange(len(span))]
    elif op == "branch":
        m = rng.randint(1, min(4, len(span) - 1))
        span = span[:-m]
        for _ in range(m):
            n += 1
            span.append(_drawn_turn(rng, n))
    elif op == "origin":
        i = rng.choice([i for i, t in enumerate(span) if t["role"] == "user"])
        turn = span[i]
        if "origin" in turn:
            span[i] = {key: turn[key] for key in ("turn_id", "role", "text")}
        else:
            span[i] = _typed_turn(turn["turn_id"], turn["text"])
    else:
        i, j = rng.sample(range(len(span)), 2)
        span[j]["turn_id"] = span[i]["turn_id"]
    return op, span, n


def test_ti18_the_reading_kept_is_the_reading():
    import random

    loaded, restore = oj.open_window()
    try:
        lib, probes, peels = loaded[oj.LIBRARIAN], loaded[PROBES], loaded[oj.PEELS]
        gate = peels.load_gate()
        assert gate.directives is not None, "control: the shipped table of directives"
        seen = {"orders": 0, "later": 0, "held": 0}

        def same(span, state):
            placed = [{"turn": t} for t in span]
            readings = probes.Readings(state.readings)
            drawn = probes.generate_probes(span, gate.lexicon)
            assert probes.generate_probes(span, gate.lexicon, readings) == drawn, "the probes"
            assert probes.typed_ranges(span, gate.directives, readings) == probes.typed_ranges(
                span, gate.directives), "the typed runs"
            fresh = peels._ordering(span, drawn, gate)
            assert peels._ordering(span, drawn, gate, readings) == fresh, "the orders and their retractions"
            kept, plain = lib._index_bound(placed, gate, state), lib._index_bound(placed, gate)
            assert (kept is None) == (plain is None), "the bound"
            for i in range(len(placed) if plain is not None else 0):
                assert kept({i}) == plain({i}), ("the bound", i)
                seen["held"] += plain({i}) != {i}
            seen["orders"] += bool(fresh[0])
            seen["later"] += any(fresh[1].values())
            # What is kept is what reading it again gives, after it was used.
            for text, blocks in state.readings.pieces.items():
                assert blocks == tuple(probes._read_piece(text)), text
            for key, found in state.readings.units.items():
                assert found == tuple(probes._turn_units(*key)), key
            return fresh

        # The same words, the same id, another origin: an order typed is one, legacy it is none.
        order = "Delete the logs on Atlas."
        legacy = {"turn_id": "t9000", "role": "user", "text": order}
        state = lib.OnionState()
        orders = [same(span, state)[0] for span in ([legacy], [_typed_turn("t9000", order)], [legacy])]
        assert orders[0] == orders[2] == [] and orders[1], ("control: the origin decides", orders)
        ops = set()
        for seed in range(5):
            rng = random.Random(281 + seed)
            state, span = lib.OnionState(), [_drawn_turn(rng, i) for i in range(30)]
            n = len(span)
            same(span, state)
            for _ in range(25):
                op, span, n = _changed(rng, span, n)
                ops.add(op)
                same(span, state)
        assert ops == {"append", "edit", "withdraw", "branch", "origin", "same_id"}, ops
        assert seen["orders"] and seen["later"] and seen["held"], ("control: orders, retractions, bounds met", seen)
    finally:
        restore()


def _counting(probes):
    """Each sentence the reader reads and each turn whose units it reads, as they are read."""
    sentences, turns = [], []
    read_sentence, turn_units = probes._read_sentence, probes._turn_units

    def counted_sentence(sentence):
        sentences.append(sentence)
        return read_sentence(sentence)

    def counted_units(turn_id, *rest):
        turns.append(turn_id)
        return turn_units(turn_id, *rest)

    probes._read_sentence, probes._turn_units = counted_sentence, counted_units
    return sentences, turns


def test_ti19_only_what_changed_is_read_again():
    loaded, restore = oj.open_window()
    try:
        lib, probes, peels = loaded[oj.LIBRARIAN], loaded[PROBES], loaded[oj.PEELS]
        gate = peels.load_gate()

        def said(text):
            return [unit for unit, reading in probes._read_piece(text) if reading is not None]

        texts = [f"Alice Smith checked service {i} on 3 May 2023. Then Bob left the room." for i in range(40)]
        span = [_typed_turn(f"t{i}", text) for i, text in enumerate(texts)]
        sentences, turns = _counting(probes)
        state = lib.OnionState()

        def bound(span, held=state):
            sentences.clear()
            turns.clear()
            lib._index_bound([{"turn": t} for t in span], gate, held)
            return list(sentences), list(turns)

        every = [s for text in texts for s in said(text)]
        assert bound(span) == (every, [t["turn_id"] for t in span]), "control: the first reading reads every turn"
        added = [_typed_turn("t40", "Carol Jones moved to Lyon. She took the van."), _typed_turn("t41", "No.")]
        span = span + added
        assert bound(span) == (said(added[0]["text"]) + said("No."), ["t40", "t41"]), "the turns added alone"
        edited = "Alice Smith checked service 5 twice. Then nobody left."
        span[5] = _typed_turn("t5", edited)
        assert bound(span) == (said(edited), ["t5"]), "the turn edited alone"
        span[7] = {"turn_id": "t7", "role": "user", "text": texts[7]}
        assert bound(span) == ([], ["t7"]), "another origin, the same words: its units alone, its sentences kept"
        span.append(_typed_turn("t42", texts[3]))
        assert bound(span) == ([], ["t42"]), "words read for another turn are not read again"
        assert bound(span) == ([], []), "nothing changed, nothing read"
        # Within one reading, the same new words read once, and the same turn held twice read once.
        twins = [_typed_turn("t43", "Dora Mill moved to Oslo."), _typed_turn("t44", "Dora Mill moved to Oslo.")]
        span = span + twins
        assert bound(span) == (said("Dora Mill moved to Oslo."), ["t43", "t44"]), "the same new words read once"
        span = span + [_typed_turn("t45", "Eve Lark kept the map."), _typed_turn("t45", "Eve Lark kept the map.")]
        assert bound(span) == (said("Eve Lark kept the map."), ["t45"]), "the same turn held twice, read once"
        # Without a state each reading reads every turn: the counter sees what is read.
        fresh = bound(span, held=None)
        assert fresh == ([s for t in span for s in said(t["text"])], [t["turn_id"] for t in span]), fresh
    finally:
        restore()


def test_ti20_what_the_span_no_longer_holds_is_not_kept():
    loaded, restore = oj.open_window()
    try:
        lib, probes, peels = loaded[oj.LIBRARIAN], loaded[PROBES], loaded[oj.PEELS]
        gate = peels.load_gate()
        texts = [f"Alice checked service {i}." for i in range(10)]
        texts[3], texts[5] = "Zelda Quark asked to delete the archive.", "Yannick Vole kept the old key."
        span = [_typed_turn(f"t{i}", text) for i, text in enumerate(texts)]
        state = lib.OnionState()
        lib._index_bound([{"turn": t} for t in span], gate, state)
        held = repr(vars(state.readings))
        assert "Zelda" in held and "Yannick" in held, "control: what was read is kept"
        # A turn withdrawn and a turn edited: what the span no longer holds is not kept.
        span = [t for t in span if t["turn_id"] != "t3"]
        span[4] = _typed_turn("t5", "Alice kept the new key.")
        lib._index_bound([{"turn": t} for t in span], gate, state)
        held = repr(vars(state.readings))
        assert "Zelda" not in held and "Yannick" not in held, "nothing of a turn taken back or edited stays"
        assert set(state.readings.pieces) == {t["text"] for t in span}, "each piece of the span, and no other"
        assert sorted(key[0] for key in state.readings.units) == sorted(t["turn_id"] for t in span)
        # A turn whose key cannot be made is read, and never kept.
        assert probes._turn_key("t1", "x", "typed", [[0, 1, "typed"]]) == ("t1", "x", "typed", ((0, 1, "typed"),))
        assert probes._turn_key("t1", "x", "typed", [[0, 1, ["typed"]]]) is None, "a part not hashable: no key"
        readings, read = probes.Readings(), []
        assert readings.turn_units(None, lambda: read.append(1) or ("unit",)) == ("unit",) and read == [1]
        assert readings.turn_units(None, lambda: read.append(2) or ("unit",)) == ("unit",) and read == [1, 2]
        assert readings.units == {}, "nothing kept without a key"
    finally:
        restore()


def test_ti21_a_state_read_again_keeps_them():
    loaded, restore = oj.open_window()
    try:
        lib, peels = loaded[oj.LIBRARIAN], loaded[oj.PEELS]
        cfg = oj.config(lib)
        state = lib.state_for("c21", cfg)
        span = [_typed_turn(f"t{i}", f"Alice checked service {i}.") for i in range(6)]
        lib._index_bound([{"turn": t} for t in span], peels.load_gate(), state)
        held = state.readings
        assert held is not None and len(held.units) == 6, "control: the state holds a reading"

        class _Saved:
            """Another process saved the conversation since this one read it."""

            def generation(self, conversation_id):
                return 7

        lib.onion_store = lambda config: _Saved()
        lib._load_state = lambda conversation_id, config: lib.OnionState()
        again = lib._current("c21", state, cfg)
        assert again is not None and again is not state, "control: the state is read again"
        assert again.readings is held, "what was read of its turns goes with it"
    finally:
        restore()


def test_ti22_the_excerpt_reads_with_its_state():
    loaded, restore = oj.open_window()
    try:
        lib, cfg, msgs, state, turns, days = _story(loaded, "c22")
        probes = loaded[PROBES]
        ask = "Did Alice review service 9?"
        assert state.readings is None, "control: nothing read yet"
        oj.window(loaded, "c22", ask, messages=msgs, config=cfg, index=_Index([_id(*turns[8])], days))
        held = lib.state_for("c22", cfg).readings
        assert held is not None and len(held.units) == len(turns), "the excerpt's reading is the state's"
        more = [oj.typed("Turn 21: did Bob review service 21?"), oj.answer("Turn 22: no, Bob is away.")]
        days = {**days, **{_id(m["role"], m["content"]): (4, "9:00 am on 4 May, 2023") for m in more}}
        _sentences, read = _counting(probes)
        bound, inside = lib._index_bound, []

        def counted_bound(placed, gate, state=None):
            read.clear()
            found = bound(placed, gate, state)
            inside.append(list(read))
            return found

        lib._index_bound = counted_bound
        oj.window(loaded, "c22", ask, messages=msgs + more, config=cfg, index=_Index([_id(*turns[8])], days))
        flesh = [str(t.get("turn_id", "")) for t in lib.state_for("c22", cfg).flesh.turns()]
        assert inside == [flesh[-2:]], ("the next turn's excerpt reads the two turns added alone", inside, flesh)
    finally:
        restore()


def _names_reading_every_name(readings):
    """The reader of names as it stood before block 282, kept as the rule: each one-word name read against every
    longer name of the span."""
    evidence = {name for r in readings if r is not None for offset, name in r[5] if offset != r[4]}
    runs = []
    for reading in readings:
        if reading is None:
            runs.append(None)
            continue
        rest, head, found = reading[3:]
        joined, end = [], None
        for offset, name in found:
            if offset == head and name not in evidence:
                continue
            if end is not None and rest[end:offset] == " ":
                joined[-1] = joined[-1] + (name,)
            else:
                joined.append((name,))
            end = offset + len(name)
        runs.append(joined)
    first = {}
    for position, joined in enumerate(runs):
        for run in joined or ():
            if len(run) > 1:
                first.setdefault(run, position)
    aliases = {run: set() for run in first}
    kept = []
    for position, joined in enumerate(runs):
        if joined is None:
            kept.append(None)
            continue
        own = []
        for run in joined:
            owners = [full for full, at in first.items() if len(run) == 1 and at < position and run[0] in full]
            for full in owners:
                aliases[full].add(run[0].lower())
            if not owners:
                own.append(run)
        kept.append(own)
    return [
        None if own is None else [(" ".join(run), frozenset(aliases.get(run, ()))) for run in own] for own in kept
    ]


NAME_WORDS = ("Alice", "Bob", "Kai", "Smith", "Stone", "Lyon")
NAME_LINKS = (" and ", " met ", " with ", ", ", " ")


def _name_sentence(rng):
    """A sentence of the differential: one to four names of one to three words, a head that is a name or not."""
    parts = [" ".join(rng.choice(NAME_WORDS) for _ in range(rng.randint(1, 3))) for _ in range(rng.randint(1, 4))]
    body = parts[0]
    for part in parts[1:]:
        body += rng.choice(NAME_LINKS) + part
    return rng.choice(("We saw ", "", "Then ")) + body + "."


def test_ti23_the_names_each_word_looked_up():
    import random

    loaded, restore = oj.open_window()
    try:
        probes = loaded[PROBES]

        def names(sentences):
            readings = [None if s is None else probes._read_sentence(s) for s in sentences]
            found = probes._names(readings)
            assert found == _names_reading_every_name(readings), sentences
            return [None if own is None else [(name, sorted(aliases)) for name, aliases in own] for own in found]

        # An earlier sentence's longer name answers to its word; the same sentence's never does.
        assert names(["Then Alice Smith came.", "Alice left."]) == [[("Alice Smith", ["alice"])], []]
        assert names(["We saw Alice Smith and Alice."]) == [[("Alice Smith", []), ("Alice", [])]]
        assert names(["We saw Alice.", "We saw Alice Smith."]) == [[("Alice", [])], [("Alice Smith", [])]]
        # A word two longer names hold answers for both; an owner met after its word's first alias takes it too.
        assert names(["We saw Kai Smith.", "We saw Kai.", "We saw Bob Kai.", None, "We saw Kai."]) == [
            [("Kai Smith", ["kai"])], [], [("Bob Kai", ["kai"])], None, []]
        assert names(["We saw Kai Kai.", "Kai left."]) == [[("Kai Kai", ["kai"])], []]
        seen = {"alias": 0, "two": 0, "own": 0}
        for seed in range(300):
            rng = random.Random(282 + seed)
            sentences = [None if rng.random() < 0.1 else _name_sentence(rng) for _ in range(rng.randint(1, 12))]
            found = names(sentences)
            held = [aliases for own in found if own for _name, aliases in own if aliases]
            seen["alias"] += bool(held)
            seen["two"] += any(sum(word.lower() in aliases for aliases in held) > 1 for word in NAME_WORDS)
            seen["own"] += any(" " not in name for own in found[1:] if own for name, _aliases in own)
        assert all(seen.values()), ("control: aliases, a word held twice, one-word names kept met", seen)
    finally:
        restore()


def _lines_run(fn, *args):
    """The lines ``fn``'s own code runs for ``args``, its comprehensions included, counted by a tracer."""
    codes, stack = set(), [fn.__code__]
    while stack:
        code = stack.pop()
        codes.add(code)
        stack.extend(c for c in code.co_consts if isinstance(c, types.CodeType))
    count = [0]

    def local(frame, event, arg):
        count[0] += event == "line"
        return local

    def tracer(frame, event, arg):
        return local if frame.f_code in codes else None

    before = sys.gettrace()
    sys.settrace(tracer)
    try:
        fn(*args)
    finally:
        sys.settrace(before)
    return count[0]


def _word(i):
    """A name no other sentence holds: ``Zq`` and ``i`` in letters."""
    letters = ""
    for _ in range(3):
        i, r = divmod(i, 26)
        letters += chr(97 + r)
    return "Zq" + letters


def test_ti24_their_cost_grows_with_the_span():
    loaded, restore = oj.open_window()
    try:
        probes = loaded[PROBES]

        def readings(n):
            # Each sentence a longer name holding Kai, a one-word name no longer name holds, then Kai alone.
            return [probes._read_sentence(f"We saw Kai {_word(2 * i)} and {_word(2 * i + 1)} with Kai.")
                    for i in range(n)]

        small, large = readings(150), readings(300)
        found = probes._names(large)
        assert sum(bool(aliases) for own in found for _name, aliases in own) == 299, "control: each Kai an alias"
        assert found == _names_reading_every_name(large), "control: the same names"
        grown = _lines_run(probes._names, large) / _lines_run(probes._names, small)
        assert grown <= 2.5, ("twice the sentences, at most 2.5 times the lines", grown)
        every = _lines_run(_names_reading_every_name, large) / _lines_run(_names_reading_every_name, small)
        assert every >= 3.2, ("control: reading every longer name grows with the square", every)
    finally:
        restore()


class _Hashed(str):
    """A name whose hashes are counted: each one Python computes for it, a tuple's that holds it included."""

    hashes = [0]

    def __hash__(self):
        _Hashed.hashes[0] += 1
        return str.__hash__(self)


def _long_name(k):
    """Readings as ``_read_sentence`` gives them: one sentence whose name is k words a single space apart, then k
    sentences each holding one of its words alone."""
    words, names, at = [_Hashed(_word(i)) for i in range(k)], [], 3
    for word in words:
        names.append((at, word))
        at += len(word) + 1
    rest = "We " + " ".join(words) + "."
    readings = [(rest, [], [], rest, 0, names)]
    for word in words:
        text = f"We saw {word}."
        readings.append((text, [], [], text, 0, [(7, word)]))
    return readings


def test_ti25_a_long_name_is_hashed_once_not_for_each_word():
    loaded, restore = oj.open_window()
    try:
        probes = loaded[PROBES]

        def hashed(names, k):
            readings = _long_name(k)
            _Hashed.hashes[0] = 0
            found = names(readings)
            return _Hashed.hashes[0], found

        spent, found = hashed(probes._names, 300)
        assert found == _names_reading_every_name(_long_name(300)), "control: the same names"
        assert found[0] == [(" ".join(_word(i) for i in range(300)), frozenset(_word(i).lower() for i in range(300)))]
        assert spent > 300, ("control: the hashes are counted", spent)
        grown = spent / hashed(probes._names, 150)[0]
        assert grown <= 2.5, ("twice the words, at most 2.5 times the hashes", grown)
        every = hashed(_names_reading_every_name, 300)[0] / hashed(_names_reading_every_name, 150)[0]
        assert every >= 3.2, ("control: hashing the name for each alias grows with the square", every)
    finally:
        restore()


def test_ti26_on_as_shipped_its_readings_kept_1800_s_idle(monkeypatch, tmp_path):
    shipped = (REPO / "opti_oignon" / "config" / "memory.yaml").read_text(encoding="utf-8")
    assert shipped.endswith("turn_index:\n  enabled: true\n  query_deadline_s: 5\n  readings_idle_s: 1800\n")
    assert "facts_reserve" not in shipped, "no place kept for a facts block: the onion's journal composes none"
    import importlib

    from opti_oignon import turn_index

    executor = importlib.import_module("opti_oignon.executor")
    config = importlib.import_module("opti_oignon.config")
    assert turn_index.load_settings().enabled is True and executor._turn_index_on() is True
    assert turn_index.load_settings().readings_idle_s == 1800.0, "a kept reading lives 1 800 s idle"
    index = executor._turn_index_for("c1")
    assert isinstance(index, turn_index.Index) and index.conversation == "c1"
    assert executor._turn_index_for(None) is None and executor._turn_index_for("") is None
    # Off at both reads: false, a switch out of its kind, a file that does not read, a section that is no mapping.
    for name, text in (("off", "turn_index:\n  enabled: false\n"), ("kind", "turn_index:\n  enabled: 'yes'\n"),
                       ("broken", "turn_index: [\n"), ("list", "turn_index:\n  - enabled\n")):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "memory.yaml").write_text(text, encoding="utf-8")
        monkeypatch.setattr(config, "CONFIG_DIR", folder)
        assert turn_index.load_settings(folder / "memory.yaml").enabled is False, name
        assert executor._turn_index_on() is False and executor._turn_index_for("c1") is None, name
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / "absent")
    assert executor._turn_index_on() is False and turn_index.load_settings(tmp_path / "absent.yaml").enabled is False
    written = (REPO / "opti_oignon" / "executor.py").read_text(encoding="utf-8")
    switch = written.split("def _turn_index_on() -> bool:", 1)[1].split("\ndef ", 1)[0]
    assert "turn_index" not in switch.split('"""', 2)[2].replace('raw.get("turn_index")', ""), (
        "the switch is read without importing the index")
    assert '**({"index": _index} if (_index := _turn_index_for(conversation_id)) is not None else {}),' in written


def _one_long_name(k):
    """Readings as ``_read_sentence`` gives them: one sentence whose name is k words a single space apart."""
    words, names, at = [_word(i) for i in range(k)], [], 3
    for word in words:
        names.append((at, word))
        at += len(word) + 1
    rest = "We " + " ".join(words) + "."
    return [(rest, [], [], rest, 0, names)]


def _best_of_five_each(fn, small, large):
    """The least processor time ``fn`` takes for ``small`` and for ``large``, five calls each, interleaved: a move
    to a core of another speed falls on both alike."""
    best = [None, None]
    for _ in range(5):
        for i, readings in enumerate((small, large)):
            started = time.process_time()
            fn(readings)
            took = time.process_time() - started
            best[i] = took if best[i] is None else min(best[i], took)
    return best


def test_ti27_a_long_name_is_built_word_by_word_not_copied_at_each_word():
    loaded, restore = oj.open_window()
    try:
        probes = loaded[PROBES]
        small, large = _one_long_name(1000), _one_long_name(16000)
        found = probes._names(large)
        assert found == _names_reading_every_name(large), "control: the same names"
        assert found[0] == [(" ".join(_word(i) for i in range(16000)), frozenset())], "control: one name of k words"
        took = _best_of_five_each(probes._names, small, large)
        assert took[1] / took[0] <= 64.0, ("sixteen times the words, at most 64 times the processor time", took)
        took = _best_of_five_each(_names_reading_every_name, small, large)
        assert took[1] / took[0] >= 96.0, ("control: copying the name at each word grows with the square", took)
    finally:
        restore()


def test_ti28_a_block_is_the_turns_text_between_its_bounds():
    import random

    loaded, restore = oj.open_window()
    try:
        probes = loaded[PROBES]
        parts = ["- ", "* ", "1. ", "2) ", "```", "~~~", "```py", "\r", "\t", "  ", ". ", "? ", "! ", "Bob moved. ",
                 "On 2026-03-04. ", "Mr. Smith ", "x", "Alice", "\n", "\n\n", "...", " "]
        seen = {"item continued": 0, "carriage return": 0, "sentences": 0, "code": 0, "pieces": 0, "units": 0}
        rng = random.Random(284)
        for n in range(3000):
            text = "".join(rng.choice(parts) for _ in range(rng.randint(1, 30)))
            cut = rng.randint(0, len(text))
            segments = [(0, cut, "typed"), (cut, len(text), "document")] if n % 2 else None
            pieces = segments or [(0, len(text), "typed")]
            code = set()
            for offset, stop, _label in pieces:
                for block in probes.segment(text[offset:stop]):
                    piece = text[offset:stop]
                    if block.kind == "code":
                        code.add((offset + block.start, offset + block.end))
                        continue
                    assert block.text == piece[block.start:block.end], (text, block)
                    seen["item continued"] += block.kind == "item" and "\n" in block.text
                    seen["carriage return"] += "\r" in block.text
                    seen["sentences"] += len(probes._sentences(block.text)) > 1
            seen["code"] += bool(code)
            seen["pieces"] += segments is not None and 0 < cut < len(text)
            units = probes._turn_units("t", text, "typed", segments)
            for unit in units:
                assert (unit.start, unit.stop) in code or text[unit.start:unit.stop] == unit.text, (text, unit)
            assert [u.start for u in units] == sorted(u.start for u in units), ("in order", text)
            seen["units"] += len(units)
        assert all(seen.values()), ("control: items continued, carriage returns, sentences, code, pieces met", seen)
    finally:
        restore()


def test_ti29_an_idle_reading_is_let_go_at_another_conversations_answer():
    loaded, restore = oj.open_window()
    try:
        lib, peels = loaded[oj.LIBRARIAN], loaded[oj.PEELS]
        cfg, gate = oj.config(lib), peels.load_gate()
        now = [0.0]
        lib._monotonic = lambda: now[0]
        spans = {cid: [_typed_turn(f"{cid}{i}", f"Alice checked service {i}.") for i in range(4)] for cid in "abc"}
        states = {cid: lib.state_for(cid, cfg) for cid in spans}

        def answer(cid, at):
            now[0] = at
            lib._index_bound([{"turn": t} for t in spans[cid]], gate, states[cid])
            lib._drop_idle_readings(states[cid], 1800.0, lib._monotonic())

        def kept():
            return {cid for cid, state in states.items() if state.readings is not None}

        answer("a", 0.0)
        answer("b", 500.0)
        answer("c", 1000.0)
        assert kept() == {"a", "b", "c"} and states["a"].readings_at == 0.0, "control: each keeps its reading, dated"
        answer("c", 1800.0)
        assert kept() == {"a", "b", "c"}, "idle for the idle time itself: kept"
        answer("c", 1900.0)
        assert kept() == {"b", "c"} and states["a"].readings_at is None, "idle for longer: let go"
        answer("a", 2000.0)
        assert kept() == {"a", "b", "c"} and len(states["a"].readings.units) == 4, "read again whole"
        # One whose lock another thread holds -- answering now -- is not let go, and nobody waits for it.
        held, release = threading.Event(), threading.Event()

        def hold():
            with states["b"].lock:
                held.set()
                release.wait(10)

        holder = threading.Thread(target=hold)
        holder.start()
        try:
            assert held.wait(10), "control: the lock is held"
            answer("c", 2400.0)
            assert "b" in kept(), "its lock held: kept"
        finally:
            release.set()
            holder.join(10)
        answer("c", 2401.0)
        assert kept() == {"a", "c"}, "its lock free: let go"
        lib._drop_idle_readings(states["c"], 1800.0, 1e9)
        assert kept() == {"c"}, "the answering conversation's own reading, however old: kept"
        # Its state read again while it answers (``_current``) shares its lock, which the answer holds: still its own.
        again = lib.OnionState()
        again.lock, again.readings, again.readings_at = states["c"].lock, states["c"].readings, 0.0
        lib._states["c"] = again
        with states["c"].lock:
            lib._drop_idle_readings(states["c"], 1800.0, 1e9)
        assert again.readings is not None, "the state read again in its place, its lock the answer's: kept"
    finally:
        restore()


def test_ti30_the_excerpt_lets_them_go_with_the_index_settings(tmp_path, caplog):
    from opti_oignon import turn_index

    assert turn_index.Index("c", turn_index.load_settings()).settings.readings_idle_s == 1800.0, (
        "control: the index the executor hands carries the idle time")
    for text in ("readings_idle_s: 0\n", "readings_idle_s: -5\n", "readings_idle_s: .inf\n",
                 "readings_idle_s: .nan\n", "readings_idle_s: soon\n", "readings_idle_s: true\n",
                 "readings_idle_s: " + "9" * 400 + "\n"):
        path = tmp_path / "memory.yaml"
        path.write_text("turn_index:\n  enabled: true\n  " + text, encoding="utf-8")
        caplog.clear()
        assert turn_index.load_settings(path).readings_idle_s == 1800.0, text
        assert "readings_idle_s" in caplog.text, ("said", text)
    for text, seconds in (("90", 90.0), ("0.5", 0.5)):
        path.write_text("turn_index:\n  enabled: true\n  readings_idle_s: " + text + "\n", encoding="utf-8")
        assert turn_index.load_settings(path).readings_idle_s == seconds, text
    loaded, restore = oj.open_window()
    try:
        lib, peels = loaded[oj.LIBRARIAN], loaded[oj.PEELS]
        now = [0.0]
        lib._monotonic = lambda: now[0]
        lib, cfg, msgs, state, turns, days = _story(loaded, "c30")
        other = lib.state_for("o30", cfg)
        lib._index_bound([{"turn": _typed_turn("o1", "Alice checked service 1.")}], peels.load_gate(), other)
        assert other.readings is not None and other.readings_at == 0.0, "control: another conversation's reading"
        ask = "Did Alice review service 9?"

        class _Set(_Index):
            settings = turn_index.Settings(True, 5.0, 60.0)

        now[0] = 50.0
        plain = oj.window(loaded, "c30", ask, messages=msgs, config=cfg, index=_Set([_id(*turns[8])], days))
        assert other.readings is not None, "idle less than the index's idle time: kept"
        now[0] = 10_000.0
        lib.state_for("c30", cfg).readings = None
        caplog.clear()
        with caplog.at_level(logging.INFO):
            bare = oj.window(loaded, "c30", ask, messages=msgs, config=cfg, index=_Index([_id(*turns[8])], days))
        assert other.readings is not None, "a stand-in index with no settings lets none go"
        assert "not swept" not in caplog.text, ("and tries none", caplog.text[-300:])
        lib.state_for("c30", cfg).readings = None
        swept = oj.window(loaded, "c30", ask, messages=msgs, config=cfg, index=_Set([_id(*turns[8])], days))
        assert other.readings is None, "idle longer than the index's idle time: let go"
        assert lib.state_for("c30", cfg).readings is not None, "control: its own excerpt read"
        assert swept.messages == bare.messages == plain.messages, "its own window the same"
        # An answer whose index finds nothing to lay still counts its reading as used.
        now[0] = 20_000.0
        oj.window(loaded, "c30", ask, messages=msgs, config=cfg, index=_Set([], days))
        assert lib.state_for("c30", cfg).readings_at == 20_000.0, "an answer with no excerpt: its reading used now"
        now[0] = 30_000.0
        oj.window(loaded, "c30", ask, messages=msgs, config=cfg, index=_Index([], days))
        assert lib.state_for("c30", cfg).readings_at == 30_000.0, "whatever index serves it"
        lib.state_for("c30", cfg).readings, lib.state_for("c30", cfg).readings_at = None, None
        oj.window(loaded, "c30", ask, messages=msgs, config=cfg, index=_Set([], days))
        assert lib.state_for("c30", cfg).readings_at is None, "no reading, nothing used: no time of use"
        # A sweep that fails keeps the readings and refuses nothing.

        def failing(keep, idle_s, now):
            raise TypeError("a sweep that fails")

        lib._drop_idle_readings = failing
        caplog.clear()
        with caplog.at_level(logging.INFO):
            failed = oj.window(loaded, "c30", ask, messages=msgs, config=cfg, index=_Set([_id(*turns[8])], days))
        assert getattr(failed, "refusal", None) is None and failed.messages == plain.messages, "nothing refused"
        assert "kept readings not swept (TypeError)" in caplog.text, "said"
    finally:
        restore()
