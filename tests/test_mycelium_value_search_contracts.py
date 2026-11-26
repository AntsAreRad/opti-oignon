"""Contracts of the value head in the Mycelium's search (``opti_oignon/mycelium/search.py``, ``value.py``,
``traits.rows_of``), of the encoder, the bridge and the walk the package ships (``opti_oignon/config/mycelium.yaml``,
``opti_oignon/mycelium/value_head.json``, ``index.py``) -- block 277b.

The store is a real one, indexed by the real ``Indexer``, its vectors those of a stand-in encoder on this machine (the
seams of ``test_mycelium_vector_contracts``); the heads are written here, but for the shipped one, read from the
package itself.

  * VB1 -- THE HEAD OFF: with none given, or the settings turning it off, the search cites the fused order, its
    lists asked as before (no matrix handed over).
  * VB2 -- THE HEAD ON: the store reading the card the head names, the files are the head's order of the candidates
    of the three lists, and the first twenty passages are sorted by their file's rank, the others as they came, then
    cut to k.
  * VB3 -- ANOTHER ENCODER: a store reading another card keeps the fused order, said.
  * VB4 -- A HEAD THAT CANNOT BE READ: an envelope of another shape, a record the head refuses, a file that is not
    JSON or not there, settings refused: refused by name; the search keeps the fused order and says it; a head of
    other traits too.
  * VB5 -- THE VECTORS SILENT: no encoder active, or the question's vector refused: the fused order, said.
  * VB6 -- ASKED ONCE: under the head, one question vector from the engine and one full-text query per search.
  * VB7 -- THE JUDGE AFTER THE HEAD: the reranker is handed the head's order, as deep as it judges; the cut to k
    after it.
  * VB8 -- THE BRIDGE AS SHIPPED TRANSLATES AND DOES NOT REWRITE (supersedes MB11's first assertion; its others
    kept): the shipped settings, read strictly.
  * VB9 -- THE WALK LISTS .github: and no other dot-folder, no dotfile, no secret, inside it or out.
  * VB10 -- THE MOVE FROM EMBEDDINGGEMMA 2: a store built under the old card keeps its vectors' search and the fused
    order, said; once J3 v4 covers it, the shipped head applies.
  * VB11 -- THE REAL PACKAGE SHAPE: the envelope lies in the package beside value.py; the turn's and the agent's
    searchers are handed the shipped head.
  * VB12 -- THE SHIPPED CARD IS THE ONE MEASURED (supersedes MV13's first assertions; its others kept): oo-j3v4,
    2 560, the instruction without a closing space, the full header; the envelope names the same card.
  * VB13 -- ANOTHER HEADER: a source embedded under another header than the head's: the fused order, said.
  * VB14 -- THE SAME CARD UNDER ANOTHER NAME: the fused order, said.
  * VB15 -- THE TRAITS SILENT: the tables not whole, or the store moved between the search and them: the fused
    order, both said.
  * VB16 -- A SEARCH WITHOUT THE VECTORS (the turn's lexical stages): no head, no trait read, nothing said.
  * VB17 -- THE REWRITTEN LIST ON: no head (it was learned under three lists), said; no matrix handed over.
  * VB18 -- TWO SOURCES, ONE PATH: the passages sorted by (source, path), each file its own rank.
  * VB19 -- THE SHIPPED HEAD IS THE ONE CHOSEN: bit for bit, the kind_* and test traits at 0.
  * VB20 -- THE CHANGELOG SAYS IT.
  * VB25 -- THE MODEL IS NOT TOLD WHY THE HEAD STOOD ASIDE (review 1): the agent's tool shows the other silences and
    keeps the value head's out of its answer, logged by its key alone, as the turn logs its own; a long silence shown
    counts in the answer's room, so the answer keeps its bounds and cuts its passages (review 2).
  * VB26 -- ONE READING OF THE ENCODER (review 1): the head applies only to vectors read under the card it names; a
    pass that switches the encoder between the search's look at it and its matrix leaves the fused order, said.
"""
import hashlib
import json
import sqlite3
import sys
import threading
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_mycelium_vector_contracts import A, B, Engine, Governor, Registry  # noqa: E402

from opti_oignon.mycelium import search, traits, value, vectors  # noqa: E402
from opti_oignon.mycelium.index import Indexer, listing  # noqa: E402
from opti_oignon.mycelium.search import Searcher  # noqa: E402
from opti_oignon.mycelium.store import Store  # noqa: E402
from opti_oignon.mycelium.vectors import Embedder, Encoder  # noqa: E402

BUDGET_S = {
    "test_vb1_the_head_off_cites_the_fused_order": 3.0,
    "test_vb2_the_head_on_orders_the_files_and_sorts_the_first_twenty_passages": 3.0,
    "test_vb3_another_encoder_keeps_the_fused_order_said": 3.0,
    "test_vb4_a_head_that_cannot_be_read_is_refused_by_name_and_said": 3.0,
    "test_vb5_the_vectors_silent_keep_the_fused_order_said": 3.0,
    "test_vb6_under_the_head_one_question_vector_and_one_full_text_query": 3.0,
    "test_vb7_the_judge_after_the_head_and_the_cut_after_the_judge": 3.0,
    "test_vb8_the_shipped_bridge_translates_and_does_not_rewrite": 2.0,
    "test_vb9_the_walk_lists_github_and_no_other_dot_folder_or_secret": 3.0,
    "test_vb10_a_store_built_under_embeddinggemma_moves_to_j3v4": 8.0,
    "test_vb11_the_real_package_shape": 6.0,
    "test_vb12_the_shipped_card_is_the_one_measured": 2.0,
    "test_vb13_a_source_under_another_header_keeps_the_fused_order_said": 3.0,
    "test_vb14_the_same_card_under_another_name_keeps_the_fused_order_said": 3.0,
    "test_vb15_the_traits_silent_keep_the_fused_order_said": 3.0,
    "test_vb16_a_search_without_the_vectors_reads_no_trait": 3.0,
    "test_vb17_the_rewritten_list_on_keeps_the_fused_order_said": 3.0,
    "test_vb18_two_sources_one_path_each_file_its_own_rank": 4.0,
    "test_vb19_the_shipped_head_is_the_one_chosen": 1.0,
    "test_vb20_the_changelog_says_it": 1.0,
    "test_vb25_the_value_heads_silence_is_logged_not_shown_to_the_model": 3.0,
    "test_vb26_the_head_reads_the_card_of_the_vectors_it_scores": 3.0,
}

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "select_peels share of terms"
FILES = {
    "pkg/gate.py": 'def select_peels(conversation_id, query):\n    """Choose the peels of a conversation by '
                   'their share of terms."""\n    chosen = []\n    for peel in conversation_id:\n'
                   '        if peel:\n            chosen.append(peel)\n    return chosen\n\n\ndef share_of(a, b):\n'
                   '    """The share of terms two texts hold."""\n    left = set(a.split())\n'
                   '    right = set(b.split())\n    if not left:\n        return 0.0\n'
                   '    return len(left & right) / len(left)\n',
    "pkg/peels.py": "from pkg.gate import select_peels\n\n\ndef held(conversation_id):\n"
                    '    return select_peels(conversation_id, "")\n',
    "pkg/other.py": 'from pkg.gate import select_peels\n\n\ndef again():\n    return select_peels("a", "b")\n',
    "tests/test_gate.py": "from pkg.gate import select_peels\n\n\ndef test_select_peels_is_empty():\n"
                          '    assert select_peels("c", "q") == []\n',
    "docs/guide.md": "# Guide\n\nHow the peels of a conversation are selected by their share of terms.\n",
    "config/settings.yaml": "peels:\n  share: 0.5\n",
}
# The card of J3 v4 as V2 and V3 measured it (sessions' harness), byte for byte.
J3V4 = Encoder("oo-j3v4", 2560, "Instruct: Given a question about a software repository, retrieve the code or "
                                "documentation that answers it\nQuery:", "")
GEMMA = Encoder("embeddinggemma-2", 768, "task: code retrieval | query: ", "title: none | text: ")
# sha256 of the chosen record (sessions/p20/verif/v3/fit_notest/product_head.json), as json.dumps(sort_keys=True).
CHOSEN = "2464dae314a70d10cfff4607803223c68ebc5f3b3bb40d8555c03a919c97b1a5"


@pytest.fixture(autouse=True)
def seams(monkeypatch):
    """The stand-in encoders on this machine; no contract reaches the machine's engine or governor."""
    engines = {"enc-a": Engine(), "enc-b": Engine(), "enc-c": Engine(), "embeddinggemma-2": Engine(dim=768),
               "oo-j3v4": Engine(dim=2560)}
    monkeypatch.setattr(vectors, "_registry", lambda: Registry(engines))
    monkeypatch.setattr(vectors, "_governor", lambda: Governor())
    return engines


def _write(root, files):
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def _store(tmp_path, encoder=A, header="full", files=FILES, name="corpus.myc", sources=("oo",)):
    held = Store(tmp_path / name, sqlite3.connect)
    for source in sources:
        Indexer(held, header=header).index(source, _write(tmp_path / f"src_{source}", files))
    if encoder is not None:
        Indexer(held, header=header).embed(Embedder(encoder))
    return held


def _head(weights, names=traits.TRAITS):
    """A head of ``weights`` (trait -> weight) over the named traits, centred on 0 and scaled by 1."""
    return value.Head(traits=tuple(names), mean=(0.0,) * len(names), scale=(1.0,) * len(names),
                      weights=tuple(float(weights.get(n, 0.0)) for n in names), bias=0.0, c=1.0, rows=10,
                      positives=1, steps=1, engine="reference")


# A head that puts a test first: the fused order puts the code that defines the question's name first.
TESTS_FIRST = _head({"test": 5.0, "dense_rank": 1.0})


def _shipped(card=A, header="full", head=TESTS_FIRST):
    return value.Shipped(card=card.card(), header=header, provenance={}, head=head)


def _keys(hits):
    return [(h["source"], h["path"], h["first"], h["last"]) for h in hits]


def _expected(store, question=QUESTION, k=10, head=TESTS_FIRST, **kw):
    """The head's order computed apart: the fused order's cited passages, POOL of them, sorted by their file's rank
    in the head's order of ``traits.rows``' candidates (source, path), the others as they came, cut to k."""
    plain = Searcher(store, **kw)
    fused = plain.find(question, max(k, search.POOL)).hits
    found = traits.rows(Searcher(store, **kw), question)
    ranks = {tuple(found.files[i]): n for n, i in enumerate(value.order(head, found.rows))}
    first = sorted(fused[:search.POOL], key=lambda h: ranks.get((h["source"], h["path"]), len(ranks)))
    return (first + fused[search.POOL:])[:k], ranks


def _spy_lists(monkeypatch):
    calls = []
    real = Searcher._lists

    def spied(self, query, stages, silent, whole=False):
        calls.append(whole)
        return real(self, query, stages, silent, whole=whole)

    monkeypatch.setattr(Searcher, "_lists", spied)
    return calls


def _settings(tmp_path, text):
    path = tmp_path / "settings.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_vb1_the_head_off_cites_the_fused_order(tmp_path, monkeypatch):
    store = _store(tmp_path)
    try:
        listed = Searcher(store).lists(QUESTION)
        order, fused, why = search.fuse(listed.lists)
        cited = [c for c in (Searcher(store).cite(p, fused[p], why[p]) for p in order) if c is not None]
        calls = _spy_lists(monkeypatch)
        found = Searcher(store).find(QUESTION, 5)
        assert found.hits == cited[:5] and calls == [False] and "value" not in found.silent
        assert value.shipped_head(settings=_settings(tmp_path, "value:\n  enabled: false\n")) is None
        off = Searcher(store, head=None).find(QUESTION, 5)
        assert off.hits == found.hits and off.silent == found.silent
    finally:
        store.close()


def test_vb2_the_head_on_orders_the_files_and_sorts_the_first_twenty_passages(tmp_path, monkeypatch):
    store = _store(tmp_path)
    try:
        assert store.active_encoder()["card"] == A.card()
        expected, ranks = _expected(store, k=4)
        plain = Searcher(store).find(QUESTION, 4).hits
        assert min(ranks, key=ranks.get) == ("oo", "tests/test_gate.py")
        # Only the pool brings the test's passage: the fused order's first k do not hold it (review 1).
        assert "tests/test_gate.py" not in {h["path"] for h in plain}
        calls = _spy_lists(monkeypatch)
        found = Searcher(store, head=_shipped()).find(QUESTION, 4)
        assert calls == [True] and "value" not in found.silent and "traits" not in found.silent, found.silent
        assert found.hits == expected and len(found.hits) == 4
        assert found.hits[0]["path"] == "tests/test_gate.py" and _keys(found.hits) != _keys(plain)
        # Past the pool, the passages keep the fused order: the pool's bound is the measured one.
        assert search.POOL == 20
        hits = [{"source": "oo", "path": f"f{n}.py"} for n in range(25)]
        ranks = {("oo", f"f{n}.py"): 24 - n for n in range(25)}
        out = search._by_head(hits, ranks)
        assert out[:20] == list(reversed(hits[:20])) and out[20:] == hits[20:]
    finally:
        store.close()


def test_vb3_another_encoder_keeps_the_fused_order_said(tmp_path):
    store = _store(tmp_path, encoder=B)
    try:
        plain = Searcher(store).find(QUESTION, 5)
        found = Searcher(store, head=_shipped(card=A)).find(QUESTION, 5)
        assert found.hits == plain.hits and "enc-b" in found.silent["value"] and "enc-a" in found.silent["value"]
        assert "fused order" in found.silent["value"]
    finally:
        store.close()


def test_vb4_a_head_that_cannot_be_read_is_refused_by_name_and_said(tmp_path):
    on = _settings(tmp_path, "value:\n  enabled: true\n")
    good = {"format": 1, "card": A.card(), "header": "full", "provenance": {"from": "here"},
            "head": TESTS_FIRST.as_record()}
    path = tmp_path / "envelope.json"
    path.write_text(json.dumps(good), encoding="utf-8")
    shipped = value.shipped_head(path=path, settings=on)
    assert isinstance(shipped, value.Shipped) and shipped.head == TESTS_FIRST and shipped.card == A.card()
    bad = {"format": {**good, "format": 2}, "key": {**good, "more": 1},
           "card": {**good, "card": {**A.card(), "dim": True}},
           "name": {**good, "card": {**A.card(), "model": " "}}, "header": {**good, "header": ""},
           "provenance": {**good, "provenance": {"from": 1}},
           "record": {**good, "head": {**TESTS_FIRST.as_record(), "weights": [0.0]}}}
    words = {"format": "shape", "key": "shape", "card": "card", "name": "card", "header": "header",
             "provenance": "provenance", "record": "lengths"}
    for name, envelope in bad.items():
        path.write_text(json.dumps(envelope), encoding="utf-8")
        refused = value.shipped_head(path=path, settings=on)
        assert isinstance(refused, value.Refused) and words[name] in refused.why, (name, refused)
    path.write_text("{not json", encoding="utf-8")
    assert "JSONDecodeError" in value.shipped_head(path=path, settings=on).why
    assert "FileNotFoundError" in value.shipped_head(path=tmp_path / "gone.json", settings=on).why
    for text in ("value:\n  enabled: 'true'\n", "value:\n  enabeld: true\n", "vectors: {}\n"):
        refused = value.shipped_head(path=path, settings=_settings(tmp_path, text))
        assert isinstance(refused, value.Refused) and "settings" in refused.why, (text, refused)
    store = _store(tmp_path)
    try:
        plain = Searcher(store).find(QUESTION, 5)
        found = Searcher(store, head=value.Refused("the shipped value head cannot be read (X)")).find(QUESTION, 5)
        assert found.hits == plain.hits and found.silent["value"].startswith("the shipped value head cannot be read")
        other = _shipped(head=_head({"test": 5.0}, names=(*traits.TRAITS[:-1], "words_of_the_path")))
        found = Searcher(store, head=other).find(QUESTION, 5)
        assert found.hits == plain.hits and "other traits" in found.silent["value"]
    finally:
        store.close()


def test_vb5_the_vectors_silent_keep_the_fused_order_said(tmp_path, seams):
    store = _store(tmp_path, encoder=None)
    try:
        plain = Searcher(store).find(QUESTION, 5)
        found = Searcher(store, head=_shipped()).find(QUESTION, 5)
        assert found.hits == plain.hits and "no encoder" in found.silent["value"] and "dense" in found.silent
    finally:
        store.close()
    store = _store(tmp_path, name="second.myc")
    try:
        seams.pop("enc-a")          # the engine no longer serves the encoder: the question's vector is refused
        plain = Searcher(store).find(QUESTION, 5)
        found = Searcher(store, head=_shipped()).find(QUESTION, 5)
        assert "dense" in found.silent and "vectors'" in found.silent["value"], found.silent
        assert found.hits == plain.hits
    finally:
        store.close()


def test_vb6_under_the_head_one_question_vector_and_one_full_text_query(tmp_path, seams, monkeypatch):
    store = _store(tmp_path)
    try:
        engine = seams["enc-a"]
        lexical, rows_of, rows = [], [], []
        real_lexical, real_rows_of, real_rows = Searcher.lexical, traits.rows_of, traits.rows
        monkeypatch.setattr(Searcher, "lexical",
                            lambda self, *a, **kw: lexical.append(a) or real_lexical(self, *a, **kw))
        monkeypatch.setattr(traits, "rows_of", lambda *a, **kw: rows_of.append(1) or real_rows_of(*a, **kw))
        monkeypatch.setattr(traits, "rows", lambda *a, **kw: rows.append(1) or real_rows(*a, **kw))
        before = len(engine.calls)
        found = Searcher(store, head=_shipped()).find(QUESTION, 5)
        asked = [texts for _m, texts in engine.calls[before:]]
        assert "value" not in found.silent and len(found.hits) == 5
        assert asked == [[A.query_prefix + QUESTION]], asked
        assert len(lexical) == 1 and rows_of == [1] and rows == []
    finally:
        store.close()


class _Judge:
    """A reranker that records the passages it is handed and gives them back reversed."""

    def __init__(self, depth):
        self.settings = type("S", (), {"depth": depth})()
        self.handed = []

    def __call__(self, query, hits, read, silent):
        self.handed.append(list(hits))
        return list(reversed(hits))


def test_vb7_the_judge_after_the_head_and_the_cut_after_the_judge(tmp_path):
    store = _store(tmp_path)
    try:
        expected, _ranks = _expected(store, k=6)
        judge = _Judge(6)
        found = Searcher(store, head=_shipped(), reranker=judge).find(QUESTION, 3, rerank=True)
        assert judge.handed == [expected], "the judge reads the head's order, as deep as it judges"
        assert found.hits == list(reversed(expected))[:3] and "value" not in found.silent
    finally:
        store.close()


def _write_yaml(tmp_path, name, text):
    (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path / name


def test_vb8_the_shipped_bridge_translates_and_does_not_rewrite(tmp_path):
    from opti_oignon.mycelium import bridge as bridge_module
    from opti_oignon.mycelium import rerank as rerank_module

    b, r = bridge_module.load_settings(), rerank_module.load_settings()
    assert b.model == r.model == "qwen3.5:4b" and b.translate and not b.rewrite and b.timeout_s == 30.0
    # MB11's other assertions, word for word.
    assert (r.depth, r.parallel, r.max_chars, r.timeout_s) == (20, 4, 3000, 60.0)
    good_b = "bridge:\n  model: m\n"
    good_r = "rerank:\n  model: m\n"
    assert bridge_module.load_settings(_write_yaml(tmp_path, "b.yaml", good_b)).cache == 256
    assert rerank_module.load_settings(_write_yaml(tmp_path, "r.yaml", good_r)).depth == 20
    bad_b = (good_b + "  translate: 'false'\n", good_b + "  timeout_s: 0\n", good_b + "  timeout_s: 100000\n",
             good_b + "  cache: -1\n", good_b + "  cache: 100000\n", "bridge:\n  model: ' '\n", "- bridge\n")
    for n, text in enumerate(bad_b):
        with pytest.raises(ValueError, match="mycelium.yaml"):
            bridge_module.load_settings(_write_yaml(tmp_path, f"bb{n}.yaml", text))
    bad_r = (good_r + "  depth: 1000\n", good_r + "  parallel: 64\n", good_r + "  max_chars: 0\n",
             good_r + "  timeout_s: .nan\n", good_r + "  depth: true\n", "rerank: [model]\n")
    for n, text in enumerate(bad_r):
        with pytest.raises(ValueError, match="mycelium.yaml"):
            rerank_module.load_settings(_write_yaml(tmp_path, f"rb{n}.yaml", text))


def test_vb9_the_walk_lists_github_and_no_other_dot_folder_or_secret(tmp_path):
    root = _write(tmp_path / "plain", {
        "gate.py": FILES["pkg/gate.py"], ".github/workflows/ci.yml": "on: push\n",
        ".github/scripts/size_guard.py": "def size_guard():\n    return 1\n", ".github/.env": "TOKEN=1\n",
        ".github/id.pem": "-----BEGIN-----\n", ".github/.hidden/x.py": "X = 1\n", "vendor/.git/config": "[core]\n",
        "vendor/lib.py": "W = 1\n", ".venv/lib.py": "Y = 1\n", ".cache/z.py": "Z = 1\n", ".notes.md": "# Notes\n",
        ".env": "TOKEN=2\n"})
    # A .git folder at the root would make it a repository, listed from its index: one below it is walked past.
    assert sorted(listing(root)) == [".github/scripts/size_guard.py", ".github/workflows/ci.yml", "gate.py",
                                     "vendor/lib.py"]
    store = Store(tmp_path / "s.myc", sqlite3.connect)
    try:
        Indexer(store).index("oo", root)
        hits = Searcher(store).search("size_guard", stages=("symbols",))
        assert [h["path"] for h in hits] == [".github/scripts/size_guard.py"]
    finally:
        store.close()


def test_vb10_a_store_built_under_embeddinggemma_moves_to_j3v4(tmp_path):
    store = _store(tmp_path, encoder=GEMMA)
    try:
        shipped = value.shipped_head()
        assert isinstance(shipped, value.Shipped) and store.active_encoder()["card"] == GEMMA.card()
        plain = Searcher(store).find(QUESTION, 5)
        found = Searcher(store, head=shipped).find(QUESTION, 5)
        assert "dense" not in found.silent and found.hits == plain.hits
        assert "embeddinggemma-2" in found.silent["value"] and "oo-j3v4" in found.silent["value"]
        settings = vectors.load_settings()
        Indexer(store).embed(Embedder(settings.encoder))
        assert store.active_encoder()["card"] == J3V4.card() == shipped.card
        found = Searcher(store, head=shipped).find(QUESTION, 5)
        assert "value" not in found.silent and "dense" not in found.silent, found.silent
        assert found.hits == _expected(store, k=5, head=shipped.head)[0]
    finally:
        store.close()


def test_vb11_the_real_package_shape(tmp_path, monkeypatch):
    import opti_oignon
    from opti_oignon.mycelium import place, tool, turn

    shipped = value.shipped_head()
    assert value.SHIPPED == Path(opti_oignon.__file__).resolve().parent / "mycelium" / "value_head.json"
    assert value.SHIPPED.is_file() and isinstance(shipped, value.Shipped)
    assert shipped.card == vectors.load_settings().encoder.card()
    store = _store(tmp_path, encoder=J3V4)
    try:
        assert tool._searcher(store, ["oo"]).head == shipped
    finally:
        store.close()
    handed = []

    class Seen(Searcher):
        def __init__(self, *a, **kw):
            handed.append(kw.get("head"))
            super().__init__(*a, **kw)

    monkeypatch.setattr(search, "Searcher", Seen)
    monkeypatch.setattr(place, "open_to_read", lambda corpus: Store(tmp_path / "corpus.myc", sqlite3.connect))
    monkeypatch.setattr(turn, "_bridge", lambda: None)
    monkeypatch.setattr(turn, "_reranker", lambda: None)
    out, silent = turn._search("project_1", QUESTION, 4, lexical=False)
    assert handed == [shipped] and out and "value" not in silent, silent
    handed.clear()
    turn._search("project_1", QUESTION, 4, lexical=True)
    assert handed == [None]


def test_vb12_the_shipped_card_is_the_one_measured(tmp_path, seams):
    settings = vectors.load_settings()
    assert settings.encoder == J3V4 and not settings.encoder.query_prefix.endswith(" ")
    envelope = json.loads(value.SHIPPED.read_text(encoding="utf-8"))
    assert envelope["card"] == J3V4.card() and envelope["header"] == settings.header == "full"
    # MV13's other assertions, word for word.
    assert settings.enabled and settings.header == "full" and settings.batch > 0
    good = "vectors:\n  encoder: e\n  encoders:\n    e:\n      dim: 4\n"
    (tmp_path / "ok.yaml").write_text(good, encoding="utf-8")
    assert vectors.load_settings(tmp_path / "ok.yaml").encoder == Encoder("e", 4)
    bad = {"header.yaml": good + "  header: whole\n", "card.yaml": "vectors:\n  encoder: f\n  encoders: {}\n",
           "prefix.yaml": good + "      query_prefix: " + chr(233) * 700 + "\n"}
    bad.update({"huge.yaml": good.replace("dim: 4", "dim: " + "9" * 400),
                "prefix_flag.yaml": good + "      query_prefix: false\n",
                "syntax.yaml": "vectors: [unclosed\n", "list.yaml": "- vectors\n",
                "timeout.yaml": good + "  timeout_s: -1\n", "zero.yaml": good + "  timeout_s: 0\n",
                "nan.yaml": good + "  timeout_s: .nan\n", "enabled.yaml": good + "  enabled: 'false'\n",
                "dim.yaml": good.replace("dim: 4", "dim: true"), "batch.yaml": good + "  batch: 2.5\n"})
    for name, text in bad.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
        with pytest.raises(vectors.VectorError, match="mycelium.yaml"):
            vectors.load_settings(tmp_path / name)
    long = "vectors:\n  encoder: " + "m" * 100 + "\n  encoders:\n    " + "m" * 100 + ":\n      dim: 16\n"
    long += "      query_prefix: " + chr(233) * 300 + "\n      text_prefix: " + "t" * 300 + "\n"
    (tmp_path / "long.yaml").write_text(long, encoding="utf-8")
    wide = vectors.load_settings(tmp_path / "long.yaml").encoder
    root = _write(tmp_path / "src", {"gate.py": FILES["pkg/gate.py"]})
    store = Store(tmp_path / "s.myc", sqlite3.connect)
    Indexer(store).index("oo", root)
    seams[wide.model] = Engine()
    assert Indexer(store).embed(Embedder(wide)).get("activated") and store.active_encoder()["key"] == wide.key
    store.close()


def test_vb13_a_source_under_another_header_keeps_the_fused_order_said(tmp_path):
    store = _store(tmp_path, header="path")
    try:
        assert store.active_encoder()["card"] == A.card()
        plain = Searcher(store).find(QUESTION, 5)
        found = Searcher(store, head=_shipped()).find(QUESTION, 5)
        assert found.hits == plain.hits and "header" in found.silent["value"]
    finally:
        store.close()


def test_vb14_the_same_card_under_another_name_keeps_the_fused_order_said(tmp_path):
    store = _store(tmp_path, encoder=replace(A, model="enc-c"))
    try:
        plain = Searcher(store).find(QUESTION, 5)
        found = Searcher(store, head=_shipped(card=A)).find(QUESTION, 5)
        assert found.hits == plain.hits and "enc-c" in found.silent["value"]
    finally:
        store.close()


def test_vb15_the_traits_silent_keep_the_fused_order_said(tmp_path, monkeypatch):
    store = _store(tmp_path)
    try:
        plain = Searcher(store).find(QUESTION, 5)
        real = traits._held
        monkeypatch.setattr(traits, "_held", lambda searcher, build=True: {**real(searcher, build), "complete": False})
        found = Searcher(store, head=_shipped()).find(QUESTION, 5)
        assert found.hits == plain.hits and "traits" in found.silent and "traits" in found.silent["value"]

        def moved(searcher, build=True):
            tables = real(searcher, build)
            ids, files = tables["matrix_rows"]
            return {**tables, "matrix_rows": (list(reversed(ids)), files)}

        monkeypatch.setattr(traits, "_held", moved)
        found = Searcher(store, head=_shipped()).find(QUESTION, 5)
        assert found.hits == plain.hits and "moved" in found.silent["traits"] and "value" in found.silent
        stop = threading.Event()
        stop.set()
        found = Searcher(store, head=_shipped(), stop=stop).find(QUESTION, 5)
        assert "value" in found.silent and "dense" in found.silent
    finally:
        store.close()


def test_vb16_a_search_without_the_vectors_reads_no_trait(tmp_path, monkeypatch):
    store = _store(tmp_path)
    try:
        read = []
        monkeypatch.setattr(traits, "rows_of", lambda *a, **kw: read.append(1))
        lexical = ("symbols", "lexical")
        plain = Searcher(store).find(QUESTION, 5, stages=lexical)
        found = Searcher(store, head=_shipped()).find(QUESTION, 5, stages=lexical)
        assert found.hits == plain.hits and read == [] and "value" not in found.silent
        found = Searcher(store, head=value.Refused("unread")).find(QUESTION, 5, stages=lexical)
        assert "value" not in found.silent
    finally:
        store.close()


class _Words:
    """A bridge that gives the question as typed, and a rewritten list when it has words."""

    def __init__(self, rewrite, said="share terms peels conversation", settings=True):
        if settings:
            self.settings = type("S", (), {"rewrite": rewrite})()
        self.said = said

    def english(self, question, silent):
        return question

    def rewritten(self, question, silent):
        return self.said


def test_vb17_the_rewritten_list_on_keeps_the_fused_order_said(tmp_path, monkeypatch):
    store = _store(tmp_path)
    try:
        plain = Searcher(store, bridge=_Words(True)).find(QUESTION, 5)
        calls = _spy_lists(monkeypatch)
        found = Searcher(store, bridge=_Words(True), head=_shipped()).find(QUESTION, 5)
        assert found.hits == plain.hits and calls == [False] and "rewritten" in found.silent["value"]
        # A bridge that gives a fourth list without saying so: caught by the lists themselves.
        found = Searcher(store, bridge=_Words(False, settings=False), head=_shipped()).find(QUESTION, 5)
        assert found.hits == plain.hits and "three lists" in found.silent["value"]
        # The rewrite off: the head applies under the bridge.
        found = Searcher(store, bridge=_Words(False, said=""), head=_shipped()).find(QUESTION, 5)
        assert "value" not in found.silent and found.hits[0]["path"] == "tests/test_gate.py"
    finally:
        store.close()


def test_vb18_two_sources_one_path_each_file_its_own_rank(tmp_path):
    hits = [{"source": "a", "path": "x.py", "n": 0}, {"source": "b", "path": "x.py", "n": 1},
            {"source": "a", "path": "y.py", "n": 2}, {"source": "c", "path": "z.py", "n": 3},
            {"source": "b", "path": "x.py", "n": 4}]
    ranks = {("b", "x.py"): 0, ("a", "y.py"): 1, ("a", "x.py"): 2}
    assert [h["n"] for h in search._by_head(hits, ranks)] == [1, 4, 2, 0, 3]
    store = _store(tmp_path, sources=("one", "two"))
    try:
        expected, ranks = _expected(store, k=10)
        assert {s for s, _p in ranks} == {"one", "two"}
        found = Searcher(store, head=_shipped()).find(QUESTION, 10)
        assert "value" not in found.silent and found.hits == expected
        seen = [ranks.get((h["source"], h["path"]), len(ranks)) for h in found.hits]
        assert seen == sorted(seen)
    finally:
        store.close()


def test_vb19_the_shipped_head_is_the_one_chosen():
    envelope = json.loads(value.SHIPPED.read_text(encoding="utf-8"))
    assert hashlib.sha256(json.dumps(envelope["head"], sort_keys=True).encode()).hexdigest() == CHOSEN
    head = value.Head.from_record(envelope["head"])
    weights = dict(zip(head.traits, head.weights))
    assert head.traits == traits.TRAITS
    assert all(weights[t] == 0.0 for t in traits.TRAITS if t.startswith("kind_") or t in ("test", "rewritten_rank"))
    assert envelope["provenance"]["gguf_sha256"] == "0d0851d1746268158ebd0142771649c2d3fa024b7c58e08a4670d75997c8760c"
    assert "j3v4soup:test" in envelope["provenance"]["encoder_measured"]


def test_vb20_the_changelog_says_it():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    added = changelog.split("### Added\n", 1)[1].split("\n### ", 1)[0]
    entry = " ".join(next((e for e in added.split("\n- ") if "VB1-VB20" in e), "").split())
    for said in ("value_head.json", "value.enabled: false", "twenty passages", "kind_* and test", "oo-j3v4",
                 "three lists", "one question vector"):
        assert said in entry, (said, entry[:300])
    changed = changelog.split("### Changed\n", 1)[1].split("\n### ", 1)[0]
    for marker, said in (("VB12", "J3 v4"), ("VB12", "Modelfile"), ("VB12", "MP-01"), ("VB8", "rewrite: false"),
                         ("VB9", ".github")):
        entry = " ".join(next((e for e in changed.split("\n- ") if marker in e and said in e), "").split())
        assert entry, (marker, said)


def test_vb25_the_value_heads_silence_is_logged_not_shown_to_the_model(tmp_path, caplog, monkeypatch):
    import logging

    from opti_oignon.mycelium import tool

    store = _store(tmp_path)
    try:
        searcher = Searcher(store, head=_shipped(card=B))
        found = searcher.find(QUESTION, 3)
        assert "value" in found.silent
        found = found._replace(silent={**found.silent, "dense": "the vectors are left out (a stand-in)"})
        with caplog.at_level(logging.INFO, logger=tool.__name__):
            answer = tool.render(searcher, found, None)
        assert "dense: the vectors are left out (a stand-in)" in answer, answer[:400]
        assert "value" not in answer and "head" not in answer, answer[:400]
        logged = [r.getMessage() for r in caplog.records if r.name == tool.__name__]
        assert any("value" in line for line in logged), logged
        assert not any(found.silent["value"] in line for line in logged), "the reason is logged by its key alone"
        alone = found._replace(silent={"value": found.silent["value"]})
        assert "Stages left out" not in tool.render(searcher, alone, None)
        # A long silence shown under a tight bound: its line is counted in the room (review 2). The bound leaves the
        # passages 300 bytes past the closing line's room and the silences' line, so they are cut.
        wide = found._replace(silent={**found.silent, "dense": "the vectors are left out " + "x" * 870})
        line = "Stages left out of this search: " + "; ".join(
            f"{k}: {v}" for k, v in sorted(wide.silent.items()) if k not in tool.QUIET)[:1000]
        tight = 200 + tool.MAX_NAMED * 120 + len(line.encode("utf-8")) + 2 + 300
        monkeypatch.setattr(tool, "MAX_BYTES", tight)
        answer = tool.render(searcher, wide, None)
        assert line in answer and len(answer.encode("utf-8")) <= tight, len(answer.encode("utf-8"))
        assert answer.count("\n") + 1 <= tool.MAX_LINES and "the answer's bound" in answer, answer[-300:]
    finally:
        store.close()


def test_vb26_the_head_reads_the_card_of_the_vectors_it_scores(tmp_path, monkeypatch):
    store = _store(tmp_path)
    try:
        real = Searcher._matrix
        other = {"key": B.key, "card": B.card()}

        def switched(self):
            held = real(self)
            return None if held is None else (other, held[1], held[2])

        monkeypatch.setattr(Searcher, "_matrix", switched)
        plain = Searcher(store).find(QUESTION, 4)       # the fused order of the vectors read under enc-b
        found = Searcher(store, head=_shipped()).find(QUESTION, 4)
        assert found.hits == plain.hits and "enc-b" in found.silent["value"], found.silent
    finally:
        store.close()
