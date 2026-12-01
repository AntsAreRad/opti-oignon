#!/usr/bin/env python3
"""The user's words replace the fact the model drew; a fact that is the user's is never rewritten.

A write that lands on a near duplicate (Jaccard 0.6, then cosine 0.92) merged into it and kept the old text: the
user's own words landing on a fact the model drew ("completed 30 videos" on "completed 20 videos") were claimed onto
the old text, and the 30 never written. Now a fact the model drew from a conversation takes the words of the user's
own act that lands on it -- by hand, through the agent, a proposal accepted -- its text, its source, its vector; the
import of the old store, a write the model draws (the last written is not the last said: a capture re-reads the last
turns of its conversation), and any write landing on a fact that is the user's only reinforce. This suite pins:

  * NR1 -- a write the model draws merges into the fact it lands on, its text kept, whatever its conversation;
  * NR2 -- the same text is its bytes, spaces collapsed: a respaced statement merges; an order reversed, or a letter
    whose accent the word-set comparison drops, replaces;
  * NR3 -- the user's act replaces a fact the model drew with their words, under their act's source, adopted by the
    writer: by hand, through the agent (whose message says so), by the route; one fact, the vector the words' own;
  * NR4 -- a fact that is the user's is never rewritten, by the model or by another act: text, source, endorsement;
  * NR5 -- the import of the old store never replaces: it merges as before;
  * NR6 -- an endorsement names the old text and falls with it; the new text is adopted again by its digest;
  * NR7 -- the user's words take the fact out of its conversation: its deletion takes nothing, the old value never
    comes back;
  * NR8 -- the vector is never another text's: with no embedding the vector is dropped and owed, and an owed add
    replaces a vector held of another text;
  * NR9 -- a peer's change of a fact's text drops this device's vector at once and owes it: the old words never stay;
  * NR10 -- the readers of the decision: the extraction's count leaves a replacement out; the terminal's adoption
    claims the fact, as the route's does;
  * NR11 -- the older conversation's deletion empties the facts' log and the caches, a fact of it replaced or not;
  * NR12 -- a fact put in the trash between the read and the write takes no words: written anew;
  * NR13 -- a fact rewritten since the duplicate was found is decided again on what it reads now;
  * NR14 -- an owed add with no embedding drops a vector held of another text;
  * NR15 -- a replacement whose reinforcement fails leaves no vector of the old text, and no debt;
  * NR16 -- an adoption and its claim are one act under the writes' lock; a claim that fails keeps the adoption;
  * NR17 -- a replacement keeps the fact's own category, the act's outside the canon or not named;
  * NR18 -- an edit keeps no vector of the old text: with no embedding, or a vector layer that fails, it is dropped
    and owed;
  * NR19 -- a restore writes the vector of the text restored over one held of another text, and a drop owed on a fact
    in service drops a vector of another text;
  * NR20 -- the trash's pass never drops the vector of a text written meanwhile, and keeps a debt a change of text
    left meanwhile;
  * NR21 -- an adoption whose claim fails says so, once, and no more;
  * NR22 -- a replacement lands only on the fact as it was judged: a fact made the user's meanwhile is not rewritten.

The stores are real (the canonical store and the coordinated store over a temporary folder, the forgotten-facts
suite's world); the vector layer keeps each document's text as the real one does. Local-only.
"""

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_facts_forgotten_contracts as ft  # noqa: E402
import test_pending_writes_contracts as pwc  # noqa: E402
import test_turn_label_memory_contracts as tl  # noqa: E402
from _isolation import isolate, source  # noqa: E402

TWENTY = "The user has completed 20 videos of Corey Schafer's Python series."
THIRTY = "The user has completed 30 videos of Corey Schafer's Python series."


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _Layer(ft._Vectors):
    """The vector layer as it answers: an add of an id it holds is skipped (``vector_db.add``), an update of one it
    does not hold says False; each embedding asked and kept; ``fail`` makes the embedder give nothing."""

    def __init__(self):
        super().__init__()
        self.fail = False
        self.embedded = []
        self.embeddings = {}

    def embed(self, text):
        self.embedded.append(text)
        return None if self.fail else [float(len(text)), 1.0]

    def add(self, fact_id, text, *, embedding=None, user_id=None, category=None, source=None):
        if fact_id not in self.items:
            self.items[fact_id] = text
            self.embeddings[fact_id] = embedding
        return fact_id

    def update(self, fact_id, *, text=None, embedding=None, **_kwargs):
        if fact_id not in self.items:
            return False
        if text is not None:
            self.items[fact_id] = text
        if embedding is not None:
            self.embeddings[fact_id] = embedding
        return True


def _terminal(memory):
    """The terminal's session over ``memory`` (the turn-label suite's, its encryption module whole)."""
    loaded, restore = isolate(
        targets={"opti_oignon.source_withdrawal": source("source_withdrawal.py"),
                 "opti_oignon.memory.canonical_store": source("memory", "canonical_store.py"),
                 "opti_oignon.cli.session": source("cli", "session.py")},
        seeded={"opti_oignon.db_encryption": ft._module("opti_oignon.db_encryption", SQLCIPHER_AVAILABLE=False,
                                                        get_encrypted_connection=ft._plain),
                "opti_oignon.user_isolation": SimpleNamespace(DEFAULT_LOCAL_USER="local",
                                                              effective_user_id=lambda u, s=True: "local")},
        packages=("opti_oignon.cli", "opti_oignon.memory"),
    )
    return loaded["opti_oignon.cli.session"].ChatSession(memory=memory), restore


def _unendorsed(store):
    return {record.id for record in store.unendorsed()}


def test_nr1_a_write_the_model_draws_merges_its_text_kept(tmp_path):
    layer = _Layer()
    world = ft._world(tmp_path, vectors=layer)
    try:
        store = world.store()
        old, first = store.add(TWENTY, "fact", source="auto-capture:a1")
        assert first.action == "insert" and layer.items[old.id] == TWENTY, "control: written with its vector"
        for source_ in ("auto-capture:b2", "extract:b2", "extraction"):
            kept, decision = store.add(THIRTY, "fact", source=source_)
            assert (decision.action, kept.id, kept.text, kept.source) == ("merge", old.id, TWENTY, "auto-capture:a1"), (
                f"the last written is not the last said: {source_} {decision}")
        assert layer.items[old.id] == TWENTY and [r.id for r in store.list()] == [old.id]
    finally:
        world.restore()


def test_nr2_the_same_text_is_its_bytes_spaces_collapsed(tmp_path):
    layer = _Layer()
    world = ft._world(tmp_path, vectors=layer)
    try:
        store = world.store()
        tea, _ = store.add("The user drinks green tea every morning.", "fact", source="auto-capture:a1")
        again, decision = store.add(" The user  drinks green tea\tevery morning.", "fact", source="manual")
        assert decision.action == "merge", decision
        assert (again.id, again.text, again.source) == (tea.id, "The user drinks green tea every morning.",
                                                         "manual"), "respaced: the same text, untouched, claimed"
        older, _ = store.add("Alice is older than Bob.", "fact", source="auto-capture:a1")
        flipped, decision = store.add("Bob is older than Alice.", "fact", source="manual")
        assert (decision.action, flipped.id, flipped.text) == ("replace", older.id, "Bob is older than Alice."), (
            "the same words in another order are another statement")
        acute, diaeresis = "The user's sister is called Zo" + chr(0xE9) + ".", "The user's sister is called Zo" + \
            chr(0xEB) + "."
        sister, _ = store.add(acute, "fact", source="auto-capture:a1")
        renamed, decision = store.add(diaeresis, "fact", source="manual")
        assert (decision.action, renamed.id, renamed.text) == ("replace", sister.id, diaeresis), (
            "a letter the word-set comparison drops is still another text")
    finally:
        world.restore()


def test_nr3_the_users_act_replaces_a_drawn_fact_with_their_words(tmp_path):
    layer = _Layer()
    world = ft._world(tmp_path, vectors=layer, routes=True)
    try:
        store, pending = world.store(), world.mod("pending_writes")
        drawn, _ = store.add(TWENTY, "fact", source="extract:a1")
        mine, decision = store.add(THIRTY, "fact", source="manual")
        assert (decision.action, mine.id, mine.text, mine.source) == ("replace", drawn.id, THIRTY, "manual"), mine
        cat, _ = store.add("The user has a cat named Luna.", "fact", source="auto-capture:a1")
        said = pending.apply_write("memory", "add", {"text": "The user has a cat named Miso."}, source="agent",
                                   memory_store=store)
        assert said.startswith("Memory replaced"), f"the agent is told where the words landed: {said}"
        now = store.get(cat.id)
        assert (now.text, now.source) == ("The user has a cat named Miso.", "agent"), now
        assert cat.id not in _unendorsed(store), "the user's words, adopted by their digest"
        bike, _ = store.add("The user owns a red bicycle with ten gears.", "fact", source="auto-capture:a1")
        routes, schemas = world.mod("api.routes_memory"), world.mod("api.schemas")
        shown = routes.add_fact(schemas.MemoryAddRequest(fact="The user owns a blue bicycle with ten gears.",
                                                         category="context"))
        assert shown.id == bike.id and shown.fact == "The user owns a blue bicycle with ten gears.", shown
        assert store.get(bike.id).source == "manual" and bike.id not in _unendorsed(store)
        assert layer.items[bike.id] == "The user owns a blue bicycle with ten gears."
    finally:
        world.restore()


def test_nr4_a_fact_that_is_the_users_is_never_rewritten(tmp_path):
    layer = _Layer()
    world = ft._world(tmp_path, vectors=layer)
    try:
        store = world.store()
        mine, _ = store.add(TWENTY, "fact", source="manual")
        assert store.adopt(mine.id, _sha(TWENTY)), "control: adopted"
        for source_ in ("auto-capture:b2", "extract:b2", "agent", "accepted:p1", "manual"):
            kept, decision = store.add(THIRTY, "fact", source=source_)
            assert (decision.action, kept.id, kept.text, kept.source) == ("merge", mine.id, TWENTY, "manual"), (
                source_, kept)
        assert mine.id not in _unendorsed(store) and layer.items[mine.id] == TWENTY, "endorsement and vector kept"
    finally:
        world.restore()


def test_nr5_the_import_of_the_old_store_never_replaces(tmp_path):
    world = ft._world(tmp_path, vectors=_Layer())
    try:
        store = world.store()
        drawn, _ = store.add(TWENTY, "fact", source="auto-capture:a1")
        merged, decision = store.add(THIRTY, "fact", source="legacy-import")
        assert (decision.action, merged.id, merged.text) == ("merge", drawn.id, TWENTY), (
            "the last written is not the last said: an import merges, its fact claimed as before")
        assert merged.source == "legacy-import"
    finally:
        world.restore()


def test_nr6_an_endorsement_falls_with_its_text_and_the_new_one_is_adopted_again(tmp_path):
    world = ft._world(tmp_path, vectors=_Layer())
    try:
        store = world.store()
        drawn, _ = store.add(TWENTY, "fact", source="auto-capture:a1")
        assert store.adopt(drawn.id, _sha(TWENTY)) and drawn.id not in _unendorsed(store), "control: adopted"
        replaced, decision = store.add(THIRTY, "fact", source="agent")
        assert decision.action == "replace" and replaced.text == THIRTY
        assert drawn.id in _unendorsed(store), "the endorsement named the old text: it falls with it"
        assert not store.adopt(drawn.id, _sha(TWENTY)), "the old digest adopts nothing"
        assert store.adopt(drawn.id, _sha(THIRTY)) and drawn.id not in _unendorsed(store), "adopted by the new digest"
    finally:
        world.restore()


def test_nr7_the_users_words_take_the_fact_out_of_its_conversation(tmp_path):
    layer = _Layer()
    world = ft._world(tmp_path, vectors=layer)
    try:
        store = world.store()
        older = ft._conversation(world, "Lyon")
        fact, _ = store.add(TWENTY, "fact", source=f"auto-capture:{older}")
        mine, decision = store.add(THIRTY, "fact", source="manual")
        assert decision.action == "replace" and mine.id == fact.id
        assert world.manager.delete_conversation(older) is True
        kept = store.get(fact.id)
        assert (kept.text, kept.source) == (THIRTY, "manual"), "the user's words stay when the conversation goes"
        assert layer.items[fact.id] == THIRTY and [r.text for r in store.list()] == [THIRTY], (
            "the older value never comes back")
    finally:
        world.restore()


def test_nr8_the_vector_is_never_another_texts(tmp_path):
    layer = _Layer()
    world = ft._world(tmp_path, vectors=layer)
    try:
        store = world.store()
        canonical = world.mod("memory.canonical_store").get_canonical_store()
        drawn, _ = store.add(TWENTY, "fact", source="auto-capture:a1")
        layer.fail = True
        replaced, decision = store.add(THIRTY, "fact", source="manual")
        assert decision.action == "replace" and replaced.text == THIRTY
        assert drawn.id not in layer.items, "no embedding for the new text: the old text's vector dropped"
        assert (drawn.id, "add") in canonical.owed_vectors(), "and owed"
        layer.fail = False
        assert store.settle_vectors() >= 1 and layer.items[drawn.id] == THIRTY, "settled on the new text"
        canonical.owe_vector(drawn.id, "add")
        layer.items[drawn.id] = TWENTY
        store.settle_vectors()
        assert layer.items[drawn.id] == THIRTY, "an owed add replaces a vector held of another text"
        assert canonical.owed_vectors() == []
    finally:
        world.restore()


def test_nr9_a_peers_change_of_text_drops_this_devices_vector_at_once(tmp_path):
    layer = _Layer()
    world = ft._world(tmp_path, vectors=layer)
    try:
        store = world.store()
        canonical = world.mod("memory.canonical_store").get_canonical_store()
        ft._peer_fact(world, "p1", TWENTY, "auto-capture:a1", updated_at="2026-01-01T00:00:00+00:00")
        layer.items["p1"] = TWENTY  # this device's vector of the peer's fact
        ft._peer_fact(world, "p1", THIRTY, "auto-capture:b2", updated_at="2026-01-02T00:00:00+00:00")
        assert "p1" not in layer.items, "the old text's vector dropped at once"
        assert ("p1", "add") in canonical.owed_vectors(), "the new text's owed"
        assert not [text for text in layer.items.values() if "20 videos" in text], "the old words never stay"
        store.settle_vectors()
        assert layer.items["p1"] == THIRTY
        ft._peer_fact(world, "p1", THIRTY, "auto-capture:b2", updated_at="2026-01-03T00:00:00+00:00")
        assert layer.items["p1"] == THIRTY and canonical.owed_vectors() == [], "the same text: the vector stays"
    finally:
        world.restore()


def test_nr10_the_readers_of_the_decision(tmp_path):
    typed = "I adopted a second cat."
    mirror = [{"role": "user", "content": typed, "origin": "typed", "segments": []}]
    results = [(SimpleNamespace(id="f1", text=typed), SimpleNamespace(action="insert")),
               (SimpleNamespace(id="f2", text="The user has two cats."), SimpleNamespace(action="replace")),
               (SimpleNamespace(id="f3", text="The user likes cats."), SimpleNamespace(action="merge"))]
    loaded, _handed, restore = pwc._extraction_world(mirror, results, [])
    try:
        pwc_mod, routes = loaded[pwc._PW], loaded[pwc._MEMORY_ROUTES]
        pwc_mod.set_pending_store(pwc._queue(pwc_mod, tmp_path))
        out = routes.extract_facts("conv-x")
    finally:
        restore()
    assert out.facts_added == 1, f"a replacement is not an added fact: {out}"

    class _Claiming(tl._MemorySeam):
        def __init__(self, records):
            super().__init__(records)
            self.claimed = []

        def claim(self, fact_id, source, *, user_id=None):
            self.claimed.append((fact_id, source))
            return True

    text = "Alice lives in Lyon."
    memory = _Claiming([SimpleNamespace(id="f1", text=text, category="fact")])
    session, restore = _terminal(memory)
    try:
        assert [event.kind for event in session.handle(f"/adopt-memory f1 {_sha(text)[:16]}")] == ["info"]
    finally:
        restore()
    assert memory.adopted == [("f1", _sha(text))] and memory.claimed == [("f1", "manual")], (
        "adopted at the terminal is the user's, as by the route: never replaced by a later statement")


def test_nr11_the_older_conversations_deletion_empties_the_log_and_the_caches_after_a_replacement(tmp_path):
    world = ft._world(tmp_path, vectors=_Layer())
    try:
        store = world.store()
        canonical = world.mod("memory.canonical_store").get_canonical_store()
        emptied = []
        canonical._forget_cached_answers = lambda: emptied.append("caches")
        older = ft._conversation(world, "Lyon")
        fact, _ = store.add(TWENTY, "fact", source=f"auto-capture:{older}")
        path = world.data / "memory_facts.db"
        keeper = ft._keeper(path)
        store.add(THIRTY, "fact", source="manual")
        assert store.get(fact.id).text == THIRTY, "control: replaced"
        assert world.manager.delete_conversation(older) is True
        held = ft._bytes(path)
        keeper.close()
        assert b"20 videos" not in held, "the older conversation's words stayed in the facts' file or its log"
        assert b"30 videos" in held, "control: the kept fact is read from the same bytes"
        assert emptied, "the caches kept answers the older words entered"
    finally:
        world.restore()


def test_nr12_a_fact_put_in_the_trash_before_the_write_takes_no_replacement(tmp_path):
    world = ft._world(tmp_path, vectors=_Layer())
    try:
        store = world.store()
        canonical = world.mod("memory.canonical_store").get_canonical_store()
        drawn, _ = store.add(TWENTY, "fact", source="auto-capture:a1")
        real_get = canonical.get
        stamps = []

        def get(fact_id, *, user_id=None):
            record = real_get(fact_id, user_id=user_id)
            if fact_id == drawn.id and getattr(record, "active", False) and not stamps:
                canonical.soft_delete(fact_id)  # the user trashes it between the read and the write
                stamps.append(real_get(fact_id).updated_at)  # the day its time in the trash began
            return record

        canonical.get = get
        written, decision = store.add(THIRTY, "fact", source="manual")
        canonical.get = real_get
        assert decision.action == "insert" and written.id != drawn.id, f"written anew: {decision}"
        trashed = real_get(drawn.id)
        assert (trashed.active, trashed.text, trashed.updated_at) == (False, TWENTY, stamps[0]), (
            "the trashed fact took no words and its days in the trash did not restart")
    finally:
        world.restore()


def test_nr13_a_fact_changed_since_the_duplicate_was_found_is_decided_again(tmp_path):
    world = ft._world(tmp_path, vectors=_Layer())
    try:
        store = world.store()
        cat, _ = store.add("The user has a cat named Luna.", "fact", source="auto-capture:a1")
        dedup = store._dedup
        real = dedup.find_duplicate
        once = []

        def find_duplicate(text, **kwargs):
            decision = real(text, **kwargs)
            if "Miso" in text and not once:
                once.append(True)  # another writer replaces the fact meanwhile
                store.add("The user has a dog named Luna.", "fact", source="manual")
            return decision

        dedup.find_duplicate = find_duplicate
        miso, decision = store.add("The user has a cat named Miso.", "fact", source="agent")
        dedup.find_duplicate = real
        assert store.get(cat.id).text == "The user has a dog named Luna.", "the other writer's fact is intact"
        assert decision.action == "insert" and miso.id != cat.id, f"decided again on what it reads now: {decision}"
    finally:
        world.restore()


def test_nr14_an_owed_add_with_no_embedding_drops_a_vector_of_another_text(tmp_path):
    layer = _Layer()
    world = ft._world(tmp_path, vectors=layer)
    try:
        store = world.store()
        canonical = world.mod("memory.canonical_store").get_canonical_store()
        drawn, _ = store.add(THIRTY, "fact", source="auto-capture:a1")
        layer.items[drawn.id] = TWENTY  # a vector of the old text, left by a drop that failed
        canonical.owe_vector(drawn.id, "add")
        layer.fail = True
        store.settle_vectors()
        assert drawn.id not in layer.items, "no embedding for the new text: the old text's vector goes all the same"
        assert (drawn.id, "add") in canonical.owed_vectors(), "the add still owed"
    finally:
        world.restore()


def test_nr15_a_replacement_whose_reinforcement_fails_leaves_no_vector_of_the_old_text(tmp_path):
    layer = _Layer()
    world = ft._world(tmp_path, vectors=layer)
    try:
        store = world.store()
        canonical = world.mod("memory.canonical_store").get_canonical_store()
        drawn, _ = store.add(TWENTY, "fact", source="auto-capture:a1")

        def touch(fact_id, *, user_id=None):
            raise RuntimeError("database is locked")

        canonical.touch = touch
        replaced, decision = store.add(THIRTY, "fact", source="manual")
        assert decision.action == "replace" and replaced.text == THIRTY
        assert layer.items[drawn.id] == THIRTY and canonical.owed_vectors() == [], (
            "a reinforcement that failed never leaves the old text's vector, nor a debt")
    finally:
        world.restore()


def test_nr16_an_adoption_and_its_claim_are_one_act(tmp_path):
    world = ft._world(tmp_path, vectors=_Layer(), routes=True)
    try:
        store = world.store()
        dedup = world.mod("memory.dedup")
        routes, schemas = world.mod("api.routes_memory"), world.mod("api.schemas")
        drawn, _ = store.add(TWENTY, "fact", source="auto-capture:a1")
        held = []
        canonical = store._canonical
        real_adopt = canonical.adopt

        def adopt(fact_id, digest, *, user_id=None):
            held.append(dedup._WRITE_LOCK._is_owned())
            return real_adopt(fact_id, digest, user_id=user_id)

        def ask(fact_id, text):
            request = schemas.MemoryAdoptRequest(items=[{"id": fact_id, "digest": _sha(text)}])
            return routes.adopt_memories(request, current_user={"sub": None})

        canonical.adopt = adopt
        assert ask(drawn.id, TWENTY) == {"adopted": [drawn.id], "refused": []}
        assert held == [True], "adopted under the writes' lock: no replacement between the adoption and the claim"
        now = store.get(drawn.id)
        assert (now.source, now.text) == ("manual", TWENTY) and drawn.id not in _unendorsed(store)
        assert ask(drawn.id, THIRTY) == {"adopted": [], "refused": [drawn.id]}, "another text's digest adopts nothing"

        def claim(*_a, **_k):
            raise RuntimeError("the vector layer is down")

        other, _ = store.add("The user has a cat named Luna.", "fact", source="auto-capture:a1")
        store.claim = claim
        assert ask(other.id, "The user has a cat named Luna.") == {"adopted": [other.id], "refused": []}, (
            "the endorsement written stands when the claim fails")
        assert other.id not in _unendorsed(store)
    finally:
        world.restore()


def test_nr17_a_category_outside_the_canon_keeps_the_facts_own_on_a_replacement(tmp_path):
    world = ft._world(tmp_path, vectors=_Layer())
    try:
        store = world.store()
        drawn, _ = store.add(TWENTY, "project", source="auto-capture:a1")
        replaced, decision = store.add(THIRTY, "hobby", source="agent")
        assert decision.action == "replace" and (replaced.text, replaced.category) == (THIRTY, "project")
        liked, _ = store.add("The user likes green tea in the morning.", "preference", source="auto-capture:a1")
        pending = world.mod("pending_writes")
        pending.apply_write("memory", "add", {"text": "The user likes black tea in the morning."}, source="agent",
                            memory_store=store)
        assert store.get(liked.id).category == "preference", "an act that named no category keeps the fact's own"
    finally:
        world.restore()



def test_nr18_an_edit_keeps_no_vector_of_the_old_text(tmp_path):
    layer = _Layer()
    world = ft._world(tmp_path, vectors=layer)
    try:
        store = world.store()
        canonical = world.mod("memory.canonical_store").get_canonical_store()
        older = ft._conversation(world, "Lyon")
        fact, _ = store.add(TWENTY, "fact", source=f"auto-capture:{older}")
        layer.fail = True
        assert store.update(fact.id, text=THIRTY).text == THIRTY
        assert fact.id not in layer.items and (fact.id, "add") in canonical.owed_vectors(), (
            "no embedding for the edited text: the old text's vector dropped and the add owed")
        layer.fail = False
        cat, _ = store.add("The user has a cat named Luna.", "fact", source=f"auto-capture:{older}")
        real_update = layer.update

        def failing(*_a, **_k):
            raise RuntimeError("database is locked")

        layer.update = failing
        try:
            store.update(cat.id, text="The user has a cat named Miso.")
        except RuntimeError:
            pass
        layer.update = real_update
        assert layer.items.get(cat.id) != "The user has a cat named Luna." and (cat.id, "add") in \
            canonical.owed_vectors(), "a vector layer that failed: the old text's vector dropped, the add owed"
        assert world.manager.delete_conversation(older) is True
        assert not [text for text in layer.items.values() if "20 videos" in text or "Luna" in text], (
            "the conversation's words stayed in the vectors")
    finally:
        world.restore()


def test_nr19_a_restore_and_a_drop_owed_never_keep_another_texts_vector(tmp_path):
    layer = _Layer()
    world = ft._world(tmp_path, vectors=layer)
    try:
        store = world.store()
        canonical = world.mod("memory.canonical_store").get_canonical_store()
        fact, _ = store.add(TWENTY, "fact", source="auto-capture:a1")
        layer.refuse = fact.id  # this device's vector layer fails the drop
        ft._peer_fact(world, fact.id, THIRTY, "manual", active=False, owner="local",
                      updated_at="2099-01-01T00:00:00+00:00")
        layer.refuse = None
        assert layer.items[fact.id] == TWENTY and (fact.id, "drop") in canonical.owed_vectors(), "control"
        assert store.restore(fact.id)
        assert layer.items[fact.id] == THIRTY, "the restore wrote the restored text's vector over the old one"
        store.settle_vectors()
        assert layer.items[fact.id] == THIRTY and canonical.owed_vectors() == []
        layer.items[fact.id] = TWENTY
        canonical.owe_vector(fact.id, "drop")
        store.settle_vectors()
        assert layer.items.get(fact.id) != TWENTY, "a drop owed on a fact in service drops a vector of another text"
    finally:
        world.restore()


def test_nr20_the_trash_pass_never_undoes_a_write_made_meanwhile(tmp_path):
    layer = _Layer()
    world = ft._world(tmp_path, vectors=layer)
    try:
        store = world.store()
        canonical = world.mod("memory.canonical_store").get_canonical_store()
        fact, _ = store.add(TWENTY, "fact", source="auto-capture:a1")
        canonical.owe_vector(fact.id, "add")
        real_embed, done = layer.embed, []

        def embed(text):
            if text == TWENTY and not done:
                done.append(True)  # the user's words land while the pass asks the embedder, which gives nothing
                store.add(THIRTY, "fact", source="manual", embedding=[9.0, 1.0])
                return None
            return real_embed(text)

        layer.embed = embed
        store.settle_vectors()
        assert layer.items[fact.id] == THIRTY, "the pass dropped the vector of the text written meanwhile"
        other, _ = store.add("The user has a cat named Luna.", "fact", source="auto-capture:a1")
        canonical.owe_vector(other.id, "add")
        done.clear()

        def embed_racing_a_peer(text):
            if text == "The user has a cat named Luna." and not done:
                done.append(True)  # a peer's change of text lands while the pass asks the embedder
                ft._peer_fact(world, other.id, "The user has a cat named Miso.", "manual", owner="local",
                              updated_at="2099-01-01T00:00:00+00:00")
            return real_embed(text)

        layer.embed = embed_racing_a_peer
        store.settle_vectors()
        assert (other.id, "add") in canonical.owed_vectors(), "the debt the peer's change left is kept"
        layer.embed = real_embed
        store.settle_vectors()
        assert layer.items[other.id] == "The user has a cat named Miso."
    finally:
        world.restore()


def test_nr21_an_adoption_whose_claim_fails_says_so_once(tmp_path):
    class _Failing(tl._MemorySeam):
        def claim(self, fact_id, source, *, user_id=None):
            raise RuntimeError("the vector layer is down")

    text = "Alice lives in Lyon."
    memory = _Failing([SimpleNamespace(id="f1", text=text, category="fact")])
    session, restore = _terminal(memory)
    try:
        said = [(event.kind, event.text) for event in session.handle(f"/adopt-memory f1 {_sha(text)[:16]}")]
    finally:
        restore()
    assert memory.adopted == [("f1", _sha(text))], "the adoption is written"
    assert len(said) == 1 and said[0][0] == "info", said
    assert "not yet made yours" in said[0][1] and "stays when its conversation goes" not in said[0][1], said


def test_nr22_a_replacement_lands_only_on_the_fact_as_it_was_judged(tmp_path):
    world = ft._world(tmp_path, vectors=_Layer())
    try:
        store = world.store()
        canonical = world.mod("memory.canonical_store").get_canonical_store()
        drawn, _ = store.add(TWENTY, "fact", source="auto-capture:a1")
        real_update, once = canonical.update, []

        def update(fact_id, **kwargs):
            if kwargs.get("text") == THIRTY and not once:
                once.append(True)  # another process makes the fact the user's between the read and the write
                real_update(fact_id, source="manual")
            return real_update(fact_id, **kwargs)

        canonical.update = update
        landed, decision = store.add(THIRTY, "fact", source="agent")
        canonical.update = real_update
        now = store.get(drawn.id)
        assert (now.text, now.source) == (TWENTY, "manual"), "a fact made the user's meanwhile was rewritten"
        assert decision.action == "merge" and landed.id == drawn.id, decision
    finally:
        world.restore()
