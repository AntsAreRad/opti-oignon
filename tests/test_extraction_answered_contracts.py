#!/usr/bin/env python3
"""A model's answer is an answer: the pattern fallback runs only when no model answered.

The extraction asks a model for at most a couple of durable facts; a model that judges nothing durable answers an
empty array. The pattern fallback is for a pass that got no answer at all -- no backend, no model, a call that
failed, too few turns -- never for a model that answered, whatever it answered: the patterns read the user's turns,
not the reply, cut their captures at a fixed width, and wrote debris over the model's judgement ("The user likes
yet"). This suite pins:

  * XA1 -- a model answering an empty array writes nothing, the patterns would have found a name;
  * XA2 -- a model whose every fact the validation drops writes nothing of the patterns either;
  * XA3 -- a reply out of the form asked (prose, broken JSON, an unclosed thinking block, items with no ``fact``
    text, nothing at all) is still the model's answer: nothing written, said once a model, by its length alone;
  * XA4 -- an array behind a closed thinking block (its own brackets never read as the answer) or a code fence is
    the answer, an empty one included;
  * XA5 -- no backend, no model chosen, a failing call and too few turns are no answer: the patterns run, and
    ``extract`` keeps its shape (a list, never an exception).

Loaded through the shared isolation window (the extraction suite's loader). Local-only.
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_memory_extraction_bounds_contracts as ex  # noqa: E402

_NAMED = [
    {"role": "user", "content": "My name is Alice."},
    {"role": "assistant", "content": "Nice to meet you."},
    {"role": "user", "content": "I like the options you provided"},
]
_PATTERNS = ["The user's name is Alice", "The user likes the options you provided"]


def _extractor(mod, reply, store=None, model="stub"):
    return mod.FactExtractor(store or ex._Store(), chat_fn=ex._chat_returning(reply), model=model)


def _out_of_form(caplog):
    return [r.getMessage() for r in caplog.records if "out of the form asked" in r.getMessage()]


def test_xa1_an_empty_array_from_the_model_writes_nothing(caplog):
    mod, restore = ex._load()
    try:
        assert [f.text for f in mod.regex_fallback(_NAMED)] == _PATTERNS, "the patterns would find these"
        with caplog.at_level(logging.DEBUG, logger=mod.logger.name):
            assert _extractor(mod, "[]").extract_with_fallback(_NAMED) == []
            store = ex._Store()
            assert _extractor(mod, "[]", store).extract_and_store(_NAMED, source="auto-capture:c1") == []
            assert store.add_calls == [], "the model judged nothing durable: nothing written"
            assert _extractor(mod, '{"facts": []}').extract_with_fallback(_NAMED) == [], "the object form, empty"
        assert _out_of_form(caplog) == [], "an empty array is in the form asked: nothing said"
    finally:
        restore()


def test_xa2_an_answer_the_validation_empties_writes_nothing_of_the_patterns():
    mod, restore = ex._load()
    try:
        long_fact = "The user " + "really " * 14 + "likes long walks"
        reply = f'[{{"fact": "{long_fact}", "category": "preference"}}, {{"fact": "ab", "category": "fact"}}]'
        extractor = _extractor(mod, reply)
        assert extractor.extract(_NAMED) == []
        assert extractor.extract_with_fallback(_NAMED) == [], "the model answered; its facts did not pass"
    finally:
        restore()


def test_xa3_a_reply_out_of_the_form_asked_is_the_models_answer_and_said_once(caplog):
    mod, restore = ex._load()
    try:
        out_of_form = ("I could not find any durable fact here.", '[{"fact": "The user', "",
                       "<think>The user said their name is", '[{"text": "Alice lives in Lyon."}]',
                       '["The user keeps bees"]', '{"facts": "none"}', '[{"fact": null, "category": "fact"}]',
                       '[{"fact": 20260}]', '[{"fact": ["The user keeps bees"], "category": "fact"}]',
                       '[{"fact": true}]', "[" * 20000 + "]" * 20000)
        in_form = ("[]", '[{"fact": "' + "word " * 20 + '", "category": "fact"}]', '{"facts": []}')
        with caplog.at_level(logging.DEBUG, logger=mod.logger.name):
            for n, reply in enumerate(out_of_form + in_form):
                model = f"m{n}"
                assert _extractor(mod, reply, model=model).extract_with_fallback(_NAMED) == [], reply[:40]
                store = ex._Store()
                written = _extractor(mod, reply, store, model=model).extract_and_store(_NAMED, source="auto-capture:c1")
                assert written == [] and store.add_calls == [], (reply[:40], store.add_calls)
        said = _out_of_form(caplog)
        for n, reply in enumerate(out_of_form + in_form):
            mine = [m for m in said if f" m{n} " in m]
            assert len(mine) == (1 if reply in out_of_form else 0), (reply[:40], mine)
        logged = [r.getMessage() for r in caplog.records]
        assert not [m for m in logged if any(word in m for word in ("durable", "Alice", "Lyon", "bees", "think"))], \
            f"its length, never its words, at every level: the reply is drawn from the user's turns ({logged})"

        class Unreadable:
            @property
            def message(self):
                raise RuntimeError("a reply that cannot be read")

        store = ex._Store()
        returned = mod.FactExtractor(store, chat_fn=lambda **_kw: Unreadable(), model="stub")
        assert returned.extract_with_fallback(_NAMED) == [], "the call returned: its reply, however read, is the answer"
        assert returned.extract_and_store(_NAMED, source="auto-capture:c1") == [] and store.add_calls == []
    finally:
        restore()


def test_xa4_an_array_behind_thinking_or_a_fence_is_an_answer(caplog):
    mod, restore = ex._load()
    try:
        with caplog.at_level(logging.DEBUG, logger=mod.logger.name):
            for reply in ("<think>nothing [durable] here</think>[]", "```json\n[]\n```", "Here it is: []"):
                assert _extractor(mod, reply).extract_with_fallback(_NAMED) == [], reply
            kept = _extractor(mod, '<think>maybe [one] fact</think>[{"fact": "The user keeps bees", '
                                   '"category": "fact"}]')
            assert [(f.text, f.origin) for f in kept.extract_with_fallback(_NAMED)] == [("The user keeps bees",
                                                                                         "llm")]
        assert _out_of_form(caplog) == [], "in the form asked: nothing said"
    finally:
        restore()


def test_xa5_no_backend_no_model_a_failing_call_and_too_few_turns_are_no_answer():
    mod, restore = ex._load()
    try:
        def failing(**_kw):
            raise RuntimeError("model down")

        broken = mod.FactExtractor(ex._Store(), chat_fn=failing, model="stub")
        assert broken.extract(_NAMED) == [], "a list, never an exception"
        assert [f.text for f in broken.extract_with_fallback(_NAMED)] == _PATTERNS
        alone = mod.FactExtractor(ex._Store())
        assert alone.extract(_NAMED) == [] and [f.text for f in alone.extract_with_fallback(_NAMED)] == _PATTERNS
        asked = []
        counted = mod.FactExtractor(ex._Store(), chat_fn=lambda **kw: asked.append(kw) or {"message": {
            "content": "[]"}}, model="stub")
        assert [f.text for f in counted.extract_with_fallback(_NAMED[:1], min_messages=2)] == [_PATTERNS[0]]
        assert asked == [], "too few turns: no model asked, the patterns run"
        unchosen = mod.FactExtractor(ex._Store(), chat_fn=lambda **kw: asked.append(kw) or {"message": {
            "content": "[]"}}, fallback_models=[])
        assert [f.text for f in unchosen.extract_with_fallback(_NAMED)] == _PATTERNS
        assert asked == [], "no model chosen: none asked, the patterns run"
    finally:
        restore()
