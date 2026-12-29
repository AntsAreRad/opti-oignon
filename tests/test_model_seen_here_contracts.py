"""The list of models says what this machine saw of each one running, and estimates nothing.

  * MS1 -- THE STORE KEEPS WHAT WAS SEEN: a reply's speed by the engine's own counts, the last one a model, never one too
    short to tell or half said; of the last load, what it took and what the GPU held, only where both are known.
  * MS2 -- THE LIST SAYS IT: on the card, partly, on the processor; larger than the card only for a file never loaded;
    nothing when nothing was seen or read.
  * MS3 -- IN WORDS, in the composer's list, and a reply's end is what is measured.

Local-only. Needs Node >= 22.6.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_governor_learned_placement_contracts as _gl  # noqa: E402
from _frontend import read, run_ts  # noqa: E402

BUDGET_S = {
    "test_ms1_the_store_keeps_what_was_seen": 5.0,
    "test_ms2_the_list_says_it": 8.0,
    "test_ms3_in_words": 6.0,
}
_GIB = 1024**3
_DRIVER = r"""
const { seenHere } = await import(process.env.OO_WORDS);
const same = (a, b) => { if (a !== b) throw new Error(`${a} is not ${b}`); };
same(seenHere({}), undefined);
same(seenHere({ placed: null, speed: null }), undefined);
same(seenHere({ placed: 'card', speed: 41.6 }), 'On the card last time, 42 tokens/s');
same(seenHere({ placed: 'split', speed: 3.14 }), 'Partly on the card last time, 3.1 tokens/s');
same(seenHere({ placed: 'processor' }), 'On the processor last time');
same(seenHere({ placed: 'too_large' }), 'Larger than the card');
same(seenHere({ speed: 12 }), '12 tokens/s');
console.log('PASS words');
"""


def test_ms1_the_store_keeps_what_was_seen(tmp_path):
    rg, restore = _gl._open()
    try:
        store = rg.AdaptStore(tmp_path / "g.db")
        assert store.seen_running() == ({}, {})
        assert store.record_reply_speed("a", {"eval_count": 100, "eval_duration": 4_000_000_000}) is True
        assert store.record_reply_speed("a", {"eval_count": 300, "eval_duration": 6_000_000_000}) is True
        for extra in (None, {}, {"eval_count": 300}, {"eval_count": 19, "eval_duration": 10**9},
                      {"eval_count": 300, "eval_duration": 0}, {"eval_count": True, "eval_duration": 10**9}):
            assert store.record_reply_speed("a", extra) is False, extra
        store.record_model_cost("a", "old", 9 * _GIB, observed_at=1.0, on_gpu_bytes=0)
        store.record_model_cost("a", "new", 8 * _GIB, observed_at=2.0, on_gpu_bytes=8 * _GIB)
        store.record_model_cost("b", "old", 8 * _GIB, observed_at=1.0, on_gpu_bytes=8 * _GIB)
        store.record_model_cost("b", "new", 8 * _GIB, observed_at=2.0)
        assert store.seen_running() == ({"a": (8 * _GIB, 8 * _GIB)}, {"a": 50.0}), "b's last load does not say where"
    finally:
        restore()


def test_ms2_the_list_says_it(monkeypatch):
    from opti_oignon import resource_governor
    from opti_oignon.api import routes_models as routes

    names = ("card", "split", "processor", "huge", "small", "loaded")
    records = [types.SimpleNamespace(name=name, extra={"size_bytes": (30 if name in ("huge", "loaded") else 4) * _GIB})
               for name in names]
    loads = {"card": (5, 5), "split": (5, 2), "processor": (5, 0), "loaded": (30, 8)}
    seen = {"room": 8.0}
    governor = types.SimpleNamespace(
        store=types.SimpleNamespace(seen_running=lambda: (loads, {"card": 41.5})),
        get_snapshot_fast=lambda: types.SimpleNamespace(capacity_gb=seen["room"]))
    monkeypatch.setattr(resource_governor, "get_resource_governor", lambda: governor)
    monkeypatch.setattr(routes, "get_ollama_models", lambda: records)
    monkeypatch.setattr(routes, "backend_for", lambda: None)
    monkeypatch.setattr(routes, "gguf_backend", lambda: None)
    monkeypatch.setattr(routes, "writes_text", lambda name, backend: True)
    told = {one["name"]: one["placed"] for one in routes.list_models()["models"]}
    assert told == {"card": "card", "split": "split", "processor": "processor", "huge": "too_large", "small": None,
                    "loaded": "split"}
    assert [one["speed"] for one in routes.list_models()["models"]] == [41.5, None, None, None, None, None]
    seen["room"] = None
    assert {one["name"]: one["placed"] for one in routes.list_models()["models"]}["huge"] is None, "no card was read"

    def broken():
        raise RuntimeError("no store")

    monkeypatch.setattr(resource_governor, "get_resource_governor", broken)
    assert {one["placed"] for one in routes.list_models()["models"]} == {None}, "listed all the same"


def test_ms3_in_words():
    run_ts({"OO_WORDS": "frontend/src/lib/models/words.ts"}, _DRIVER, "words")
    assert "description: seenHere(model)," in read("frontend/src/lib/components/chat/ModelSelector.svelte")
    stream = read("opti_oignon/executor.py").split("for chunk in stream_iter:", 1)[1].split("routing.timeout", 1)[0]
    assert '_keep_reply_speed(routing.model, getattr(chunk, "extra", None))' in stream
