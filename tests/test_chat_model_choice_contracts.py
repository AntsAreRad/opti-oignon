"""Contracts of the chat model the memory's background passes ask (block 284b): the extraction of facts, the audit of
the facts and the summary of the path without the onion each chose, when none of its list was installed, the first
name installed in alphabetical order -- an embedding model on a machine that holds one, whose chat fails, so the
facts came from the patterns alone. One rule now, word for word in each module (each loads alone).

  * XM1 -- THE RULE: the chat model this machine names for its librarian first, then the module's list, each by its
    whole name or as the first part of an installed name, the names read sorted (the same name in every process);
    never an installed name no candidate names; a candidate the backend says cannot chat (no ``completion``) left
    out, said once; capabilities that cannot be read keep it, said once; a listing that cannot be read: the
    machine's name unverified, else the module's first (as before), else none; none installed: none, said once.
    The function is the same, word for word, in the three modules.
  * XM2 -- THE EXTRACTION: on a machine whose only models are the librarian's and an embedding model, it asks the
    librarian's, with its context and residence and asked not to think; with none of them it asks no model, and a
    model installed after is found at the next call; one of its list is asked as before, not to think, with no
    context or residence of the librarian's; a model it was given is asked as given.
  * XM3 -- THE AUDIT likewise: the librarian's model with its context and residence, never a name the backend does
    not hold, not to think.
  * XM4 -- THE SUMMARY likewise: the librarian's model first, with its context and residence, not to think; one of
    its own list with neither; no backend, no model, as before.
  * XM5 -- THE MACHINE'S MODEL is the one ``local.yaml`` names for the librarian, with the context and residence of
    the librarian's configuration; never the shipped file's stand-in: no ``local.yaml``, or one that names none,
    names none. The executor, which loads the onion, hands that reader to the inference registry, where the three
    passes read it without importing the onion; nothing handed in, or a reader that fails, names none.
  * XM6 -- THE BACKEND'S CAPABILITIES: Ollama's listed capabilities, read once a model; None, never an empty
    answer, when ``show`` fails or says none; a ``show`` that failed is asked again, not kept, so a model that
    thinks is still told not to once Ollama answers.

Local-only (the public distribution ships no tests).
"""
import ast
import logging
import shutil
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _onion_journal as oj  # noqa: E402
from _isolation import REPO, isolate, source  # noqa: E402

BUDGET_S = {
    "test_xm1_the_rule": 4.0,
    "test_xm2_the_extraction": 4.0,
    "test_xm3_the_audit": 4.0,
    "test_xm4_the_summary": 4.0,
    "test_xm5_the_machines_model_is_local_yamls": 6.0,
    "test_xm6_the_backends_capabilities": 4.0,
}

PICKERS = (("memory/extraction.py", "opti_oignon.memory.extraction"),
           ("memory/curation.py", "opti_oignon.memory.curation"),
           ("context_summary.py", "opti_oignon.context_summary"))
MACHINE = ("qwen3.5:4b", 8192, "5m")
EMBED = "coderankembed-f16:latest"
FACTS_REPLY = '[{"fact": "The user lives in Lyon.", "category": "identity"}]'


class _Backend:
    """A registry's active backend: its listing (None: it cannot list), each model's capabilities (``"raise"``: the
    read fails; absent: a chat model), and every request it was sent."""

    def __init__(self, names, caps=None, reply=FACTS_REPLY):
        self.names, self.caps, self.reply, self.calls = names, dict(caps or {}), reply, []

    def list_models(self):
        return None if self.names is None else [types.SimpleNamespace(name=name) for name in self.names]

    def capabilities(self, model):
        found = self.caps.get(model, ("completion",))
        if found == "raise":
            raise RuntimeError("show failed")
        return found

    def generate(self, *, model, messages, options=None, **kw):
        self.calls.append({"model": model, "options": dict(options or {}), **kw})
        return types.SimpleNamespace(content=self.reply)


def _seeds(backend, machine):
    """The inference registry the three modules reach: its backend, and the machine's chat model as the surface that
    loads the onion hands it in (``machine_chat_model``). The onion itself is never seeded: they do not import it."""
    registry = types.SimpleNamespace(active=backend, resolve_backend=lambda model=None: backend)
    seeds = {"opti_oignon.inference_backend": types.ModuleType("opti_oignon.inference_backend")}
    seeds["opti_oignon.inference_backend"].get_backend_registry = lambda: registry
    seeds["opti_oignon.inference_backend"].machine_chat_model = lambda: machine
    return seeds


def _load(rel, name, backend=None, machine=None):
    loaded, restore = isolate(targets={name: source(*rel.split("/"))}, seeded=_seeds(backend, machine),
                              packages=("opti_oignon.memory",))
    return loaded[name], restore


def _said(caplog, words):
    return sum(1 for record in caplog.records if words in record.getMessage())


def test_xm1_the_rule(caplog):
    dumps = []
    for rel, _name in PICKERS:
        tree = ast.parse((REPO / "opti_oignon" / rel).read_text(encoding="utf-8"))
        dumps.append([ast.dump(node) for node in tree.body
                      if isinstance(node, ast.FunctionDef) and node.name in ("_pick_chat_model", "_say_pick")])
    assert len(dumps[0]) == 2 and dumps[0] == dumps[1] == dumps[2], "the same function, word for word, in the three"
    mod, restore = _load(*PICKERS[0])
    try:
        pick = mod._pick_chat_model
        installed = {"qwen3.5:4b", EMBED, "qwen2.5:3b-z", "qwen2.5:3b-instruct-q4_K_M"}
        assert pick(installed, ["qwen2.5:3b"], named="qwen3.5:4b") == ("qwen3.5:4b", "named"), "the machine's first"
        assert pick(installed, ["qwen2.5:3b"]) == ("qwen2.5:3b-instruct-q4_K_M", "listed"), "a whole first part"
        for order in (sorted(installed), sorted(installed, reverse=True)):
            assert pick(set(order), ["qwen2.5:3b"]) == ("qwen2.5:3b-instruct-q4_K_M", "listed"), "sorted"
        assert pick({EMBED}, ["qwen2.5:3b", "llama3.2:3b"]) == (None, None), "never a name no candidate names"
        assert pick({"qwen2.5:7b"}, ["qwen2.5:3b"]) == (None, None), "a candidate's whole name, not its family"
        mistral = {"mistral-nemo:12b", "mistral:latest"}
        assert pick(mistral, [], named="mistral") == ("mistral:latest", "named"), "untagged is tagged latest"
        assert pick(mistral, ["mistral"]) == ("mistral:latest", "listed")
        assert pick({"mistral-nemo:12b"}, ["mistral"]) == (None, None), "never another model of the name's start"
        assert pick(None, [], named="mistral") == ("mistral", "unverified"), "asked as the machine wrote it"
        gguf = "Qwen3-4B-Instruct-Q4_K_M.gguf"
        assert pick({gguf, "embed.gguf"}, ["qwen2.5:3b"], named=gguf) == (gguf, "named"), "a llama.cpp file as written"
        assert pick({"qwen3-4b"}, [], named="qwen3-4b") == ("qwen3-4b", "named"), "a llama-server alias as written"
        port = {"localhost:5000/lib/qwen3.5:4b", "localhost:5000/lib/qwen3:latest"}
        assert pick(port, [], named="localhost:5000/lib/qwen3") == ("localhost:5000/lib/qwen3:latest", "named"), (
            "a registry's port is no tag")
        with caplog.at_level(logging.WARNING):
            caps = {"emb:latest": ("embedding",)}.get
            for _ in range(2):
                assert pick({"emb:latest", "qwen2.5:3b"}, ["qwen2.5:3b"], named="emb:latest",
                            capabilities=lambda name: caps(name, ("completion", "tools"))) == ("qwen2.5:3b", "listed")
            assert _said(caplog, "emb:latest cannot chat") == 1, "left out, said once"
            for reader in (lambda name: None, lambda name: (_ for _ in ()).throw(RuntimeError("down"))):
                assert pick({"qwen3.5:4b"}, [], named="qwen3.5:4b", capabilities=reader) == ("qwen3.5:4b", "named")
            assert _said(caplog, "capabilities of qwen3.5:4b could not be read") == 1, "kept, said once"
            assert pick(None, ["qwen2.5:3b"], named="qwen3.5:4b") == ("qwen3.5:4b", "unverified")
            assert _said(caplog, "could not be listed; qwen3.5:4b") == 1, "said once"
            assert pick(None, ["qwen2.5:3b"]) == ("qwen2.5:3b", "unverified"), "the module's first, as before"
            assert pick(None, []) == (None, None)
            for _ in range(2):
                assert pick({EMBED}, ["qwen2.5:3b"], who="a pass") == (None, None)
            assert _said(caplog, "a pass: no chat model installed") == 1, "none, said once a process"
    finally:
        restore()


def test_xm2_the_extraction():
    typed = [{"role": "user", "content": "I live in Lyon."}]
    backend = _Backend(["qwen3.5:4b", EMBED], caps={EMBED: ("embedding",)})
    mod, restore = _load(*PICKERS[0], backend=backend, machine=MACHINE)
    try:
        facts = mod.FactExtractor().extract(typed, min_messages=1)
        assert [f.text for f in facts] == ["The user lives in Lyon."], "control: the reply read"
        (call,) = backend.calls
        assert call["model"] == "qwen3.5:4b" and call["think"] is False and call["keep_alive"] == "5m"
        assert call["options"]["num_ctx"] == 8192, "the librarian's context: one load of the model"
    finally:
        restore()
    backend = _Backend([EMBED], caps={EMBED: ("embedding",)})
    mod, restore = _load(*PICKERS[0], backend=backend)
    try:
        worker = mod.FactExtractor()
        assert worker._resolve_model() is None and worker.extract(typed, min_messages=1) == []
        assert backend.calls == [], "the embedding model is never asked"
        backend.names = [EMBED, "qwen2.5:3b"]
        assert worker._resolve_model() == "qwen2.5:3b", "none is not kept: a model installed after is found"
        worker.extract(typed, min_messages=1)
        (call,) = backend.calls
        assert call["think"] is False and "keep_alive" not in call and "num_ctx" not in call["options"]
        backend.calls.clear()
        mod.FactExtractor(model="given:1b").extract(typed, min_messages=1)
        (call,) = backend.calls
        assert call["model"] == "given:1b" and "keep_alive" not in call and "num_ctx" not in call["options"]
    finally:
        restore()
    # The machine names a model it does not hold: one of the list is asked, without the librarian's options.
    backend = _Backend([EMBED, "qwen2.5:3b"], caps={EMBED: ("embedding",)})
    mod, restore = _load(*PICKERS[0], backend=backend, machine=MACHINE)
    try:
        mod.FactExtractor().extract(typed, min_messages=1)
        (call,) = backend.calls
        assert call["model"] == "qwen2.5:3b" and "keep_alive" not in call and "num_ctx" not in call["options"]
    finally:
        restore()


def test_xm3_the_audit():
    facts = [types.SimpleNamespace(id="f1", category="fact", text="The user lives in Lyon.")]
    backend = _Backend(["qwen3.5:4b", EMBED], caps={EMBED: ("embedding",)}, reply="[]")
    mod, restore = _load(*PICKERS[1], backend=backend, machine=MACHINE)
    try:
        mod.MemoryCurator()._llm_retirements(facts)
        (call,) = backend.calls
        assert call["model"] == "qwen3.5:4b" and call["think"] is False and call["keep_alive"] == "5m"
        assert call["options"]["num_ctx"] == 8192
    finally:
        restore()
    backend = _Backend([EMBED], caps={EMBED: ("embedding",)}, reply="[]")
    mod, restore = _load(*PICKERS[1], backend=backend)
    try:
        curator = mod.MemoryCurator()
        assert curator._resolve_model() is None, "qwen2.5:7b is not installed: it is not asked blind"
        curator._llm_retirements(facts)
        assert backend.calls == []
    finally:
        restore()
    backend = _Backend([EMBED, "qwen2.5:7b"], caps={EMBED: ("embedding",)}, reply="[]")
    mod, restore = _load(*PICKERS[1], backend=backend, machine=MACHINE)
    try:
        mod.MemoryCurator()._llm_retirements(facts)
        (call,) = backend.calls
        assert call["model"] == "qwen2.5:7b" and "keep_alive" not in call and "num_ctx" not in call["options"], (
            "the machine's model not held: one of the list, without the librarian's options")
    finally:
        restore()


def test_xm4_the_summary():
    messages = [{"role": "user", "content": "Plan the garden."}, {"role": "assistant", "content": "Leeks first."}]
    backend = _Backend(["qwen3.5:4b", EMBED], caps={EMBED: ("embedding",)}, reply="The user plans a garden.")
    mod, restore = _load(*PICKERS[2], backend=backend, machine=MACHINE)
    try:
        summariser = mod.ContextSummarizer()
        summariser.FALLBACK_MODELS = ["qwen3:8b"]
        assert summariser._find_available_model() == "qwen3.5:4b"
        summariser.summarize_messages(messages)
        (call,) = backend.calls
        assert call["model"] == "qwen3.5:4b" and call["think"] is False and call["keep_alive"] == "5m"
        assert call["options"]["num_ctx"] == 8192
    finally:
        restore()
    backend = _Backend([EMBED, "qwen3:8b-q4"], caps={EMBED: ("embedding",)}, reply="A garden.")
    mod, restore = _load(*PICKERS[2], backend=backend)
    try:
        summariser = mod.ContextSummarizer()
        summariser.FALLBACK_MODELS = ["qwen3:8b"]
        assert summariser._find_available_model() == "qwen3:8b-q4"
        summariser.summarize_messages(messages)
        (call,) = backend.calls
        assert call["think"] is False and "keep_alive" not in call and "num_ctx" not in call["options"]
        backend.names = [EMBED]
        summariser._choice = None
        assert summariser._find_available_model() is None, "never the embedding model"
    finally:
        restore()
    backend = _Backend([EMBED, "qwen3:8b-q4"], caps={EMBED: ("embedding",)}, reply="A garden.")
    mod, restore = _load(*PICKERS[2], backend=backend, machine=MACHINE)
    try:
        summariser = mod.ContextSummarizer()
        summariser.FALLBACK_MODELS = ["qwen3:8b"]
        summariser.summarize_messages(messages)
        (call,) = backend.calls
        assert call["model"] == "qwen3:8b-q4" and "keep_alive" not in call and "num_ctx" not in call["options"], (
            "the machine's model not held: one of the list, without the librarian's options")
    finally:
        restore()


def test_xm5_the_machines_model_is_local_yamls(tmp_path, monkeypatch):
    loaded, restore = oj.open_window()
    try:
        lib = loaded[oj.LIBRARIAN]
        shipped = tmp_path / "onion.yaml"
        shutil.copyfile(oj.ONION_YAML, shipped)
        monkeypatch.setattr(lib, "_CONFIG", shipped)
        assert lib.load_config().model == "qwen3:4b", "control: the shipped stand-in"
        assert lib.machine_chat_model() is None, "no local.yaml: the machine names none"
        local = tmp_path / "local.yaml"
        local.write_text("onion:\n  enabled: true\n", encoding="utf-8")
        assert lib.machine_chat_model() is None, "a local.yaml that names no model names none"
        local.write_text('onion:\n  librarian:\n    model: "qwen3.5:4b"\n', encoding="utf-8")
        config = lib.load_config()
        assert lib.machine_chat_model() == ("qwen3.5:4b", config.num_ctx, config.keep_alive)
        assert (config.num_ctx, config.keep_alive) == (8192, "5m"), "the librarian's context and residence"
    finally:
        restore()
    # The registry the three modules read it from: nothing handed in, none; a reader that fails or answers out of
    # shape, none; and the executor, which loads the onion, hands in the librarian's own reader.
    loaded, restore = isolate(targets={"opti_oignon.inference_backend": source("inference_backend.py")},
                              packages=("opti_oignon",))
    try:
        backend = loaded["opti_oignon.inference_backend"]
        assert backend.machine_chat_model() is None
        for reader, found in ((lambda: MACHINE, MACHINE), (lambda: None, None), (lambda: ("", 1, "5m"), None),
                              (lambda: ["qwen3.5:4b", 8192, "5m"], None), (lambda: 1 / 0, None)):
            backend.set_machine_chat_model(reader)
            assert backend.machine_chat_model() == found, found
    finally:
        restore()
    tree = ast.parse((REPO / "opti_oignon" / "executor.py").read_text(encoding="utf-8"))
    handed = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
              and getattr(node.func, "id", None) == "_set_machine_chat_model"]
    assert [ast.unparse(node) for node in handed] == ["_set_machine_chat_model(_machine_chat_model)"]
    imported = {(node.module, alias.name, alias.asname) for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                for alias in node.names}
    assert ("memory.librarian", "machine_chat_model", "_machine_chat_model") in imported
    assert ("inference_backend", "set_machine_chat_model", "_set_machine_chat_model") in imported


class _Shows:
    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def show(self, model):
        self.calls.append(model)
        answer = self.answers[model]
        if isinstance(answer, Exception):
            raise answer
        return answer


def test_xm6_the_backends_capabilities():
    loaded, restore = isolate(targets={"opti_oignon.inference_backend": source("inference_backend.py")},
                              packages=("opti_oignon",))
    try:
        mod = loaded["opti_oignon.inference_backend"]
        mod._live_mode = lambda: "daily"
        fake = _Shows({"qwen3.5:4b": {"capabilities": ["completion", "vision", "tools", "thinking"]},
                       EMBED: {"capabilities": ["embedding"]}, "old:1b": {"details": {}},
                       "gone:1b": RuntimeError("no such model")})
        mod.OLLAMA_AVAILABLE, mod._ollama_module = True, fake
        backend = mod.OllamaBackend()
        assert backend.capabilities("qwen3.5:4b") == ("completion", "vision", "tools", "thinking")
        assert backend.capabilities(EMBED) == ("embedding",)
        assert backend.capabilities("old:1b") is None and backend.capabilities("gone:1b") is None
        backend.capabilities("qwen3.5:4b")
        backend.capabilities("old:1b")
        assert fake.calls.count("qwen3.5:4b") == 1 and fake.calls.count("old:1b") == 1, (
            "read once a model, an answer without them kept as unknown")
        assert backend._declares_thinking("gone:1b") is False, "control: a show that fails declares nothing"
        fake.answers["gone:1b"] = {"capabilities": ["completion", "thinking"]}
        assert backend.capabilities("gone:1b") == ("completion", "thinking"), "a failed show is asked again"
        assert backend._declares_thinking("gone:1b") is True, "and the model that thinks is told not to, after all"
    finally:
        restore()
