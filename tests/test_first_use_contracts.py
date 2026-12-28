#!/usr/bin/env python3
"""Contracts of a first use on a real engine: a machine whose models are not the ones the settings name.

  * FU1 -- ``writes_text`` says False only when the engine lists what a model does and ``completion`` is not there;
    an unreadable, empty or absent list is unknown (None).
  * FU2 -- when no model the settings name is installed, the router takes the first one that can write an answer, or
    one whose engine cannot say, never an embedding model; with only embedding models, nothing is taken.
  * FU3 -- a preset's default model is never an embedding model, whatever its name says.
  * FU4 -- a size Ollama writes in millions is read as the billions it makes.
  * FU5 -- the models' listing carries the word, and the model chip leaves out a model that cannot write an answer
    and keeps one nobody knows about.
  * FU6 -- the first-run dialog set aside stays away until a reset, and keeps the preset applied before.
  * FU6b -- that state has a file of its own, and is still read where it was written before; FU6c -- the settings
    files the application writes are ignored by git, and not shipped.
  * FU7 -- the dialog tells the server only once the presets were offered, and not after one was applied.
  * FU9 -- each request of the tool loop goes with the context the governor admits for what it sends and the answer's
    room, on a step of the ladder, its ticket held around the call and given back; a ticket already held for the
    model serves as it is; a governor off, failing or refusing leaves the request as it was.
  * FU10 -- the model chosen is kept in the browser, and let go once it is no longer installed.
  * FU8 -- a turn whose sandbox holds no file shows no sandbox card; one that holds a file does.
"""

import re
import subprocess
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from _frontend import read, ssr
from test_convergence_four_contracts import _CLIENTS, _presets_seeds, _Scripted, _window
from test_tool_executor_through_registry_contracts import _TOOLS, _load, _RecorderBackend

REPO = Path(__file__).resolve().parent.parent
BUDGET_S = {
    "test_fu6b_the_choice_is_not_written_in_the_shipped_presets": 5.0,
    "test_fu6c_what_the_person_chooses_is_never_offered_for_a_commit": 5.0,
    "test_fu1_only_a_listed_absence_rules_a_model_out": 2.0,
    "test_fu2_the_last_resort_is_a_model_that_can_answer": 2.0,
    "test_fu3_a_preset_never_makes_an_embedding_model_the_default": 2.0,
    "test_fu4_a_size_in_millions_is_not_read_in_billions": 2.0,
    "test_fu5_the_chip_offers_the_models_that_write": 2.0,
    "test_fu6_the_dialog_set_aside_stays_away_until_a_reset": 2.0,
    "test_fu7_only_presets_offered_and_set_aside_are_remembered": 2.0,
    "test_fu8_an_empty_sandbox_has_no_card": 2.0,
    "test_fu9_the_tool_loop_asks_for_the_context_it_needs": 2.0,
    "test_fu10_the_chosen_model_is_kept_while_it_is_installed": 2.0,
}

_LIB = "frontend/src/lib"


class _Engine:
    """An engine that lists its models and says what each does; None is one that does not say."""

    name = "ollama"

    def __init__(self, does):
        self._does = does

    def list_models(self):
        return [SimpleNamespace(name=name, extra={"size_bytes": 1}, parameter_size=size)
                for name, (size, _) in self._does.items()]

    def capabilities(self, model):
        if self._does[model][1] == "fails":
            raise RuntimeError("engine restarting")
        return None if self._does[model][1] is None else tuple(self._does[model][1])


def _engine_seed(does):
    """The registry's module over one ``_Engine``."""
    engine = _Engine(does)
    module = types.ModuleType("opti_oignon.inference_backend")
    module.get_backend_registry = lambda: SimpleNamespace(active=engine, resolve_backend=lambda model: engine)
    return {"opti_oignon.inference_backend": module}


_VECTORS = ["tools", "embedding"]
_WRITES = ["completion", "tools"]


def test_fu1_only_a_listed_absence_rules_a_model_out():
    does = {"vec": ("4.0B", _VECTORS), "chat": ("4.0B", _WRITES), "mute": ("4.0B", None), "none": ("4.0B", []),
            "down": ("4.0B", "fails")}
    mod, restore = _window("registry_clients.py", _CLIENTS, seeded=_engine_seed(does), with_clients=False)
    try:
        assert {m: mod.writes_text(m) for m in does} == {
            "vec": False, "chat": True, "mute": None, "none": None, "down": None}
        mod._resolve_backend = lambda model=None: SimpleNamespace()
        assert mod.writes_text("vec") is None, "an engine without the question is unknown"
        mod._resolve_backend = lambda model=None: None
        assert mod.writes_text("vec") is None, "no engine is unknown"
    finally:
        restore()


def _router(does):
    config = types.ModuleType("opti_oignon.config")
    config.config = SimpleNamespace()
    analyzer = types.ModuleType("opti_oignon.analyzer")
    analyzer.AnalysisResult = analyzer.TaskType = SimpleNamespace
    seeds = {"opti_oignon.config": config, "opti_oignon.analyzer": analyzer, **_engine_seed(does)}
    return _window("router.py", "opti_oignon.router", seeded=seeds)


def test_fu2_the_last_resort_is_a_model_that_can_answer():
    cases = [({"vec": ("4B", _VECTORS), "chat": ("4B", _WRITES), "later": ("4B", _WRITES)}, ("chat", "emergency")),
             ({"vec": ("4B", _VECTORS), "mute": ("4B", None)}, ("mute", "emergency")),
             ({"vec": ("4B", _VECTORS)}, ("wanted", "unavailable"))]
    for does, want in cases:
        mod, restore = _router(does)
        try:
            router = mod.ModelRouter()
            assert router.find_best_available("wanted", ["other"]) == want
            assert router.find_best_available("vec", []) == ("vec", "primary"), "a model named is the user's to name"
        finally:
            restore()


def test_fu3_a_preset_never_makes_an_embedding_model_the_default():
    does = {"oo-vec": ("0.5B", _VECTORS), "small": ("873.44M", _WRITES), "big": ("27.3B", _WRITES), "top-vec": ("90B", _VECTORS)}
    mod, restore = _window("system_presets.py", "opti_oignon.system_presets", seeded={**_presets_seeds(), **_engine_seed(does)})
    try:
        found = mod.detect_ollama_models()
        assert mod._select_model_by_strategy(found, "smallest") == "small"
        assert mod._select_model_by_strategy(found, "largest") == "big"
        only = [m for m in found if m.name.endswith("vec")]
        assert mod._select_model_by_strategy(only, "largest") is None
        sizeless = [mod.ModelInfo(name="small", size_bytes=1, parameter_count_b=0.0)]
        assert mod._select_model_by_strategy(sizeless, "largest") == "small", "a writer of unknown size is still taken"
    finally:
        restore()


def test_fu4_a_size_in_millions_is_not_read_in_billions():
    mod, restore = _window("system_presets.py", "opti_oignon.system_presets", scripted=_Scripted(), seeded=_presets_seeds())
    try:
        sizes = {"595.78M": 0.6, "271.00M": 0.27, "4.0B": 4.0, "35.5B": 35.5, "7": 7.0, "137m": 0.14, "": 0.0}
        assert {s: mod._parse_parameter_count("model", SimpleNamespace(parameter_size=s)) for s in sizes} == sizes
        assert mod._parse_parameter_count("qwen:8b", SimpleNamespace(parameter_size="595.78M")) == 8.0
    finally:
        restore()


def test_fu5_the_chip_offers_the_models_that_write():
    route = read("opti_oignon/api/routes_models.py")
    assert route.count("writes_text=writes_text(str(name), backend)") == 1
    assert route.count("backend_for()") == 1, "the engine is resolved once for the list, not once a model"
    assert re.search(r"class ModelInfo\(BaseModel\):(?:(?!\nclass ).)*\n    writes_text: bool \| None = None",
                     read("opti_oignon/api/schemas.py"), re.S)
    row = "{ name: '%s', size: '1GB', modified_at: null, family: 'f', parameter_size: null, quantization_level: null, mtp_capable: false%s }"
    rows = ", ".join([row % ("a-vector", ", writes_text: false"), row % ("a-writer", ", writes_text: true"),
                      row % ("not-said", ", writes_text: null"), row % ("old-server", "")])
    server = ssr()
    # The list is drawn once open: the chip is drawn over a stand-in that prints the options it is handed.
    server.plant(f"{_LIB}/_fu5list.svelte", "<script>\nexport let options = [];\n</script>\n"
                 "{#each options as option}<i>{option.label}</i>{/each}\n")
    chip = read(f"{_LIB}/components/chat/ModelSelector.svelte")
    assert chip.count("'$lib/ds/ListboxChip.svelte'") == 1
    for picker in ("AnswerVerifier", "CitationVerifier", "benchmark/BenchmarkRunSection"):
        assert len(re.findall(r"\bwriters(?:<.*?>)?\(", read(f"{_LIB}/components/panels/{picker}.svelte"))) == 1, picker
    server.plant(f"{_LIB}/_fu5chip.svelte", chip.replace("$lib/ds/ListboxChip.svelte", "$lib/_fu5list.svelte"))
    server.plant(f"{_LIB}/_fu5.svelte", "<script lang=\"ts\">\n"
                 "import ListboxProbe from '$lib/_fu5chip.svelte';\n"
                 "import { availableModels } from '$lib/stores/chatOptions';\n"
                 f"availableModels.set([{rows}]);\n</script>\n<ListboxProbe />\n")
    html = server.render(f"{_LIB}/_fu5.svelte", {}).html
    assert [n for n in ("a-vector", "a-writer", "not-said", "old-server") if n in html] == ["a-writer", "not-said", "old-server"]


def test_fu6_the_dialog_set_aside_stays_away_until_a_reset(tmp_path):
    kept = tmp_path / "system_presets.yaml"
    kept.write_text("x")
    disk = {"onboarding": {"user_initialized": False, "applied_preset": "balanced", "applied_at": "2026-01-01"}, "presets": {}}
    seeds = _presets_seeds()
    seeds["opti_oignon.config"].load_yaml = lambda path: dict(disk)
    seeds["opti_oignon.config"].save_yaml = lambda path, data: disk.update(data) or True
    mod, restore = _window("system_presets.py", "opti_oignon.system_presets", empty=True, seeded=seeds)
    try:
        first = mod.SystemPresetsManager(kept)
        assert first.is_initialized() is False
        first.skip_onboarding()
        again = mod.SystemPresetsManager(kept)
        assert again.is_initialized() is True, "the next start reads it"
        assert again.get_onboarding_state()["applied_preset"] == "balanced"
        again.reset_onboarding()
        assert mod.SystemPresetsManager(kept).is_initialized() is False
    finally:
        restore()
    route = read("opti_oignon/api/routes_system_presets.py")
    assert re.search(r'@router\.post\("/onboarding/skip"\)\ndef \w+\(\) -> dict:(?:(?!\n@router).)*\.skip_onboarding\(\)', route, re.S)


def test_fu6b_the_choice_is_not_written_in_the_shipped_presets(tmp_path):
    """The first-run dialog's state is the person's: it has a file of its own, and one written before in the shipped
    file is still read."""
    from opti_oignon import system_presets

    shipped = tmp_path / "system_presets.yaml"
    words = "# as shipped\nsystem_presets:\n  one: {name: One}\nonboarding: {user_initialized: true, applied_preset: one}\n"
    shipped.write_text(words, encoding="utf-8")
    first = system_presets.SystemPresetsManager(shipped)
    assert first.is_initialized() and first.get_onboarding_state()["applied_preset"] == "one", "what was chosen before is lost"
    first.reset_onboarding()
    again = system_presets.SystemPresetsManager(shipped)
    assert not again.is_initialized() and [p.id for p in again.list_presets()] == ["one"], "the old state comes back"
    again.skip_onboarding()
    assert system_presets.SystemPresetsManager(shipped).is_initialized()
    assert shipped.read_text(encoding="utf-8") == words
    assert sorted(p.name for p in tmp_path.iterdir()) == ["onboarding.yaml", "system_presets.yaml"]


def test_fu6c_what_the_person_chooses_is_never_offered_for_a_commit():
    """Every settings file the application writes in its data folder is ignored by git and not shipped; the presets it
    ships are."""
    from opti_oignon import store_inventory

    entry = next(e for e in store_inventory.STORES if "user_config.yaml" in e.names)
    assert "onboarding.yaml" in entry.names
    asked = [f"opti_oignon/data/{name}" for name in entry.names if name.endswith(".yaml") and name != "cli.yaml"]
    asked += [f"{name}.bak" for name in asked]

    def git(*words):
        done = subprocess.run(["git", *words], cwd=REPO, capture_output=True, text=True)
        assert done.returncode in (0, 1), done.stderr
        return done.stdout.splitlines()

    shipped = "opti_oignon/data/system_presets.yaml"
    assert git("check-ignore", "--no-index", *asked, shipped) == asked
    assert git("ls-files", "--", *asked, shipped) == [shipped]


def test_fu7_only_presets_offered_and_set_aside_are_remembered():
    overlay = read(f"{_LIB}/components/ui/OnboardingOverlay.svelte")
    body = re.search(r"\n\tfunction handleSkip\(\) \{\n(.*?)\n\t\}", overlay, re.S).group(1)
    code = re.sub(r"\s*//[^\n]*", "", body)
    assert re.sub(r"\s+", " ", code).strip() == (
        "visible = false; if (applyResult) refreshAfterConfigChange(); "
        "else if (step === 'ready') skipOnboarding().catch(() => {});")
    assert overlay.count("skipOnboarding(") == 1
    assert "apiPost<{ skipped: boolean }>('/api/system-presets/onboarding/skip')" in read(f"{_LIB}/api/systemPresets.ts")


def test_fu8_an_empty_sandbox_has_no_card():
    def drawn(files):
        message = {"id": "1", "role": "assistant", "content": "Hello", "timestamp": "", "model": "m",
                   "sandbox_meta": {"sandbox_session_id": "qs-1", "sandbox_files": files, "sandbox_files_created": []}}
        return "sfm-root" in ssr().render(f"{_LIB}/components/chat/ChatMessage.svelte", {"message": message}).html

    assert drawn([{"path": "a.txt", "size": 3}]) is True
    assert drawn([]) is False
    assert drawn(None) is False


class _Governor(types.ModuleType):
    """A governor that admits what it is asked, records it, and holds one ticket at a time."""

    def __init__(self, *, enabled=True, admitted=True, fails=False):
        super().__init__("opti_oignon.resource_governor")
        self.asked, self.ticket, self.fails, self.admitted = [], None, fails, admitted
        self.config = SimpleNamespace(enabled=enabled, ctx_ladder=[32768, 16384, 8192, 4096])
        self.get_resource_governor = lambda: self
        self.get_active_ticket = lambda: self.ticket

    def admit(self, model, requested_ctx=None, caller="chat"):
        if self.fails:
            raise RuntimeError("no reading")
        self.asked.append((model, requested_ctx, caller))
        return SimpleNamespace(admitted=self.admitted, model=model, num_ctx=requested_ctx)

    @contextmanager
    def ticket_scope(self, decision):
        before, self.ticket = self.ticket, decision
        try:
            yield
        finally:
            self.ticket = before


class _Watched(_RecorderBackend):
    """A backend that records the ticket held when each request reaches it."""

    def __init__(self, governor):
        super().__init__()
        self.governor, self.held = governor, []

    def generate(self, **kwargs):
        self.held.append(getattr(self.governor.ticket, "num_ctx", None))
        response = super().generate(**kwargs)
        response.thinking = ""
        return response

    def stream(self, **kwargs):
        self.held.append(getattr(self.governor.ticket, "num_ctx", None))
        yield from super().stream(**kwargs)


def _loop(governor, text):
    """The five requests of the loop over ``text``; what each sent, and the ticket it was sent under."""
    backend = _Watched(governor)
    mod, _client, restore = _load(backend=backend)
    before = sys.modules.get(governor.__name__)
    sys.modules[governor.__name__] = governor
    try:
        messages = [{"role": "user", "content": text}]
        executor = mod.ToolExecutor(default_model="m")
        executor._native_tool_decision(messages, "m", _TOOLS)
        executor._enum_force_tool(messages, "m", ["search"])
        assert "".join(executor._stream_final_response(messages, "m")) == "final answer"
        executor._generate_final_response(text, "m", [], [], [])
        assert executor._ask_llm_for_tool(text, "m", "tools", [], []).tool_name == "search"
        sent = [call["options"].get("num_ctx") for call in backend.calls[:2] + backend.streams + backend.calls[2:]]
        return sent, backend.held, mod
    finally:
        if before is None:
            sys.modules.pop(governor.__name__, None)
        else:
            sys.modules[governor.__name__] = before
        # Last: it gives back what was loaded before, the real governor among it.
        restore()


def test_fu9_the_tool_loop_asks_for_the_context_it_needs():
    governor = _Governor()
    sent, held, mod = _loop(governor, "hello")
    assert sent == held == [8192] * 5, "what is sent and the answer's room, on a step"
    assert governor.asked == [("m", 8192, "chat")] * 5 and governor.ticket is None, "given back after each call"
    assert _loop(_Governor(), "x" * 30_000)[0] == [16384] * 5
    assert _loop(_Governor(), "x" * 99_000)[0] == [65536] * 5, "past the last step, a multiple of it"
    tools = [{"function": {"name": "t", "description": "d" * 15_000}}]
    assert mod._context_asked([], {"tools": tools}, [8192, 16384]) == 16384, "the tools' definitions count"
    assert mod._context_asked([], {}, []) > 4096

    held_before = _Governor()
    held_before.ticket = SimpleNamespace(admitted=True, model="m", num_ctx=12000)
    assert _loop(held_before, "hello")[0] == [12000] * 5 and held_before.asked == []
    other = _Governor()
    other.ticket = SimpleNamespace(admitted=True, model="another", num_ctx=12000)
    assert _loop(other, "hello")[0] == [8192] * 5 and other.ticket.model == "another"
    for quiet in (_Governor(enabled=False), _Governor(fails=True), _Governor(admitted=False)):
        assert _loop(quiet, "hello")[:2] == ([None] * 5, [None] * 5)


def test_fu10_the_chosen_model_is_kept_while_it_is_installed():
    store = re.sub(r"\s*//[^\n]*", "", read(f"{_LIB}/stores/chatOptions.ts"))
    assert "selectedModel = writable<string | null>(rememberedModel());" in store
    kept = store.split("selectedModel.subscribe(", 1)[1].split("\n});", 1)[0]
    assert "if (model) localStorage.setItem(MODEL_KEY, model);" in kept
    assert "else localStorage.removeItem(MODEL_KEY);" in kept and "catch" in kept
    assert "catch" in store.split("function rememberedModel()", 1)[1].split("\n}", 1)[0]
    assert ("if (chosen && models.length > 0 && !models.some((model) => model.name === chosen)) selectedModel.set(null);"
            in store), "an empty list is an engine that did not answer"
