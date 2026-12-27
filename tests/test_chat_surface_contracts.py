#!/usr/bin/env python3
"""Contracts for the chat surface: what the store and the client promise each other.

A reply streams through one client (``lib/api/chat.ts``, which hands the
browser's socket to ``lib/chat/stream.ts``) and one store
(``lib/stores/chat.ts``). The client declares its callbacks in
``ChatStreamCallbacks`` (``lib/types.ts``). A callback declared and never
called, or called and never provided, is a frame the interface silently
drops.

The names the contracts read:

  * ``ChatStreamCallbacks`` -- the declared callbacks, one per key of the
    interface.
  * The client: ``lib/api/chat.ts`` and the ``lib/chat`` modules it imports.
    Its ``streamChat`` and ``retryChat`` both open the stream through
    ``openStream``.
  * The store: ``sendMessage`` and ``retryLastMessage``, each passing a
    literal ``callbacks: ChatStreamCallbacks`` object to the client;
    ``cancelCurrentGeneration``, the Stop, which keeps the partial reply.
  * The chat route (``routes/(app)/(use)/chat/[id]/+page.svelte``): its
    thread, the element named "Chat messages", and the components it mounts
    there; its composer, the component it mounts with ``submit``.

They read sources as text; they prove a form, never a browser.

Local-only (the public distribution ships no tests).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_navigation_contracts as _nav  # noqa: E402
from _frontend import REPO, files, read, run_ts, ssr  # noqa: E402

# Seconds each contract may take on this machine, read back by the ladder
# from the junit file.
BUDGET_S = {
    "test_cm6_every_declared_callback_has_a_caller_and_a_provider[caller]": 1.0,
    "test_cm6_every_declared_callback_has_a_caller_and_a_provider[provider]": 1.0,
    "test_cm5_the_chat_textarea_stays_usable_while_a_reply_streams": 1.0,
    "test_cm7_a_stopped_reply_keeps_its_text_and_says_it_stopped": 1.0,
    "test_cm14_one_status_region_speaks_for_the_stream[content]": 1.0,
    "test_cm14_one_status_region_speaks_for_the_stream[status]": 1.0,
    "test_cm1_the_model_is_chosen_in_one_place": 2.0,
    "test_cm2_one_preset_control_automatic_first_and_no_icon_of_the_servers": 2.0,
    "test_cm19_the_model_chip_says_it_opens_a_list_and_whether_it_is_open": 8.0,
    "test_cm3_nothing_in_the_chat_writes_a_server_wide_switch": 2.0,
    "test_cm4_sandbox_and_code_are_sent_explicitly_from_the_servers_defaults[modes]": 2.0,
    "test_cm4_sandbox_and_code_are_sent_explicitly_from_the_servers_defaults[fields]": 2.0,
    "test_cm4_sandbox_and_code_are_sent_explicitly_from_the_servers_defaults[wiring]": 2.0,
    "test_cm20_an_armed_pipeline_is_named_in_the_composer_and_can_be_dropped": 8.0,
    "test_cm22_an_option_left_to_the_server_says_auto": 8.0,
    "test_cm8_every_panel_has_its_tab": 2.0,
    "test_cm9_one_panel_at_a_time_and_leaving_closes_it[reducer]": 2.0,
    "test_cm9_one_panel_at_a_time_and_leaving_closes_it[wiring]": 2.0,
    "test_cm10_the_live_figures_show_only_in_the_inspector_and_never_an_invented_one": 2.0,
    "test_cm12_the_context_is_asked_for_in_one_place": 2.0,
    "test_cm18_branches_are_drawn_only_where_they_were_asked_for": 2.0,
    "test_cm21_a_panel_leaves_the_conversation_in_reach_on_a_desktop": 2.0,
    "test_cm11_no_action_waits_for_a_pointer_to_show": 2.0,
    "test_cm13_one_way_in_for_files": 2.0,
    "test_cm15_a_reply_can_be_copied_and_only_the_last_asked_again": 8.0,
    "test_cm16_export_and_wipe_are_in_the_more_menu": 2.0,
    "test_cm17_each_server_switch_says_how_long_a_change_lasts[table]": 2.0,
    "test_cm17_each_server_switch_says_how_long_a_change_lasts[wiring]": 2.0,
    "test_cm23_the_composer_tracks_each_edit_and_the_page_sends_all_it_holds": 2.0,
    "test_cm25_another_conversation_brings_its_own_context_branch_and_project": 2.0,
    "test_cm26_nothing_attached_is_lost_or_blocks_the_message": 2.0,
    "test_cm24_a_server_switch_nobody_has_read_yet_cannot_be_pressed": 8.0,
}

_SRC = "frontend/src"
_LIB = f"{_SRC}/lib"
_TYPES = f"{_LIB}/types.ts"
_API = f"{_LIB}/api/chat.ts"
_STORE = f"{_LIB}/stores/chat.ts"
_CHAT = f"{_LIB}/components/chat"
_ROUTE = f"{_SRC}/routes/(app)/(use)/chat/[id]/+page.svelte"

# The paths the store sends through, and the client call each one makes.
_PATHS = {"sendMessage": "streamChat", "retryLastMessage": "retryChat"}


def _balanced(text, start):
    """The index just past the bracket that closes the one at ``start``."""
    pairs = {"{": "}", "(": ")", "[": "]"}
    stack, at = [], start
    quote = None
    while at < len(text):
        char = text[at]
        if quote:
            if char == "\\":
                at += 2
                continue
            if char == quote:
                quote = None
        elif char in "'\"`":
            quote = char
        elif char in pairs:
            stack.append(pairs[char])
        elif stack and char == stack[-1]:
            stack.pop()
            if not stack:
                return at + 1
        at += 1
    raise AssertionError(f"unbalanced bracket at {start}")


def _interface_keys(script, name):
    """The member names of ``interface name { ... }``."""
    match = re.search(rf"\binterface\s+{re.escape(name)}\s*\{{", script)
    assert match, f"interface {name} is declared"
    body = script[match.end():_balanced(script, match.end() - 1) - 1]
    keys, depth = [], 0
    for line in body.splitlines():
        if depth == 0:
            found = re.match(r"\s*(\w+)\??\s*[:(]", line)
            if found:
                keys.append(found.group(1))
        depth += line.count("{") + line.count("(") - line.count("}") - line.count(")")
    return keys


def _object_keys(literal):
    """The top-level keys of an object literal (``{`` ... ``}``)."""
    assert literal.startswith("{"), literal[:40]
    keys, at, depth = [], 1, 0
    expect = True
    quote = None
    while at < len(literal) - 1:
        char = literal[at]
        if quote:
            if char == "\\":
                at += 2
                continue
            if char == quote:
                quote = None
            at += 1
            continue
        if char in "'\"`":
            quote = char
        elif char in "{([":
            depth += 1
        elif char in "})]":
            depth -= 1
        elif depth == 0 and char == ",":
            expect = True
        elif depth == 0 and expect and not char.isspace():
            found = re.match(r"(?:async\s+)?(\w+)\s*(?=[:(,}]|$)", literal[at:])
            if found:
                keys.append(found.group(1))
                at += found.end()
                expect = False
                continue
            expect = False
        at += 1
    return keys


def _function_body(script, name):
    match = re.search(rf"\bfunction\s+{re.escape(name)}\s*\(", script)
    assert match, f"{name} is defined"
    close = _balanced(script, match.end() - 1)
    start = script.index("{", close)
    return script[start:_balanced(script, start)]


def _declared():
    keys = _interface_keys(_nav._script(_TYPES), "ChatStreamCallbacks")
    assert {"onToken", "onDone", "onError"} <= set(keys), f"the declared callbacks are read: {keys}"
    return keys


def _client_files():
    """The client: the API module and every lib/chat module it imports."""
    script = _nav._script(_API)
    found = [_API]
    for match in _nav._IMPORT.finditer(script):
        path = _nav._resolve(_API, match.group(2))
        if path and path.startswith(f"{_LIB}/chat/") and path not in found:
            found.append(path)
    return found


@pytest.mark.parametrize("half", ("caller", "provider"))
def test_cm6_every_declared_callback_has_a_caller_and_a_provider(half):
    declared = _declared()

    if half == "caller":
        sample = "callbacks.onToken(data.content); callbacks.onThinking?.(data.content);"
        assert all(re.search(rf"\bcallbacks\.{n}\s*(?:\?\.)?\s*\(", sample) for n in ("onToken", "onThinking")), (
            "the probe reads a plain and an optional call"
        )
        client = _client_files()
        code = "\n".join(_nav._code(path) for path in client)
        uncalled = [name for name in declared
                    if not re.search(rf"\bcallbacks\.{name}\s*(?:\?\.)?\s*\(", code)]
        assert not uncalled, f"every declared callback is called by the client ({client}): {uncalled}"
        api = _nav._script(_API)
        for path in _PATHS.values():
            assert "openStream" in _function_body(api, path), (
                f"{path} reads its stream through openStream, where every callback is called"
            )
        return

    sample = "{ onToken: (c) => { a({ x: 1 }); }, onDone, async onError(e) { f(e); }, onFrame: feed }"
    assert _object_keys(sample) == ["onToken", "onDone", "onError", "onFrame"], (
        f"the probe reads top-level keys only: {_object_keys(sample)}"
    )
    store = _nav._script(_STORE)
    missing = {}
    for name, call in _PATHS.items():
        body = _function_body(store, name)
        match = re.search(r"\bconst\s+callbacks\s*:\s*ChatStreamCallbacks\s*=\s*\{", body)
        assert match, f"{name} builds its callbacks as one ChatStreamCallbacks literal"
        literal = body[match.end() - 1:_balanced(body, match.end() - 1)]
        provided = _object_keys(literal)
        absent = [key for key in declared if key not in provided]
        if absent:
            missing[name] = absent
        assert re.search(rf"\b{call}\s*\([^)]*\bcallbacks\b", body), f"{name} hands its callbacks to {call}"
    assert not missing, f"every declared callback is provided by the store on both paths: {missing}"


# ---------------------------------------------------------------------------
# The chat route: its composer and its thread
# ---------------------------------------------------------------------------
def _closure(root):
    """Every repository file ``root`` reaches by import, itself first."""
    seen, todo = [], [root]
    while todo:
        path = todo.pop(0)
        if path in seen or not (REPO / path).is_file():
            continue
        seen.append(path)
        todo.extend(_nav._imports(path))
    return seen


def _mounted(path, name):
    """The repository path of the component ``path`` imports as ``name``."""
    match = re.search(rf"\bimport\s+{re.escape(name)}\s+from\s+(['\"])([^'\"]+)\1", _nav._script(path))
    assert match, f"{path} imports {name}"
    return _nav._resolve(path, match.group(2))


def _composer():
    """The component the chat route mounts with ``submit``: its composer."""
    names = re.findall(r"<([A-Z]\w*)\b[^>]*\bsubmit\s*=", _nav._markup(_ROUTE))
    assert len(names) == 1, f"the chat route mounts one composer: {names}"
    return _mounted(_ROUTE, names[0])


def _element(markup, opening):
    """The inner markup of the element ``opening`` (a match of its open tag) starts."""
    tag = re.match(r"<(\w+)", opening.group(0)).group(1)
    depth, at = 1, opening.end()
    pattern = re.compile(rf"<{tag}\b[^>]*?(/?)>|</{tag}\s*>")
    while depth:
        found = pattern.search(markup, at)
        assert found, f"the <{tag}> is closed"
        if found.group(0).startswith("</"):
            depth -= 1
        elif not found.group(1):
            depth += 1
        at = found.end()
    return markup[opening.end():found.start()]


def _thread(route=_ROUTE):
    """The route and every component it mounts in its thread, with theirs:
    what a reader hears while a reply is written into it."""
    markup = _nav._markup(route)
    opening = re.search(r"<\w+\b[^>]*\baria-label\s*=\s*[\"']Chat messages[\"'][^>]*>", markup)
    assert opening, "the chat route names its thread"
    names = sorted(set(re.findall(r"<([A-Z]\w*)\b", _element(markup, opening))))
    found = [route]
    for name in names:
        for path in _closure(_mounted(route, name)):
            if path.endswith(".svelte") and path not in found:
                found.append(path)
    return found, names


# ---------------------------------------------------------------------------
# CM5: the chat textarea stays usable while a reply streams
# ---------------------------------------------------------------------------
_TEXTAREA = re.compile(r"<textarea\b(?:[^>{]|\{[^}]*\})*>")
_DISABLED = re.compile(r"\bdisabled\s*=\s*\{([^}]*)\}")


def test_cm5_the_chat_textarea_stays_usable_while_a_reply_streams():
    sample = '<textarea bind:value={text} on:keydown={(e) => send(e)} disabled={disabled || isStreaming} />'
    tags = _TEXTAREA.findall(sample)
    assert len(tags) == 1 and _DISABLED.search(tags[0]).group(1) == "disabled || isStreaming", (
        f"the probe reads a textarea and what disables it: {tags}"
    )
    composer = _composer()
    markup, script = _nav._markup(composer), _nav._script(composer)
    tags = _TEXTAREA.findall(markup)
    assert len(tags) == 1, f"the composer the chat route mounts ({composer}) holds the chat's textarea: {len(tags)}"
    streaming = re.findall(r"\bexport\s+let\s+(\w*[Ss]treaming\w*)\b", script)
    assert streaming, f"the composer is told a reply streams: {composer}"
    disabled = _DISABLED.search(tags[0])
    read = [name for name in streaming if disabled and re.search(rf"\b{name}\b", disabled.group(1))]
    assert not read, f"the textarea is never disabled by streaming: disabled={{{disabled.group(1)}}}"
    can_send = re.search(r"\$:\s*canSend\s*=([^;]*);", script)
    assert can_send and any(re.search(rf"!\s*{name}\b", can_send.group(1)) for name in streaming), (
        f"and sending still refuses while a reply streams: {can_send.group(1) if can_send else None}"
    )


# ---------------------------------------------------------------------------
# CM7: a stopped reply keeps its text, marked stopped
# ---------------------------------------------------------------------------
def _replies(body):
    """The assistant messages a function body builds: its object literals
    that carry ``role: 'assistant'``."""
    found = []
    for match in re.finditer(r"\{", body):
        literal = body[match.start():_balanced(body, match.start())]
        if re.search(r"^\{\s*[^{}]*?\brole\s*:\s*['\"]assistant['\"]", literal, re.S) and literal not in found:
            found.append(literal)
    return found


def _value(literal, key):
    """The top-level value of ``key`` in an object literal, as written."""
    match = re.search(rf"(?:^\{{|,)\s*{key}\s*:\s*", literal)
    if not match:
        return None
    at, depth = match.end(), 0
    for end in range(at, len(literal) - 1):
        char = literal[end]
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            return literal[at:end].strip()
    return literal[at:len(literal) - 1].strip()


def test_cm7_a_stopped_reply_keeps_its_text_and_says_it_stopped():
    sample = (
        "{ const kept = { id: null, role: 'assistant', content: partial + '\\n\\n[Generation cancelled]', model }; }"
    )
    replies = _replies(sample)
    assert len(replies) == 1 and _value(replies[0], "content") == "partial + '\\n\\n[Generation cancelled]'", (
        f"the probe reads a kept reply and its content: {replies}"
    )
    cancel = _function_body(_nav._script(_STORE), "cancelCurrentGeneration")
    assert "keepPartialReply(" in cancel, "a Stop nobody answered ends as an error does, its reply kept by one writer"
    body = _function_body(_nav._script(_STORE), "keepPartialReply")
    kept = _replies(body)
    assert kept, "a Stop without an answer keeps the partial reply as a message"
    for literal in kept:
        content = _value(literal, "content")
        assert content and re.fullmatch(r"[A-Za-z_$][\w$]*", content), (
            f"the kept reply is the text written, nothing added to it: content: {content}"
        )
    assert re.search(r"if \(stopAsked\(\)\) kept\.stopped = true;", body), f"and it says it stopped: {body}"


# ---------------------------------------------------------------------------
# CM14: one status region speaks for the stream
# ---------------------------------------------------------------------------
_LIVE_CONTENT = re.compile(r"""\baria-live\s*=|\brole\s*=\s*\{?\s*["'`](?:log|marquee)["'`]""")
_STATUS_ROLE = re.compile(r"""\brole\s*=\s*\{?\s*["'`]status["'`]""")
_STREAM_STATUS = f"{_CHAT}/StreamingStatus.svelte"

# The live regions of the thread that hold no reply, each with its reason.
_NOT_CONTENT = {
    "frontend/src/lib/components/ui/ErrorBoundary.svelte": (
        "the alert that stands in for a thread that failed to render, never a reply"
    ),
    "frontend/src/lib/ds/Toast.svelte": "a notification of the reader's own action, never a reply",
}

# The regions of the thread that do not speak for the stream, each with its reason.
_NOT_THE_STREAM = {
    f"{_CHAT}/markdown/CodeBlock.svelte": (
        "a code block's Copy outcome, said on the reader's own gesture (mk16)"
    ),
    f"{_CHAT}/MessageSkeleton.svelte": "shown while a thread loads, never while a reply streams",
}


@pytest.mark.parametrize("half", ("content", "status"))
def test_cm14_one_status_region_speaks_for_the_stream(half):
    thread, names = _thread()
    assert "ChatMessage" in names and len(thread) >= 5, (
        f"the census reads the thread and the components it mounts: {names}"
    )

    if half == "content":
        sample = '<div role="log"></div><p aria-live={on ? "polite" : "off"}></p><i role={"marquee"}></i>'
        assert len(_LIVE_CONTENT.findall(sample)) == 3, "the probe reads a live attribute and the live roles"
        assert not _LIVE_CONTENT.search('<p role="status"></p>'), "the one region is not content"
        assert all(_NOT_CONTENT.values()), "every exception carries its reason"
        live = {path: hits for path in thread if path not in _NOT_CONTENT
                for hits in [_LIVE_CONTENT.findall(_nav._markup(path))] if hits}
        assert not live, f"nothing the reply is written into is live: {live}"
        return

    assert len(_STATUS_ROLE.findall("<p role=\"status\"></p><span role={'status'}></span>")) == 2, (
        "the probe reads the role in each spelling"
    )
    assert all(_NOT_THE_STREAM.values()), "every exception carries its reason"
    counts = {path: n for path in thread for n in [len(_STATUS_ROLE.findall(_nav._markup(path)))] if n}
    speaking = {path: n for path, n in counts.items() if path not in _NOT_THE_STREAM}
    assert speaking == {_STREAM_STATUS: 1}, (
        f"while a reply streams, one region speaks for it, the loader's: {speaking}"
    )


# ---------------------------------------------------------------------------
# The surface around the thread: what the contracts below read
# ---------------------------------------------------------------------------
_LAYOUT = f"{_SRC}/routes/(app)/(use)/chat/+layout.svelte"
_HEADER = f"{_CHAT}/ChatHeader.svelte"
_SHEET = f"{_CHAT}/ChatMoreSheet.svelte"
_HOME = "frontend/src/routes/(app)/(use)/+page.svelte"
_MORE = f"{_CHAT}/ChatMoreMenu.svelte"
_MESSAGE = f"{_CHAT}/ChatMessage.svelte"
_OPTIONS = f"{_CHAT}/ComposerOptions.svelte"
_PANELS = f"{_CHAT}/ChatPanels.svelte"
_INSPECTOR = f"{_CHAT}/Inspector.svelte"
_AUTOMATE = f"{_CHAT}/Automate.svelte"
_SWITCHES = f"{_LIB}/components/workshop/ServerSwitches.svelte"

_SWITCH_WRITES = (
    "toggleSemCache", "updateSemCacheConfig", "updateCascadingConfig", "updateHumanizerConfig",
    "setQuickSandbox", "setChatCoding",
)

_DRIVER = r"""
const clause = process.argv[2];
const input = JSON.parse(process.env.OO_INPUT || 'null');
const say = (value) => console.log('RESULT ' + JSON.stringify(value));
if (clause === 'modes') {
	const m = await import(process.env.OO_CHOICES);
	say(input.map(([state, presses]) => {
		let modes = { ...m.UNKNOWN_MODES, ...state };
		for (const which of presses) modes = m.press(modes, which);
		return [m.sent(modes.sandbox), m.sent(modes.coding)];
	}));
} else if (clause === 'options') {
	const m = await import(process.env.OO_FIELDS);
	say(input.map((selection) => m.chatOptions(selection)));
} else if (clause === 'panels') {
	const m = await import(process.env.OO_PANELS);
	say({ tabs: [m.INSPECTOR_TABS, m.AUTOMATE_TABS],
		runs: input.map((actions) => actions.reduce(m.reducePanels, m.CLOSED)) });
} else if (clause === 'rows') {
	const m = await import(process.env.OO_ROWS);
	say(Object.fromEntries(Object.entries(m.SWITCH_ROWS).map(([key, row]) =>
		[key, { saved: row.saved, known: m.switchNote(row, true, false),
			unknown: m.switchNote(row, true, true), missing: m.switchNote(row, false, true) }])));
}
console.log('PASS ' + clause);
"""
_NODE_MODULES = {
    "OO_CHOICES": f"{_LIB}/chat/composerChoices.ts",
    "OO_FIELDS": f"{_LIB}/chat/requestFields.ts",
    "OO_PANELS": f"{_LIB}/chat/panelState.ts",
    "OO_ROWS": f"{_LIB}/switches/switchRows.ts",
}


def _run(clause, var, data=None):
    out = run_ts({var: _NODE_MODULES[var]}, _DRIVER, clause, env={"OO_INPUT": json.dumps(data)})
    return json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[7:])


def _chat_components():
    """Every component of ``lib/components/chat`` with the chat's own routes."""
    return [
        path for path in files(".svelte")
        if path.startswith(_CHAT + "/") or path.startswith(f"{_SRC}/routes/(app)/(use)/chat/")
    ]


def _holders(pattern, paths=None, part=_nav._markup):
    """``{path: count}`` of ``pattern`` over the chat's components."""
    found = {}
    for path in paths or _chat_components():
        count = len(re.findall(pattern, part(path)))
        if count:
            found[path] = count
    return found


_PLANTED = {}


def _shown(name, setup, tag):
    """The text and markup of a component rendered once the stores say ``setup``."""
    path = f"{_LIB}/components/chat/Planted{name}.svelte"
    if path not in _PLANTED:
        ssr().plant(path, f"<script>\n{setup}\n</script>\n\n{tag}\n")
        _PLANTED[path] = ssr().render(path, {}).html
    return re.sub(r"<!--.*?-->", "", _PLANTED[path], flags=re.S)


def _buttons(html):
    """Each button of the markup as ``(attributes, text)``."""
    return [
        (attrs, " ".join(re.sub(r"<[^>]+>", " ", body).split()))
        for attrs, body in re.findall(r"<button\b([^>]*)>(.*?)</button>", html, re.S)
    ]


# ---------------------------------------------------------------------------
# CM1, CM2, CM19: the model and the preset are each shown once, as chips
# ---------------------------------------------------------------------------
def test_cm1_the_model_is_chosen_in_one_place():
    mounts = _holders(r"<ModelSelector\b", [*_chat_components(), _HOME])
    assert mounts == {_HEADER: 1, _SHEET: 1, _HOME: 1}, f"the header, a phone's details sheet, and Home, mount the model chip: {mounts}"
    selects = _holders(r"<select\b[^>]*selectedModel")
    assert not selects, f"no second control chooses the model: {selects}"


def test_cm2_one_preset_control_automatic_first_and_no_icon_of_the_servers():
    mounts = _holders(r"<PresetSelector\b", [*_chat_components(), _HOME])
    assert mounts == {_HEADER: 1, _SHEET: 1, _HOME: 1}, f"the header, a phone's details sheet, and Home, mount the preset chip: {mounts}"
    script = _nav._script(f"{_CHAT}/PresetSelector.svelte")
    values = re.findall(r"\{\s*value:\s*([\w.]+)\s*,\s*label:\s*(?:'([^']*)')?", script)
    assert values and values[0][1] == "Automatic", f"automatic comes first: {values}"
    printed = _holders(r"\bpreset\.icon\b", part=read)
    assert not printed, f"the preset's emoji is never printed: {printed}"


def test_cm19_the_model_chip_says_it_opens_a_list_and_whether_it_is_open():
    html = _shown("Model", "\timport ModelSelector from './ModelSelector.svelte';", "<ModelSelector />")
    chips = [attrs for attrs, _ in _buttons(html) if 'aria-haspopup="listbox"' in attrs]
    assert len(chips) == 1 and 'aria-expanded="false"' in chips[0], f"one chip, closed: {html}"
    capitals = _holders(r"\buppercase\b|text-transform\s*:\s*uppercase", [
        f"{_LIB}/ds/ListboxChip.svelte", f"{_CHAT}/ModelSelector.svelte", f"{_CHAT}/PresetSelector.svelte",
    ], part=read)
    assert not capitals, f"no chip shouts: {capitals}"


# ---------------------------------------------------------------------------
# CM3, CM4, CM20, CM22: what the composer holds and sends
# ---------------------------------------------------------------------------
def test_cm3_nothing_in_the_chat_writes_a_server_wide_switch():
    pattern = r"\b(?:" + "|".join(_SWITCH_WRITES) + r")\b"
    assert len(re.findall(pattern, read(_SWITCHES))) >= 5, "control: the Workshop's switches write them"
    writers = _holders(pattern, part=read)
    assert not writers, f"the chat writes a server default: {writers}"


_KNOWN = {"sandbox": {"available": True, "fallback": True, "choice": None},
          "coding": {"available": True, "fallback": False, "choice": None}}


@pytest.mark.parametrize("half", ("modes", "fields", "wiring"))
def test_cm4_sandbox_and_code_are_sent_explicitly_from_the_servers_defaults(half):
    if half == "modes":
        missing = {**_KNOWN, "coding": {"available": False, "fallback": True, "choice": None}}
        got = _run("modes", "OO_CHOICES", [
            [{}, []], [_KNOWN, []], [_KNOWN, ["sandbox"]], [_KNOWN, ["coding"]],
            [_KNOWN, ["coding", "coding"]], [missing, ["coding"]],
        ])
        assert got[0] == [None, None], f"an unknown default sends nothing: {got[0]}"
        assert got[1] == [True, False], f"the server's defaults are sent as they are: {got[1]}"
        assert got[2] == [False, False], f"an off is sent, not left out: {got[2]}"
        assert got[3] == [False, True], f"one turned on turns the other off: {got[3]}"
        assert got[4] == [False, False], f"turned off again, the other stays off: {got[4]}"
        assert got[5] == [True, None], f"a mode the server cannot run is not sent: {got[5]}"
        return
    if half == "fields":
        nothing = {"model": None, "preset": None, "temperature": None, "usePresets": True, "think": False,
                   "webSearch": False, "quickSandbox": None, "chatCoding": None, "execPipeline": None}
        got = _run("options", "OO_FIELDS", [
            nothing, {**nothing, "quickSandbox": False, "chatCoding": False},
            {**nothing, "think": True, "webSearch": True, "execPipeline": "review"},
            {**nothing, "temperature": 0},
        ])
        assert got[0] == {}, f"no selection sends no option: {got[0]}"
        assert got[1] == {"quick_sandbox": False, "chat_coding": False}, f"off is said: {got[1]}"
        assert got[2] == {"think": True, "web_search": True, "exec_pipeline": "review"}, got[2]
        assert got[3] == {"temperature": 0}, f"a temperature of 0 is a choice: {got[3]}"
        return
    options = _nav._script(f"{_LIB}/stores/chatOptions.ts") or read(f"{_LIB}/stores/chatOptions.ts")
    built = options[options.index("function getChatOptions"):]
    for field, mode in (("quickSandbox", "sandbox"), ("chatCoding", "coding")):
        assert re.search(rf"{field}:\s*sent\(\s*get\(runModes\)\.{mode}\s*\)", built), f"{field} is sent through sent()"
    layout = _nav._script(_LAYOUT)
    assert len(re.findall(r"\bloadComposerDefaults\(\)", layout)) == 2 and "$configEpoch" in layout, (
        "the defaults are read when the chat opens and again when the configuration changes"
    )


def test_cm20_an_armed_pipeline_is_named_in_the_composer_and_can_be_dropped():
    composer = _composer()
    assert len(re.findall(r"<PipelineChip\b", _nav._markup(composer))) == 1, "the composer mounts the chip"
    base = "\timport PipelineChip from './PipelineChip.svelte';\n\timport { selectedExecPipeline } from '$lib/stores/chatOptions';\n"
    armed = _shown("Armed", base + "\tselectedExecPipeline.set('review-code');", "<PipelineChip />")
    idle = _shown("Idle", base + "\tselectedExecPipeline.set(null);", "<PipelineChip />")
    assert "review-code" in armed and len(_buttons(armed)) == 1, f"the armed pipeline is named: {armed}"
    assert not _buttons(idle) and "Pipeline" not in idle, f"nothing is drawn without one: {idle}"
    assert re.search(r"on:click=\{\(\)\s*=>\s*selectedExecPipeline\.set\(null\)\}",
                     _nav._markup(f"{_CHAT}/PipelineChip.svelte")), "its button drops the pipeline"


def test_cm22_an_option_left_to_the_server_says_auto():
    base = ("\timport ComposerOptions from './ComposerOptions.svelte';\n"
            "\timport { thinkingEnabled, webSearchEnabled } from '$lib/stores/chatOptions';\n")
    left = _shown("Left", base + "\tthinkingEnabled.set(false); webSearchEnabled.set(false);", "<ComposerOptions />")
    asked = _shown("Asked", base + "\tthinkingEnabled.set(true); webSearchEnabled.set(true);", "<ComposerOptions />")
    for html, pressed in ((left, "false"), (asked, "true")):
        pills = _buttons(html)
        assert len(pills) == 4, f"four options: {pills}"
        for attrs, text in pills[:2]:
            assert f'aria-pressed="{pressed}"' in attrs, f"{text}: {attrs}"
            assert ("auto" in text.split()) == (pressed == "false"), f"auto is said only when left alone: {text!r}"
    assert "oo-chip-check" in asked and "oo-chip-check" not in left, "a pressed option shows its check"


# ---------------------------------------------------------------------------
# CM8, CM9, CM10, CM12, CM18, CM21: the two panels
# ---------------------------------------------------------------------------
def test_cm8_every_panel_has_its_tab():
    tabs = _run("panels", "OO_PANELS", [])["tabs"]
    expected = {
        _INSPECTOR: ("ArtifactPanel", "CodePanel", "MemoryPanel", "ContextPanel", "BranchExplorer"),
        _AUTOMATE: ("PipelinePanel", "ExecPipelinePanel", "AgentPanel", "SandboxPanel", "PluginsQuickPanel"),
    }
    for (host, panels), names in zip(expected.items(), tabs):
        markup = _nav._markup(host)
        for panel in panels:
            assert len(re.findall(rf"<{panel}\b", markup)) == 1, f"{host} mounts {panel}"
        compared = re.findall(r"\btab === '([a-z]+)'", markup)
        assert compared == list(names), f"{host} draws each tab of the reducer, in its order: {compared}"
        listed = re.findall(r"\{\s*id:\s*'([a-z]+)'", _nav._script(host))
        assert listed == list(names), f"{host} names each tab: {listed}"


@pytest.mark.parametrize("half", ("reducer", "wiring"))
def test_cm9_one_panel_at_a_time_and_leaving_closes_it(half):
    if half == "reducer":
        toggle = {"type": "toggle", "panel": "inspector"}
        show = {"type": "show", "tab": "sandbox"}
        runs = _run("panels", "OO_PANELS", [
            [toggle], [toggle, toggle], [toggle, show], [show, {"type": "close"}],
            [show, {"type": "leave"}], [{"type": "show", "tab": "nothing"}],
        ])["runs"]
        assert [run["open"] for run in runs] == ["inspector", None, "automate", None, None, None], runs
        assert runs[3]["automate"] == "sandbox", "a panel closed keeps its tab"
        assert runs[4]["automate"] == "pipelines", "a conversation left forgets it"
        return
    layout = _nav._script(_LAYOUT)
    assert re.search(r"if \(!routeId\) dispatchPanel\(\{ type: 'leave' \}\)", layout), "the index closes it"
    assert re.search(r"onDestroy\(\(\) => dispatchPanel\(\{ type: 'leave' \}\)\)", layout), "so does leaving the chat"
    escape = _function_body(layout, "closeOnEscape")
    assert "'Escape'" in escape and "defaultPrevented" in escape and "type: 'close'" in escape, escape
    assert re.search(r"<svelte:window\s+on:keydown=\{closeOnEscape\}", _nav._markup(_LAYOUT)), "Escape is heard"


def test_cm10_the_live_figures_show_only_in_the_inspector_and_never_an_invented_one():
    mounts = _holders(r"<LiveMetrics\b")
    assert mounts == {_INSPECTOR: 1}, f"the Inspector alone shows them: {mounts}"
    markup = _nav._markup(_INSPECTOR)
    context = markup[markup.index("tab === 'context'"):markup.index("tab === 'branches'")]
    assert "<LiveMetrics" in context, "in its Context tab"
    script = _nav._script(f"{_CHAT}/LiveMetrics.svelte")
    figures = re.findall(r"sample\.\w+ >=? 0", script)
    assert len(figures) == 5 and script.count(": null") >= 5, f"each figure the server lacks is left out: {figures}"


def test_cm12_the_context_is_asked_for_in_one_place():
    callers = {
        path: count for path in files((".svelte", ".ts"))
        if path != f"{_LIB}/api/context.ts" and (count := len(re.findall(r"\bgetContextHealth\s*\(", read(path))))
    }
    assert callers == {f"{_LIB}/stores/contextHealth.ts": 1}, f"one fetch site: {callers}"


def test_cm18_branches_are_drawn_only_where_they_were_asked_for():
    mounts = _holders(r"<BranchExplorer\b")
    assert mounts == {_INSPECTOR: 1}, f"no branch bar stands over a conversation: {mounts}"
    markup = _nav._markup(_ROUTE)
    picks = re.search(r"\{#if picking && [^}]*\}\s*<Button\b(.*?)</Button\b", markup, re.S)
    assert picks and "forkPoint.set(msg.id)" in picks.group(1), "a message is picked only while the tab asks"


def test_cm21_a_panel_leaves_the_conversation_in_reach_on_a_desktop():
    markup = _nav._markup(_PANELS)
    phone, desktop = markup[:markup.index("{:else if open}")], markup[markup.index("{:else if open}"):]
    assert "{#if $isPhone}" in phone and re.search(r"<Modal\b[^>]*variant=\"drawer-bottom\"", phone), "a sheet on a phone"
    assert "<StopAllButton" in phone, "a sheet makes the page inert, so it holds Stop all"
    assert "<SidePanel" in desktop and "<Modal" not in desktop, "a side panel on a desktop"
    for part in (phone, desktop):
        assert "<Inspector" in part and "<Automate" in part, "both panels, at both widths"
    opening = re.search(r"<SidePanel\b(?:[^>{]|\{[^}]*\})*>", desktop)
    assert opening and "on:resize=" in opening.group(0) and "width={$panelWidth}" in opening.group(0), (
        f"the panel takes its width and its resizes from the store: {opening}"
    )
    assert len(re.findall(r"<IconButton\b[^\n]*Close[^\n]*on:click=\{close\}", desktop)) == 1, "a named control closes it"
    by_hand = r"cursor-col-resize|role=[\"']separator|addEventListener\(\s*[\"']mousemove|<aside\b"
    assert len(re.findall(by_hand, '<div role="separator" class="cursor-col-resize">')) == 2, "control"
    made = _holders(by_hand, [_LAYOUT, _PANELS, f"{_LIB}/components/layout/AppShell.svelte"], part=read)
    assert not made, f"no frame resizes by hand or draws a panel of its own: {made}"
    shell = read(f"{_LIB}/components/layout/AppShell.svelte")
    assert "SidePanel" not in shell, "the shell of every page hosts no side panel"
    inert = _holders(r"\binert\b")
    assert not inert, f"nothing makes the conversation inert: {inert}"


# ---------------------------------------------------------------------------
# CM11, CM13, CM15, CM16, CM17: controls in sight, each once
# ---------------------------------------------------------------------------
def test_cm11_no_action_waits_for_a_pointer_to_show():
    pattern = r"\bgroup-hover:|\bopacity-0\b"
    assert len(re.findall(pattern, '<b class="opacity-0 group-hover:opacity-100">')) == 2, "control"
    hidden = _holders(pattern, [_ROUTE, _LAYOUT, _MESSAGE, _HEADER, f"{_CHAT}/ReplyActions.svelte",
                                f"{_CHAT}/FeedbackWidget.svelte", _composer()])
    assert not hidden, f"an action shows only under a pointer: {hidden}"


def test_cm13_one_way_in_for_files():
    inputs = _holders(r"<input\b[^>]*type=\"file\"")
    assert inputs == {_composer(): 1}, f"one file input: {inputs}"
    drops = _holders(r"\bon:drop\s*=")
    assert drops == {_composer(): 1}, f"one drop target: {drops}"
    script = _nav._script(_composer())
    for handler in ("handleChosen", "handlePaste", "handleDrop"):
        assert "addFiles(" in _function_body(script, handler), f"{handler} goes through the one path"


def test_cm15_a_reply_can_be_copied_and_only_the_last_asked_again():
    reply = {"id": 2, "role": "assistant", "content": "A rank test.", "timestamp": None,
             "model": "gemma4:27b", "token_estimate": 4}

    def drawn(**props):
        html = ssr().render(_MESSAGE, {"message": reply, "conversationId": "c", **props}).html
        labels = [m.group(1) for attrs, _ in _buttons(html) if (m := re.search(r'aria-label="([^"]*)"', attrs))]
        heading = re.search(r'<h[23]\b[^>]*class="[^"]*sr-only[^"]*"[^>]*>(.*?)</h[23]>', html, re.S)
        assert heading and "gemma4:27b" in heading.group(1), f"the heading says the model: {html[:400]}"
        return labels, html.replace(heading.group(0), "").count("gemma4:27b")

    labels, named = drawn(chipModel="qwen3.5:9b")
    assert "Copy the reply" in labels and "Ask again" not in labels, f"an older reply is copied only: {labels}"
    assert named == 1, "a reply from another model than the chip's says which"
    labels, named = drawn(chipModel="gemma4:27b", isLast=True)
    assert "Copy the reply" in labels and "Ask again" in labels, f"the last one can be asked again: {labels}"
    assert named == 0, "the chip's own model is not repeated"
    labels, _ = drawn(chipModel="gemma4:27b", isLast=True, isStreaming=True)
    assert "Copy the reply" not in labels and "Ask again" not in labels, f"none while it streams: {labels}"
    reply["content"] = ""
    labels, _ = drawn(isLast=True)
    assert "Ask again" in labels and "Copy the reply" not in labels, f"stopped before a word, it can be asked again: {labels}"
    mine = ssr().render(_MESSAGE, {"message": {**reply, "role": "user", "content": "And with three?"}}).html
    labels = [m.group(1) for attrs, _ in _buttons(mine) if (m := re.search(r'aria-label="([^"]*)"', attrs))]
    assert labels == ["Copy the message"], f"the user's own message can be copied: {labels}"


def test_cm16_export_and_wipe_are_in_the_more_menu():
    wipes = _holders(r"\bwipeConversation\s*\(", part=read)
    assert wipes == {_MORE: 1}, f"the menu alone wipes: {wipes}"
    exports = _holders(r"\bopenExportDialog\s*\(", part=read)
    assert set(exports) <= {_MORE, f"{_SRC}/routes/(app)/(use)/chat/+page.svelte"} and _MORE in exports, exports
    assert _holders(r"<ChatMoreMenu\b") == {_HEADER: 1, _SHEET: 1}, "the header and a phone's details sheet mount it"


@pytest.mark.parametrize("half", ("table", "wiring"))
def test_cm17_each_server_switch_says_how_long_a_change_lasts(half):
    if half == "table":
        rows = _run("rows", "OO_ROWS")
        assert {key: row["saved"] for key, row in rows.items()} == {
            "cache": False, "cascading": True, "humanizer": False, "sandbox": False, "coding": False,
        }, f"only the cascading configuration is written to disk: {rows}"
        for key, row in rows.items():
            words = "Saved." if row["saved"] else "Lasts until the server restarts."
            assert words in row["known"] and words in row["unknown"], f"{key}: {row}"
            assert "not known" in row["unknown"] and "not known" not in row["known"], f"{key}: {row}"
            assert "Saved" not in row["missing"], f"{key}: {row}"
        return
    markup = _nav._markup(_SWITCHES)
    for key in ("cache", "cascading", "humanizer", "sandbox", "coding"):
        assert re.search(rf"label=\{{SWITCH_ROWS\.{key}\.label\}}\s+description=\{{switchNote\(SWITCH_ROWS\.{key},", markup), (
            f"the {key} row's words come from the table"
        )
    assert markup.count("<Switch") == 5, "five switches"


# ---------------------------------------------------------------------------
# CM23, CM24: what the new composer and the moved switches keep
# ---------------------------------------------------------------------------
def test_cm23_the_composer_tracks_each_edit_and_the_page_sends_all_it_holds():
    composer = read(_composer())
    script = _nav._script(_composer())
    assert re.search(r"import\s*\{[^}]*\bapplyEdit\b[^}]*\}\s*from\s*'\$lib/pasteRanges'", script), (
        "the composer keeps its ranges through the module")
    assert re.search(r"on:beforeinput=\{\s*\w+\s*\}", composer), "it sees an edit's selection before it"
    assert re.search(r"on:input=\{\s*\w+\s*\}", composer), "it reads each edit"
    assert re.search(r"applyEdit\([^;]*pasted:\s*true", _function_body(script, "handleBeforeInput")), (
        "a change the composer was not told of is held pasted")
    send = _function_body(script, "handleSend")
    assert re.search(r"const\s*\{\s*text\s*,\s*pasted\s*\}\s*=\s*sendable\(\s*inputText\s*,\s*pastedRanges\s*\)", send), send
    assert re.search(r"message:\s*ComposedMessage\s*=\s*\{\s*text,\s*images,\s*pasted,\s*documents\s*\}", send), send
    assert re.search(r"taken\s*=\s*await submit\(message\)", send), "all of it goes to the page that mounts it"
    assert send.index("await submit(") < send.index("if (!taken") < send.index("inputText = ''"), (
        "nothing written is let go before the message is taken")
    assert re.search(r"documents\s*=\s*attachedFiles\.map\(\(\{\s*filename,\s*content\s*\}\)\s*=>\s*\(\{\s*filename,\s*content\s*\}\)\)", send), (
        "a file travels as a document, its name and its text and nothing else")
    for source in (script, _nav._script(_ROUTE)):
        assert "[File:" not in source and not re.search(r"attachedFiles[^;]*\.content\b", source), (
            "no file's text is wrapped into the message")
    assert ".trim()" not in send, "the text is never trimmed apart from its ranges"
    page = _nav._script(_ROUTE)
    joined = _function_body(_nav._code("frontend/src/lib/chat/composed.ts"), "withAttachments")
    for name in ("images", "pasted", "documents"):
        assert re.search(rf"\b{name}:\s*message\.{name}\b", joined), f"the request carries the {name}"
    assert re.search(r"send\(message\.text,\s*withAttachments\(getChatOptions\(\),\s*message\)\)", page), "with the text"
    assert re.search(r"sendMessage\(\s*convId\s*,\s*text\s*,\s*options\s*\)", page), "as they were joined"


def test_cm24_a_server_switch_nobody_has_read_yet_cannot_be_pressed():
    # The server renders without onMount: no state has been read.
    html = ssr().render(_SWITCHES, {}).html
    switches = [attrs for attrs, _ in _buttons(html) if 'role="switch"' in attrs]
    assert len(switches) == 5, f"five switches: {html}"
    for attrs in switches:
        assert re.search(r"\bdisabled\b", attrs), f"pressed before its state is known: {attrs}"
        assert 'aria-checked="true"' not in attrs, f"shown on before its state is known: {attrs}"
    assert html.count("State not known yet.") == 5, "each one says its state is not known"


# ---------------------------------------------------------------------------
# CM25: what belongs to one conversation never shows over another
# ---------------------------------------------------------------------------
def test_cm25_another_conversation_brings_its_own_context_branch_and_project():
    layout = _nav._script(_LAYOUT)
    assert re.search(r"if \(mounted && \(!\$isStreaming \|\| routeId !== healthFor\)\)", layout), (
        "another conversation's context is read even while a reply streams"
    )
    changed = re.search(r"if \(mounted && routeId !== sharedFor\) \{(.*?)\n\t\}", layout, re.S)
    assert changed and "resetFork()" in changed.group(1) and "loadConversationProject(routeId)" in changed.group(1), changed
    reset = _function_body(read(f"{_LIB}/stores/forkPoint.ts"), "resetFork")
    assert all(f"{name}.set(" in reset for name in ("forkPoint", "activeBranch", "forkName")), reset
    explorer = _nav._script(f"{_CHAT}/BranchExplorer.svelte")
    assert "parent_branch_id: $activeBranch" in explorer and not re.search(r"\blet (?:activeBranch|forkName)", explorer), (
        "the branch and its name outlive the sheet that is closed to pick a message"
    )
    assert re.search(r"\{#key \$activeConversationId\}\s*<BranchExplorer", _nav._markup(_INSPECTOR)), "each has its own tree"
    found = _function_body(read(f"{_LIB}/stores/projects.ts"), "loadConversationProject")
    assert found.index("conversationProjectId.set(null)") < found.index("await"), "the last one's project goes first"
    assert "mine === projectAsked" in found, "a late answer is dropped"


def test_cm26_nothing_attached_is_lost_or_blocks_the_message():
    script = _nav._script(_composer())
    add = _function_body(script, "addFiles")
    assert "documents > MAX_DOCUMENTS" in add, "more documents than a message carries are refused before it is sent"
    limit = re.search(r"max_documents:\s*(\d+)", (REPO / "opti_oignon/config/chat.yaml").read_text(encoding="utf-8"))
    said = re.search(r"MAX_DOCUMENTS\s*=\s*(\d+)", script)
    assert limit and said and said.group(1) == limit.group(1), "the limit is the server's"
    assert "stopReading(entry.id)" in _nav._markup(_composer()), "a file that never finishes can be taken off"
    assert _function_body(script, "addFile").count("if (!wanted()) return;") == 2, "and its late answer is dropped"
