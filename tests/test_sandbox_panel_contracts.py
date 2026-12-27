#!/usr/bin/env python3
"""The sandbox panel says which workspace a chat works in, in words a reader knows.

The list asked the binding module for a function it does not have, and swallowed the error: an attached workspace was
never shown attached, and could not be detached.

  * SB1 -- the list names the chat a workspace is attached to, through the real binding store, and none once detached;
  * SB2 -- a workspace is known by its label, the chat that made it, or a short id, and the state says what the
    isolation is worth;
  * SB3 -- the list offers only what the workspace allows;
  * SB4 -- a saved workspace is known by its name, opened again when it can be, and the page says what keeps them.

Local-only.
"""

import importlib
import json
import re
from types import SimpleNamespace

import _frontend

BUDGET_S = {
    "test_sb1_an_attached_workspace_is_listed_attached": 5.0,
    "test_sb2_the_words_of_the_panel": 10.0,
    "test_sb3_the_list_offers_what_the_workspace_allows": 40.0,
    "test_sb4_the_saved_ones": 40.0,
}


def _row(sid, **more):
    return {"session_id": sid, "workspace_path": f"/ws/{sid}", "isolation_backend": "bwrap", "created_at": 1.0,
            "active": True, "command_count": 0, **more}


def test_sb1_an_attached_workspace_is_listed_attached(monkeypatch):
    routes = importlib.import_module("opti_oignon.api.routes_sandbox")
    live = SimpleNamespace(active=True, owner_user_id="u", workspace_path="/ws/x")
    manager = SimpleNamespace(list_sessions=lambda: [_row("ws-1"), _row("ws-2"), _row("chat-b")],
                              get_session=lambda sid: live, set_binding=lambda *a, **k: None)
    store = routes._ws.WorkspaceBindings()
    monkeypatch.setattr(routes._ws, "get_workspace_bindings", lambda: store)
    monkeypatch.setattr(routes, "sandbox_manager", manager)
    monkeypatch.setattr(routes, "_qs_manager", SimpleNamespace(
        get_session=lambda sid: SimpleNamespace(conversation_id="chat-b") if sid == "chat-b" else None))
    store.bind("chat-a", "ws-1", user_id="u", manager=manager)

    def held():
        return {one.session_id: one.bound_conversation_id for one in routes.list_sessions()}

    assert held() == {"ws-1": "chat-a", "ws-2": None, "chat-b": "chat-b"}
    store.unbind("chat-a", user_id="u", manager=manager)
    assert held()["ws-1"] is None


_DRIVER = """
const { ago, sandboxState, size, workspaceLine, workspaceName } = await import(process.env.OO_WORDS);
const base = { session_id: 'ws-abcdef123', label: '', bound_conversation_id: null, disk_use_bytes: 0, network_enabled: false, last_activity: 0 };
const made = { ...base, session_id: 'c1', bound_conversation_id: 'c1', disk_use_bytes: 2048, last_activity: 700 };
const titles = new Map([['c1', 'Maps'], ['c2', 'Rivers']]);
const state = { enabled: true, bwrap_available: true, degraded_mode: false, degraded_confirmed: false, active_sessions: 1, max_sessions: 5 };
const line = (one, chat) => workspaceLine(one, chat, titles, 1000);
console.log('RESULT ' + JSON.stringify({
  names: [workspaceName({ ...base, label: 'Mine' }, titles), workspaceName(made, titles), workspaceName(made, new Map()), workspaceName(base, titles)],
  lines: [line(base, 'c1'), line(made, 'c1'), line(made, 'c2'), line({ ...base, bound_conversation_id: 'c1' }, 'c1'),
    line({ ...base, bound_conversation_id: 'c2', network_enabled: true }, 'c1')],
  sizes: [size(0), size(1536), size(20 * 1024 * 1024)], ago: [ago(5), ago(3700), ago(200000)],
  safe: sandboxState(state),
  states: [sandboxState({ ...state, enabled: false }), sandboxState({ ...state, bwrap_available: false, degraded_mode: true }),
    sandboxState({ ...state, bwrap_available: false, degraded_mode: true, degraded_confirmed: true })].map((one) => [one.safe, one.said])
}));
console.log('PASS ' + process.argv[2]);
"""


def test_sb2_the_words_of_the_panel():
    out = _frontend.run_ts({"OO_WORDS": "frontend/src/lib/sandbox/words.ts"}, _DRIVER, "words")
    said = json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[len("RESULT "):])
    assert said["names"] == ["Mine", "Maps", "A chat", "Workspace abcdef"]
    assert said["lines"] == [
        "Empty \u00b7 Never used", "Made by this chat \u00b7 2.0 KB \u00b7 5 min ago", "2.0 KB \u00b7 5 min ago",
        "Used by this chat \u00b7 Empty \u00b7 Never used", "Used by Rivers \u00b7 Empty \u00b7 Network on \u00b7 Never used"]
    assert said["sizes"] == ["0 B", "1.5 KB", "20 MB"] and said["ago"] == ["just now", "1 h ago", "2 d ago"]
    assert said["safe"] == {"said": "Commands run isolated from your files. 1 of 5 workspaces.", "safe": True}
    assert [safe for safe, _said in said["states"]] == [False, False, False]
    off, refused, bare = (words for _safe, words in said["states"])
    assert "turned off" in off and "commands are refused" in refused and "not isolated from your files" in bare


def test_sb3_the_list_offers_what_the_workspace_allows():
    page = _frontend.ssr()
    row = {**_row("ws-abcdef"), "label": "", "bound_conversation_id": None, "network_enabled": False,
           "last_activity": 0, "disk_use_bytes": 0, "running": False}

    def buttons(chat="c1", **more):
        html = page.render("frontend/src/lib/components/panels/SandboxWorkspaceList.svelte",
                           {"sessions": [{**row, **more}], "activeConversationId": chat}).html
        html = html.split("</ul>")[0]
        return [" ".join(re.sub(r"<[^>]+>", " ", one).split()) for one in re.findall(r"<button.*?</button>", html, re.S)]

    assert buttons() == ["Attach to this chat", "Delete"]
    assert buttons(chat=None) == ["Delete"]
    assert buttons(bound_conversation_id="c1") == ["Detach", "Delete"]
    assert buttons(bound_conversation_id="c2") == ["Delete"]
    assert buttons(session_id="c1", bound_conversation_id="c1", running=True) == ["Stop", "Delete"]
    assert buttons(chat=None, kept=True, disk_use_bytes=9) == ["Save and close", "Delete"]
    assert buttons(chat=None, kept=True, disk_use_bytes=9, running=True) == ["Stop", "Delete"]
    assert buttons(chat=None, kept=True) == buttons(chat=None, disk_use_bytes=9) == ["Delete"]


_SAVED = """
const w = await import(process.env.OO_WORDS);
const titles = new Map([['c1', 'Maps']]);
const one = { vault_id: 'v-1', readable: true, why: '', label: '', session_id: 'c1', conversation_id: null, size: 2048,
  last_activity: 1000, by_chat: true };
const state = (more) => w.keptState({ vault_refusal: null, vault_used_bytes: 2048, vault_limit_bytes: 1073741824,
  vault_passphrase: true, ...more });
console.log('RESULT ' + JSON.stringify({
  names: [one, { ...one, session_id: 'c9' }, { ...one, label: 'Mine' }, { ...one, by_chat: false, session_id: 'ws-abcdefgh' },
    { ...one, readable: false }].map((x) => w.savedName(x, titles)),
  lines: [w.savedLine(one, 1300), w.savedLine({ ...one, readable: false, why: 'Sealed with another key' }, 1300)],
  states: [state({}), state({ vault_passphrase: false }), state({ vault_refusal: 'gocryptfs is not installed' })] }));
console.log('PASS saved');
"""


def test_sb4_the_saved_ones():
    out = _frontend.run_ts({"OO_WORDS": "frontend/src/lib/sandbox/words.ts"}, _SAVED, "saved")
    said = json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[len("RESULT "):])
    assert said["names"] == ["Maps", "A chat", "Mine", "Workspace abcdef", "A workspace that cannot be read"]
    assert said["lines"] == ["2.0 KB \u00b7 5 min ago", "Sealed with another key. 2.0 KB"]
    kept, open_to_all, none = said["states"]
    assert kept == "Workspaces are kept encrypted on your disk, 2.0 KB of 1.0 GB used."
    assert open_to_all.startswith(kept) and "no passphrase" in open_to_all
    assert "not kept: gocryptfs is not installed" in none and "go once they are idle" in none
    one = {"vault_id": "v-1", "readable": True, "why": "", "label": "Mine", "session_id": "ws-1", "size": 9,
           "conversation_id": None, "last_activity": 1.0, "by_chat": False}

    def buttons(full=False, **more):
        html = _frontend.ssr().render("frontend/src/lib/components/panels/SandboxSavedList.svelte",
                                      {"saved": [{**one, **more}], "full": full}).html.split("</ul>")[0]
        return [(" ".join(re.sub(r"<[^>]+>", " ", b).split()), "disabled" in b.split(">")[0])
                for b in re.findall(r"<button.*?</button>", html, re.S)]

    assert buttons() == [("Open again", False), ("Delete", False)]
    assert buttons(full=True) == [("Open again", True), ("Delete", False)]
    assert buttons(readable=False) == [("Delete", False)]
