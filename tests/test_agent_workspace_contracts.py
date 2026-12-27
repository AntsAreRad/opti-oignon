"""The workspace an agent's run works in: the user's Start ties one to a chat that has none.

The server refuses every file and command of a run whose chat holds no
workspace, and makes none by itself: a run started from the panel had no tool
that worked, and the panel did not say why.

- AW1: a chat that holds a workspace keeps it, one that holds none gets a new
  one tied to it, and a tie the server refuses leaves no workspace behind;
- AW2: the panel asks for it before the run, for the chat the run is told,
  says so before Start, and a run the user stopped is said stopped whatever
  the model's last words were;
- AW3: a workspace made for a run the server then refuses is not left tied to
  the chat, and one the chat already held stays.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _frontend import read, run_ts  # noqa: E402

BUDGET_S = {
    "test_aw1_a_chat_without_a_workspace_gets_one": 8.0,
    "test_aw2_the_panel_ties_it_before_the_run_and_says_a_stop": 5.0,
    "test_aw3_a_workspace_made_for_a_refused_run_goes_with_it": 5.0,
}

_LIB = "frontend/src/lib"
_DRIVER = r"""
const { workspaceFor } = await import(process.env.OO_WORKSPACE);
const need = (held, said) => { if (!held) { console.error(said); process.exit(1); } };
const world = (held, ties) => {
	const said = [];
	return { said, calls: {
		held: async (chat) => (said.push(`held ${chat}`), { session_id: held }),
		make: async () => (said.push('make'), { session_id: 's2' }),
		tie: async (chat, session) => { said.push(`tie ${chat} ${session}`); if (!ties) throw new Error('taken'); },
		drop: async (session) => { said.push(`drop ${session}`); throw new Error('gone already'); }
	} };
};
let one = world('s1', true);
let got = await workspaceFor('c', one.calls);
need(got.session === 's1' && !got.made && one.said.join() === 'held c', 'a chat that holds one keeps it');
one = world(null, true);
got = await workspaceFor('c', one.calls);
need(got.session === 's2' && got.made && one.said.join() === 'held c,make,tie c s2', 'a new one is tied to the chat');
one = world(null, false);
let failure = null;
try { await workspaceFor('c', one.calls); } catch (error) { failure = error; }
need(failure?.message === 'taken' && one.said.at(-1) === 'drop s2', 'what could not be tied is left behind');
console.log('PASS workspace');
"""


def test_aw1_a_chat_without_a_workspace_gets_one():
    run_ts({"OO_WORKSPACE": f"{_LIB}/sandbox/agentWorkspace.ts"}, _DRIVER, "workspace")


def test_aw2_the_panel_ties_it_before_the_run_and_says_a_stop():
    panel = read(f"{_LIB}/components/panels/AgentPanel.svelte")
    start = panel.split("async function start()", 1)[1].split("\n\t}\n", 1)[0]
    assert 0 < start.index("await workspaceFor(chat, {") < start.index("await runAgent({"), start
    assert "...(chat ? { conversation_id: chat } : {})," in start, "the run is told another chat than the tied one"
    assert "if (stoppedByUser && ended === 'done') stopReason = 'cancelled';" in panel
    assert panel.count("stoppedByUser = true;") == 1 and "stoppedByUser = false;" in start
    note = panel.split("{#if unbound}", 1)[1].split("{/if}", 1)[0]
    assert "Start gives it an empty one" in note, note


def test_aw3_a_workspace_made_for_a_refused_run_goes_with_it():
    panel = read(f"{_LIB}/components/panels/AgentPanel.svelte")
    start = panel.split("async function start()", 1)[1].split("\n\t}\n", 1)[0]
    made = start.split("if (made) {", 1)[1].split("}", 1)[0]
    assert "own = session;" in made and start.count("own = ") == 2, "only the workspace this Start made is its own"
    undone = start.split("} catch (failure) {", 1)[1]
    assert "if (chat && own && said.status >= 400) {" in undone, "a lost answer may hide a run that works in it"
    assert 0 < undone.index("await unbindConversation(chat)") < undone.index("destroySandbox(own)"), undone
