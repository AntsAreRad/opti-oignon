"""A reply kept elsewhere: as a note, or at the end of a long document of the chat's project.

  * KR1 -- THE NOTE holds the reply whole, is named by its first words, and says who wrote it.
  * KR2 -- THE DOCUMENT takes words without their markdown marks, code left as it is, in its last section with none
    inside; a document without a section takes nothing.
  * KR3 -- FROM THE REPLY'S ACTIONS: the documents asked for once a chat, a refusal said, the way there given; and
    nothing says the words are the person's own.

Local-only. Needs Node >= 22.6.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _frontend import read, run_ts  # noqa: E402

BUDGET_S = {
    "test_kr1_the_note": 6.0,
    "test_kr2_the_document": 6.0,
    "test_kr3_from_the_replys_actions": 2.0,
}
_LIB = "frontend/src/lib"
_MODULES = {"OO_NOTES": f"{_LIB}/notes/words.ts", "OO_WRITING": f"{_LIB}/writing/words.ts"}
_DRIVER = r"""
const K = { ...(await import(process.env.OO_NOTES)), ...(await import(process.env.OO_WRITING)) };
const same = (a, b, what) => { if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(`${what}: ${JSON.stringify(a)} is not ${JSON.stringify(b)}`); };
const clause = process.argv[2];
if (clause === 'note') {
  const reply = '\n## The **skewed** groups\n\nUse ranks.\n';
  same(K.asNote(reply, 'qwen3.5:9b'), { title: 'The skewed groups', body: '## The **skewed** groups\n\nUse ranks.\n\n---\n\nFrom a reply of qwen3.5:9b.\n' }, 'named by its first words');
  same(K.asNote('Yes.', null).body, 'Yes.\n\n---\n\nFrom a reply in a chat.\n', 'no model known');
  same(K.asNote('***\n', ' ').title, 'A reply', 'no word to name it');
} else {
  same(K.plainWords('# Title\n\n> A **bold** and __strong__ word, `code`.\n\n\n\n- one\n- 2 * 3 * 4 [a.md]\n'),
    'Title\n\nA bold and strong word, code.\n\n- one\n- 2 * 3 * 4 [a.md]', 'the marks');
  same(K.plainWords('Run:\n```py\n# **kept**\nx = `y`\n```\nThen **stop**.'), 'Run:\n# **kept**\nx = `y`\nThen stop.', 'code');
  same(K.plainWords('````\n```\n# in\n````\n# out'), '```\n# in\nout', 'a fence in a longer one');
  const section = (...children) => ({ children, blocks: [] });
  same(K.lastSection({ roots: ['a', 'b'], sections: { a: section(), b: section('c', 'd'), c: section(), d: section() } }), 'd', 'the last leaf');
  same(K.lastSection({ roots: ['a', 'b'], sections: { a: section(), b: section('c'), c: section(), z: section() } }), 'c', 'in reading order');
  same(K.lastSection({ roots: [], sections: {} }), null, 'no section');
}
console.log('PASS ' + clause);
"""


def test_kr1_the_note():
    run_ts(_MODULES, _DRIVER, "note")


def test_kr2_the_document():
    run_ts(_MODULES, _DRIVER, "document")


def test_kr3_from_the_replys_actions():
    message = read(f"{_LIB}/components/chat/ChatMessage.svelte")
    actions = message.split("<ReplyActions write={displayContent ? copyReply : null}", 1)[1].split("</ReplyActions>", 1)[0]
    assert "{#if displayContent}<KeepReply reply={displayContent} model={message.model} />{/if}" in actions
    store = read(f"{_LIB}/stores/keepReply.ts")
    assert store.count("listLongDocuments(project)") == 1 and "if (!left) set(held);" in store, "a late list is dropped"
    into = store.split("export async function keepInDocument", 1)[1]
    assert into.index("if (section === null) throw") < into.index("await addParagraph(") < into.index("said(")
    assert "held.revision" in into, "over the text as it was read, and refused if it changed"
    assert "changeOwn" not in store and "own:" not in store, "a model's sentence is not said to be the person's own"
    menu = read(f"{_LIB}/components/chat/KeepReply.svelte")
    assert "toastError(parseApiError(error).message);" in menu and "if (going) return;" in menu
    assert "listLongDocuments" not in menu, "asked once a chat, not once a reply"
