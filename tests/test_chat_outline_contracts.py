"""The outline of a long chat: the reader's own questions, in the margin, each leading to its place.

  * OL1 -- THE QUESTIONS AND NO REPLY, by their first line that says something, cut at a word; none for a short chat.
  * OL2 -- THE ONE BEING READ is the last whose top has passed the line, the first above them all.
  * OL3 -- IT STANDS IN THE CHAT'S MARGIN ALONE: not on a phone, not where there is no room, each question a button
    that gives its message the focus, the one being read said to a screen reader too.

Local-only. Needs Node >= 22.6.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _frontend import read, run_ts  # noqa: E402

BUDGET_S = {
    "test_ol1_the_questions_and_no_reply": 6.0,
    "test_ol2_the_one_being_read": 6.0,
    "test_ol3_it_stands_in_the_margin_alone": 2.0,
}
_LIB = "frontend/src/lib"
_DRIVER = r"""
const O = await import(process.env.OO_OUTLINE);
const same = (a, b, what) => { if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(`${what}: ${JSON.stringify(a)} is not ${JSON.stringify(b)}`); };
const clause = process.argv[2];
if (clause === 'questions') {
  const chat = (...asked) => asked.flatMap((content) => [{ role: 'user', content }, { role: 'assistant', content: 'A reply.' }]);
  same(O.outlineOf(chat('1', '2', '3', '4')), [], 'a short chat');
  same(O.outlineOf(chat('One', 'Two', '\n---\n  Third   line\nmore', 'Four', null)),
    [[0, 'One'], [2, 'Two'], [4, 'Third line'], [6, 'Four'], [8, 'A file']].map(([index, said]) => ({ index, said })), 'five');
  const long = 'word '.repeat(40);
  const said = (text) => O.outlineOf(chat(text, '2', '3', '4', '5'))[0].said;
  same(said(long), `${'word '.repeat(18).trim()}...`, 'cut at a word');
  same(said('x'.repeat(200)), `${'x'.repeat(90)}...`, 'one long word');
  same(said('a' + '\u{1F33F}'.repeat(80) + 'b'), `a${'\u{1F33F}'.repeat(44)}...`, 'no half of a character');
  same(said('x'.repeat(90)), 'x'.repeat(90), 'at the bound');
} else {
  same([O.readingAt([0, 100, 200], 150), O.readingAt([0, 100, 200], 100), O.readingAt([50, 100], 10), O.readingAt([], 10), O.readingAt([-900, -10, Infinity], 5)], [1, 1, 0, 0, 1], 'reading');
}
console.log('PASS ' + clause);
"""


def test_ol1_the_questions_and_no_reply():
    run_ts({"OO_OUTLINE": f"{_LIB}/chat/outline.ts"}, _DRIVER, "questions")


def test_ol2_the_one_being_read():
    run_ts({"OO_OUTLINE": f"{_LIB}/chat/outline.ts"}, _DRIVER, "reading")


def test_ol3_it_stands_in_the_margin_alone():
    page = read("frontend/src/routes/(app)/(use)/chat/[id]/+page.svelte")
    assert page.count("{#if messagesContainer && !$isPhone}<Outline messages={$messages} page={messagesContainer} />{/if}") == 1
    assert page.index('oo-chat-foot">') < page.index("<Outline ") < page.index("<ChatInput ")
    shown = read(f"{_LIB}/components/chat/Outline.svelte")
    assert "$: shown = questions.length > 0 && margin >= NARROWEST;" in shown and "{#if shown}" in shown
    assert "'.oo-message[data-role=\"reply\"] .oo-message-body'" in shown, "the margin is measured to the words"
    assert 'aria-label="Questions of this chat"' in shown and "aria-current={n === reading ? 'true' : undefined}" in shown
    going = shown.split("function goTo(", 1)[1].split("\n\t}\n", 1)[0]
    assert "item.focus({ preventScroll: true });" in going and "behavior: scrollBehavior()" in going
