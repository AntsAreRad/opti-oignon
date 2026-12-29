"""The proofs of an answer stand beside the sentences they bear out, where those sentences are and nowhere else.

  * PB1 -- THE PLACE IS COUNTED IN THE ANSWER: the statement before the quotation, the same for each quotation given for
    it, the quotation's own words when nothing is stated; none for an answer that cites nothing, and the place of the
    answer's own citation when the sentence came from asking again.
  * PB2 -- A PLACE KEPT IS TWO NUMBERS IN ORDER, or none.
  * PB3 -- THE STATEMENT IS FOUND AGAIN IN THE WORDS ON THE PAGE: through its emphasis, its links and its list's marks,
    the right one of several alike; one that is not on the page, or that lies past the text, has no proof beside it.
  * PB4 -- THE NOTES NEVER COVER ONE ANOTHER, each level with its line or under the one before.
  * PB5 -- "FOUND IN THE FILE" IS SAID OF A WHOLE SENTENCE ALONE, the list under the answer leaves out what stands
    beside it and no more, and only over the words the server read.

Local-only. Needs Node >= 22.6 and ``frontend/node_modules``.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _frontend import read, run_ts, ssr  # noqa: E402

from opti_oignon import quotations  # noqa: E402

BUDGET_S = {
    "test_pb1_the_place_is_counted_in_the_answer": 4.0,
    "test_pb2_a_place_kept_is_two_numbers_in_order": 2.0,
    "test_pb3_the_statement_is_found_again_on_the_page": 8.0,
    "test_pb4_the_notes_never_cover_one_another": 8.0,
    "test_pb5_what_is_said_beside_and_under": 40.0,
}
_LIB = "frontend/src/lib"
HELD = [{"name": "plan.md", "first": 10, "last": 12, "page": "", "cut": False,
         "text": "The fee is ten euros a month.\nIt is paid on the first day.\nNo one else pays it."}]


def _places(answer, held=HELD):
    return [(entry["state"], answer[slice(*entry["at"])] if "at" in entry else None)
            for entry in quotations.check(answer, held)]


def test_pb1_the_place_is_counted_in_the_answer():
    fee, day = '"The fee is ten euros a month." [plan.md, line 10]', '"It is paid on the first day." [plan.md, line 11]'
    first = "\u00c9t\u00e9 comes. It costs ten euros."
    assert _places(f"{first} {fee}") == [("whole", "It costs ten euros.")]
    assert _places(f"{first} {fee} {day}") == [("whole", "It costs ten euros.")] * 2, "one statement, two quotations"
    assert _places(f"{first} {fee}\n\nIt is due early. {day}") == [
        ("whole", "It costs ten euros."), ("whole", "It is due early.")]
    assert _places(fee) == [("whole", "The fee is ten euros a month.")], "nothing stated: the quotation's own words"
    assert _places('Well, "It is paid on the first day" as they say.') == [("whole", '"It is paid on the first day"')]
    assert _places("It costs ten euros [plan.md].") == [("unquoted", "It costs ten euros")]
    assert _places("Hello there.") == [("unquoted", None)]
    answer, told = "One. It costs ten euros [plan.md].", []
    found = quotations.check(answer, HELD, told)
    [entry] = quotations.completed(found, told, f"1. {fee}", HELD)
    assert entry["asked"] and entry["state"] == "whole" and answer[slice(*entry["at"])] == "It costs ten euros"


def test_pb2_a_place_kept_is_two_numbers_in_order():
    [entry] = quotations.check('It costs. "The fee is ten euros a month." [plan.md]', HELD)
    assert quotations.clean(json.loads(json.dumps([entry]))) == [entry] and entry["at"] == [0, 9]
    for odd in (None, "x", [1], [1, 2, 3], [2, 2], [3, 1], [-1, 4], ["0", "9"], [0.0, 9.0], [False, True], {"0": 1}):
        [kept] = quotations.clean([{**entry, "at": odd}])
        assert "at" not in kept and kept["said"] == entry["said"], odd


_DRIVER = r"""
const Q = await import(process.env.OO_ROWS);
const P = await import(process.env.OO_PROOFS);
const same = (a, b, what) => { if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(`${what}: ${JSON.stringify(a)} is not ${JSON.stringify(b)}`); };
const clause = process.argv[2];
if (clause === 'found') {
  const row = (at, more = {}) => ({ state: 'whole', name: 'a.md', said: 'The source.', first: 1, last: 1, page: '', moved: false, at, ...more });
  const read = (answer, page, ...said) => {
    const rows = said.map((one) => {
      const [text, nth = 0] = [one].flat();
      let at = -1;
      for (let n = 0; n <= nth; n += 1) at = answer.indexOf(text, at + 1);
      const start = Array.from(answer.slice(0, at)).length;
      return row([start, start + Array.from(text).length]);
    });
    return P.proofsOf(Q.quotationRows(rows), answer, page).map((one) => [one.index, page.slice(one.from, one.to)]);
  };
  same(read('It **costs** `ten` euros. More.', 'It costs ten euros. More.', 'It **costs** `ten` euros.'), [[0, 'It costs ten euros']], 'emphasis');
  same(read('See [the plan](http://a.b/c1 "t") now.', 'See the plan now.', 'See [the plan](http://a.b/c1 "t") now.'), [[0, 'See the plan now']], 'a link');
  same(read('1. It costs ten.\n2. It is due.', 'It costs ten.It is due.', '2. It is due.'), [[0, 'It is due']], 'a list');
  same(read('It is so. No. It is so.', 'It is so. No. It is so.', ['It is so.', 1], 'No.').map(([n]) => n), [0, 1], 'both');
  const twice = Q.quotationRows([row([14, 23])]);
  same(P.proofsOf(twice, 'It is so. No. It is so.', 'It is so. No. It is so.').map((one) => one.from), [14], 'the second of two alike');
  same(read('\u{1F33F} \u00c9t\u00e9 \u{1D7D9} is hot.', '\u{1F33F} \u00c9t\u00e9 \u{1D7D9} is hot.', '\u00c9t\u00e9 \u{1D7D9}'), [[0, '\u00c9t\u00e9 \u{1D7D9}']], 'counted in characters');
  same(read('It costs ten. The rest.', 'It costs', 'It costs ten.'), [], 'folded away');
  same(P.proofsOf(Q.quotationRows([row([0, 99]), row(undefined), row([5, 2]), row('x'), row([0, 2], { state: 'unquoted' }), row([0, 2], { said: '' })]),
    'It costs.', 'It costs.'), [], 'no place, no proof');
  same(P.proofsOf(Q.quotationRows([row([8, 9])]), 'It costs.', 'It costs.'), [], 'a place with no word');
} else {
  same(P.stacked([0, 100, 110], [40, 40, 40], 10), [0, 100, 150], 'level, then under');
  same(P.stacked([50, 0], [10, 80], 10), [90, 0], 'in the order of the page');
  same(P.stacked([20, 20], [10, 10], 5), [20, 35], 'two proofs of one line');
  same(P.stacked([], [], 5), [], 'none');
}
console.log('PASS ' + clause);
"""
_MODULES = {"OO_ROWS": f"{_LIB}/chat/quotations.ts", "OO_PROOFS": f"{_LIB}/chat/proofs.ts"}


def test_pb3_the_statement_is_found_again_on_the_page():
    run_ts(_MODULES, _DRIVER, "found")


def test_pb4_the_notes_never_cover_one_another():
    run_ts(_MODULES, _DRIVER, "stacked")


def test_pb5_what_is_said_beside_and_under():
    beside = read(f"{_LIB}/components/chat/Proofs.svelte")
    said = [line.strip() for line in beside.splitlines() if "Found in the file" in line]
    assert len(said) == 1 and said[0].startswith("{#if proof.state === 'whole'}") and said[0].endswith("{/if}"), said
    assert "{#each proof.differs as differs}" in beside and "beside = proofs.map((one) => one.index);" in beside
    # `beside` told to the message hands the entries back: read by their words, they are not laid out again without end.
    assert "$: key = JSON.stringify(entries ?? null);" in beside and "$: rows = quotationRows(JSON.parse(key));" in beside
    # At 1440 pixels the page leaves less than the widest column: it takes what there is, down to the narrowest.
    assert "return left >= NARROWEST;" in beside and "column.style.width = `${wide}px`;" in beside
    # Once it goes, the answer is as tall as its words again.
    leaves = beside[beside.index("return () => {\n\t\t\tturn += 1;"):]
    assert "body.style.minHeight = '';" in leaves[:leaves.index("\t\t};")]
    message = read(f"{_LIB}/components/chat/ChatMessage.svelte")
    proven = re.search(r"\$: proven = ([^;]+);", message).group(1)
    assert "!isStreaming" in proven and "displayContent === message.content" in proven, proven
    assert "$: if (!proven) beside = [];" in message
    assert "<Proofs entries={message.quotations} answer={message.content} host={words} bind:beside />" in message
    rows = [{"state": state, "name": "a.md", "said": text, "first": 1, "last": 1, "page": "", "moved": False}
            for state, text in (("whole", "One stands."), ("absent", "Two is not there."), ("whole", "Three stands."))]

    def under(aside):
        html = ssr().render(f"{_LIB}/components/chat/Quotations.svelte", {"entries": rows, "beside": aside}).html
        return " ".join(re.sub(r"<[^>]+>", " ", re.sub(r"<!--.*?-->", "", html)).split())

    assert "2 source sentences found, 1 to check" in under([])
    left = under([0])
    assert "One stands." not in left and "Two is not there." in left and "Three stands." in left
    assert left.startswith("1 source sentence found, 1 to check"), left
    assert under([0, 1, 2]) == "", "nothing is said twice"
