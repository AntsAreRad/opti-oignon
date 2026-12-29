"""A notification of the computer when a long job ends: off until asked for, and nothing private in it.

  * TE1 -- WHAT ENDED: a long job that was at work and is no more; not a reply, not one the reader stopped; said by its
    kind alone, never its title.
  * TE2 -- OFF until the reader turns it on and the browser allows it; shown only while the app is not in front.
  * TE3 -- KNOWN WHILE THE PAGE IS HIDDEN: the list is then read slowly, only when it was asked for and a long job is
    at work; a sign-out and a failed read tell nothing.
  * TE4 -- ITS PLACE IN THE PREFERENCES: gd4 of tests/test_garden_doors_contracts.py holds with it, one group more, in
    Chats.

Local-only. Needs Node >= 22.6.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_garden_doors_contracts as _gd  # noqa: E402
import test_sheet_style_contracts as _st  # noqa: E402
from _frontend import read, run_ts  # noqa: E402

BUDGET_S = {
    "test_te1_what_ended": 6.0,
    "test_te2_off_until_asked_for": 2.0,
    "test_te3_known_while_the_page_is_hidden": 2.0,
    "test_te4_its_place_in_the_preferences": 15.0,
}
_LIB = "frontend/src/lib"
_DRIVER = r"""
const W = await import(process.env.OO_WORDS);
const same = (a, b, what) => { if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(`${what}: ${JSON.stringify(a)} is not ${JSON.stringify(b)}`); };
const job = (kind, id, more = {}) => ({ kind, id, title: 'The zanzibar plan', done: 0, total: 0, href: '', stopping: false, ...more });
const KINDS = ['document', 'plan', 'files', 'index', 'agent', 'coding'];
const before = [job('reply', 'c1'), ...KINDS.map((kind) => job(kind, 'x')), job('files', 'y'), job('index', 'z', { stopping: true })];
same(W.ended(before, []).map((one) => one.kind + one.id), [...KINDS.map((kind) => kind + 'x'), 'filesy'], 'all ended');
same(W.ended(before, before), [], 'none ended');
same(W.ended([job('files', 'y')], [job('files', 'x')]).length, 1, 'another of its kind');
same(W.ended([], before), [], 'begun');
same(W.endOf('reply'), null, 'a reply');
same([W.long(job('reply', 'c')), W.long(job('agent', 'run'))], [false, true], 'long');
for (const kind of KINDS) if (!/ has ended\.$/.test(W.endOf(kind)) || W.endOf(kind).includes('zanzibar')) throw new Error(kind);
console.log('PASS ended');
"""


def _code(path):
    return re.sub(r"/\*.*?\*/|//[^\n]*", "", read(path), flags=re.S)


def test_te1_what_ended():
    run_ts({"OO_WORDS": f"{_LIB}/running/words.ts"}, _DRIVER, "ended")


def test_te2_off_until_asked_for():
    store = _code(f"{_LIB}/stores/tellEnded.ts")
    assert "localStorage.getItem(KEY) === 'on' && allowed()" in store
    assert store.count("requestPermission()") == 1 and "requestPermission()" in store.split("function setTellEnded", 1)[1].split(
        "export function tell(", 1)[0], "the browser is asked by the reader's own gesture alone"
    tell = store.split("export function tell(", 1)[1]
    assert "!get(tellEnded) || !allowed() || (!document.hidden && document.hasFocus())) return;" in tell
    assert re.findall(r"new Notification\(([^;]*)\);", store) == [
        "'Opti-Oignon', { body: said, tag: `oo-ended-${kind}` }"], "the kind of job, and nothing else"
    assert "title" not in store and "href" not in store
    choice = read(f"{_LIB}/components/settings/sections/AppearanceSection.svelte").split('id="appearance-ended"', 1)[1]
    assert "checked={$tellEnded}" in choice.split("</SettingsGroup>", 1)[0]


def test_te3_known_while_the_page_is_hidden():
    store = _code(f"{_LIB}/stores/running.ts")
    assert "const awaited = () => get(tellEnded) && get(running).some(long);" in store
    assert "const HIDDEN_MS = 30_000;" in store and "} else if (watching && awaited()) {" in store
    reading = store.split("export const refreshRunning", 1)[1].split("catch", 1)[0]
    assert reading.index("await getRunning()") < reading.index("ended(get(running), now)) tell(job.kind);") \
        < reading.index("running.set(now);"), "what a read found, against the read before"
    assert store.count("tell(") == 1, "neither a sign-out nor a failed read tells of an end"
    assert "if (watching) for (const job of ended(" in store
    assert "if (on) leave ??= running.subscribe(" in store.split("export function watchEnds()", 1)[1]
    assert "onMount(watchEnds);" in read(f"{_LIB}/components/layout/AppShell.svelte"), "a folded left column stops nothing"


def test_te4_its_place_in_the_preferences(monkeypatch):
    placed = _st._again(_gd, "test_gd4_the_catalog_holds_58_groups", {
        "changes = {": "changes = {'**navigation._PLACEMENT, **added}': "
                       "'**navigation._PLACEMENT, **added, \"appearance-ended\": (\"use\", \"chats\")}',",
        r'"== 58, f\\\"the catalog holds its 58 groups"': r'"== 59, f\\\"the catalog holds its 59 groups"',
        r"'counts[\"use\"] == 15'": r"'counts[\"use\"] == 16'",
        '"== 58 and len(live) == 57"': '"== 59 and len(live) == 58"',
    })
    placed(monkeypatch)
