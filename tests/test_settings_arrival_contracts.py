"""Contracts of the arrival on a settings page.

  * SA1 -- the first page the app opens has an origin with no address: it is an arrival like another, and throws
    nothing, for an error there keeps the router from starting and every link then loads the whole app again;
  * SA2 -- the words follow the address, but for the address the search wrote itself.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_navigation_contracts as _nav  # noqa: E402
from _frontend import files, read, run_ts  # noqa: E402

BUDGET_S = {
    "test_sa1_the_first_page_comes_from_nowhere": 2.0,
    "test_sa2_the_words_follow_the_address": 2.0,
}

_HUB = "frontend/src/lib/components/settings/SettingsHub.svelte"
# The hub's own callback, run over stand-ins for what it changes.
_DRIVER = r"""
const at = (path) => ({ url: path === null ? null : new URL(path, 'http://here') });
const cases = {
  first: [[at(null), at('/workshop/models?q=tor'), '', null], [null, at('/workshop/models'), 'old', null]],
  words: [[at('/a'), at('/b'), 'old', null], [at('/a'), at('/a?q=new'), 'old', null], [at('/a'), at('/a?q=old'), 'old ', '/a?q=old'],
    [at('/a'), at('/a?q=old'), 'old', '/a?q=other']]
};
const run = new Function('from', 'to', 'words', 'wrote', `let leaving = true, fresh = false, opened = null;
  const edited = { set: () => (fresh = true) }, arrive = (url) => (opened = url && url.pathname);
  (${process.env.OO_CALLBACK})({ from, to }); return [words, fresh, opened, wrote, leaving];`);
console.log('RESULT ' + JSON.stringify(cases[process.argv[2]].map((one) => run(...one))));
console.log('PASS ' + process.argv[2]);
"""


def _node(clause):
    callback = _nav._call_argument(_nav._code(_HUB), "afterNavigate")
    out = run_ts({"OO_WORDS": "frontend/src/lib/notes/words.ts"}, _DRIVER, clause, env={"OO_CALLBACK": callback})
    return json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[len("RESULT "):])


def test_sa1_the_first_page_comes_from_nowhere():
    assert _node("first") == [["tor", True, "/workshop/models", None, False], ["", True, "/workshop/models", None, False]]
    loose = [path for path in files((".svelte", ".ts"), within="frontend/src") if "from.url." in read(path)]
    assert loose == [], f"an origin's address read as if it were always there: {loose}"


def test_sa2_the_words_follow_the_address():
    assert _node("words") == [["", True, "/b", None, False], ["new", False, "/a", None, False], ["old ", False, None, None, False],
                              ["old", False, "/a", None, False]]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
