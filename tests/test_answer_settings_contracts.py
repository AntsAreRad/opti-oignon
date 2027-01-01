"""Contracts of two things a person could not reach.

  * AS1 -- each switch the server reads for an answer is on a page of Preferences, under Chats, and no longer in the group
    that has no page;
  * AS2 -- that group is one more of the catalog, and every other keeps its place;
  * AS3 -- a program of the sandbox that computes with many cores starts: the count of its threads does not follow the
    machine's, which its memory cap would not hold.

AS2 takes the place of WK9 (tests/test_workshop_six_contracts.py), which counted one group less.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_more_languages_contracts as _ml  # noqa: E402
import test_sheet_style_contracts as _st  # noqa: E402
import test_workshop_six_contracts as _six  # noqa: E402

BUDGET_S = {
    "test_as1_the_switches_of_an_answer_have_a_page": 2.0,
    "test_as2_the_group_has_its_place": 20.0,
    "test_as3_the_sandbox_bounds_the_threads_of_a_computation": 4.0,
}

ROOT = Path(__file__).resolve().parents[1]
_LIVE = ("code_execution", "code_auto_verify", "worked_answers", "citations_ask_again")


def _group(text, name):
    """The markup of one group, its opening tag to its end."""
    found = re.findall(r"<SettingsGroup\s+id=\"" + name + r"\".*?</SettingsGroup>", text, re.DOTALL)
    assert len(found) == 1, (name, len(found))
    return found[0]


def test_as1_the_switches_of_an_answer_have_a_page():
    catalog = (ROOT / "frontend/src/lib/settings/catalog.ts").read_text(encoding="utf-8")
    (row,) = re.findall(r"\{[^{}]*id: 'conversation-answers'[^{}]*\}", catalog)
    assert "sectionId: 'conversation'" in row and "space: 'use', section: 'chats'" in row and "retired" not in row
    screen = (ROOT / "frontend/src/lib/components/settings/sections/ConversationDefaults.svelte").read_text(encoding="utf-8")
    shown, kept = _group(screen, "conversation-answers"), _group(screen, "conversation-defaults")
    assert "{#if shows('conversation-answers')}" in screen
    for key in _LIVE:
        assert shown.count(f"saveSetting('{key}',") == 1, f"{key} is changed on a page"
        assert f"saveSetting('{key}'," not in kept, f"{key} is not in the group that has none"
    assert "onReset={resetAnswers}" in shown and "onReset={resetDefaults}" in kept
    back = screen.split("async function resetAnswers()", 1)[1].split("async function resetDefaults()", 1)[0]
    for key, value in zip(_LIVE, ("false", "false", "true", "true")):
        assert f"updateSetting('{key}', {value})" in back, f"{key} goes back to what it was shipped with"
    assert "updateSetting('temperature'" not in back


def test_as2_the_group_has_its_place(monkeypatch):
    _st._again(_six, "test_wk9_every_group_has_its_new_page", {
        r'(\\"use\\", \\"appearance\\")}' + "'": r'(\\"use\\", \\"appearance\\"), \\"conversation-answers\\": (\\"use\\", \\"chats\\")}' + "'",
        r'== 60, f\\\"the catalog holds its 60 groups': r'== 61, f\\\"the catalog holds its 61 groups',
        "== 17'": "== 18'",
        "== 60 and len(live) == 59": "== 61 and len(live) == 60",
    })(monkeypatch)


def test_as3_the_sandbox_bounds_the_threads_of_a_computation(tmp_path):
    sm, _ce, restore = _ml._window(tmp_path, _ml._ON)
    try:
        made = sm._build_bwrap_command("true", str(tmp_path), sm.SandboxConfig())
        given = {made[i + 1]: made[i + 2] for i, word in enumerate(made) if word == "--setenv"}
    finally:
        restore()
    assert 1 <= int(given["OPENBLAS_NUM_THREADS"]) <= 8, given
