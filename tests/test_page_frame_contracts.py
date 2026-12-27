"""Contracts of what frames a page: its title, its entry in the sidebar, its width.

  * PF1 -- every page names the browser's tab: one that does not keeps the title of the page before it;
  * PF2 -- the sidebar brings the current page's entry into view, at first and on each page;
  * PF3 -- what a settings page adds above its groups keeps the column of the groups;
  * PF4 -- no text is written in the accent's fill, too pale to read on a page: a word takes the accent's ink.
"""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_navigation_contracts as _nav  # noqa: E402
import test_shell_contracts as _sh  # noqa: E402
from _frontend import files, read, run_ts, ssr  # noqa: E402

BUDGET_S = {
    "test_pf1_every_page_names_the_tab": 2.0,
    "test_pf2_the_current_entry_is_in_view": 2.0,
    "test_pf3_one_column[NetworkReachability-.oo-reach]": 2.0,
    "test_pf3_one_column[SecurityGrade-.oo-sec-grade]": 2.0,
    "test_pf4_no_word_in_the_accents_fill": 2.0,
}

_LIB = "frontend/src/lib"
_HUB = f"{_LIB}/components/settings"


def test_pf1_every_page_names_the_tab():
    pages = {path: url for path, url in _nav._page_components().items() if "/dev/" not in path}
    assert len(pages) >= 12, pages
    # A page's own components, and those of the layout beside it (the notes' list and note share one panel).
    drawn = {path: _nav._reachable(path) + _nav._reachable(re.sub(r"(/\[\w+\])?/\+page\.svelte$", "/+layout.svelte", path))
             for path in pages}
    untitled = [url for path, url in pages.items()
                if not any(re.search(r"<svelte:head>\s*<title>[^<]+</title>", _nav._markup(one)) for one in drawn[path])]
    assert untitled == [], "these keep the title of the page before"
    titles = []
    for space, section in (("use", None), ("workshop", "models"), ("workshop", "security")):
        path = f"{_HUB}/__contract_title_{section}.svelte"
        ssr().plant(path, "<script>\n\timport SettingsHub from './SettingsHub.svelte';\n</script>\n"
                          f'<SettingsHub space="{space}" section={{{"null" if section is None else repr(section)}}} />\n')
        titles += re.findall(r"<title>(.*?)</title>", ssr().render(path, {}).head)
    assert titles == ["Preferences", "Models and inference", "Security"], titles
    chat = _nav._markup("frontend/src/routes/(app)/(use)/chat/[id]/+page.svelte")
    assert "<title>{$activeConversation?.title || 'Chat'}</title>" in chat, "a chat is named by its own title"


def test_pf2_the_current_entry_is_in_view(tmp_path):
    path = f"{_LIB}/components/layout/Sidebar.svelte"
    rows = re.search(r"\{#each entries as d .*?\{/each\}", _nav._markup(path), re.S).group(0)
    assert "use:inView={state === 'active'}" in rows, "every destination of the space"
    module = tmp_path / "current.ts"
    body = re.search(r"\tfunction inView\(.*?\n\t\}\n", _nav._code(path), re.S).group(0)
    module.write_text("export const steps: string[] = [];\nconst tick = async () => { steps.push('drawn'); };\n"
                      f"export {body.strip()}\n", encoding="utf-8")
    run_ts({"OO_CURRENT": str(module)}, """
        const { inView, steps } = await import(process.env.OO_CURRENT);
        const settle = () => new Promise((done) => setTimeout(done, 0));
        const row = { scrollIntoView: (how) => steps.push(how.block) };
        const held = inView(row, false); await settle();
        held.update(true); await settle();
        inView(row, true); await settle();
        const wanted = ['drawn', 'drawn', 'nearest', 'drawn', 'nearest'];
        if (JSON.stringify(steps) !== JSON.stringify(wanted)) { console.log(JSON.stringify(steps)); process.exit(1); }
        console.log('PASS PF2');
    """, "PF2")


@pytest.mark.parametrize("name, block", (("NetworkReachability", ".oo-reach"), ("SecurityGrade", ".oo-sec-grade")))
def test_pf3_one_column(name, block):
    column = dict(_sh._rules(_sh._style(f"{_HUB}/SettingsHub.svelte")))
    held = next(found for selector, found in column.items() if ".oo-hub-section" in selector and "max-width" in found)
    rule = next(found for selector, found in _sh._rules(_sh._style(f"{_HUB}/{name}.svelte")) if selector.strip() == block)
    assert rule.get("max-width") == held["max-width"], (rule, held)
    assert rule.get("margin", "").startswith("0 auto"), rule


_PALE = re.compile(r"(?<![-\w])color:[^;\"]*?--oo-acc-(?:600|fill)\b")


def test_pf4_no_word_in_the_accents_fill():
    seen = [_PALE.search(line) is not None for line in (
        "color: var(--oo-acc-600);", "color: {on ? 'var(--oo-acc-fill)' : 'x'};", "background-color: var(--oo-acc-600);",
        "color: var(--oo-acc-ink); border: 1px solid var(--oo-acc-600);")]
    assert seen == [True, True, False, False], seen
    pale = [path for path in files((".svelte", ".css"), within="frontend/src") if _PALE.search(read(path))]
    assert pale == [], "these words are drawn in a colour made for a button's ground"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
