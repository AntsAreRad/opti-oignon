"""Contracts of what a reader asked of the application on 2026-12-28.

  * CN1 -- a tile of Home that holds one thing is, whole, the way to it; one that holds several has a way each;
  * CN2 -- a chat is renamed from the sidebar, its own header, its menu and the chats index, through one dialog;
  * CN3 -- the mark beside the name is the cut onion, a picture of the application's own that asks for nothing.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _isolation import REPO  # noqa: E402

BUDGET_S = {
    "test_cn1_a_tile_is_the_way_to_what_it_holds": 1.0,
    "test_cn2_a_chat_is_renamed_from_everywhere_it_is_named": 1.0,
    "test_cn3_the_mark_is_a_cut_onion_of_its_own": 1.0,
}

_SRC = REPO / "frontend" / "src"


def _read(*parts):
    return _SRC.joinpath(*parts).read_text(encoding="utf-8")


def test_cn1_a_tile_is_the_way_to_what_it_holds():
    tiles = _read("lib", "components", "home", "ResumeTiles.svelte")
    assert "data-whole={tiles" not in tiles and "data-whole={tile.links.length === 1 ? 'true' : undefined}" in tiles
    rule = re.search(r"\.oo-resume-tile\[data-whole\] a::after \{([^}]*)\}", tiles)
    assert rule and "position: absolute" in rule[1] and "inset: 0" in rule[1] and "content: ''" in rule[1]
    held = re.search(r"\.oo-resume-tile\[data-whole\] \{([^}]*)\}", tiles)
    assert held and "position: relative" in held[1], "the way would cover more than its own tile"


def test_cn2_a_chat_is_renamed_from_everywhere_it_is_named():
    for place in (("lib", "components", "layout", "Sidebar.svelte"), ("lib", "components", "chat", "ChatHeader.svelte"),
                  ("lib", "components", "chat", "ChatMoreMenu.svelte"), ("routes", "(app)", "(use)", "chat", "+page.svelte")):
        assert "openRenameDialog(" in _read(*place), place
    assert "<RenameChatDialog />" in _read("routes", "(app)", "+layout.svelte")
    dialogs = [path for path in _SRC.rglob("*.svelte") if "Rename this chat\" confirmLabel" in path.read_text(encoding="utf-8")]
    assert [path.name for path in dialogs] == ["RenameChatDialog.svelte"], "one dialog, not one a page"
    index = _read("routes", "(app)", "(use)", "chat", "+page.svelte")
    assert "onDestroy(lastRenamed.subscribe(follow))" in index and "$lastRenamed" not in index, "a reactive line draws nothing again"
    dialog = _read("lib", "components", "chat", "RenameChatDialog.svelte")
    assert "await renameConv(chat.id, wanted)" in dialog and "'A chat needs a title.'" in dialog
    menu = _read("lib", "components", "chat", "ChatMoreMenu.svelte")
    named = menu[menu.index("action === 'rename'"):menu.index("action === 'export'")]
    assert named.index("await leave();") < named.index("openRenameDialog("), "a phone's sheet is shut before the dialog opens"
    assert "$activeConversation?.title ?? (await titleElsewhere(id))" in named, "an older chat is renamed from an empty field"


def test_cn3_the_mark_is_a_cut_onion_of_its_own():
    drawn = (REPO / "frontend" / "static" / "onion.svg").read_text(encoding="utf-8")
    assert drawn.startswith("<svg ") and "rotate(14 " in drawn and drawn.count("<path") >= 10
    assert not re.search(r"<script|href|url\(|<image|<foreignObject|\son\w+=", drawn), "a picture that asks for something"
    for name in ("Sidebar.svelte", "PhoneHeader.svelte"):
        assert "<OnionMark height=" in _read("lib", "components", "layout", name)
    assert 'src="/onion.svg" alt=""' in _read("lib", "components", "layout", "OnionMark.svelte")
