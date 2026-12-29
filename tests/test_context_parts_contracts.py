"""What shares a context window is told apart, and a built-in pipeline is changed as one's own.

  * CP1 -- THE PALETTES HOLD THE FOUR PARTS, the approved ones, and still no colour stands elsewhere. Succeeds GD1
    (deselected by name in ``pyproject.toml``), run over the roles with the parts.
  * CP2 -- EVERY COLOUR COMES FROM A ROLE, the parts' four included. Succeeds DS30, run the same way.
  * CP3 -- THE FOUR ARE FAR APART, and one thing has one colour in the chat's panel and in the settings, with its name
    and its figure beside it, and a gap between two parts.
  * CP4 -- A BUILT-IN PIPELINE OPENS AS ONE OF THE READER'S OWN: nothing is made before they save, and it is said.

Local-only.
"""
from __future__ import annotations

import itertools
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_design_tokens_contracts as _ds  # noqa: E402
import test_garden_doors_contracts as _gd  # noqa: E402
import test_sheet_style_contracts as _st  # noqa: E402
from _frontend import read  # noqa: E402

BUDGET_S = {
    "test_cp1_the_palettes_hold_the_four_parts": 25.0,
    "test_cp2_every_colour_comes_from_a_role_the_parts_included": 2.0,
    "test_cp3_the_four_are_far_apart_and_one_thing_has_one_colour": 1.0,
    "test_cp4_a_built_in_pipeline_opens_as_the_readers_own": 1.0,
}

_DAY = ("#4A7F35", "#D99A2B", "#3F6FB5", "#8A2F55")
_NIGHT = ("#2F8A5F", "#C5922C", "#5B8BD6", "#C9628C")
_CONTRAST = ("#46A377", "#D3A03C", "#6F9CE3", "#D47A9F")
_PARTS = {"day": _DAY, "sheet-day": _DAY, "night": _NIGHT, "sheet-night": _NIGHT, "high-contrast": _CONTRAST}
_ROLES = tuple(f"part-{index}" for index in range(1, 5))


@pytest.fixture
def with_the_parts(monkeypatch):
    monkeypatch.setattr(_ds, "_ROLES_WITH_THE_LOADER", (*_ds._ROLES_WITH_THE_LOADER, *_ROLES))


def test_cp1_the_palettes_hold_the_four_parts(with_the_parts, monkeypatch):
    # Two more files hold colours: the other night (NN1), and the starts of a theme of the reader's own (OT1).
    apart, reads = ("frontend/src/styles/night-nord.css", "frontend/src/lib/theme/own.ts"), _ds._sources
    monkeypatch.setattr(_ds, "_sources", lambda *a, **k: {path: text for path, text in reads(*a, **k).items() if path not in apart})
    _gd.test_gd1_one_file_for_the_accents()
    held = {}
    for pid, path in _st._FIVE.items():
        declared = dict(_ds._palette_declarations(path)[1])
        held[pid] = tuple(declared[f"{_ds._ROLE_PREFIX}{role}"].upper() for role in _ROLES)
    assert held == _PARTS


def test_cp2_every_colour_comes_from_a_role_the_parts_included(with_the_parts):
    _ds.test_ds30_every_colour_comes_from_a_role_the_loaders_two_included()
    tokens = _ds._derivation()
    assert [tokens[f"--oo-part-{index}"].replace(" ", "") for index in range(1, 5)] == [
        f"var({_ds._ROLE_PREFIX}{role})" for role in _ROLES]


def _oklab(text):
    light = [int(text[at:at + 2], 16) / 255 for at in (1, 3, 5)]
    r, g, b = (one / 12.92 if one <= 0.04045 else ((one + 0.055) / 1.055) ** 2.4 for one in light)
    long, middle, short = (one ** (1 / 3) for one in (
        0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
        0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
        0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b))
    return (0.2104542553 * long + 0.7936177850 * middle - 0.0040720468 * short,
            1.9779984951 * long - 2.4285922050 * middle + 0.4505937099 * short,
            0.0259040371 * long + 0.7827717662 * middle - 0.8086757660 * short)


def _apart(one, other):
    return 100 * sum((a - b) ** 2 for a, b in zip(_oklab(one), _oklab(other), strict=True)) ** 0.5


def test_cp3_the_four_are_far_apart_and_one_thing_has_one_colour():
    assert _apart("#000000", "#FFFFFF") == pytest.approx(100, abs=0.1)
    near = {pid: round(min(_apart(a, b) for a, b in itertools.combinations(four, 2)), 1) for pid, four in _PARTS.items()}
    assert all(one >= 15 for one in near.values()), near

    panel = read("frontend/src/lib/components/chat/ContextPanel.svelte")
    settings = read("frontend/src/lib/components/settings/ContextOptimizerPanel.svelte")
    shares = panel[panel.index("<!-- Budget allocation -->"):]
    assert re.findall(r"h-full bg-\[var\(--oo-([\w-]+)\)\]", shares) == ["part-1", "part-2", "part-free"]
    named = re.findall(r"rounded-sm bg-\[var\(--oo-([\w-]+)\)\]\" />\s*<span[^>]*>(\w+)</span>", shares)
    assert named == [("part-1", "System"), ("part-2", "History"), ("part-free", "Response")]
    zones = dict(re.findall(r"(\w+): \{ label: '[^']+', color: 'var\(--oo-([\w-]+)\)' \}", settings))
    assert zones == {"system": "part-1", "project": "part-4", "history": "part-2", "user": "part-3", "reserve": "part-free"}
    assert "overflow-hidden flex gap-0.5" in shares
    assert len(re.findall(r'class="flex gap-0\.5 h-\d rounded', settings)) == 3


def test_cp4_a_built_in_pipeline_opens_as_the_readers_own():
    panel = read("frontend/src/lib/components/panels/ExecPipelinePanel.svelte")
    write = panel[panel.index("function write("):panel.index("async function save(")]
    own = write[write.index("if (from?.is_builtin) {"):write.index("return;")]
    assert "id: null" in own and "kept: from.name" in own and "steps: from.steps.map((step) => ({ ...step }))" in own
    assert "ExecPipeline(" not in write, "nothing is made before it is saved"
    assert "{ id: 'edit', label: 'Edit' },\n\t\t{ id: 'copy', label: 'Copy' }," in panel
    assert "...(one.is_builtin ? [] : [{ id: 'delete', label: 'Delete', danger: true }])" in panel
    assert "{form.kept} stays as it is. What you change here is saved as your own." in panel
