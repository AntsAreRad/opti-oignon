"""What the enabled plugins make of an answer, and the commands a message can give them.

A plugin that rewrites an answer (a summary above it, its code laid out, its tone) never replaces the model's words:
its text is kept beside them, with the names of the plugins it comes from, and the page shows it with the way back.
What the model reads again of the conversation is what the model wrote.

A command is a message that starts with a word a plugin declares in its manifest (``commands``). It goes to that
plugin alone, no model reads it, and neither it nor its reply enters the conversation.
"""

import logging
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

# The key an answer's metadata and its last frame keep the plugins' text under.
KEY = "plugin_text"

# The longest text kept beside an answer, and the longest reply of a command.
TEXT_LIMIT = 400_000
_NAMES_LIMIT = 32
_NAME = re.compile(r"[a-z][a-z0-9_-]{1,63}")

_COMMAND = re.compile(r"/[a-z][a-z0-9-]{0,30}")
_USAGE_LIMIT = 80
_ABOUT_LIMIT = 120
_COMMANDS_LIMIT = 20
# Words the chat keeps for itself.
_TAKEN = frozenset({"/code"})


def text_of(report: Any, answer: str) -> dict | None:
    """The answer as the plugins left it and who changed it, from a ``post_inference`` report; None when none did."""
    from .plugin_hooks import REDACTED_PLACEHOLDER

    by, shown = [], answer
    for result in report.results:
        text = (result.modified_data or {}).get("response") if result.success else None
        # A plugin not allowed to read the answer has nothing to say of it: its words would stand for all of it.
        if isinstance(text, str) and text != shown and REDACTED_PLACEHOLDER not in text:
            by.append(result.plugin_name)
            shown = text
    return clean({"text": shown, "by": by}) if shown != answer else None


def clean(value: Any) -> dict | None:
    """A kept text read back in its closed shape: words, and the plugins' names; None when it is not one."""
    if not isinstance(value, dict):
        return None
    text, by = value.get("text"), value.get("by")
    if not isinstance(text, str) or not text.strip() or len(text) > TEXT_LIMIT or not isinstance(by, list):
        return None
    names = [name for name in by if isinstance(name, str) and _NAME.fullmatch(name)][:_NAMES_LIMIT]
    return {"text": text, "by": names} if names else None


def declared(plugin_dir: str | Path) -> list[dict]:
    """The commands the manifest in ``plugin_dir`` declares: ``command``, ``usage`` and ``about``. A line outside that
    shape, or a word the chat keeps for itself, is left out; none when the manifest cannot be read."""
    try:
        import yaml

        manifest = yaml.safe_load((Path(plugin_dir) / "manifest.yaml").read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - a manifest that cannot be read declares nothing
        logger.debug("no command read from %s: %s", plugin_dir, exc)
        return []
    lines = manifest.get("commands") if isinstance(manifest, dict) else None
    kept = []
    for line in lines if isinstance(lines, list) else []:
        usage, about = (line.get("usage"), line.get("about", "")) if isinstance(line, dict) else (None, "")
        if not isinstance(usage, str) or not isinstance(about, str):
            continue
        usage = " ".join(usage.split())
        word = usage.split(" ")[0]
        if _COMMAND.fullmatch(word) and word not in _TAKEN and len(usage) <= _USAGE_LIMIT:
            kept.append({"command": word, "usage": usage, "about": " ".join(about.split())[:_ABOUT_LIMIT]})
    return kept[:_COMMANDS_LIMIT]


def commands(records: Iterable[Any]) -> list[dict]:
    """Every command of the enabled plugins among ``records``, with its plugin. A word two of them declare is the
    first's, by name."""
    owner: dict[str, str] = {}
    out = []
    for record in sorted(records, key=lambda one: one.manifest.name):
        if record.state != "enabled" or "tool_call" not in record.manifest.hooks:
            continue
        name = record.manifest.name
        for line in declared(record.plugin_dir):
            if owner.setdefault(line["command"], name) == name:
                out.append({**line, "plugin": name})
    return out


def run_command(text: str, records: Iterable[Any], conversation_id: str | None = None) -> dict:
    """Give ``text`` to the plugin whose command it starts with, and return ``{plugin, text}``.

    ``LookupError`` when no enabled plugin has that command, ``ValueError`` when the plugin knows the word and not
    what follows it (the message says the usages), ``RuntimeError`` when it failed.
    """
    from . import plugin_hooks

    text = text.strip()
    word = text.split(None, 1)[0] if text else ""
    lines = [line for line in commands(records) if line["command"] == word]
    if not lines:
        raise LookupError(f"No enabled plugin has the command {word[:32] or '(none)'}")
    name = lines[0]["plugin"]
    report = plugin_hooks.hook_manager.execute(
        "tool_call", conversation_id=conversation_id, data={"tool_name": "", "user_input": text}, only=name)
    if not report.results:
        raise RuntimeError(f"{name} is enabled but not running: turn it off and on again")
    result = report.results[0]
    if not result.success:
        raise RuntimeError(f"{name} failed: {result.error}")
    reply = (result.modified_data or {}).get("response")
    if not isinstance(reply, str) or not reply.strip():
        raise ValueError(f"{name} does not know this one. Try: " + ", ".join(line["usage"] for line in lines))
    return {"plugin": name, "text": reply[:TEXT_LIMIT]}
