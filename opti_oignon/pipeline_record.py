"""One exchange for a pipeline's run: the rows its steps would have saved, and the record its answer keeps of them.

A pipeline asks the model several times to answer one message. Each step's call would save its own exchange, and the
conversation would read as if the user had typed the steps' prompts. The run hands every call a ``HeldRows`` in the
store's place (``run.rows``); once the run is over its one exchange is saved: the user's message as it was sent, and
the answer of the last step that gave one.

The answer rests on every step before it, so it carries their flags, their kinds of source and their lineage. The
steps' own texts are kept beside it (``KEY``), encrypted with the rest of the conversation's words
(``conversation._sealed_metadata``), so a step can be read again.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

# The key an answer's metadata, the run's results and its last frame keep the record under.
KEY = "pipeline_run"

STATES = ("done", "failed", "skipped", "cancelled", "not_run")
STEPS_LIMIT = 50
NAME_LIMIT = 200
REASON_LIMIT = 300
TEXT_LIMIT = 200_000


class HeldRows:
    """The conversation's store as a step's call sees it: the rows are kept here, none is written."""

    def __init__(self) -> None:
        self.pairs: dict[int, dict] = {}
        self.step = 0
        self.offer = None
        self.kept: dict[str, Any] = {}

    def begin(self, step: int) -> None:
        """The rows that come next are those of ``step``."""
        self.step = step
        self.pairs.pop(step, None)

    def add_message(self, conv_id, role, content, model=None, metadata=None, *, origin="legacy", segments=(),
                    context=None, lineage=None) -> None:
        if role == "assistant":
            self.pairs[self.step] = {"model": model, "metadata": metadata, "origin": origin, "context": context,
                                     "lineage": lineage}

    def update_conversation_metadata(self, conv_id, **fields) -> None:
        self.kept.update(fields)

    def once_saved(self, offer) -> None:
        """What to call once the run's one exchange is saved: it offers the conversation to the memory."""
        self.offer = offer

    def label(self, upto: int) -> tuple[str, list, list]:
        """Who stands behind an answer that rests on the steps up to ``upto``: its origin, context and lineage."""
        flags, context, lineage = set(), set(), set()
        for index, said in self.pairs.items():
            if index > upto:
                continue
            own = str(said["origin"] or "").split("+")[1:]
            flags.update(own)
            # An answer no one named the sources of is legacy, with the kinds its flags name.
            context.update(said["context"] if said["context"] is not None else ["legacy", *own])
            lineage.update(said["lineage"] or ())
        return "+".join(["assistant", *sorted(flags)]), sorted(context), sorted(lineage)


def save(run: Any, store: Any, conversation_id: str, message: str, trail: list[dict], record: dict) -> bool:
    """Save the run's one exchange; False when no step held a row, and nothing is written.

    ``trail`` is the steps as they ended; the answer is the output of the last one that is ``done`` and held a row:
    a later one without it is named in the log, and costs the run nothing of what it has."""
    held = run.rows
    answered = [step for step in trail if step["state"] == "done" and step["output"].strip()]
    unheld = [step["index"] + 1 for step in answered if step["index"] not in held.pairs]
    if unheld:
        logger.warning("a pipeline's steps %s ended without a row to keep", unheld)
    answered = [step for step in answered if step["index"] in held.pairs]
    if not answered:
        return False
    last = answered[-1]
    said = held.pairs[last["index"]]
    claim = getattr(run, "user_turn", None)
    origin, segments = claim.parts_for(message) if callable(getattr(claim, "parts_for", None)) else ("legacy", [])
    results = run.results if isinstance(getattr(run, "results", None), dict) else {}
    metadata = dict(said["metadata"] or {})
    pages = results.get("run_web_sources") or results.get("web_sources")
    if pages:
        metadata["web_sources"] = pages
    metadata[KEY] = record
    who, context, lineage = held.label(last["index"])
    asked = store.add_message(conversation_id, "user", message, origin=origin, segments=segments)
    answer = store.add_message(conversation_id, "assistant", last["output"], model=said["model"], metadata=metadata,
                               origin=who, context=context, lineage=lineage)
    rows = [getattr(row, "id", None) for row in (asked, answer)]
    if all(type(row) is int for row in rows):
        results["stored_rows"] = rows
    if held.kept:
        store.update_conversation_metadata(conversation_id, **held.kept)
    if callable(held.offer):
        held.offer()
    return True


def _line(value: Any, limit: int) -> str:
    return " ".join(value.split())[:limit] if isinstance(value, str) else ""


def clean(value: Any) -> dict | None:
    """A kept record read back in its closed shape: a step outside it is left out; None when none is left."""
    if not isinstance(value, dict) or not isinstance(value.get("steps"), list):
        return None
    steps = []
    for step in value["steps"][:STEPS_LIMIT]:
        if not isinstance(step, dict) or step.get("state") not in STATES or type(step.get("index")) is not int:
            continue
        spent, output = step.get("duration_ms"), step.get("output")
        steps.append({
            "index": step["index"],
            "label": _line(step.get("label"), NAME_LIMIT),
            "step_type": _line(step.get("step_type"), 40),
            "state": step["state"],
            "model": _line(step.get("model"), NAME_LIMIT) or None,
            "reason": _line(step.get("reason"), REASON_LIMIT) or None,
            "duration_ms": spent if type(spent) is int and spent >= 0 else None,
            "output": output[:TEXT_LIMIT] if isinstance(output, str) else "",
        })
    if not steps:
        return None
    return {"id": _line(value.get("id"), NAME_LIMIT), "name": _line(value.get("name"), NAME_LIMIT), "steps": steps}


def recent(store: Any, limit: int = 50) -> list[dict]:
    """The last runs the conversations keep, newest first: when, where, and how each step ended -- not its text."""
    runs = []
    for kept in store.answers_keeping(KEY, limit):
        record = clean(kept[KEY])
        if record is None:
            continue
        for step in record["steps"]:
            step["output"] = ""
        runs.append({"conversation_id": kept["conversation_id"], "message_id": kept["message_id"],
                     "title": kept["title"] or "", "at": kept["at"], **record})
    return runs
