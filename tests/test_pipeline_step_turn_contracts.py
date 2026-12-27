#!/usr/bin/env python3
"""Contracts for what a pipeline's later step says of its prompt when the onion lays the window.

A later step's prompt holds the user's question and the whole answer of the
step before. Laid as words the user typed, a long answer went over the cap of
a turn's words and the step was refused. The step now carries a turn that
names its parts.

  * SU1 -- ``step_turn`` moves the user's own parts to where their words lie,
    names the earlier step's answer a document, and vouches for nothing more:
    None for another message, a legacy turn or a run that carries no turn.
  * SU2 -- with the onion itself, an answer several times over the cap of a
    turn's words reaches the next step, inside the untrusted-data envelope;
    the user's question stays outside it.
  * SU3 -- with the onion off, or a step that takes nothing from the one
    before, the step's call gets the turn's own run, and the prompt is the
    same text as ever.
  * SU4 -- a web search of the step looks for the user's words alone, and the
    gate holds as typed the words the user typed, never the earlier answer's.

Local-only (the public distribution ships no tests).
"""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _onion_tool_world as tw  # noqa: E402
from test_executor_onion_pipelines_contracts import _runner  # noqa: E402

BUDGET_S = {
    "test_su1_a_steps_turn_names_its_parts_and_vouches_for_nothing_more": 2.0,
    "test_su2_a_long_answer_reaches_the_next_step_as_a_document": 8.0,
    "test_su3_with_the_onion_off_nothing_changes": 6.0,
    "test_su4_a_steps_search_and_gate_read_the_users_words": 2.0,
}
_ASKED = "Which bed suits the shallots?"
_LONG = " ".join(f"Bed {n} drains well and holds its row of shallots." for n in range(700))
_PARTS = [("Before:\n", None), (_LONG, "step"), ("\nAsked: ", None), (_ASKED, "user"), ("\nGo on.", None)]


def test_su1_a_steps_turn_names_its_parts_and_vouches_for_nothing_more():
    from opti_oignon.executor import UserTurn, step_turn, user_turn

    turn = step_turn(user_turn(_ASKED, _ASKED), _PARTS)
    assert turn.content == "".join(text for text, _who in _PARTS) and turn.origin == "typed"
    assert [(turn.content[start:end], label) for start, end, label in turn.segments] == [
        (_LONG, "document"), (_ASKED, "typed")], turn.segments
    # A message with a paste in it keeps its own bounds, moved.
    pasted = user_turn("See this: a, b", "See this: a, b", (), [[10, 14]])
    moved = step_turn(pasted, [("Asked: ", None), (pasted.content, "user"), ("\n", None), ("An answer.", "step")])
    assert [(moved.content[start:end], label) for start, end, label in moved.segments] == [
        *((pasted.content[start:end], label) for start, end, label in pasted.segments), ("An answer.", "document")]
    assert step_turn(UserTurn("Other words.", "typed"), _PARTS) is None
    assert step_turn(UserTurn(_ASKED, "legacy"), _PARTS) is None
    assert step_turn(None, _PARTS) is None


def test_su2_a_long_answer_reaches_the_next_step_as_a_document():
    world, close = tw.open_tools(script=[tw.say(_LONG), tw.say("The fourth bed.")], real=True, gov={})
    try:
        run, yields, _trace = _runner(world, [("direct", "Weigh"), ("direct", "Answer")], question=_ASKED)
    finally:
        close()
    said = "".join(chunk for chunk in yields if isinstance(chunk, str))
    assert "refused" not in said and "The fourth bed." in said, said[-300:]
    assert not run.results.get("step_error"), run.results
    sent = world.requests[-1][-1]["messages"][-1]["content"]
    assert "Bed 1 drains well" in sent and _ASKED in sent, sent[:300]
    from opti_oignon.agent.untrusted_context import wrap

    opening = next(row for row in wrap("x", source="file").splitlines() if row.startswith("<untrusted"))
    assert opening in sent, sent[:300]
    envelope, after = sent[sent.index(opening):].split("</untrusted_data>", 1)
    assert "drains well" in envelope and "drains well" not in after
    assert _ASKED not in envelope and _ASKED in after, "the user's question is laid as data"


def test_su3_with_the_onion_off_nothing_changes():
    from opti_oignon import pipelines as P
    from opti_oignon.executor import user_turn

    run = SimpleNamespace(user_turn=user_turn(_ASKED, _ASKED))
    off = SimpleNamespace(journal_lays=lambda conversation: False)
    on = SimpleNamespace(journal_lays=lambda conversation: True)
    assert P.PipelineRunner._run_of(run, _PARTS, off, "c") is run
    assert P.PipelineRunner._run_of(run, [(_ASKED, "user")], on, "c") is run
    own = P.PipelineRunner._run_of(run, _PARTS, on, "c")
    assert own is not run and own.user_turn.asked is run.user_turn, "the turn's own run must stay as it is"
    seen = []

    class Agent:
        def execute(self, message, **kwargs):
            seen.append(message)
            yield "One."

    pipeline = P.ExecutionPipeline(id="p", name="p", created_at="", updated_at="", steps=[
        P.ExecutionStep("direct", label="A"), P.ExecutionStep("direct", label="B"),
        P.ExecutionStep("direct", label="C", instructions="Say it."),
        P.ExecutionStep("direct", label="D", pass_previous_output=False)])
    list(P.PipelineRunner(agentic_executor=Agent()).execute(pipeline, _ASKED, SimpleNamespace(model="m"),
                                                            keep_model=True))
    assert seen == [
        _ASKED,
        "Based on the following previous analysis:\n\n---\nOne.\n---\n\nOriginal question: " + _ASKED
        + "\n\nNow continue with: B",
        "The user's request:\n\n" + _ASKED + "\n\nWhat the step before gave:\n\n---\nOne.\n---\n\n"
        "Your task now (C):\n\nSay it.",
        _ASKED,
    ], seen


def test_su4_a_steps_search_and_gate_read_the_users_words():
    from opti_oignon import provenance
    from opti_oignon.executor import _search_words, step_turn, user_turn

    turn = step_turn(user_turn(_ASKED, _ASKED), _PARTS)
    assert _search_words(turn.content, turn) == _ASKED
    gate = provenance.TurnProvenance.of_user_turn(turn)
    assert gate.endorse(_ASKED) is not None, "the user typed it"
    assert gate.endorse(_LONG) is None and gate.endorse("Bed 1 drains well") is None
