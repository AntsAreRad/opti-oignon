"""A run that only searches the web ends on an answer, a call the engine could not read is written again, and a held call
can be allowed for the whole session in ``oo code``'s Python twin.

SA1  pages a run already had: it is told so twice, then its next reply is given no tool
SA2  an ending that says nothing of the pages is asked for once more, without a tool; a short answer, another kind of run and
     a last round are left alone
SA3  a call the engine could not read is asked for again, twice at most; any other failure still ends the run
SA4  the twin: "a" allows the session's calls and nothing written to the folder, and /ask takes it back
SA5  the application's page and the twin say each of the two in words
"""

from types import SimpleNamespace

import pytest

from opti_oignon.agent import loop as agent_loop
from opti_oignon.cli import code
from opti_oignon.provenance import TurnProvenance

# BUDGET_S: seconds each contract may take
BUDGET_S = {
    "test_sa1_the_same_pages_are_said_to_be": 8.0,
    "test_sa2_an_ending_without_the_answer_is_asked_again": 8.0,
    "test_sa3_an_unreadable_call_is_written_again": 8.0,
    "test_sa4_the_twin_allows_a_session": 5.0,
    "test_sa5_both_are_said_in_words": 20.0,
}

TASK = "recherche la d\u00e9finition larousse de alambiqu\u00e9 sur internet"
PAGE = ("[1] D\u00e9finition : alambiqu\u00e9 - Larousse sur internet\nQui recherche une subtilit\u00e9 excessive ; qui est trop raffin\u00e9, contourn\u00e9.\n"
        "URL: https://www.larousse.fr/dictionnaires/francais/{}\n\n[2] Synonymes : compliqu\u00e9, 1694\nURL: https://a.example/{}\n")
ANSWER = "Alambiqu\u00e9 : d'une subtilit\u00e9 excessive, trop raffin\u00e9, contourn\u00e9 (larousse.fr)."


@pytest.fixture(autouse=True)
def budget(request):
    import time

    start = time.monotonic()
    yield
    assert time.monotonic() - start < BUDGET_S[request.node.originalname], request.node.name


def _call(name="web_search", **arguments):
    return {"content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments or {"query": "alambiqu\u00e9"}}}]}


def _loop(replies, pages=None, **more):
    """The real loop: what the model was sent, whether it was given its tools, and the events."""
    left, seen, events = list(replies), [], []
    shown = iter(pages or [])

    def model(messages, tools=None):
        seen.append((messages[-1]["content"], tools is not None))
        said = left.pop(0)
        if isinstance(said, Exception):
            raise said
        return {"message": said if isinstance(said, dict) else {"content": said, "tool_calls": None}}

    tools = [{"type": "function", "function": {"name": "web_search", "parameters": {}}}]
    handlers = {"web_search": lambda arguments: next(shown, PAGE.format("x", "x")), "todo": lambda arguments: "noted"}
    result = agent_loop.run(TASK, model_client=model, mode="daily", include_memory=False, tools=tools, tool_handlers=handlers,
                            provenance=TurnProvenance(demand=lambda *a, **k: True),
                            on_event=lambda event: events.append((event.kind, event.data)), **{"max_rounds": 12, **more})
    return result, seen, events


def _query(at):
    return _call(query=f"alambiqu\u00e9 {at}")


def test_sa1_the_same_pages_are_said_to_be():
    result, seen, events = _loop([_query(1), _query(2), _query(3), _query(4), ANSWER])
    assert result.final_text == ANSWER and result.stop_reason == "done", result
    assert [said for said, _tools in seen[2:]] == [agent_loop.SEARCH_KNOWN, agent_loop.SEARCH_KNOWN, agent_loop.SEARCH_ENOUGH], seen
    assert [tools for _said, tools in seen] == [True] * 4 + [False], "it could go on searching"
    assert "asked_again" not in [kind for kind, _data in events]

    # New pages are what a search is for: nothing is said, however many.
    pages = [PAGE.format(at, at) for at in range(6)]
    _result, seen, _events = _loop([_query(at) for at in range(6)] + [ANSWER], pages)
    assert all(tools for _said, tools in seen) and not {agent_loop.SEARCH_KNOWN, agent_loop.SEARCH_ENOUGH} & {said for said, _tools in seen}

    # A page seen two searches ago is known too.
    _result, seen, _events = _loop([_query(1), _query(2), _query(3), ANSWER], [PAGE.format(at, at) for at in (1, 2, 1)])
    assert [said == agent_loop.SEARCH_KNOWN for said, _tools in seen] == [False, False, False, True], seen

    # Less than half known is new; a run that did something else than search is let be.
    found = agent_loop._Found(TASK)
    ran = lambda name, said: SimpleNamespace(executed=True, tool_name=name, observation=said)  # noqa: E731
    many = "".join(f"URL: https://b.example/{at}\n" for at in range(3))
    assert found.took([], [ran("web_search", PAGE.format("x", "x"))]) == ""
    assert found.took([], [ran("web_search", many + "URL: https://a.example/x\n")]) == ""
    assert found.took([], [ran("web_search", many)]) == agent_loop.SEARCH_KNOWN
    assert found.took([], [ran("ls", "a.py")]) == "" and found.took([], [ran("web_search", many)]) == ""


def test_sa2_an_ending_without_the_answer_is_asked_again():
    # Endings of a 0.8B model whose first search held the answer.
    for ending in ("", "Je vais vous rechercher la d\u00e9finition compl\u00e8te de alambiqu\u00e9 sur Larousse.fr.",
                   "Je cherche la d\u00e9finition Larousse de alambiqu\u00e9 sur internet, un instant.",
                   "Recherche concernant la d\u00e9finition compl\u00e8te en fran\u00e7ais du mot alambiqu\u00e9..."):
        result, seen, events = _loop([_query(1), ending, ANSWER])
        assert (result.final_text, result.stop_reason, len(seen)) == (ANSWER, "done", 3), (ending, result)
        assert seen[-1] == (agent_loop.SEARCH_ANSWER, False), "it was given its tools again"
        assert [data for kind, data in events if kind == "asked_again"] == [{"for": "answer"}], events

    # An answer is kept as it is, a short one too.
    for ending in (ANSWER, "1694", "Oui.", "En 1694, selon la page."):
        result, seen, events = _loop([_query(1), ending])
        assert (result.final_text, len(seen)) == (ending, 2), result
    # Nothing better comes: what it wrote stands, and it is asked once.
    promise = "Je vais maintenant chercher la d\u00e9finition compl\u00e8te pour vous."
    for second in ("", _query(2), RuntimeError("gone")):
        result, seen, _events = _loop([_query(1), promise, second, ANSWER])
        assert (result.final_text, result.stop_reason, len(seen)) == (promise, "done", 3), (second, result)
    # No round left; no search; something else than a search.
    assert len(_loop([_query(1), promise], max_rounds=2)[1]) == 2
    assert len(_loop([promise])[1]) == 1
    assert len(_loop([_query(1), _call("todo", todos=[]), promise])[1]) == 3


def test_sa3_an_unreadable_call_is_written_again():
    cut = RuntimeError("XML syntax error on line 33: unexpected EOF (status code: -1)")
    result, seen, events = _loop([cut, _query(1), ANSWER])
    assert (result.final_text, result.stop_reason) == (ANSWER, "done"), result
    assert seen[1][0] == agent_loop.UNREADABLE_CALL
    assert [kind for kind, _data in events if kind in ("error", "call_unreadable")] == ["call_unreadable"], events
    result, seen, _events = _loop([RuntimeError("error parsing tool call: raw='{'")] * 5)
    assert (result.stop_reason, len(seen)) == ("error", 3), "asked without end"
    assert _loop([RuntimeError("connection refused"), ANSWER])[0].stop_reason == "error"
    assert _loop([cut, ANSWER], max_rounds=1)[0].stop_reason == "error"


def test_sa4_the_twin_allows_a_session(tmp_path):
    said, answered, typed, asked = [], [], ["y", "a", "n"], []

    class Client:
        pending: list = []

        def delete(self, path):
            return {}

        def get(self, path):
            return {"pending": self.pending, "entries": []}

        def answer_approval(self, aid, allowed):
            answered.append((aid, allowed))

    def allow(question):
        asked.append(question)
        return typed.pop(0)

    session = code.CodeSession(Client(), tmp_path, color=False, say=said.append, confirm=lambda question: False, allow=allow)
    session.conversation = "c1"

    def held(*names):
        Client.pending = [{"approval_id": name, "conversation_id": "c1", "tool_name": "web_search", "arguments": {}} for name in names]
        session._answer(set())

    held("one")
    held("two", "three")
    held("four")
    assert answered == [(name, True) for name in ("one", "two", "three", "four")] and len(asked) == 2, (answered, asked)
    assert said.count("  allowed: web_search") == 2, said
    assert session.confirm("Write 1 file(s)?") is False, "the folder's own question was answered for the person"
    lines = ["/ask", None]
    code.converse(session, "", lambda: lines.pop(0))
    assert not session.all_allowed, "/ask takes nothing back"
    held("five")
    assert answered[-1] == ("five", False) and "/ask " in code.HELP
    # Whoever only says yes or no is still heard.
    plain = code.CodeSession(Client(), tmp_path, say=said.append, confirm=lambda question: True)
    assert plain._allowed(plain.allow("?")) and not plain.all_allowed


def test_sa5_both_are_said_in_words(tmp_path):
    from test_agent_page_contracts import _asked

    asked = {"kind": "asked_again", "data": {"for": "answer"}}
    cut = {"kind": "call_unreadable", "data": {"error": "XML syntax error"}}
    cites = {"kind": "asked_again", "data": {}}
    page = _asked([asked, cut, cites])["said"]
    assert "the answer" in page[0] and "could not be read" in page[1] and "sentences" in page[2], page
    said = []
    code.CodeSession(None, tmp_path, say=said.append)._print([asked, cut, cites], 0)
    assert "the answer" in said[0] and "could not be read" in said[1] and "citations" in said[2], said
