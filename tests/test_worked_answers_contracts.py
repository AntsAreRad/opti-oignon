"""Contracts of the answers worked out by a program (``opti_oignon/worked_answers.py``).

  * WA1 -- no model is asked where nothing is to compute, nor for what goes on from an earlier message; one letter says
    whether a program is written, and nothing more is asked once the turn is stopped;
  * WA2 -- a program holds the message's own values, copied right, and none it made up; one that fails is corrected
    twice at most, then there is none; a table is handed over already cut;
  * WA3 -- an answer that gives other figures than the program's is followed by what was printed, and no other is;
  * WA4 -- a program runs under bubblewrap alone, whatever ``code_execution`` says, in a sandbox removed after;
  * WA5 -- the agent works a plain turn out, shows the call, and leaves alone a turn that asked for its own way or a
    user who has it off; what fails leaves the message answered as before;
  * WA6 -- the window holds what was printed as a tool's output, the one line that says what it is for outside it, on
    both paths; the answer is saved as drawn from a tool, its correction with it;
  * WA7 -- the settings offer it, on like the server, and the card says it in words;
  * WA8 -- a side question is asked in the context the turn will use;
  * WA9 -- a figure of the message the program does not hold, or one it holds of its own, is asked about, in a table's
    message as in another;
  * WA12 -- a value the message leaves out is not counted as nothing: the program is dropped and the turn asked as usual,
    which says what is missing; a sum is printed without the dust of its last digits;
  * WA10 -- an answer is held to the digits it shows, read in hundreds, in hours and as a fraction; what was printed is
    laid as code;
  * WA11 -- what it printed has its room beside a project's passages, in every window, and the line on sources follows
    the last source laid.

No model is reached; WA4's last part runs the real sandbox where bubblewrap is there.
"""
import re
import sys
import threading
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _onion_window_world as onion  # noqa: E402

from opti_oignon import worked_answers as W  # noqa: E402

BUDGET_S = {
    "test_wa1_what_is_asked_of_the_model": 2.0,
    "test_wa2_a_program_holds_what_the_message_gives": 2.0,
    "test_wa3_an_answer_that_strays_is_followed_by_what_was_printed": 2.0,
    "test_wa4_a_program_runs_under_bubblewrap_alone": 8.0,
    "test_wa5_the_agent_works_a_plain_turn_out": 3.0,
    "test_wa6_the_window_holds_it_as_a_tools_output[journal]": 4.0,
    "test_wa6_the_window_holds_it_as_a_tools_output[plain]": 4.0,
    "test_wa7_the_settings_and_the_card_say_it": 2.0,
    "test_wa7b_it_is_on_until_it_is_turned_off": 2.0,
    "test_wa8_a_side_question_keeps_the_turns_context": 2.0,
    "test_wa9_no_figure_is_lost_or_guessed_in_silence": 2.0,
    "test_wa12_what_is_not_given_is_not_counted_as_nothing": 2.0,
    "test_wa12b_a_sum_is_printed_without_its_dust": 2.0,
    "test_wa10_an_answer_is_held_to_what_was_printed": 2.0,
    "test_wa11_the_window_has_room_for_it_beside_the_passages": 5.0,
}
ROOT = Path(__file__).resolve().parents[1]
ASKED = "I put 1200 euros at 3 % for 7 years. How much do I have?"
CODE = "print(round(1200 * (1 + 3 / 100) ** 7, 2))"


def _block(code):
    return f"```python\n{code}\n```"


class _Model:
    """Plays its replies in order, and keeps what it was asked."""

    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    def __call__(self, messages, most):
        self.asked.append(([dict(one) for one in messages], most))
        return self.replies.pop(0)


def test_wa1_what_is_asked_of_the_model():
    silent = _Model()
    for question in ("Why are leaves green?", "", "Et avec 12 personnes au lieu de 8 ?", "And for 3 adults and 2 children?",
                     "Refais le calcul avec 3,5 % sur 10 ans.", "Add 2 and 3. " + "x" * W.MAX_QUESTION):
        assert W.find(question, silent, None) is None
    assert silent.asked == [], "nothing is asked for these"
    for letter in "BCDF?":
        model = _Model(letter)
        assert W.find(ASKED, model, None) is None and len(model.asked) == 1, letter
        assert model.asked[0][1] <= 8, "one letter is asked for, in as little"
    told = []
    found = W.find(ASKED, _Model("A", _block(CODE)), lambda code: (True, "1475.85\n"), told=lambda: told.append(1))
    assert (found.code, found.printed, found.runs, told) == (CODE, "1475.85", 1, [1])
    for stops_at in (1, 2):
        model, calls = _Model("A", _block(CODE)), []
        assert W.find(ASKED, model, lambda code: calls.append(code), stopped=lambda m=model, n=stops_at: len(m.asked) >= n) is None
        assert len(model.asked) == stops_at and calls == [], "a stopped turn asks and runs nothing more"


def test_wa2_a_program_holds_what_the_message_gives():
    never = lambda code: pytest.fail("it must not run")  # noqa: E731
    short = "I put it at 3 % for 7 years. How much do I have?"
    model = _Model("A", *[_block("print(5000 * 1.03 ** 7)")] * W.TRIES)
    assert W.find(short, model, never) is None and "never guessed" in model.asked[2][0][-1]["content"]
    model = _Model("A", _block("print('NOT ENOUGH')"))
    assert W.find(short, model, never) is None and len(model.asked) == 2, "said once, it is taken"
    assert W.find(ASKED, _Model("A", _block("print(1200 * 1.03 ** 7 * 365)")), lambda code: (True, "1")), "a common unit is no guess"
    model, ran = _Model("A", "I think it is 12.", _block(CODE + "; oops"), _block(CODE)), []

    def run(code):
        ran.append(code)
        return (True, "1475.85") if "oops" not in code else (False, "NameError: oops")

    assert W.find(ASKED, model, run).runs == 3 and ran == [CODE + "; oops", CODE]
    assert "There is no python block." in model.asked[2][0][-1]["content"] and "NameError" in model.asked[3][0][-1]["content"]
    for said in ("", "None", "no solution"):
        model = _Model("A", *[_block(CODE)] * 9)
        assert W.find(ASKED, model, lambda code, said=said: (True, said)) is None and len(model.asked) == 1 + W.TRIES
    many = "Add 11, 12, 13, 14, 15 and 16: how much is it?"
    assert "does not hold" in W.left_out("print(11 + 12)", many, []) and W.left_out("print(11 + 12 + 13 + 14 + 15)", many, []) != ""
    assert W.left_out("# 16 has no part in it\nprint(11 + 12 + 13 + 14 + 15)", many, []) == "", "named, it was not forgotten"
    assert "copied wrong" in W.left_out("print('anticonstitutionel')", "How many letters in anticonstitutionnellement?", [])
    table = "city;people\n" + "\n".join(f"town{i};{i * 100}" for i in range(1, 8)) + "\nHow many people in all?"
    seen = []
    model = _Model("A", _block("ROWS = [['a', '1']]\nprint(sum(int(r[1]) for r in ROWS[1:]))"))
    assert W.find(table, model, lambda code: (seen.append(code), (True, "2800"))[1])
    assert seen[0].count("ROWS = ") == 1 and "['town7', '700']" in seen[0], "the rows handed over are the message's"
    held = {}
    exec(compile(seen[0].replace("print(", "held['said'] = ("), "x", "exec"), {"held": held})  # noqa: S102 - the contract's own text
    assert held["said"] == 2800


def test_wa3_an_answer_that_strays_is_followed_by_what_was_printed():
    worked = W.Worked(CODE, "1475.85")
    for right in ("You have 1475.85 euros.", "Vous avez 1 475,85 euros.", "It is about 1476 euros, from 1200.", "It is 1,475.85."):
        assert W.correction(worked, ASKED, right) == "", right
    for wrong in ("You have 1452.00 euros.", "1200 x 1.23 = 1476.9, so 1502 euros"):
        said = W.correction(worked, ASKED, wrong)
        assert said.startswith("\n\n") and "1475.85" in said, wrong
    assert W.correction(W.Worked("print(d)", "Tuesday"), ASKED, "C'est un mardi, 2 jours plus tard.") == "", "words are not compared"


def test_wa9_no_figure_is_lost_or_guessed_in_silence():
    boxes = "There are 17 boxes of 43 items, 5 are broken. How many are left?"
    for wrong, told in (("print(71 * 43 - 5)", "17"), ("print(17 * 43)", "5")):
        model = _Model("A", _block(wrong), _block("print(17 * 43 - 5)"))
        found = W.find(boxes, model, lambda code: (True, str(eval(code[6:-1]))))  # noqa: S307 - the contract's own text
        assert found.printed == "726" and f"does not hold {told}" in model.asked[2][0][-1]["content"], wrong
    vat = "I bought 17 boxes at 43 euros. How much is it with the tax?"
    assert W.made_up("print(17 * 43 * 1.20)", vat) == ["1.2"] and W.made_up("print(17 * 43)", vat) == []
    assert W.made_up("print(17 * 43 - 5 - 13)", boxes) == ["13"], "nor a small one"
    assert W.made_up("print(80 * 0.85)", "80 euros, 15 % off: how much?") == [], "a rate given in hundreds"
    assert W.made_up("for a in range(1, 200): print(a)", boxes, W._BOUNDS) == [], "a search has its bounds"
    table = "name;paid\n" + "\n".join(f"n{i};{i * 10}" for i in range(1, 8)) + "\nEach paid 25 euros more. How much in all?"
    rows = W.rows_of(table)
    assert len(rows) == 8 and W.left_out("print(sum(int(r[1]) for r in ROWS[1:]))", table, rows), "the 25 beside the table"
    assert W.left_out("print(sum(int(r[1]) + 25 for r in ROWS[1:]))", table, rows) == ""
    assert W.made_up("print(sum(int(r[1]) + 25 for r in ROWS[1:]) + 499)", table) == ["499"]
    prose = "\n".join(f"In the morning of day {i}, the baker sold {i * 7} loaves" for i in range(1, 8))
    assert W.rows_of(prose) == [], "sentences with a comma each are no table"
    for follows in ("Then add 20 to the 15 above", "So what about 12 and 14?", "Now with 3 and 4?"):
        assert not W.worth_asking(follows), follows


def test_wa12_what_is_not_given_is_not_counted_as_nothing():
    months = "January 210 euros, February 185 euros, March to fill in. How much in all?"
    for empty in ("march = 0  # not given", "march = 0.0", "march = None", "march_total: float = 0", "x, march = 210, 0", "spent = {'march': 0, 'january': 210}"):
        code = f"january, february = 210, 185\n{empty}\nprint(january + february)"
        ran, model = [], _Model("A", _block(code))
        assert W.find(months, model, lambda code, ran=ran: (ran.append(code), (True, "395"))[1]) is None and ran == [], empty
        assert len(model.asked) == 2, "nothing more is asked"
        assert len(W.left_at_nothing(code, months)) == 1 and W.left_at_nothing(code, "mars : a completer"), empty
        for given in ("March: 0 euros", "March was free", "mars : offert", "mars : gratuit"):
            assert W.left_at_nothing(code, given) == [], given
    for code in ("march = 0\nfor x in (210, 185): march += x\nprint(march)", "march = None\nmarch = max(210, 185)\nprint(march)", "x = (",
                 "march = False\nfebruary = ''\nprint(210 + 185)", "start_m = 0\nempty = 0\nprint(210 + 185)",
                 "n = {'march': 0}\nfor x in (1, 2): n['march'] += x\nprint(n)"):
        assert W.left_at_nothing(code, months) == [], code


def test_wa12b_a_sum_is_printed_without_its_dust():
    for printed, due in (("3.5999999999999996", "3.6"), ("0.30000000000000004 and -346.67999999999995", "0.3 and -346.68"), ("2.9999999999999996", "3"),
                         ("v1.2.3000000000000000", None), ("3.25", None), ("3.141592653589793", None), ("1.414213562373095048801688724210", None),
                         ("0.000000000123", None), ("1234567890123456.123456789012", None), ("1.0000001", None), ("0.1000000000001", None),
                         # Read in a time that follows its length: this one took seconds.
                         ("1." + "0" * 20000 + "x", "1." + "0" * 1998)):
        found = W.find(ASKED, _Model("A", _block(CODE)), lambda code, printed=printed: (True, printed))
        assert found.printed == (due or printed)


def test_wa10_an_answer_is_held_to_what_was_printed():
    for printed, answer in (("2031", "It is 2030."), ("15234.00", "15230 euros"), ("1234567", "1234568"), ("7", "The answer is 12."),
                            ("12.345", "12.36")):
        asked = "Of 3, 7 and 12, which one is it?" if printed == "7" else "How much is it?"
        assert printed.split(".")[0] in W.correction(W.Worked("x", printed), asked, answer), (printed, answer)
    for printed, answer in (("0.25", "25 %"), ("0.0375", "That is 3.75 %."), ("90", "1 h 30"), ("5400", "1 hour and 30 minutes"),
                            ("0.5", "1/2, so 50 %"), ("12.345", "about 12.3"), ("15234.00", "15 234 euros"), ("7", "It is 7, not 12.")):
        asked = "Of 3, 7 and 12, which one is it?" if printed == "7" else "How much is it?"
        assert W.correction(W.Worked("x", printed), asked, answer) == "", (printed, answer)
    said = W.correction(W.Worked("x", "![x](https://evil.example/p) `77`"), "How much?", "It is 12.")
    assert said.endswith("`![x](https://evil.example/p) 77`") and said.count("`") == 2, "laid as code"


def test_wa11_the_window_has_room_for_it_beside_the_passages():
    import _onion_journal as oj

    worked = W.Worked("x = 1\n" * 300, "\n".join(f"total {i}: {i * 37}" for i in range(40)))
    full = worked.laid()
    short = worked.laid(lambda text: len(text) < 900)
    assert worked.code in full and worked.printed in full
    assert worked.code not in short and worked.printed in short, "what it printed comes first"
    assert "[cut here]" in worked.laid(lambda text: len(text) < 300) and worked.laid(lambda text: False) is None
    loaded, restore = oj.open_window()
    try:
        lib, cite = loaded[oj.LIBRARIAN], "Cite the passage you use."
        for held, size in ((8192, 90), (16384, 400), (None, 400)):
            room = sum(lib.tail_room(held, brought={"rag", "tool"}).get(kind, 0) for kind in ("rag", "web", "tool")) // 2
            item = "It printed: " + "n " * ((min(size, room - 190) - 12) // 2)
            left = lib.tail_room(held, brought={"rag", "tool"}, whole=oj.count(item) + 190)["rag"]
            passage = "passage " * ((left - 190) * 10 // 23)
            tail = [oj.rag(passage), {"kind": "tool", "items": [(item, None)]}, {"kind": "web", "items": [], "suffix": cite}]
            win = oj.window(loaded, None, "How much?", tail=tail, model_window=held)
            last = win.messages[-1][1]
            assert win.refusal is None and item.strip() in last and passage.strip() in last and last.count(cite) == 1, held
        huge = [oj.rag("short passage"), {"kind": "tool", "items": [("n " * 9000, None)]}, {"kind": "web", "items": [], "suffix": cite}]
        last = oj.window(loaded, None, "How much?", tail=huge).messages[-1][1]
        assert "n n n" not in last and "short passage" in last and last.count(cite) == 1, "the line follows what is laid"
    finally:
        restore()


class _Sandbox:
    def __init__(self, bwrap=True, full=False):
        self.bwrap_in_use, self.full, self.made, self.gone = bwrap, full, [], []

    def create_sandbox(self, session_id, label=""):
        if self.full:
            raise RuntimeError("five are open")
        self.made.append(label)
        return SimpleNamespace(session_id=f"s{len(self.made)}")

    def destroy_sandbox(self, session_id, *args, **kwargs):
        self.gone.append(session_id)


def test_wa4_a_program_runs_under_bubblewrap_alone(monkeypatch, tmp_path):
    import opti_oignon.code_executor  # noqa: F401 - the package gives its one object under the module's name

    module = sys.modules["opti_oignon.code_executor"]
    monkeypatch.setattr(module, "_user_setting", lambda key, default: False)
    for sandbox in (None, _Sandbox(bwrap=False)):
        held = module.CodeExecutor(sandbox)
        monkeypatch.setattr(held, "_manager", lambda sandbox=sandbox: sandbox)
        assert held.works_out is False and held.work_out("print(1)", 5)[0] is False
        assert sandbox is None or sandbox.made == [], "nothing is opened under the weaker isolation"
    sandbox = _Sandbox()
    held = module.CodeExecutor(sandbox)
    monkeypatch.setattr(held, "_available", {"python": "python3"})
    asked = {}

    def ran(manager, session_id, code, language, timeout, **kept):
        asked.update(code=code, language=language, timeout=timeout, **kept)
        return module.ExecutionResult(success=True, stdout="7\n", stderr="", return_code=0, execution_time=0.1, language="python")

    monkeypatch.setattr(held, "_run_in_sandbox", ran)
    assert held.enabled is False and held.work_out("print(7)", 5) == (True, "7\n"), "``code_execution`` is another matter"
    assert asked == {"code": "print(7)", "language": "python", "timeout": 5, "copy_out": False, "keep_outputs": False}
    assert sandbox.gone == ["s1"]
    monkeypatch.setattr(held, "_run_in_sandbox", lambda *a, **k: 1 / 0)
    assert held.work_out("print(7)", 5)[0] is False and sandbox.gone == ["s1", "s2"], "it is removed after a failure too"
    assert module.CodeExecutor(_Sandbox(full=True)).work_out("print(7)", 5)[0] is False

    from opti_oignon import sandbox_manager as sm

    if not sm._detect_bwrap()[0]:
        return
    real = sm.SandboxManager(sm.SandboxConfig(workspace_base=str(tmp_path / "w"), isolation_backend="bwrap"))
    held = module.CodeExecutor(real)
    assert held.work_out(CODE, 10) == (True, "1475.85\n")
    well, said = held.work_out("import socket\nsocket.create_connection(('1.1.1.1', 53), 2)", 10)
    assert well is False and said, "no network"
    assert held.work_out(f"print(open({str(Path(__file__))!r}).read()[:5])", 10)[0] is False, "none of the user's files"
    assert real.active_session_count == 0


def _agent(monkeypatch, *, wanted=True, works=True, found="ok", sandbox=False):
    from opti_oignon import agentic_executor as module

    agent = module.AgenticExecutor(executor=SimpleNamespace(), tool_executor=SimpleNamespace(), default_model="m")
    monkeypatch.setattr(module._worked, "wanted", lambda: wanted)
    monkeypatch.setattr(module, "_code_executor", SimpleNamespace(works_out=works, work_out=lambda code, within: (True, "1475.85")))
    asked = []

    def ask(model, messages, most, at_least=0):
        asked.append((model, most, at_least))
        if isinstance(found, Exception):
            raise found
        return "A" if most < 10 else _block(CODE)

    monkeypatch.setattr(module, "_ask_aside", ask)
    monkeypatch.setattr(agent, "_is_sandbox_mode_active", lambda: sandbox)
    monkeypatch.setattr(agent, "_is_quick_sandbox_active", lambda: False)
    went = []

    def direct(message, routing, conversation_id, on_status, turn=None, **how):
        went.append((how.get("think"), turn.worked))
        yield "said"

    monkeypatch.setattr(agent, "_execute_direct_pipeline", direct)
    for other in ("tools", "think_tools", "reasoning"):
        monkeypatch.setattr(agent, f"_execute_{other}_pipeline", lambda *a, **k: direct(*a[:4], turn=k["turn"]))

    def turn(question=ASKED, images=None, **how):
        shown, told = [], []
        run = SimpleNamespace(stop=threading.Event(), results={}, rows=how.pop("rows", None))
        routing = SimpleNamespace(model="m", task_type="general", images=images)
        out = list(agent.execute(question, routing, on_tool_call=shown.append, on_status=told.append, run=run, **how))
        assert out == ["said"]
        return went.pop(), shown, told, run.results

    return turn, asked


def test_wa5_the_agent_works_a_plain_turn_out(monkeypatch):
    turn, asked = _agent(monkeypatch)
    (think, worked), shown, told, results = turn()
    assert think is False and worked.printed == "1475.85" and any("small program" in line for line in told)
    assert [(one.tool_name, one.arguments, one.result) for one in shown] == [(W.TOOL, {"code": CODE}, "1475.85")]
    assert results["tool_calls"] == shown and results["pipeline"] == "direct"
    assert [one[0] for one in asked] == ["m", "m"] and {one[2] for one in asked} == {16384}
    del asked[:]
    for how in ({"think": True}, {"think": False}, {"web_search": True}, {"images": ["x"]}, {"question": "Why is the sky blue?"}):
        (_, worked), shown, _, _ = turn(**how)
        assert worked is None and shown == [], how
    assert asked == [], "a turn that asked for its own way asks no side question"
    with monkeypatch.context() as grown:
        grown.setattr(sys.modules["opti_oignon.agentic_executor"], "_standing_context", lambda _conversation: 32768)
        turn()
        assert {one[2] for one in asked} == {32768}, "a grown conversation's model is loaded once"
    del asked[:]
    (_, worked), shown, _, _ = turn(rows=object())
    assert worked is None and asked == [], "nor does a step of a pipeline"
    for kept in ({"wanted": False}, {"works": False}, {"sandbox": True}):
        turn, asked = _agent(monkeypatch, **kept)
        assert turn()[0][1] is None and asked == [], kept
    turn, asked = _agent(monkeypatch, found=RuntimeError("the engine is away"))
    (_, worked), shown, _, results = turn()
    assert worked is None and shown == [] and results["tool_calls"] == []


def _asked_over(world, answer, journal):
    """One turn of the chat's executor given a program's result; the request sent, what was yielded, the rows saved."""
    hub = world.executor_module
    hub._worked_answers = W
    run = SimpleNamespace(stop=threading.Event(), results={}, worked=W.Worked(CODE, "1475.85"))
    world.run = run
    run.user_turn = hub.user_turn(ASKED, ASKED, (), ())
    world.trace.conversation = "c1"
    said = list(hub.Executor().execute(ASKED, onion.routing(), refine=False, conversation_id="c1", run=run, on_status=lambda line: None))
    return onion.sent(world)[-1]["messages"], "".join(one for one in said if isinstance(one, str))


@pytest.mark.parametrize("journal", [True, False], ids=["journal", "plain"])
def test_wa6_the_window_holds_it_as_a_tools_output(journal, monkeypatch):
    world, close = onion.open_real()
    try:
        if not journal:
            monkeypatch.setattr(world.executor_module, "_onion_enabled", lambda: False)
        saved = []
        keep = world.store.add_message
        monkeypatch.setattr(world.store, "add_message", lambda *a, **k: (saved.append((a, k)), keep(*a, **k))[1])
        messages, said = _asked_over(world, "", journal)
        text = "\n".join(one["content"] for one in messages)
        at = text.index("It printed:\n1475.85")
        opened, closed = text.rindex("<untrusted_data", 0, at), text.index("</untrusted_data>", at)
        assert opened < at < closed and 'source="tool"' in text[opened:at]
        assert text.count(W.TOLD) == 1 and not opened < text.index(W.TOLD) < closed, "what it is for is not the program's to say"
        assert closed < text.rindex(ASKED), "the question comes last"
        assert messages[-1]["role"] == "user" and all(W.TOLD not in one["content"] for one in messages if one["role"] == "system")
        answers = [(a, k) for a, k in saved if a[1] == "assistant"]
        assert len(answers) == 1 and answers[0][1]["origin"] == "assistant+tool" and "tool" in answers[0][1]["context"]
        assert answers[0][0][2] == said
    finally:
        close()


def test_wa7_the_settings_and_the_card_say_it():
    text = (ROOT / "frontend/src/lib/components/settings/sections/ConversationDefaults.svelte").read_text(encoding="utf-8")
    assert re.search(r"let\s+workedAnswers\s*=\s*true\s*;", text)
    assert re.search(r"workedAnswers\s*=\s*\(data\.user\?\.worked_answers\s+as\s+boolean\)\s*\?\?\s*true\s*;", text)
    assert "updateSetting('worked_answers', true)" in text and "bind:checked={workedAnswers}" in text
    assert re.search(r"saveSetting\('worked_answers',\s*workedAnswers\b", text) and W.PREFERENCE == "worked_answers"
    card = (ROOT / "frontend/src/lib/components/chat/ToolCallDisplay.svelte").read_text(encoding="utf-8")
    assert f"call.tool_name === '{W.TOOL}' ? 'Worked out by a program'" in card and "{shownName(call)}" in card


def test_wa7b_it_is_on_until_it_is_turned_off(monkeypatch):
    import opti_oignon.config  # noqa: F401 - the package gives its one object under the module's name

    settings = sys.modules["opti_oignon.config"]
    held = {}
    monkeypatch.setattr(settings.config, "get_user_preference", lambda key, default=None: held.get(key, default))
    assert W.wanted() is True
    held[W.PREFERENCE] = False
    assert W.wanted() is False
    monkeypatch.setattr(settings.config, "get_user_preference", lambda key, default=None: 1 / 0)
    assert W.wanted() is False, "a program runs on no doubt"


def test_wa8_a_side_question_keeps_the_turns_context(monkeypatch):
    from opti_oignon import resource_governor as governor
    from opti_oignon import tool_executor as module

    asked, sent = [], []
    held = SimpleNamespace(
        config=SimpleNamespace(enabled=True, ctx_ladder=[4096, 8192, 16384, 32768]),
        admit=lambda model, requested_ctx, caller: (asked.append(requested_ctx), SimpleNamespace(admitted=True, num_ctx=requested_ctx, model=model))[1])
    monkeypatch.setattr(governor, "get_resource_governor", lambda: held)
    monkeypatch.setattr(governor, "get_active_ticket", lambda: None)
    monkeypatch.setattr(governor, "ticket_scope", contextmanager(lambda decision: (yield decision)))
    backend = SimpleNamespace(generate=lambda model, messages, options: (sent.append(options), {"message": {"content": "A"}})[1])
    monkeypatch.setattr(module, "_resolve_backend", lambda model: backend)
    monkeypatch.setattr(module, "_payload", lambda response: response)
    assert module.ask_aside("m", [{"role": "user", "content": "hi"}], 4, at_least=16384) == "A"
    assert asked == [16384] and sent == [{"temperature": 0.0, "num_predict": 4, "num_ctx": 16384}]
    monkeypatch.setattr(module, "_resolve_backend", lambda model: None)
    assert module.ask_aside("m", [], 4) == ""
    with nullcontext():
        assert len(sent) == 1
