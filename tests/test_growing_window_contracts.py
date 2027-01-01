"""Contracts of a window that grows with its conversation: ``grow_rung`` of ``onion.yaml``.

  * GR1 -- a conversation starts at ``home_rung`` and is given the next rung once it no longer fits under the burst's
    mark there; nothing of it has left the window;
  * GR2 -- what was just said is in the next window, however long the message before it;
  * GR3 -- past the last rung, a burst brings it under the mark of that rung, with its summaries;
  * GR4 -- a machine that gives less twice in a row is not asked for a while: the burst aims at what was given, and the
    next windows with it; asked again and given more, the conversation grows again;
  * GR5 -- what was read for the longer window and does not fit the one given is read again for it, never refused;
  * GR6 -- a model's own context bounds it, and ``grow_rung`` is read strictly;
  * GR7 -- a tool turn counts the room its schemas take, and its burst does not cut a conversation that may still grow.
  * GR9 -- a document handed over is laid whole while there is room for it, the window growing for it, and is still whole
    at the next question; past the last rung it is reduced to the most that stays;
  * GR10 -- a document longer than its share is laid at the rung it is in, when what the conversation leaves holds it;
  * GR11 -- a machine busy for one turn costs the conversation nothing, and what one model was given says nothing of
    another;
  * GR12 -- a turn read again for the context it was given evicts nothing;
  * GR13 -- the newest exchange is the last to leave, at the plan as in a burst.

Contracts of other suites describe a conversation that stays at home, its documents held to their share. Each is run here
as it is written, with no ``grow_rung``: GR8 stands for JW22 of ``tests/test_onion_journal_contracts.py``, for JW9, JW17,
JW20 and JW24 of ``tests/test_onion_journal_shadow_contracts.py``, and for PX1, PX2, PX3, PX7, PX9, PX13 to PX17, PX19,
PX20, PX24 and PX25 of ``tests/test_pasted_excerpts_contracts.py``.
"""
import inspect
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _onion_journal as oj  # noqa: E402
import _onion_window_world as world  # noqa: E402
import test_onion_journal_contracts as journals  # noqa: E402
import test_onion_journal_shadow_contracts as shadows  # noqa: E402
import test_pasted_excerpts_contracts as pasted  # noqa: E402

HOME = (
    (journals, "test_jw22_a_turns_images_take_their_room_from_the_flesh_and_are_refused_by_name_past_every_rung"),
    (shadows, "test_jw9_a_conversation_unseen_is_caught_up_at_its_plan_with_no_model"),
    (shadows, "test_jw17_a_plan_shares_the_writer_with_the_burst"),
    (shadows, "test_jw20_a_burst_fires_at_the_journals_mark_and_evicts_down_to_it"),
    (shadows, "test_jw24_a_flesh_that_does_not_fit_is_laid_over_a_shadow_or_caught_up"),
    (pasted, "test_px1_a_paste_over_its_share_is_admitted_as_excerpts_within_its_room"),
    (pasted, "test_px2_the_parts_the_words_typed_find_best_in_the_pastes_order"),
    (pasted, "test_px3_the_line_word_for_word"),
    (pasted, "test_px7_no_word_typed_or_none_in_common_the_first_parts_and_the_last"),
    (pasted, "test_px9_the_label_kept_and_no_typed_unit"),
    (pasted, "test_px13_an_attached_document_follows_the_same_rule"),
    (pasted, "test_px14_the_turn_after_lays_and_counts_the_excerpts_as_shown"),
    (pasted, "test_px15_the_same_paste_and_words_give_the_same_excerpts"),
    (pasted, "test_px16_the_check_again_at_the_same_rung"),
    (pasted, "test_px17_several_documents_fill_the_room_smallest_first"),
    (pasted, "test_px19_the_shares_borrowed_are_those_the_turn_does_not_bring"),
    (pasted, "test_px20_the_status_line_and_the_loaders_words"),
    (pasted, "test_px24_the_memory_never_claims_the_shares_the_documents_borrowed"),
    (pasted, "test_px25_a_turn_mirrored_without_its_shown_form_is_reduced_at_the_mirror"),
)
BUDGET_S = {
    "test_gr1_a_conversation_grows_before_it_is_cut": 6.0,
    "test_gr2_what_was_just_said_is_in_the_next_window": 6.0,
    "test_gr3_past_the_last_rung_it_is_summed_up": 8.0,
    "test_gr4_a_machine_that_gives_less_is_not_asked_again": 8.0,
    "test_gr5_what_does_not_fit_what_was_given_is_read_again": 6.0,
    "test_gr6_the_bounds": 4.0,
    "test_gr7_a_tool_turn_counts_the_room_its_schemas_take": 6.0,
    "test_gr8_a_conversation_kept_at_home_is_as_it_was[jw22]": 8.0,
    "test_gr8_a_conversation_kept_at_home_is_as_it_was[jw9]": 12.0,
    "test_gr8_a_conversation_kept_at_home_is_as_it_was[jw17]": 12.0,
    "test_gr8_a_conversation_kept_at_home_is_as_it_was[jw20]": 8.0,
    "test_gr8_a_conversation_kept_at_home_is_as_it_was[jw24]": 15.0,
    "test_gr8_a_conversation_kept_at_home_is_as_it_was[px1]": 6.0,
    "test_gr8_a_conversation_kept_at_home_is_as_it_was[px2]": 6.0,
    "test_gr8_a_conversation_kept_at_home_is_as_it_was[px3]": 6.0,
    "test_gr8_a_conversation_kept_at_home_is_as_it_was[px7]": 6.0,
    "test_gr8_a_conversation_kept_at_home_is_as_it_was[px9]": 6.0,
    "test_gr8_a_conversation_kept_at_home_is_as_it_was[px13]": 6.0,
    "test_gr8_a_conversation_kept_at_home_is_as_it_was[px14]": 8.0,
    "test_gr8_a_conversation_kept_at_home_is_as_it_was[px15]": 6.0,
    "test_gr8_a_conversation_kept_at_home_is_as_it_was[px16]": 30.0,
    "test_gr8_a_conversation_kept_at_home_is_as_it_was[px17]": 6.0,
    "test_gr8_a_conversation_kept_at_home_is_as_it_was[px19]": 6.0,
    "test_gr8_a_conversation_kept_at_home_is_as_it_was[px20]": 10.0,
    "test_gr8_a_conversation_kept_at_home_is_as_it_was[px24]": 8.0,
    "test_gr8_a_conversation_kept_at_home_is_as_it_was[px25]": 8.0,
    "test_gr9_a_document_is_whole_while_there_is_room": 8.0,
    "test_gr10_a_document_takes_what_the_conversation_leaves": 6.0,
    "test_gr11_a_machine_busy_for_one_turn_costs_the_conversation_nothing": 8.0,
    "test_gr12_a_turn_read_again_for_less_evicts_nothing": 8.0,
    "test_gr13_the_newest_exchange_is_the_last_to_leave": 6.0,
}


@contextmanager
def at_home(monkeypatch):
    """Every window opened meanwhile reads the shipped budgets with ``grow_rung`` at ``home_rung``."""
    opened = oj.open_window

    def opening(**kw):
        loaded, restore = opened(**kw)
        read = loaded[oj.COMPOSER].load_budgets

        def kept(*args, **given):
            budgets = read(*args, **given)
            return replace(budgets, grow=0)

        loaded[oj.COMPOSER].load_budgets = kept
        return loaded, restore

    with monkeypatch.context() as patched:
        patched.setattr(oj, "open_window", opening)
        yield


@pytest.fixture
def onion():
    loaded, restore = oj.open_window()
    try:
        yield loaded
    finally:
        restore()


def _said(win):
    return "\n".join(str(message[1]) for message in win.messages)


def _long(tokens, mark="w"):
    words, n = [], 0
    while oj.count(" ".join(words)) < tokens:
        words += [f"{mark}{i}" for i in range(n, n + 50)]
        n += 50
    return " ".join(words)


def _summary(turns):
    return " ".join(str(turn.get("text", "")) for turn in turns)[:400]


def test_gr1_a_conversation_grows_before_it_is_cut(onion):
    lib, composer = onion[oj.LIBRARIAN], onion[oj.COMPOSER]
    budgets, journal, cfg = composer.load_budgets(), composer.load_journal(), oj.config(onion[oj.LIBRARIAN])
    assert budgets.home == 16384 and budgets.grow == 32768, "as shipped"
    mark = journal.burst_mark * budgets.at(16384).flesh
    seen = []
    for turns in range(40, 340, 20):
        said = oj.conversation(turns)
        win = oj.window(onion, "c", "And now?", messages=said, config=cfg)
        flesh = sum(oj.count(m["content"]) + journal.message_overhead for m in said)
        assert win.refusal is None and win.rung == (16384 if flesh <= mark else 32768), (turns, flesh, win.rung)
        assert all(m["content"] in _said(win) for m in said), ("every turn of it is there", turns)
        assert not lib.maybe_curate("c", said, config=replace(cfg, min_new_turns=10 ** 6), runner=lambda _c: None), (
            "nothing to evict while it may grow")
        seen.append(win.rung)
    assert seen[0] == 16384 and seen[-1] == 32768 and seen == sorted(seen), seen
    assert not lib.state_for("c", cfg).ledger.all(), "nothing left the conversation"


def test_gr2_what_was_just_said_is_in_the_next_window(onion):
    cfg = oj.config(onion[oj.LIBRARIAN])
    report = _long(7000)
    said = oj.conversation(10) + [oj.typed(report), oj.answer("I have read it.")]
    win = oj.window(onion, "c", "What was the first word?", messages=said, config=cfg)
    assert win.refusal is None and win.rung == 32768, (win.refusal, win.rung)
    assert report in _said(win) and "I have read it." in _said(win), "the message before, whole"


def test_gr3_past_the_last_rung_it_is_summed_up(onion):
    lib, composer = onion[oj.LIBRARIAN], onion[oj.COMPOSER]
    budgets, journal, cfg = composer.load_budgets(), composer.load_journal(), oj.config(lib, max_steps_per_burst=64)
    said = [m for i in range(18) for m in (oj.typed(_long(600, f"q{i}x")), oj.answer(f"Answer {i}."))]
    first = oj.window(onion, "c", "And now?", messages=said, config=cfg)
    assert first.refusal is None and first.rung == 32768
    state, mark = lib.state_for("c", cfg), journal.burst_mark * budgets.at(32768).flesh
    cost = state.journal.burst[2]
    assert sum(map(cost, state.flesh.turns())) > mark, "control: past the mark of the last rung"
    assert lib.maybe_curate("c", said, config=replace(cfg, min_new_turns=10 ** 6), runner=lambda _c: None)
    assert lib._curation_burst("c", config=cfg, summarize=_summary) >= 1
    left = sum(map(cost, state.flesh.turns()))
    assert budgets.at(16384).flesh < left <= mark, ("down to the last rung's mark, no further", left, mark)
    after = oj.window(onion, "c", "And now?", messages=said, config=cfg)
    assert after.refusal is None and after.rung == 32768, "it stays where it stands"


def _count(lib, cfg):
    return len(lib.state_for("c", cfg).flesh.turns())


def test_gr4_a_machine_that_gives_less_is_not_asked_again(onion):
    lib, composer = onion[oj.LIBRARIAN], onion[oj.COMPOSER]
    budgets, journal, cfg = composer.load_budgets(), composer.load_journal(), oj.config(lib, max_steps_per_burst=64)
    said = oj.conversation(260)

    def turn(given=None, **more):
        win = oj.window(onion, "c", "And now?", messages=said, config=cfg, **({"num_ctx": given} if given else {}), **more)
        assert win.refusal is None, win.refusal
        return win

    assert turn(16384).num_ctx == 16384, "composed for what was given"
    state = lib.state_for("c", cfg)
    assert turn(16384).num_ctx == 16384 and state.journal.burst[0].window == 16384, "twice: the burst aims at it"
    lib._curation_burst("c", config=cfg, summarize=_summary)
    assert sum(map(state.journal.burst[2], state.flesh.turns())) <= journal.burst_mark * budgets.at(16384).flesh
    said += [oj.typed(_long(5000)), oj.answer("Noted.")]
    asked = [turn().rung for _ in range(lib._ASK_AGAIN)]
    assert asked == [16384] * lib._ASK_AGAIN, "the next turns ask for what was given"
    climbed = turn()
    assert climbed.rung == 32768 and state.most is None, "asked again after a while, and given: it may grow again"


def test_gr11_a_machine_busy_for_one_turn_costs_the_conversation_nothing(onion):
    lib, cfg = onion[oj.LIBRARIAN], oj.config(onion[oj.LIBRARIAN], max_steps_per_burst=64)
    said = oj.conversation(260)
    before = oj.window(onion, "c", "And now?", messages=said, config=cfg)
    held = _count(lib, cfg)
    assert before.rung == 32768 and held == 260, "control"
    short = oj.window(onion, "c", "And now?", messages=said, config=cfg, num_ctx=16384)
    assert short.refusal is None and short.num_ctx == 16384
    lib._curation_burst("c", config=cfg, summarize=_summary)
    after = oj.window(onion, "c", "And now?", messages=said, config=cfg)
    assert _count(lib, cfg) == held, "nothing left the conversation"
    assert after.rung == 32768 and all(m["content"] in _said(after) for m in said)
    for _ in range(2):
        oj.window(onion, "c", "And now?", messages=said, config=cfg, num_ctx=16384)
    other = oj.window(onion, "c", "And now?", messages=said, config=cfg, model="other:1b")
    assert other.rung == 32768, "what one model was given says nothing of another"


def test_gr12_a_turn_read_again_for_less_evicts_nothing(onion):
    lib, cfg = onion[oj.LIBRARIAN], oj.config(onion[oj.LIBRARIAN])
    said = oj.conversation(260)
    assert oj.window(onion, "c", "And now?", messages=said, config=cfg).refusal is None
    held = _count(lib, cfg)
    for given in (4096, 8192):
        win = oj.window(onion, "c", _long(300), messages=said, config=cfg, model_window=given, settle=False)
        assert win.refusal is None and win.rung == given, (given, win.refusal)
        assert _count(lib, cfg) == held, "laid over a shadow"
    opened, close = world.open_real(gov={"num_ctx": 8192}, limits=(131072, None))
    try:
        seen, real = [], opened.executor_module._onion_plan_window
        opened.executor_module._onion_plan_window = lambda *a, **k: seen.append(k) or real(*a, **k)
        world.run_turns(opened, [("c1", _long(5000), {})])
        assert [k.get("settle", True) for k in seen] == [True, False], "the executor asks it so"
    finally:
        opened.executor_module._onion_plan_window = real
        close()


def test_gr13_the_newest_exchange_is_the_last_to_leave(onion):
    lib, composer, cfg = onion[oj.LIBRARIAN], onion[oj.COMPOSER], oj.config(onion[oj.LIBRARIAN], max_steps_per_burst=64)
    cap = composer.load_budgets().at(32768).flesh
    said = [oj.typed(_long(1700, "a")), oj.answer("First."), oj.typed(_long(8000, "b")), oj.answer(_long(2600, "c"))]
    win = oj.window(onion, "c", "And now?", messages=said, config=cfg)
    state = lib.state_for("c", cfg)
    assert sum(oj.count(m["content"]) for m in said) > cap, "control: one span, past the cap"
    assert win.refusal is None and said[3]["content"] in _said(win) and said[2]["content"][:400] in _said(win)
    lib._curation_burst("c", config=cfg, summarize=_summary)
    assert [t["text"] for t in state.flesh.turns()] == [m["content"] for m in said[2:]], "past the mark, within the cap"


def test_gr5_what_does_not_fit_what_was_given_is_read_again():
    opened, close = world.open_real(gov={"num_ctx": 16384}, limits=(131072, None))
    try:
        ask = _long(4000)
        rows = world.run_turns(opened, [("c1", ask, {})])
        sent = world.sent(opened)[-1]
        assert not str(rows[0]["returned"][1]).startswith("[ERR]"), rows[0]["returned"]
        assert ask in str(sent), "the whole message reached the model"
        words, paste = "What does this report say? ", "\n".join(f"Line {i}: the gauge read {i * 7} bars." for i in range(900))
        rows = world.run_turns(opened, [("c2", words + paste, {"pasted": ((len(words), len(words) + len(paste)),)})])
        assert not str(rows[0]["returned"][1]).startswith("[ERR]"), rows[0]["returned"]
        assert "Line 3: the gauge read 21 bars." in str(world.sent(opened)[-1]), "a document read again for it"
    finally:
        close()


def test_gr6_the_bounds(onion, tmp_path):
    composer, cfg = onion[oj.COMPOSER], oj.config(onion[oj.LIBRARIAN])
    said = oj.conversation(300)
    small = oj.window(onion, "c", "And now?", messages=said, config=cfg, model_window=16384)
    assert small.refusal is None and small.rung == 16384, "a model's own context bounds it"
    shipped = oj.ONION_YAML.read_text(encoding="utf-8")
    assert shipped.count("\ngrow_rung: 32768\n") == 1
    for written, grow in (("", 16384), ("\ngrow_rung: 16384\n", 16384)):
        path = tmp_path / "onion.yaml"
        path.write_text(shipped.replace("\ngrow_rung: 32768\n", written or "\n"), encoding="utf-8")
        assert composer.load_budgets(path).grow == grow, "left out, a conversation stays at home"
    for wrong in ("8192", "20000", "65536", "'32768'", "true"):
        path.write_text(shipped.replace("\ngrow_rung: 32768\n", f"\ngrow_rung: {wrong}\n"), encoding="utf-8")
        with pytest.raises(composer.BudgetError, match="grow_rung"):
            composer.load_budgets(path)


def test_gr7_a_tool_turn_counts_the_room_its_schemas_take(onion):
    lib, composer = onion[oj.LIBRARIAN], onion[oj.COMPOSER]
    budgets, journal, cfg = composer.load_budgets(), composer.load_journal(), oj.config(lib)
    said, schemas = oj.conversation(110), ("schema " * 1000,)
    plain = oj.window(onion, "c", "And now?", messages=said, config=cfg)
    tooled = oj.window(onion, "t", "And now?", messages=said, config=cfg, tools=schemas)
    assert plain.refusal is None and tooled.refusal is None, (plain.refusal, tooled.refusal)
    assert plain.rung == 16384 and tooled.rung == 32768, ("their room is counted", plain.rung, tooled.rung)
    assert all(m["content"] in _said(tooled) for m in said), "nothing of the conversation gave it"
    few = oj.window(onion, "f", "And now?", messages=oj.conversation(20), config=cfg, tools=schemas)
    assert few.rung == 16384
    aimed = lib.state_for("f", cfg).journal.burst[0]
    assert aimed.flesh > budgets.at(16384).flesh, ("the burst leaves it the room it would grow to", aimed.flesh)
    assert journal.tool_room > 0


@pytest.mark.parametrize("case", HOME, ids=lambda case: case[1].split("_")[1])
def test_gr8_a_conversation_kept_at_home_is_as_it_was(case, monkeypatch, tmp_path):
    module, name = case
    held, given = getattr(module, name), {"monkeypatch": monkeypatch, "tmp_path": tmp_path}
    with at_home(monkeypatch):
        wanted = inspect.signature(held).parameters
        if "onion" not in wanted:
            held(**{key: given[key] for key in wanted})
            return
        loaded, restore = oj.open_window()
        try:
            held(**{key: loaded if key == "onion" else given[key] for key in wanted})
        finally:
            restore()


def _lines(tokens):
    rows, n = [], 0
    while oj.count("\n".join(rows)) < tokens:
        rows.append(f"Visit {n}: the surveyor wrote the mark K{n * 7 + 1000}.")
        n += 1
    return "\n".join(rows)


def test_gr9_a_document_is_whole_while_there_is_room(onion):
    lib, composer = onion[oj.LIBRARIAN], onion[oj.COMPOSER]
    cfg, journal = oj.config(lib), composer.load_journal()
    for cid, before in (("first", 0), ("later", 20)):
        said, report = oj.conversation(before), _lines(7500)
        turn = oj.pasted("Read this. ", report)
        win = oj.window(onion, cid, turn, messages=said, config=cfg)
        assert win.refusal is None and win.rung == 32768, (cid, win.refusal, win.rung)
        assert report in win.messages[-1][1], ("whole", cid)
        assert win.accounted + journal.answer_floor <= win.num_ctx, "the answer keeps its room"
        after = oj.window(onion, cid, "And visit 130?", messages=said + [turn, oj.answer("Read.")], config=cfg)
        assert after.refusal is None and report in _said(after) and "Read." in _said(after), ("and still there", cid)
    long = oj.pasted("Read this. ", _lines(40000))
    win = oj.window(onion, "long", long, messages=[], config=cfg)
    shown = win.messages[-1][1]
    assert win.refusal is None and win.rung == 32768 and "Excerpts of the pasted document: " in shown
    flesh = composer.load_budgets().at(32768).flesh
    assert 7000 < oj.count(shown) < journal.burst_mark * flesh, oj.count(shown)
    after = oj.window(onion, "long", "And then?", messages=[long, oj.answer("Read.")], config=cfg)
    assert after.refusal is None and "Excerpts of the pasted document: " in _said(after), "what was shown stays"


def test_gr10_a_document_takes_what_the_conversation_leaves(onion):
    lib, composer = onion[oj.LIBRARIAN], onion[oj.COMPOSER]
    cfg, report = oj.config(lib), _lines(2600)
    share = composer.load_journal().shares()["document"]
    assert oj.count(report) > 0.65 * composer.load_budgets().at(16384).tail > share, "control: past its share"
    win = oj.window(onion, "c", oj.pasted("Read this. ", report), messages=oj.conversation(10), config=cfg)
    assert win.refusal is None and win.rung == 16384 and report in win.messages[-1][1], (win.refusal, win.rung)
    small = oj.window(onion, "s", oj.pasted("Read this. ", report), messages=[], config=cfg, model_window=8192)
    assert small.refusal is None and small.rung == 8192, "a small model still has its excerpts"
    assert "Excerpts of the pasted document: " in small.messages[-1][1]
