"""Contracts of the onion memory shipped on.

  * ON1 -- ``onion.yaml`` turns it on, and a machine turns it off in its own ``local.yaml``; a file that does not read is
    off, and the rest of the librarian's configuration is the file's;
  * ON2 -- where the machine names no model for its librarian, a run asks the one the conversation's last turn was sent
    to, which is there and loaded: never the shipped name, which the machine may not have; a name of its own wins;
  * ON3 -- a chat in the terminal and a skill run with it on, on a conversation whose store answers the onion's read;
  * ON4 -- the switches give way both ways whatever is shipped, and with it off nothing of a turn changes.

ON3 and ON4 stand for contracts written while it was shipped off. Each is run as it is written: those of
``tests/test_chat_session_contracts.py`` (CH1, CH2, CH7, CH8, CH9, CH12, CH13, CH14) and
``tests/test_approval_shows_contracts.py`` (AP19, AP20, AP22) with what their stand-ins lacked: the
onion's read of their store, and the messages a close is handed; LS1, LS4 and
LS5 of ``tests/test_local_switches_contracts.py``, LM1 of ``tests/test_librarian_machine_contracts.py``, JW32c of
``tests/test_onion_journal_config_contracts.py``, JW13c and JW13d of ``tests/test_executor_onion_off_golden_contracts.py``
and DL19 and DL20 of ``tests/test_deletion_leaves_nothing_contracts.py`` on a copy of the file with the switch off. ON1
stands for LA16 of ``tests/test_librarian_call_contracts.py``.
"""
import inspect
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _onion_journal as oj  # noqa: E402
import _onion_off_golden as off_golden  # noqa: E402
import test_approval_shows_contracts as shows  # noqa: E402
import test_chat_session_contracts as chats  # noqa: E402
import test_deletion_leaves_nothing_contracts as deletion  # noqa: E402
import test_executor_onion_off_golden_contracts as golden  # noqa: E402
import test_librarian_machine_contracts as machine  # noqa: E402
import test_local_switches_contracts as switches  # noqa: E402
import test_onion_journal_config_contracts as config  # noqa: E402

ANSWERED = (
    (chats, "test_ch1_a_line_is_a_turn_streamed_through_the_executor_under_one_conversation"),
    (chats, "test_ch2_a_published_skill_rides_the_system_prompt_and_every_other_is_refused"),
    (chats, "test_ch7_skill_refuses_bytes_received_by_sync_and_never_adopted_here"),
    (chats, "test_ch8_adopt_shows_the_bytes_and_adopts_those_and_no_others"),
    (chats, "test_ch9_pin_close_open_recall_and_resolve_act_on_the_real_onion"),
    (chats, "test_ch12_every_refusal_is_an_event_and_a_close_the_gate_refuses_still_empties_the_flesh"),
    (chats, "test_ch13_a_close_that_ended_without_the_model_says_so"),
    (chats, "test_ch14_oo_chat_drives_the_session_at_the_keyboard_and_refuses_a_command_read_from_a_pipe"),
    (shows, "test_ap19_skill_runs_hand_written_and_accepted_text_and_refuses_the_agents_unadopted_text"),
    (shows, "test_ap20_skill_runs_the_bytes_it_judged_whatever_is_written_between_two_reads"),
    (shows, "test_ap22_the_agents_old_text_is_adopted_only_by_the_digest_of_the_bytes_shown"),
)
OFF = (
    (switches, "test_ls1_the_onions_switch_gives_way_to_the_machines_own"),
    (switches, "test_ls4_the_readings_switch_gives_way_to_the_machines_own"),
    (switches, "test_ls5_the_onions_file_is_the_machines_to_name_under_the_data_directory"),
    (machine, "test_lm1_the_machine_names_its_librarians_model_in_its_own_file"),
    (config, "test_jw32c_an_edit_that_does_not_read_is_refused_by_name_as_before_and_the_file_restored_reads_again"),
    (deletion, "test_dl19_the_isolated_window_sends_the_v2_golden_requests"),
    (deletion, "test_dl20_the_integrated_window_sends_the_v2_golden_requests"),
    (golden, "test_jw13c_a_turn_reaches_the_cache_the_network_the_admission_and_the_stream_in_that_order"),
    (golden, "test_jw13d_the_two_hash_seeds_capture_the_same_bytes"),
)
BUDGET_S = {
    "test_on1_the_onion_is_on_as_shipped": 4.0,
    "test_on2_a_run_asks_the_conversations_own_model": 4.0,
    "test_on3_a_terminal_chat_runs_with_it_on[ch1]": 8.0,
    "test_on3_a_terminal_chat_runs_with_it_on[ch2]": 8.0,
    "test_on3_a_terminal_chat_runs_with_it_on[ch7]": 8.0,
    "test_on3_a_terminal_chat_runs_with_it_on[ch8]": 8.0,
    "test_on3_a_terminal_chat_runs_with_it_on[ch9]": 8.0,
    "test_on3_a_terminal_chat_runs_with_it_on[ch12]": 8.0,
    "test_on3_a_terminal_chat_runs_with_it_on[ch13]": 8.0,
    "test_on3_a_terminal_chat_runs_with_it_on[ch14]": 8.0,
    "test_on3_a_terminal_chat_runs_with_it_on[ap19]": 8.0,
    "test_on3_a_terminal_chat_runs_with_it_on[ap20]": 8.0,
    "test_on3_a_terminal_chat_runs_with_it_on[ap22]": 8.0,
    "test_on4_with_it_off_nothing_changes[ls1]": 5.0,
    "test_on4_with_it_off_nothing_changes[ls4]": 5.0,
    "test_on4_with_it_off_nothing_changes[ls5]": 5.0,
    "test_on4_with_it_off_nothing_changes[lm1]": 5.0,
    "test_on4_with_it_off_nothing_changes[jw32c]": 5.0,
    "test_on4_with_it_off_nothing_changes[dl19]": 10.0,
    "test_on4_with_it_off_nothing_changes[dl20]": 10.0,
    "test_on4_with_it_off_nothing_changes[jw13c]": 10.0,
    "test_on4_with_it_off_nothing_changes[jw13d]": 10.0,
}


def _off_text():
    shipped = oj.ONION_YAML.read_text(encoding="utf-8")
    assert shipped.count("\nenabled: true\n") == 1, "the one switch of the onion itself"
    return shipped.replace("\nenabled: true\n", "\nenabled: false\n")


def _run(case, **given):
    module, name = case
    held = getattr(module, name)
    held(**{key: given[key] for key in inspect.signature(held).parameters})


def _named(case):
    return case[1].split("_")[1]


def _onion(tmp_path, text=None):
    """The librarian from source, its file a copy in ``tmp_path``, beside which a ``local.yaml`` may be written."""
    loaded, restore = oj.open_window()
    path = tmp_path / "onion.yaml"
    path.write_text(text or oj.ONION_YAML.read_text(encoding="utf-8"), encoding="utf-8")
    for name in (oj.COMPOSER, oj.PEELS, oj.LIBRARIAN):
        loaded[name]._CONFIG = path
    return loaded[oj.LIBRARIAN], restore


def test_on1_the_onion_is_on_as_shipped(tmp_path):
    lib, restore = _onion(tmp_path)
    try:
        raw = yaml.safe_load(oj.ONION_YAML.read_text(encoding="utf-8"))
        held = lib.load_config()
        assert raw["enabled"] is True and held.enabled is True and lib.onion_enabled() is True
        assert held.keep_alive == str(raw["librarian"]["keep_alive"]) != "0", "resident for a run, let go at its end"
        assert held.model == str(raw["librarian"]["model"])
        assert held.min_new_turns == int(raw["librarian"]["min_new_turns"]) >= 1 and held.validate() == []
        for wrong in ({"min_new_turns": 0}, {"num_predict": 0}):
            assert oj.config(lib, **wrong).validate() != [], wrong
        assert lib.onion_enabled(path=tmp_path / "does-not-exist.yaml") is False, "an unreadable file is off, not on"
        (tmp_path / "local.yaml").write_text("onion:\n  enabled: false\n", encoding="utf-8")
        assert lib.onion_enabled() is False, "a machine turns it off in its own file"
        (tmp_path / "local.yaml").write_text("onion: [\n", encoding="utf-8")
        assert lib.onion_enabled() is True, "a local file that does not parse says nothing"
    finally:
        restore()


def test_on2_a_run_asks_the_conversations_own_model(tmp_path):
    lib, restore = _onion(tmp_path)
    try:
        shipped = lib.load_config()
        assert lib._run_config("c1").model == shipped.model, "no turn of it was counted here"
        said = [m for i in range(40) for m in (oj.typed(f"Question {i}? " + "word " * 300), oj.answer(f"Answer {i}."))]
        plan = oj.plan(lib, "c1", "And now?", wrap=lambda text, **_kw: text, model="local-9b.gguf", messages=said)
        assert plan.refusal is None
        held = lib._run_config("c1")
        assert held.model == "local-9b.gguf" and held.num_ctx == shipped.num_ctx, held
        assert lib._run_config("another").model == shipped.model
        asked = []
        lib._resolve_through_registry = lambda model: asked.append(model)
        lib.compose_window(plan)
        lib._curation_burst("c1")
        lib.close_onion("c1")
        assert asked and set(asked) == {"local-9b.gguf"}, asked
        (tmp_path / "local.yaml").write_text("onion:\n  librarian:\n    model: 'mine:4b'\n", encoding="utf-8")
        assert lib._run_config("c1").model == "mine:4b", "the machine's own name wins"
    finally:
        restore()


@pytest.mark.parametrize("case", ANSWERED, ids=_named)
def test_on3_a_terminal_chat_runs_with_it_on(case, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(chats._Conversations, "get_mirror_messages", chats._Conversations.get_context_messages,
                        raising=False)
    made = chats._onion_seam

    def seam(loaded, *args, **kw):
        # Its close was written before a session handed it the messages its store holds.
        held, lib, cfg, install = made(loaded, *args, **kw)
        close = held.close_onion
        held.close_onion = lambda cid, messages=None: close(cid)
        return held, lib, cfg, install

    monkeypatch.setattr(chats, "_onion_seam", seam)
    _run(case, monkeypatch=monkeypatch, tmp_path=tmp_path, capsys=capsys)


_OFF_CHILD = (
    "import _onion_off_golden as _held\n"
    "_opened = _held.isolate\n"
    "def _isolate(**kw):\n"
    "    loaded, restore = _opened(**kw)\n"
    "    for name in ('composer', 'peels', 'librarian'):\n"
    "        module = loaded.get('opti_oignon.memory.' + name)\n"
    "        if hasattr(module, '_CONFIG'):\n"
    "            module._CONFIG = __import__('pathlib').Path({path!r})\n"
    "    return loaded, restore\n"
    "_held.isolate = _isolate\n"
)


@pytest.mark.parametrize("case", OFF, ids=_named)
def test_on4_with_it_off_nothing_changes(case, monkeypatch, tmp_path, caplog):
    kept = tmp_path / "shipped_off"
    kept.mkdir()
    copy = kept / "onion.yaml"
    copy.write_text(_off_text(), encoding="utf-8")
    for module, name in ((switches, "_SHIPPED_ONION"), (machine, "_SHIPPED_ONION"), (config, "_ONION_YAML")):
        monkeypatch.setattr(module, name, copy)
    line = "sys.stdout.write("
    assert off_golden._CHILD.count(line) == 1
    monkeypatch.setattr(off_golden, "_CHILD", off_golden._CHILD.replace(line, _OFF_CHILD.format(path=str(copy)) + line))
    golden._captured.cache_clear()
    try:
        _run(case, monkeypatch=monkeypatch, tmp_path=tmp_path, caplog=caplog)
    finally:
        golden._captured.cache_clear()
