"""``oo code --empty``: an agent at work from nothing, in a workspace that holds nothing of the person's.

  * EM1 -- A FOLDER OF ITS OWN is made for what is kept, under the home, and nothing is asked of the folder the command
    is typed in; it goes when nothing was written there, and stays when anything was.
  * EM2 -- NOTHING OF THE PERSON'S IS REMOVED: a folder that was there before stays, empty or not, and a name taken in
    the same minute is not written into.
  * EM3 -- A FOLDER AND NOTHING ARE NOT ASKED TOGETHER, and the home folder's refusal says how to start from nothing.
  * EM4 -- FROM THE APP, NO FOLDER GIVEN MEANS THIS: one fixed command, from this PC alone.
  * EM6 -- THE TERMINAL'S WINDOW CLOSED IS AN END LIKE ANOTHER: the folder goes then too, where nothing was written.
  * EM7 -- A CHECK KEPT IN THE APP IS A PROJECT'S: an empty start does not run it, one typed on the line it does.
  * EM5 -- THE PAGE says what an empty start is, and lets it be opened with no folder.

Nothing is opened here, and the home is the test's own. Local-only.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _frontend import read  # noqa: E402
from test_oo_code_page_contracts import served  # noqa: E402, F401

BUDGET_S = {
    "test_em1_a_folder_of_its_own": 6.0,
    "test_em1b_the_program_is_told": 4.0,
    "test_em2_nothing_of_the_persons_is_removed": 4.0,
    "test_em3_a_folder_and_nothing_are_not_asked_together": 6.0,
    "test_em4_from_the_app_no_folder_means_this": 6.0,
    "test_em5_the_page": 1.0,
    "test_em6_the_window_closed_is_an_end": 15.0,
    "test_em7_a_check_kept_in_the_app_is_a_projects": 6.0,
}


@pytest.fixture
def home(tmp_path, monkeypatch):
    held = tmp_path / "home"
    held.mkdir()
    monkeypatch.setenv("HOME", str(held))
    return held


@pytest.fixture
def typed(home, monkeypatch):
    """The command typed in the home folder: ``(what it answered, the folder and the options the program was given)``."""
    from click.testing import CliRunner

    from opti_oignon.cli import beside, code
    from opti_oignon.cli import main as command

    ran = []
    monkeypatch.setattr(command, "_get_client", lambda _ctx: SimpleNamespace(get=lambda _path: {}))
    monkeypatch.setattr(command, "_get_config", lambda _ctx: SimpleNamespace(
        default_model="", api_url="http://127.0.0.1:1", color=False))
    monkeypatch.setattr(command, "sys", SimpleNamespace(stdin=SimpleNamespace(isatty=lambda: True), exit=sys.exit))
    monkeypatch.setattr(beside, "start_again", lambda _url: None)
    monkeypatch.setattr(code, "native_program", lambda: Path("/bin/true"))
    monkeypatch.chdir(home)

    def run(*words, writes=False, told=None):
        def native(_program, folder, _task, **how):
            assert folder.is_dir() and not list(folder.iterdir())
            ran.append((folder, how["empty"]))
            if told is not None:
                told.append(how["check"])
            if writes:
                (folder / "kept.py").write_text("x", encoding="utf-8")
            return 0

        monkeypatch.setattr(code, "run_native", native)
        return CliRunner().invoke(command.code, list(words), obj={}), ran

    return run


def test_em1_a_folder_of_its_own(home, typed):
    answer, ran = typed("--empty")
    assert answer.exit_code == 0, (answer.output, answer.exception)
    [(folder, empty)] = ran
    assert empty is True and folder.parent == home.resolve() / "oo-code"
    assert not (home / "oo-code").exists(), "an empty folder is left behind"
    answer, ran = typed("--empty", writes=True)
    assert answer.exit_code == 0 and (ran[-1][0] / "kept.py").read_text(encoding="utf-8") == "x"


def test_em1b_the_program_is_told(monkeypatch, tmp_path):
    from opti_oignon.cli import code

    started = []
    monkeypatch.setattr(code.subprocess, "run", lambda words, **_how: started.append(words) or SimpleNamespace(returncode=0))
    asked = {"model": "", "check": "", "verify": False, "whole": False, "tries": 1, "api_url": "u", "color": True}
    code.run_native(Path("/bin/true"), tmp_path, None, **asked, empty=True)
    code.run_native(Path("/bin/true"), tmp_path, None, **asked)
    assert ["--empty" in words for words in started] == [True, False]


def test_em2_nothing_of_the_persons_is_removed(home, monkeypatch):
    from opti_oignon.cli import code

    monkeypatch.setattr(code.time, "strftime", lambda _form: "now")
    (home / "oo-code" / "now").mkdir(parents=True)
    made = code.empty_folder()
    assert made == [home.resolve() / "oo-code" / "now-2"], "a folder that was there is taken for its own"
    code.leave_no_empty_folder(made)
    assert not made[0].exists() and (home / "oo-code" / "now").is_dir()
    made = code.empty_folder()
    (made[0] / "kept").write_text("x", encoding="utf-8")
    code.leave_no_empty_folder(made)
    assert (made[0] / "kept").is_file()


def test_em3_a_folder_and_nothing_are_not_asked_together(home, typed):
    (home / "project").mkdir()
    answer, ran = typed("--empty", f"--dir={home / 'project'}")
    assert answer.exit_code == 2 and "--dir" in answer.output and ran == []
    answer, ran = typed()
    assert answer.exit_code == 2 and "--empty" in answer.output and ran == []
    (home / "oo-code").write_text("a file of yours", encoding="utf-8")
    answer, ran = typed("--empty")
    assert answer.exit_code == 1 and ran == [] and (home / "oo-code").is_file()


def test_em4_from_the_app_no_folder_means_this(served, home):  # noqa: F811
    here = served.at()
    assert served.at("192.0.2.7").post("/api/oo-code/open", json={}).status_code == 403 and served.started == []
    for asked in ({}, {"folder": ""}, {"folder": "  "}):
        assert here.post("/api/oo-code/open", json=asked).json() == {"opened": ""}
        words, how = served.started.pop()
        assert words[5:] == ["code", "--empty"] and how["cwd"] == str(home.resolve())
    assert here.post("/api/oo-code/open", json={"folder": str(home)}).status_code == 422, "the home folder, named"


def test_em5_the_page():
    page = read("frontend/src/routes/(app)/(use)/oo-code/+page.svelte")
    assert "Leave it empty to start from nothing." in page and ": ' --empty'}`;" in page
    button = page[page.index('{#if opens}<Button type="submit"'):page.index("Open oo code</Button>")]
    assert "disabled" not in button


def test_em6_the_window_closed_is_an_end(home):
    import signal
    import subprocess

    before = signal.getsignal(signal.SIGHUP)
    said = f"""
import os, signal, sys
from types import SimpleNamespace
from pathlib import Path
os.environ["HOME"] = {str(home)!r}
sys.path[:] = {[str(Path(__file__).resolve().parents[1]), *sys.path]!r}
from opti_oignon.cli import beside, code, main as command
command._get_client = lambda _ctx: SimpleNamespace(get=lambda _path: {{}})
command._get_config = lambda _ctx: SimpleNamespace(default_model="", api_url="http://127.0.0.1:1", color=False)
command.sys = SimpleNamespace(stdin=SimpleNamespace(isatty=lambda: True), exit=sys.exit)
beside.start_again = lambda _url: None
code.native_program = lambda: Path("/bin/true")
def native(_program, folder, _task, **_how):
    print(folder, folder.is_dir(), flush=True)
    os.kill(os.getpid(), signal.SIGHUP)
    signal.pause()
code.run_native = native
command.code.main(["--empty"], obj={{}})
"""
    done = subprocess.run([sys.executable, "-B", "-c", said], cwd=home, capture_output=True, text=True, timeout=30,
                          check=False)
    assert "oo-code" in done.stdout and done.stdout.strip().endswith("True"), (done.stdout, done.stderr)
    assert done.returncode == 129, (done.returncode, done.stderr)
    assert not (home / "oo-code").exists(), "the window closed leaves an empty folder behind"
    assert signal.getsignal(signal.SIGHUP) is before


def test_em7_a_check_kept_in_the_app_is_a_projects(home, typed, monkeypatch):
    from opti_oignon.cli import code

    monkeypatch.setattr(code, "asked_in_app", lambda _client: {
        "model": "", "check": "pytest -q", "think": "", "verify": False, "colours": ""})
    told = []
    (home / "project").mkdir()
    for words in (["--empty"], ["--empty", "--check=make"], [f"--dir={home / 'project'}"]):
        answer, _ran = typed(*words, told=told)
        assert answer.exit_code == 0, (answer.output, answer.exception)
    assert told == ["", "make", "pytest -q"]
