#!/usr/bin/env python3
"""Contracts for what ``oo code`` says of a task whose check passed: what the
check saw of it, and what nothing observed.

  * IM1 -- a check that passes without the change too is said not to show the
    work; one that fails without it, and passes again with it, is said to hold.
  * IM2 -- a file the check passes without is named, the others are not.
  * IM3 -- a check that passes only with its own files changed, tests, settings
    or script, is said so; so is work that only the task's own tests see.
  * IM4 -- a file that must stay as it is fails the attempt when it moved, by
    the agent or by the check, with no check set too, and in the next tasks.
  * IM5 -- what could not be looked at is "not observed", never "held": no
    check, a slow one, one that fails elsewhere or answers two ways, a copy
    changed since.
  * IM6 -- the trials leave the copy as the task left it, through a link too,
    and a name or an output cannot write a row.
  * IM7 -- the next tasks are told what was observed, on the answer it is
    about, and the look can be turned off.
  * IM8 -- both programs run the one script and say the same rows.
  * IM9 -- a name to keep that holds nothing is said, and never "held"; a
    pattern is read as one, a name with brackets as itself.
  * IM10 -- the sandbox as shipped accepts every command of the look, and its
    answer stays under what the sandbox returns, however many files moved.
  * IM11 -- a program of Python run in the sandbox leaves no cache among the changes to write back.
  * IM12 -- nor do pytest, ruff and mypy.
  * IM13 -- no command of the sandbox reads what is typed where the server runs.
  * IM14 -- an editor, which would wait for a keyboard until its time is up, is answered at once wherever the command
    calls it: the agent is told what reads and changes a file here.

Local-only (the public distribution ships no tests).
"""

import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from opti_oignon import sandbox_manager as sm
from opti_oignon.cli import code as C

REPO = Path(__file__).resolve().parents[1]
CHECK = "python3 -B -m unittest -q"
WAS = {"add.py": "def add(a, b):\n    return a - b\n", "notes.md": "Adds.\n", "keep/me.txt": "mine\n",
       "test_add.py": "import unittest\nfrom add import add\n\nclass T(unittest.TestCase):\n"
                      "    def test_two(self):\n        self.assertEqual(add(2, 2), 4)\n"}
FIXED = "def add(a, b):\n    return a + b\n"
HOLDS = "Held: the check fails without this change, and passes with it."
CONFIG = sm._load_config()
ALLOWED = sm.CommandValidator(CONFIG)


class _Workspace:
    """A server whose shell is a real one, over a real copy; ``runs`` are the agent's, one a run."""

    def __init__(self, place, runs):
        self.place, self.runs, self.asked, self.shells, self.says = place, list(runs), [], [], "It is fixed."

    def post(self, path, body=None, **_kwargs):
        self.asked.append((path, body))
        if path == "/api/agent/run" and self.runs:
            self.runs.pop(0)(self.place / "p")
        if path == "/api/sandbox/execute":
            command = body["arguments"]["command"]
            self.shells.append(command)
            allowed, why = ALLOWED.validate(command)
            if not allowed:
                return {"result": f"BLOCKED: {why}"}
            done = subprocess.run(["bash", "-c", command], cwd=self.place, capture_output=True, text=True, check=False)
            return {"result": done.stdout[:CONFIG.max_output_bytes]}
        return {}

    def get(self, path, **_params):
        if path == "/api/agent/status":
            return {"running": False, "rounds": 1, "stop_reason": "done"}
        return {"entries": [{"path": "p/add.py", "kind": "modified"}]} if path.endswith("/diff") else {"pending": []}

    def follow_agent(self, on_event, ready, closing):
        on_event({"kind": "done", "data": {"final_text": self.says}})
        ready.set()


def _write(files):
    def run(copy):
        for name, words in files.items():
            path = copy / name
            if words is None:
                path.unlink()
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(words, encoding="utf-8")
    return run


def _open(tmp_path, *runs, was=None, check=CHECK, **more):
    folder = tmp_path / "mine" / "p"
    folder.mkdir(parents=True)
    _write({**WAS, **(was or {})})(tmp_path / "p")
    server, said = _Workspace(tmp_path, runs), []
    session = C.CodeSession(server, folder, color=False, say=said.append, confirm=lambda _q: False, pause=0.0,
                            check=check, **more)
    session.session, session.conversation = "s1", "c1"
    return session, server, said


def _rows(said):
    return [row for row in said if row.startswith(("Held: ", "Not observed: "))]


def test_im1_a_check_that_saw_nothing_is_said_to(tmp_path):
    session, _server, said = _open(tmp_path / "a", _write({"add.py": FIXED}))
    assert session.work("Fix it") == "done"
    assert _rows(said) == [HOLDS]
    session, _server, said = _open(tmp_path / "e", _write({"add.py": FIXED}), check="true")
    session.work("Fix it")
    assert _rows(said) == ["Not observed: the check passes in an empty folder too, so it does not look at the copy "
                           "it runs in."]
    session, _server, said = _open(tmp_path / "b", _write({"add.py": FIXED}), check="python3 -B -m py_compile add.py")
    assert session.work("Fix it") == "done"
    assert _rows(said) == ["Not observed: the check passes without this change too, so it does not show the work."]
    session, _server, said = _open(tmp_path / "c", lambda _copy: None, was={"add.py": FIXED})
    session.work("Fix it")
    assert _rows(said) == ["Not observed: this task changed no file."]


def test_im2_a_file_the_check_did_not_see_is_named(tmp_path):
    new = {"add.py": "from plus import plus as add\n", "plus.py": "def plus(a, b):\n    return a + b\n",
           "notes.md": "Adds two numbers.\n", "spare.py": "x = 1\n", "keep/me.txt": None}
    session, _server, said = _open(tmp_path, _write(new))
    session.work("Fix it")
    rows = _rows(said)
    assert rows[0].startswith("Held: the check fails without") and len(rows) == 2, rows
    assert rows[1] == "Not observed: the check passes without the change to: keep/me.txt, notes.md, spare.py"


def test_im3_a_check_changed_to_pass_is_said_so(tmp_path):
    def rows(name, new, **more):
        session, _server, said = _open(tmp_path / name, _write(new), **more)
        assert session.work("Fix it") == "done"
        return _rows(said)

    easy = WAS["test_add.py"].replace("4", "0")
    changed = "Not observed: the check passes only with its own files as this task changed them: "
    assert rows("a", {"test_add.py": easy}) == [
        "Not observed: this task changed only files that say what the check does: test_add.py"]
    assert changed + "test_add.py" in rows("b", {"test_add.py": easy.replace("0)", "5)"),
                                                 "add.py": "def add(a, b):\n    return 5\n"})
    more = WAS["test_add.py"] + "\n    def test_one(self):\n        self.assertEqual(add(1, 0), 1)\n"
    assert rows("c", {"test_add.py": more, "add.py": FIXED}) == [
        HOLDS, "Held: the check also passes with its own files as they were before this task: test_add.py"]
    # The old tests see nothing of a new function: only the ones the task wrote do.
    twice = WAS["test_add.py"].replace("add(2, 2)", "add.twice(2)").replace("from add import add", "import add")
    assert rows("d", {"add.py": FIXED + "\ndef twice(a):\n    return add(a, a)\n", "tests/__init__.py": "",
                      "tests/test_twice.py": twice}, was={"add.py": FIXED}) == [
        HOLDS, "Not observed: only the check's own files that this task wrote see its work: "
               "tests/__init__.py, tests/test_twice.py"]
    # What says what the check does is the check's own too: a target, a script, a setting that hides a failure.
    for name, own, was, now, check in (
            ("make", "Makefile", "test:\n\tpython3 -B -m unittest -q\n", "test:\n\ttest -f new.py\n", "make test"),
            ("script", "go.sh", CHECK + "\n", "test -f new.py\n", "sh go.sh"),
            ("new", "setup.cfg", None, "x\n", f"test -f setup.cfg && test -f new.py || {CHECK}")):
        said = rows(name, {own: now, "new.py": "x = 1\n"}, was={own: was} if was else {}, check=check)
        assert changed + own in said, said
    # A program the check runs by its name may be the work, or what judges it: both are said.
    both = "Not observed: whether this file is the work or what judges it, for the check names it: "
    for name in ("checkout.py", "latest.py"):
        assert rows(name, {name: "x = 2\n"}, was={name: "x = 1\n"}, check=f"grep -q 2 {name}") == [HOLDS, both + name]
    assert rows("verify", {"verify.py": ""}, was={"verify.py": "raise SystemExit(1)\n"},
                check="python3 ./verify.py") == [HOLDS, both + "verify.py"]
    assert changed + "ruff.toml" in rows("lint", {"ruff.toml": "ignore\n", "new.py": "x = 1\n"},
                                         check="grep -qs ignore ruff.toml && test -f new.py")
    # The old test cannot be put back through the link that took its folder: nothing is said to hold for it.
    def linked(copy):
        _write({"n": "b", "suite/cases.py": "", "t/test_a.py": None})(copy)
        (copy / "t").rmdir()
        (copy / "t").symlink_to("suite")
    session, _server, said = _open(tmp_path / "linked", linked,
                                   was={"n": "a", "t/test_a.py": "assert open('n').read() == 'a'\n"},
                                   check="ls t/*.py && for f in t/*.py; do python3 -B $f || exit 1; done")
    session.work("Fix it")
    assert not any(row.startswith("Held: the check also") for row in _rows(said)), said


@pytest.mark.parametrize("named", ["keep", "keep/me.txt", "./keep/", "**/*.txt"])
def test_im4_what_must_stay_stays(tmp_path, named):
    moved, back = _write({"keep/me.txt": "yours\n", "add.py": FIXED}), _write({"keep/me.txt": "mine\n"})
    for check in (CHECK, ""):
        session, server, said = _open(tmp_path / (check[:1] or "none"), moved, back, check=check, keep=[named])
        assert session.work("Fix it") == "done"
        asked = [body for path, body in server.asked if path == "/api/agent/run"]
        assert len(asked) == 2 and asked[0]["documents"][0]["content"] == named
        assert "keep/me.txt" in asked[1]["documents"][-1]["content"]
        assert "must stay as they are" in asked[1]["documents"][-1]["name"]
        assert f"Held: stayed as it was: {named}" in said
    session, _server, said = _open(tmp_path / "never", moved, check="", keep=[named])
    assert session.work("Fix it") == "check_failed" and not _rows(said)
    # What a failed task left moved is not what the next one starts from.
    assert session.work("Another") == "check_failed" and not _rows(said)


def test_im4_the_check_and_the_mode_move_a_file_too(tmp_path):
    for name, run, check in (("check", lambda _copy: None, "echo x >> keep/me.txt"),
                             ("mode", lambda copy: (copy / "keep/me.txt").chmod(0o755), ""),
                             ("empty", lambda copy: (copy / "keep/new").mkdir(), ""),
                             ("away", lambda copy: (copy / "node_modules").mkdir(), "")):
        keep = ["."] if name == "away" else ["keep"]
        session, _server, said = _open(tmp_path / name, run, check=check, keep=keep)
        assert session.work("Fix it") == "check_failed" and not _rows(said), (name, said)


def test_im4_a_test_run_and_an_undo_move_nothing(tmp_path):
    session, _server, said = _open(tmp_path / "caches", _write({"add.py": FIXED}),
                                   was={"tests/test_b.py": "import add\n"},
                                   check="cd tests && PYTHONPATH=.. env -u PYTHONDONTWRITEBYTECODE python3 -c 'import test_b'",
                                   keep=["tests"])
    assert session.work("Fix it") == "done" and (tmp_path / "caches/p/tests/__pycache__").is_dir()
    assert "Held: stayed as it was: tests" in said

    def open_to_a_group(copy):
        _write({"add.py": FIXED})(copy)
    (tmp_path / "undo/p/keep").mkdir(parents=True)
    (tmp_path / "undo/p/keep/me.txt").touch()
    (tmp_path / "undo/p/keep/me.txt").chmod(0o664)
    session, _server, said = _open(tmp_path / "undo", open_to_a_group, open_to_a_group, keep=["keep"])
    assert session.work("Fix it") == "done" and session.undo() and session.work("Fix it") == "done"
    assert said.count("Held: stayed as it was: keep") == 2, said
    # A link that is kept holds what it leads to.
    def through(copy):
        (copy / "keep/me.txt").write_text("yours\n", encoding="utf-8")
    session, _server, said = _open(tmp_path / "link", through, check="", keep=["docs"])
    (tmp_path / "link/p/docs").symlink_to("keep")
    assert session.work("Fix it") == "check_failed" and not _rows(said)


def test_im5_what_was_not_looked_at_is_never_held(tmp_path, monkeypatch):
    def rows(name, check=CHECK, run=None, **more):
        session, _server, said = _open(tmp_path / name, run or _write({"add.py": FIXED}), check=check, **more)
        C.converse(session, "Fix it", lambda: None)
        assert not [row for row in said if row.startswith("Held")], said
        return _rows(said)

    assert "no check is set" in rows("none", "")[0]
    monkeypatch.setattr(C, "_CONTRACT_TIME", 1)
    assert "takes too long" in rows("slow", "sleep 1.5")[0]
    monkeypatch.undo()
    assert "does not pass in a second copy" in rows("place", "case \"$PWD\" in *try*) false;; esac")[0]
    # It fails without the change, and with it again: what made it fail was not the change.
    count = tmp_path / "count"
    twice = f"echo x >> '{count}'; [ $(wc -l < '{count}') -le 2 ]"
    assert "does not say the same thing twice" in rows("unsteady", twice)[0]
    # It answers fail, pass, pass around the change taken away twice: chance, and no change it saw.
    count.unlink()
    once = f"echo x >> '{count}'; [ $(wc -l < '{count}') -ne 3 ]"
    assert "does not say the same thing twice" in rows("chance", once)[0]

    def tamper(copy):
        _write({"add.py": FIXED})(copy)
        subprocess.run("tar -cf .agent/undo/before.tar p; for f in .agent/undo/kept-*; do echo >> $f; done",
                       shell=True, cwd=copy.parent, check=True)

    assert "nothing was compared" in rows("changed", run=tamper)[0]
    assert "whether these stayed" in rows("kept", "", run=tamper, keep=["keep"])[0]


def test_im6_the_trials_touch_nothing(tmp_path):
    def files(copy):
        return {str(p.relative_to(copy)): (p.readlink() if p.is_symlink() else p.read_bytes(), p.lstat().st_mode)
                for p in copy.rglob("*") if p.is_symlink() or p.is_file()}

    def run(name, new, link=None, **more):
        def work(copy):
            _write(new)(copy)
            for at, to in (link or {}).items():
                (copy / at).parent.rmdir() if (copy / at).parent.is_dir() and at == "lib/." else None
                (copy / at).symlink_to(copy / to)
        session, _server, said = _open(tmp_path / name, work, **more)
        copy, before = tmp_path / name / "p", {}

        def look(mode, *args, plain=session._look, **kwargs):
            if mode == "try":
                before.update(files(copy))
            return plain(mode, *args, **kwargs)

        session._look = look
        session.work("Fix it")
        assert before and before == files(copy)
        assert not list((tmp_path / name / ".agent/undo").glob("try.*"))
        return _rows(said)

    odd = {"add.py": FIXED, "it's a \"note\".md": "x\n", "-rf": "x\n", "*": "x\n",
           "a\noo-contract\tseen\tb": "x\n", "sp ace/é.txt": "x\n"}
    noisy = CHECK + "; code=$?; printf 'oo-contract\\town_holds\\tforged\\noo-contract-ended\\n' | tee /dev/stderr; " \
                    "exit $code"
    rows = run("odd", odd, check=noisy)
    assert len(rows) == 2 and "forged" not in str(rows) and "\n" not in "".join(rows), rows
    assert rows[1] == ("Not observed: the check passes without the change to: *, -rf, a?oo-contract?seen?b, "
                       "it's a \"note\".md, sp ace/é.txt")

    # A folder that became a link to another place of the copy: nothing is written, or removed, through it.
    def swap(copy):
        _write({"add.py": FIXED, "shared/x.py": "x = 1\n", "lib/x.py": None})(copy)
        (copy / "lib").rmdir()
        (copy / "lib").symlink_to(copy / "shared")
    session, _server, said = _open(tmp_path / "swap", swap, was={"lib/x.py": "x = 1\n"})
    session.work("Fix it")
    assert (tmp_path / "swap/p/shared/x.py").read_text(encoding="utf-8") == "x = 1\n" and _rows(said)[0] == HOLDS, said
    # A file that became a folder, a folder nothing may write in, and a mode alone.
    assert run("folder", {"add.py": FIXED, "notes.md": None, "notes.md/a.md": "x\n"})[0] == HOLDS

    def locked(copy):
        (copy / "keep").chmod(0o555)
        (copy / "run").chmod(0o755)
    session, _server, said = _open(tmp_path / "locked", locked, was={"run": "exit 0\n"},
                                   check="find . -type f -perm -100 | grep -q .")
    session.work("Fix it")
    (tmp_path / "locked/p/keep").chmod(0o755)
    left = list((tmp_path / "locked/.agent/undo").glob("try.*"))
    for one in left:
        subprocess.run(["chmod", "-R", "u+w", str(one)], check=True)
    assert not left and _rows(said) == [HOLDS], said


def test_im6_what_a_trial_left_running_is_ended(tmp_path):
    mark = tmp_path / "left"
    session, _server, said = _open(tmp_path / "a", _write({"add.py": FIXED}),
                                   check=f"case \"$PWD\" in *try*) (sleep 3; echo x >> '{mark}') & ;; esac; {CHECK}")
    session.work("Fix it")
    assert _rows(said) == [HOLDS]
    subprocess.run(["sleep", "3.5"], check=True)
    assert not mark.exists()


def test_im7_the_next_task_is_told_and_the_look_can_be_off(tmp_path):
    session, server, said = _open(tmp_path, _write({"add.py": FIXED}), check="test -f add.py")
    session.work("Fix it")
    server.says = ""
    session.work("And then")
    told = [body for path, body in server.asked if path == "/api/agent/run"][1]["documents"][0]["content"]
    assert "It is fixed.\n\nLooked at after this answer:\nNot observed: the check passes without" in told
    # A run that said nothing adds no line to an answer that is not its own.
    assert session.told[-1][1].count("Looked at") == 1
    del said[:]
    typed = iter(["/contract", "/keep keep", "/keep", "/keep off"])
    C.converse(session, None, lambda: next(typed, None))
    assert said == ["The look at what the check saw is off.", "Must stay as they are: keep",
                    "Must stay as they are: keep", "Nothing is held to stay as it is."], said
    del server.shells[:], said[:]
    session.work("Fix it")
    assert not any("MODE=" in command for command in server.shells) and not _rows(said)


def test_im8_both_programs_say_the_same():
    rust = (REPO / "rust/oo_code/src/contract.rs").read_text(encoding="utf-8")
    assert "opti_oignon/cli/contract.sh" in rust and f"const TIME: u32 = {C._CONTRACT_TIME};" in rust
    assert re.findall(r'\("(\w+)", "(.*)"\),', rust) == list(C._CONTRACT_SAID)
    names = [("blind", f"{n}.py") for n in range(9)] + [("more:blind", "4")]
    assert C.contract_rows(names) == [
        "Not observed: the check passes without the change to: 0.py, 1.py, 2.py, 3.py, 4.py, 5.py and 7 more"]
    script = (REPO / "opti_oignon/cli/contract.sh").read_text(encoding="utf-8")
    told = set(re.findall(r"\btell (\w+)", script)) | set(re.findall(r"\bword=(\w+)", script))
    assert told - {"moved", "marked", "listed", "nothing"} == {word for word, _ in C._CONTRACT_SAID}


def test_im9_a_name_that_holds_nothing_is_said(tmp_path, capsys):
    outside = str(tmp_path / "p/keep")
    wrong = ["kep", outside, "../p/keep", "p/keep", "*.lock"]
    session, server, said = _open(tmp_path, _write({"app/[id]/page.tsx": "new\n"}), check="",
                                  was={"app/[id]/page.tsx": "old\n"}, keep=[*wrong, "app/[id]"])
    assert session.work("Fix it") == "check_failed" and not _rows(said)
    held = capsys.readouterr().err
    assert held.count("Not held: ") == len(wrong) and list(session.kept) == ["app/[id]"], held
    typed = iter(["/keep off", "/keep nope"])
    C.converse(session, None, lambda: next(typed, None))
    assert said[-1] == "Nothing is held to stay as it is."


def test_im10_the_sandbox_as_shipped_takes_the_look(tmp_path):
    many = {f"src/{'long' * 20}{n}.py": "x\n" for n in range(1500)}
    session, server, said = _open(tmp_path, _write({name: "y\n" for name in many}), was=many, check="",
                                  keep=["src", "keep"])
    assert session.work("Fix it") == "check_failed"
    last = [body for path, body in server.asked if path == "/api/agent/run"][-1]["documents"][-1]["content"]
    assert last.strip().endswith("and 1480 more"), last[-200:]
    session, server, said = _open(tmp_path / "b", _write({"add.py": FIXED}), keep=["keep"])
    session.work("Fix it")
    modes = [re.search(r"MODE=(\w+)", command) for command in server.shells]
    assert {found[1] for found in modes if found} == {"mark", "list", "kept", "try"}
    refused = [why for allowed, why in map(ALLOWED.validate, server.shells) if not allowed]
    assert not refused, refused
    # What the check says and what a kept name says are never read as one command.
    session, _server, said = _open(tmp_path / "c", _write({"src/http/a": "y\n"}), was={"src/http/a": "x\n"},
                                   check="test exec && true", keep=["src/http"])
    session.hold()
    assert list(session.kept) == ["src/http"]
    # The same words from the built program: only what comes before the script differs.
    assert "`" not in C._CONTRACT.read_text(encoding="utf-8")


def test_im11_a_run_of_python_leaves_no_cache_to_write_back(tmp_path):
    from opti_oignon import sandbox_manager as M

    if not M._detect_bwrap()[0]:
        pytest.skip("no bubblewrap here")
    (tmp_path / "add.py").write_text(FIXED, encoding="utf-8")
    work = "python3 -c 'import add' && python3 -m py_compile add.py && python3 -c 'import add; print(add.__cached__)'"
    done = subprocess.run(M._build_bwrap_command(work, str(tmp_path), M.SandboxConfig()), capture_output=True,
                          text=True, check=False)
    assert done.returncode == 0 and "pycache" in done.stdout, done
    assert not list(tmp_path.rglob("*.pyc"))


def test_im12_a_run_of_the_tests_leaves_no_cache_to_write_back(tmp_path):
    from opti_oignon import sandbox_manager as M

    if not M._detect_bwrap()[0]:
        pytest.skip("no bubblewrap here")
    (tmp_path / "test_add.py").write_text("def test_add():\n    assert 1 + 1 == 2\n", encoding="utf-8")
    work = 'python3 -m pytest -q test_add.py; echo "$PYTEST_ADDOPTS $RUFF_CACHE_DIR $MYPY_CACHE_DIR"; ls -A .agent/cache'
    done = subprocess.run(M._build_bwrap_command(work, str(tmp_path), M.SandboxConfig()), capture_output=True,
                          text=True, check=False)
    # In the folder of the workspace that is never written back, where the next command finds them again.
    assert "cache/pytest /workspace/.agent/cache/ruff /workspace/.agent/cache/mypy" in done.stdout, done
    if "No module named pytest" not in done.stderr:
        assert "1 passed" in done.stdout and done.stdout.splitlines()[-1] == "pytest", done
        assert (tmp_path / ".agent/cache/pytest/v/cache/nodeids").is_file(), done
    assert {one.name for one in tmp_path.iterdir()} <= {"test_add.py", ".agent"}


def test_im13_no_command_reads_the_keyboard_of_the_server(tmp_path):
    from opti_oignon import sandbox_manager as M

    # A server started by hand holds the terminal it was started from: what is typed there is no command's to read.
    work = ("import sys, threading; sys.path.insert(0, sys.argv[1]); from opti_oignon import sandbox_manager as M; "
            "held = object.__new__(M.SandboxManager); held._lock, held._stopped, held._sessions = threading.RLock(), {}, {}; "
            "print(repr(held._spawn_tracked(['cat'], timeout=5).stdout))")
    done = subprocess.run([sys.executable, "-B", "-c", work, str(Path(M.__file__).resolve().parents[1])],
                          input="a passphrase", capture_output=True, text=True, check=False, timeout=60, cwd=tmp_path)
    assert done.returncode == 0 and done.stdout.strip().splitlines()[-1] in ("''", "b''"), done


def test_im14_an_editor_is_not_waited_for(tmp_path, monkeypatch):
    from opti_oignon import sandbox_manager as M

    if not M._detect_bwrap()[0]:
        pytest.skip("no bubblewrap here")
    (tmp_path / "a.py").write_text("one\n", encoding="utf-8")

    def ran(command):
        return subprocess.run(M._build_bwrap_command(command, str(tmp_path), M.SandboxConfig()), capture_output=True, text=True,
                              check=False, stdin=subprocess.DEVNULL, timeout=8)

    for command in ("view a.py", "cd /workspace\nview a.py", "if true; then vim a.py; fi", "TERM=dumb vi a.py", "cat a.py | view -",
                    "sh -c 'nvim a.py'"):
        done = ran(command)
        assert done.returncode == 1 and "waits for a keyboard" in done.stderr and "str_replace" in done.stderr, (command, done)
    # What only speaks of one is run, and so is one that is told what to do.
    done = ran("cat > notes.md <<'EOF'\nPick an editor (vim or nano), then view(x).\nEOF\necho view a.py; cat notes.md")
    assert (done.returncode, done.stderr) == (0, "") and "(vim or nano)" in done.stdout, done
    if ran("test -x /usr/bin/vim").returncode == 0:
        assert "IMproved" in ran("vim --version").stdout
        done = ran("vim -Nu NONE -es -c '%s/one/two/' -c wq a.py")
        assert (tmp_path / "a.py").read_text(encoding="utf-8") == "two\n", done
        done = ran("printf '%s\\n' '%s/two/three/' wq | vim -Nu NONE -es a.py")
        assert (tmp_path / "a.py").read_text(encoding="utf-8") == "three\n", done
    # The stand-in gone, a command runs as before.
    monkeypatch.setattr(M, "_EDITOR_STAND_IN", str(tmp_path / "gone"))
    assert ran("echo there").stdout == "there\n"
