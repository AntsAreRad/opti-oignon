"""``oo code`` starts as it was chosen in the app, and the app opens it on this PC alone.

  * OC1 -- A CHOICE IS ONE OF THOSE THERE ARE: anything else is refused whole, and left out where it is read.
  * OC2 -- THE COMMAND READS THEM, and what its own line says wins; a server that does not answer changes nothing.
  * OC3 -- IT OPENS FROM THIS PC ALONE, on a folder the command itself takes, by one fixed command that carries the
    folder as one word and none of the platform's secrets.
  * OC4 -- THE ROUTES ASK WHO IT IS.
  * OC5 -- THE PAGE shows no button from another device, keeps nothing the server refused, and is in the menu.
  * OC6 -- A FOLDER TOO LARGE IS STILL SAID (CO23 again), whatever the app chose for the command.

Nothing is opened here: the program that would start is recorded. Local-only.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _frontend import read  # noqa: E402

BUDGET_S = {
    "test_oc1_a_choice_is_one_of_those_there_are": 6.0,
    "test_oc2_the_command_reads_them": 6.0,
    "test_oc3_it_opens_from_this_pc_alone": 6.0,
    "test_oc4_the_routes_ask_who_it_is": 6.0,
    "test_oc5_the_page": 1.0,
    "test_oc6_a_folder_too_large_is_still_said": 6.0,
}

_NONE = {"model": "", "think": "", "check": "", "verify": False, "colours": "nord"}


@pytest.fixture
def served(monkeypatch):
    """The real routes on a store of the test's own: ``(client of a host, what is kept, what was started)``."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from opti_oignon.api import routes_oo_code as routes

    kept, started = {}, []

    def keep(key, value):
        kept[key] = value
        return True

    monkeypatch.setattr(routes, "config", SimpleNamespace(get_user_preference=kept.get, set_user_preference=keep))
    monkeypatch.setattr(routes, "CONFIG_AVAILABLE", True)
    monkeypatch.setattr(routes, "_terminal", lambda: ["/usr/bin/alacritty", "-e"])
    monkeypatch.setattr(routes, "subprocess", SimpleNamespace(
        DEVNULL=-3, Popen=lambda words, **how: started.append((words, how))))
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes._get_current_user] = lambda: {"id": 1}
    return SimpleNamespace(at=lambda host="127.0.0.1": TestClient(app, client=(host, 5000)), kept=kept, started=started,
                           app=app, routes=routes)


def test_oc1_a_choice_is_one_of_those_there_are(served):
    from opti_oignon import oo_code_choices as choices

    client = served.at()
    assert client.get("/api/oo-code").json() == {**_NONE, "opens": True}
    mine = {"model": "qwen3.5:9b", "think": "high", "check": "pytest -q", "verify": True, "colours": "terminal"}
    assert client.put("/api/oo-code", json=mine).json() == mine == served.kept["oo_code"]
    assert client.put("/api/oo-code", json={"think": "low"}).json() == {**mine, "think": "low"}
    for bad in ({"think": "forever"}, {"check": "a\nb"}, {"check": "\x1b[2J"}, {"model": "m" * 401}, {"verify": 1},
                {"colours": "red"}, {"shell": "sh"}, {"think": "off", "colours": ["nord"]}):
        assert client.put("/api/oo-code", json=bad).status_code == 422, bad
    assert served.kept["oo_code"] == {**mine, "think": "low"}, "a refused choice kept a part of it"
    # A file anyone's hand can be in: what is no choice is left out, the rest is read.
    served.kept["oo_code"] = {**mine, "check": "a\x07b", "think": 3, "more": "x"}
    assert client.get("/api/oo-code").json() == {**mine, "check": "", "think": "", "opens": True}
    for nothing in (None, [], "x", 4):
        assert choices.read(nothing) == _NONE


def test_oc2_the_command_reads_them(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from opti_oignon.cli import beside, code
    from opti_oignon.cli import main as command

    ran, said = [], {}

    class _Client:
        def get(self, path, **_more):
            if said.get("down"):
                raise code.CLIClientError("no answer")
            assert path == "/api/oo-code"
            return said["choices"]

    def native(_program, folder, task, **how):
        import os
        ran.append((folder, task, {name: how[name] for name in ("model", "check", "think", "verify")},
                    os.environ.get("OO_CODE_COLOURS")))
        return 0

    monkeypatch.setattr(command, "_get_client", lambda _ctx: _Client())
    monkeypatch.setattr(command, "_get_config", lambda _ctx: SimpleNamespace(
        default_model="", api_url="http://127.0.0.1:1", color=False))
    monkeypatch.setattr(command, "sys", SimpleNamespace(stdin=SimpleNamespace(isatty=lambda: True), exit=sys.exit))
    monkeypatch.setattr(beside, "start_again", lambda _url: None)
    monkeypatch.setattr(code, "native_program", lambda: Path("/bin/true"))
    monkeypatch.setattr(code, "chosen_project", lambda root, _whole: root)
    monkeypatch.setattr(code, "run_native", native)

    def run(*words):
        monkeypatch.delenv("OO_CODE_COLOURS", raising=False)
        answer = CliRunner().invoke(command.code, [f"--dir={tmp_path}", *words], obj={})
        assert answer.exit_code == 0, (answer.output, answer.exception)
        return ran[-1][2:]

    said["choices"] = {"model": "small", "think": "high", "check": " make test ", "verify": True, "colours": "terminal"}
    chosen = {"model": "small", "check": "make test", "think": "high", "verify": True}
    assert run() == (chosen, "terminal")
    assert run("--model=big", "--think=off", "--check=pytest -q") == (
        {"model": "big", "check": "pytest -q", "think": "off", "verify": True}, "terminal")
    said["choices"] = {**said["choices"], "colours": "nord", "check": "a\nb"}
    assert run() == ({**chosen, "check": ""}, None)
    said["down"] = True
    assert run() == ({"model": "", "check": "", "think": "", "verify": False}, None)


def test_oc3_it_opens_from_this_pc_alone(served, tmp_path, monkeypatch):
    project = tmp_path / "a project; echo $(id) -e x"
    project.mkdir()
    (tmp_path / "file").write_text("x", encoding="utf-8")
    from opti_oignon.process_secrets import SECRET_NAMES, withheld
    for name in SECRET_NAMES:
        monkeypatch.setenv(name, "not for a child")
    here, away = served.at(), served.at("192.0.2.7")
    assert away.get("/api/oo-code").json()["opens"] is False
    assert away.post("/api/oo-code/open", json={"folder": str(project)}).status_code == 403
    for refused in (str(Path.home()), "/", str(tmp_path / "file"), str(tmp_path / "none"), "project", "../x"):
        assert here.post("/api/oo-code/open", json={"folder": refused}).status_code == 422, refused
    assert served.started == []
    assert here.post("/api/oo-code/open", json={"folder": str(project), "task": "rm -rf /"}).json() == {"opened": str(project)}
    [(words, how)] = served.started
    assert words[:3] == ["/usr/bin/alacritty", "-e", sys.executable] and words[3] == "-c"
    assert words[5:] == ["code", f"--dir={project}"] and "rm -rf" not in " ".join(words)
    assert "shell" not in how and how["cwd"] == str(project) and how["start_new_session"] is True
    assert not [name for name in how["env"] if withheld(name)]
    monkeypatch.setattr(served.routes, "_terminal", lambda: None)
    assert here.post("/api/oo-code/open", json={"folder": str(project)}).status_code == 503
    assert here.get("/api/oo-code").json()["opens"] is False


def test_oc4_the_routes_ask_who_it_is(served):
    served.app.dependency_overrides.clear()
    served.app.dependency_overrides[served.routes._get_current_user] = _nobody
    client = served.at()
    assert [client.get("/api/oo-code").status_code, client.put("/api/oo-code", json={}).status_code,
            client.post("/api/oo-code/open", json={"folder": "/tmp"}).status_code] == [401, 401, 401]
    assert served.started == []


def _nobody():
    from fastapi import HTTPException
    raise HTTPException(status_code=401, detail="who")


def test_oc5_the_page():
    page = read("frontend/src/routes/(app)/(use)/oo-code/+page.svelte")
    assert '{#if opens}<Button type="submit"' in page and page.count("openOoCode(") == 1
    refusal = page[page.index("async function choose("):page.index("const chosen = ")]
    assert "await load();" in refusal[refusal.index("} catch"):], "a refused choice stays on the page"
    assert "What is written to your folder is always asked about." in page
    menu, icons = read("frontend/src/lib/nav/destinations.ts"), read("frontend/src/lib/ds/icons.ts")
    assert "{ id: 'oo-code', label: 'oo code', href: '/oo-code', space: 'use', icon: 'terminal', ready: true }," in menu
    assert "\n\tterminal: [" in icons


def test_oc6_a_folder_too_large_is_still_said(tmp_path, monkeypatch):
    import test_oo_code_contracts as command
    import test_sheet_style_contracts as sheet

    sheet._again(command, "test_co23_a_folder_too_large_says_what_weighs_and_which_projects_it_holds", {
        "    class Full(_Server):\n": "    class Full(_Server):\n        def get(self, path, **more):\n"
                                     "            return {} if path == \"/api/oo-code\" else super().get(path, **more)\n\n"})(
        tmp_path, monkeypatch)
