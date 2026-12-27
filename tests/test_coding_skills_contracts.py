#!/usr/bin/env python3
"""Contracts for the way of coding a run's model is given, and the coding skills that come with the program.

  * CS1 -- a run that can write is told, briefly, how code is written here; one that only reads is not.
  * CS2 -- each skill is whole and short, and names no tool a run does not have; the wheel carries them all.
  * CS3 -- a skill is named from a closed list, or is one the person's own registry admits; its text is given whole,
    and anything else is refused before the run starts.
  * CS4 -- the model can read a shipped skill itself; the person's own skill of the same name, once admitted, is the
    one it reads and the one a task is given.
  * CS6 -- in a run, a list or a search names the shipped ones and when each is right, whatever words it used.
  * CS5 -- ``/skill NAME TASK`` gives that one task its skill, and ``/skill`` lists them, in both programs.

Local-only (the public distribution ships no tests).
"""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import tomllib

from opti_oignon.agent import briefing, coding, plan, skills, tools
from opti_oignon.api import routes_agent as R
from opti_oignon.cli import code as C

ROOT = Path(coding.__file__).parents[2]


def test_cs1_a_run_that_writes_is_told_how():
    for mode in ("daily", "bulbe"):
        said = briefing.card(tools.build_tool_set(mode), rounds=5)
        assert coding.CORE in said and len(coding.CORE.split()) <= 220
    reading = plan.reading_tools(tools.build_tool_set("daily"))
    assert coding.CORE not in briefing.card(reading, rounds=5, plan=True)
    # The skills are named only where the model can open them.
    assert "fix-bug" in briefing.card(tools.build_tool_set("daily"), rounds=5)
    bulbe = tools.build_tool_set("bulbe")
    assert ("fix-bug" in briefing.card(bulbe, rounds=5)) == (tools.TOOL_MANAGE_SKILLS in bulbe.names)


def test_cs2_each_skill_is_whole_and_short():
    kept = {path.stem for path in (Path(coding.__file__).parent / "coding_skills").glob("*.md")}
    assert set(coding.NAMES) == kept and len(kept) == 6
    for name in coding.NAMES:
        text = coding.text(name)
        assert text.startswith(f"# {name}\n") and len(text.split()) <= 240, name
        assert re.findall(r"^## (.*)$", text, re.M) == ["When to Use", "Procedure", "Pitfalls", "Verification"], name
        assert text.isascii() and coding.when(name) in text and "\n" not in coding.when(name), name
    declared = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert declared["tool"]["setuptools"]["package-data"]["opti_oignon.agent"] == ["coding_skills/*.md"]


def _registry(tmp_path, *names, source="manual"):
    registry = skills.SkillRegistry(tmp_path / "skills")
    for name in names:
        registry.add(name, "mine", "## When to Use\nMine.\n\n## Procedure\n1. My own way.\n", source=source, status="published")
    return registry


def test_cs3_a_skill_is_one_of_the_list_or_one_admitted(tmp_path, monkeypatch):
    seen = {}

    def run(**given):
        seen["prompt"] = given["system_prompt"]
        return SimpleNamespace(stop_reason="done", rounds=1)

    monkeypatch.setattr(R.agent_loop, "run", run)
    registry = _registry(tmp_path, "my-way")

    def start(name):
        seen.clear()
        manager = R.AgentRunManager()
        said = manager.start("Do it", model_client=lambda *_a, **_k: None, registry=registry, skill=name, consult=False)
        if manager._thread is not None:
            manager._thread.join(10)
        return said

    assert start("fix-bug")["started"] and coding.text("fix-bug").strip() in seen["prompt"]
    assert start("my-way")["started"] and "1. My own way." in seen["prompt"]
    for name in ("../skills", "coding_skills/fix-bug", "nothing", "fix-bug.md"):
        assert start(name) == {"started": False, "reason": "unknown_skill"} and not seen, name
        with pytest.raises(LookupError):
            coding.text(name)
    # One that arrived, or that an agent wrote, and nobody accepted here is not given to a model.
    monkeypatch.setattr(registry, "admits", lambda _skill: False)
    assert start("my-way") == {"started": False, "reason": "unknown_skill"} and not seen


def test_cs4_the_model_can_open_one(tmp_path):
    handler = skills.make_manage_skills_handler(registry=_registry(tmp_path))
    assert handler({"action": "view", "name": "review"}) == coding.text("review")
    assert handler({"action": "view", "name": "nothing"}).startswith("No skill 'nothing'")
    own = skills.make_manage_skills_handler(registry=_registry(tmp_path / "own", "review"))
    assert "My own way." in own({"action": "view", "name": "review", "category": "mine"})
    assert "My own way." in own({"action": "view", "name": "review"})
    registry = _registry(tmp_path / "own")
    assert "My own way." in coding.named("review", registry)
    registry.admits = lambda _skill: False
    assert coding.named("review", registry) == coding.text("review")


class _Server:
    def __init__(self):
        self.asked = []

    def post(self, path, body=None, **_kwargs):
        if path == "/api/agent/run":
            self.asked.append(body)
        return {}

    def get(self, path, **_params):
        if path == "/api/agent/coding-skills":
            return {"skills": [{"name": name, "when": coding.when(name)} for name in coding.NAMES]}
        return {"running": False, "rounds": 1, "stop_reason": "done", "entries": []}

    def follow_agent(self, on_event, ready, _closing):
        on_event({"kind": "done", "data": {"final_text": "Done."}})
        ready.set()


def test_cs5_one_task_has_its_skill(tmp_path):
    server, said = _Server(), []
    session = C.CodeSession(server, tmp_path, color=False, say=said.append, pause=0.0)
    lines = iter(["/skill", "/skill fix-bug", "/skill fix-bug The total is wrong", "And now this", "/skill review /go"])
    C.converse(session, None, lambda: next(lines, None))
    assert [row for row in said if row.startswith("fix-bug")] == [f"fix-bug: {coding.when('fix-bug')}"] * 2, said
    assert "/skill NAME TASK: a skill is given a task to do." in said
    assert [(body["task"], body.get("skill")) for body in server.asked] == [
        ("The total is wrong", "fix-bug"), ("And now this", None), ("/go", "review")]
    listed = next(route for route in R.router.routes if route.path.endswith("/coding-skills")).endpoint()
    assert [one["name"] for one in listed["skills"]] == list(coding.NAMES)


def test_cs6_a_search_or_a_list_names_the_shipped_ones(tmp_path):
    """A model that looks for a method is told of those that come with the program, whatever words it used."""
    handler = skills.make_manage_skills_handler(registry=_registry(tmp_path, "my-way"), shipped=True)
    for asked in ({"action": "search", "query": "build a database engine"}, {"action": "search", "query": "my-way"},
                  {"action": "list"}, {"action": "index"}):
        said = handler(asked)
        assert all(f"- {name}: {coding.when(name)}" in said for name in coding.NAMES), (asked, said)
    assert "my-way" in handler({"action": "search", "query": "my-way"})
    run = Path(R.__file__).read_text(encoding="utf-8").split("return agent_skills.make_manage_skills_handler(", 1)[1]
    assert "shipped=True" in run.split("def ", 1)[0].split("skills_factory=", 1)[0], "a run's model is not told of them"
