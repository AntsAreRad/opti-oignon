#!/usr/bin/env python3
"""A run that only plans: it reads, and proposes what to do.

Two things hold it, not a request to the model: the tools that write or run
commands are not offered (``reading_tools``), and the sandbox handed to the
run refuses them whoever calls (``reading_only``) -- the run, a subtask or
the verifier, by a name the model was never shown.
"""

from dataclasses import replace
from typing import Any

from . import tools as agent_tools

checkpoint_before_apply = True

PROMPT = (
    "This run only plans. Read what you need, then answer with a plan: the files to change and how, the order, how "
    "to check the result, and what is unclear. You cannot write a file or run a command here."
)
READING = frozenset({
    agent_tools.TOOL_VIEW, agent_tools.TOOL_GREP, agent_tools.TOOL_GLOB, agent_tools.TOOL_LS, agent_tools.TOOL_TODO,
    agent_tools.TOOL_MYCELIUM_SEARCH, agent_tools.TOOL_MYCELIUM_MAP,
})


class PlanOnly(RuntimeError):
    """A call that writes or runs something, in a run that only plans."""


def reading_tools(tool_set: Any) -> Any:
    """``tool_set`` with its reading tools alone, and their handlers."""
    return replace(
        tool_set,
        schemas=[schema for schema in tool_set.schemas if schema.name in READING],
        tool_handlers={name: handler for name, handler in tool_set.tool_handlers.items() if name in READING},
    )


class _ReadingOnly:
    """A sandbox session that serves its reading tools and refuses every other call by name."""

    _SERVED = frozenset({"active", "session_id", "sandbox_manager", "view", "grep", "glob", "ls", "detach",
                         "users_folder"})

    def __init__(self, session: Any) -> None:
        self._session = session

    def __getattr__(self, name: str) -> Any:
        if name in _ReadingOnly._SERVED:
            return getattr(self._session, name)
        if name in ("bash", "create_file", "str_replace"):
            return self._refuse
        raise AttributeError(name)

    def keep_notes(self, text: str) -> Any:
        """The harness's own notebook (``agent.notebook``), and no other file; no tool of the model reaches this."""
        from opti_oignon.agent import notebook

        return self._session.create_file(notebook.PATH, text)

    @staticmethod
    def _refuse(*_args: Any, **_kwargs: Any) -> str:
        raise PlanOnly("this run only plans: it writes no file and runs no command")


def reading_only(session: Any) -> Any:
    """``session`` for a run that only plans; None stays None."""
    return None if session is None else _ReadingOnly(session)
