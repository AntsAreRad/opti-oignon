#!/usr/bin/env python3
"""API routes for ``oo code`` from the app: how it starts (``oo_code_choices``), and opening it in a terminal here.

Opening runs one fixed command on a folder, for the person at this machine alone: never from afar, never on a folder
``oo code`` itself refuses, and with no word of the request beside the folder's path."""

import logging
import shutil
import subprocess
import sys
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from opti_oignon import oo_code_choices as choices
from opti_oignon.process_secrets import child_env

from .deps import CONFIG_AVAILABLE, config

logger = logging.getLogger(__name__)

# Every new module hardcodes this; it is never overridable.
checkpoint_before_apply = True

try:
    from .routes_auth import _get_current_user
    _auth_dep = [Depends(_get_current_user)]
except ImportError:
    # No route here is served without the authentication it asks: refused (503), as in routes_security.
    async def _get_current_user() -> dict:  # type: ignore[no-redef]
        raise HTTPException(status_code=503, detail="Authentication unavailable: these endpoints are disabled.")

    _auth_dep = [Depends(_get_current_user)]

router = APIRouter(prefix="/api/oo-code", tags=["oo-code"], dependencies=_auth_dep)

# A terminal and the word that comes before the command it runs; the first this machine has.
_TERMINALS = (("alacritty", "-e"), ("kitty", "--"), ("konsole", "-e"), ("gnome-terminal", "--"), ("xterm", "-e"))


class OpenRequest(BaseModel):
    """The folder ``oo code`` opens on; none, and it starts from nothing in an empty workspace."""
    folder: str = Field("", max_length=4096)


def _terminal() -> list[str] | None:
    for name, before in _TERMINALS:
        found = shutil.which(name)
        if found:
            return [found, before]
    return None


def _here(request: Request) -> bool:
    return bool(request.client) and request.client.host in ("127.0.0.1", "::1")


@router.get("")
def read_oo_code(request: Request) -> dict:
    """How ``oo code`` starts, and whether it can be opened from this page."""
    held = config.get_user_preference(choices.SETTING) if CONFIG_AVAILABLE else None
    return {**choices.read(held), "opens": _here(request) and _terminal() is not None}


@router.put("")
def choose_oo_code(asked: dict) -> dict:
    """Change some of the choices; one that is no choice, or cannot be that, changes none."""
    wrong = choices.wrong(asked)
    if wrong:
        raise HTTPException(status_code=422, detail=f"Not a choice of oo code: {', '.join(wrong)[:200]}")
    if not CONFIG_AVAILABLE:
        raise HTTPException(status_code=503, detail="The settings cannot be read")
    kept = {**choices.read(config.get_user_preference(choices.SETTING)), **asked}
    if not config.set_user_preference(choices.SETTING, kept):
        raise HTTPException(status_code=500, detail="The choice could not be kept")
    return kept


@router.post("/open")
def open_oo_code(asked: OpenRequest, request: Request) -> dict:
    """Open ``oo code`` in a terminal of this machine, on a folder or, where none is given, from nothing."""
    from opti_oignon.cli.beside import _AGAIN
    from opti_oignon.cli.code import refused_folder

    if not _here(request):
        raise HTTPException(status_code=403, detail="oo code opens in a terminal of the PC itself: be at it.")
    empty = not asked.folder.strip()
    folder = Path.home() if empty else Path(asked.folder).expanduser()
    if not folder.is_absolute():
        raise HTTPException(status_code=422, detail="Give the folder's whole path.")
    folder = folder.resolve()
    why = None if empty else refused_folder(folder)
    if why:
        raise HTTPException(status_code=422, detail=why)
    terminal = _terminal()
    if terminal is None:
        raise HTTPException(status_code=503, detail="No terminal was found here: type oo code in yours.")
    try:
        subprocess.Popen([*terminal, sys.executable, "-c", _AGAIN, "code", "--empty" if empty else f"--dir={folder}"], cwd=str(folder),
                         env=child_env(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError as exc:
        logger.warning("oo code: the terminal did not open (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="The terminal did not open: type oo code in yours.") from exc
    return {"opened": "" if empty else str(folder)}
