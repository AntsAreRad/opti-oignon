#!/usr/bin/env python3
"""API routes for a workspace of the sandbox seen from inside: its pictures, and its folder in this PC's file explorer.

Its files, its commands and its changes are ``routes_sandbox``'s; whose workspace it is, is asked there too."""

import base64
import logging
import shutil
import subprocess

from fastapi import APIRouter, Depends, HTTPException, Request

from opti_oignon.process_secrets import child_env

from . import routes_sandbox as sandbox

logger = logging.getLogger(__name__)

# Every new module hardcodes this; it is never overridable.
checkpoint_before_apply = True

router = APIRouter(prefix="/api/sandbox", tags=["sandbox"], dependencies=[Depends(sandbox._get_current_user)])

# The pictures shown from inside a workspace, by their first bytes: a name says nothing here, a program chose it. A
# drawing (SVG) is a page with scripts, and is shown as its text.
_PICTURES = ((b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"), (b"GIF87a", "image/gif"),
             (b"GIF89a", "image/gif"))
_PICTURE_CAP = 8 * 1024 * 1024


def _picture_kind(head: bytes) -> str | None:
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    return next((kind for start, kind in _PICTURES if head.startswith(start)), None)


@router.get("/{session_id}/picture/{path:path}")
def show_picture(session_id: str, path: str, current_user: dict = Depends(sandbox._get_current_user)) -> dict:
    """A picture of the workspace, to be seen in the page: read through no link, up to 8 MB, a raster kind only."""
    sandbox._require_sandbox()
    sandbox._require_owned_session(session_id, current_user)
    try:
        held = sandbox.sandbox_manager.read_bytes(session_id, path, _PICTURE_CAP)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if held is None:
        raise HTTPException(status_code=413, detail="The picture is over 8 MB: export it to see it.")
    kind = _picture_kind(held)
    if kind is None:
        raise HTTPException(status_code=415, detail="It is not a picture that can be shown here.")
    return {"kind": kind, "data": base64.b64encode(held).decode("ascii")}


@router.post("/{session_id}/explore")
def explore_workspace(session_id: str, request: Request, current_user: dict = Depends(sandbox._get_current_user)) -> dict:
    """Open the workspace's folder in the file explorer of this PC, for the person at it alone.

    One fixed command, on the folder the manager holds: no word of the request reaches it.
    """
    sandbox._require_sandbox()
    session = sandbox._require_owned_session(session_id, current_user)
    if not (request.client and request.client.host in ("127.0.0.1", "::1")):
        raise HTTPException(status_code=403, detail="The folder opens on the PC itself: be at it.")
    opener = shutil.which("xdg-open")
    if opener is None:
        raise HTTPException(status_code=503, detail="No file explorer was found here.")
    try:
        subprocess.Popen([opener, session.workspace_path], env=child_env(), stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError as exc:
        logger.warning("The file explorer did not open (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="The file explorer did not open.") from exc
    return {"session_id": session_id, "opened": True}
