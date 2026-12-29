#!/usr/bin/env python3
"""API routes for what works for the person now (``opti_oignon.running``): one list, and a stop for each entry."""

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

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

router = APIRouter(prefix="/api/running", tags=["running"], dependencies=_auth_dep)


class StopAsked(BaseModel):
    """The job to end, as the list names it."""
    kind: Literal["reply", "document", "plan", "files", "index", "agent", "coding"]
    id: str = Field(..., min_length=1, max_length=200)


@router.get("")
def list_running() -> dict[str, Any]:
    """What works now: ``{kind, id, title, done, total, href, stopping}`` each, and ``waiting`` on
    one that goes no further until an approval is given or refused; and the kinds that could not be read, ``unread``."""
    from opti_oignon import running

    unread: list[str] = []
    return {"jobs": running.jobs(unread), "unread": unread}


@router.post("/stop")
def stop_running(asked: StopAsked) -> dict[str, bool]:
    """Ask one job to end; what it did before stays. 404 when it is not at work any more."""
    from opti_oignon import running

    if not running.stop(asked.kind, asked.id):
        raise HTTPException(status_code=404, detail="It is not running any more")
    return {"stopping": True}
