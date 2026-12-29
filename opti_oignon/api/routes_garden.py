#!/usr/bin/env python3
"""API routes for the garden's page: the garden's weather at this moment, what the beetle says of it, and what lives there.

All of it is computed from the date alone (``opti_oignon.hortus``): nothing is stored, nothing is fetched, and the being's own
routes (``routes_allium``) stay apart, off until the garden is turned on."""

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException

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

router = APIRouter(prefix="/api/garden", tags=["garden"], dependencies=_auth_dep)


def _now() -> datetime:
    return datetime.now().astimezone()


@router.get("/sky")
def read_sky() -> dict:
    """The garden's weather now, by this machine's clock: a sky of its own, not the one outside."""
    from opti_oignon.hortus import today

    return today.weather(_now())


@router.get("/life")
def read_life(night: bool = False) -> dict:
    """The garden now, square by square: its earth, its grass, its birds, what they did since midnight, and its pictures: the
    plot, the glass of the room's window, the ground cut open and the apple tree, in the colours of the day or of the ``night``."""
    from opti_oignon.hortus import engine, garden

    try:
        now = _now()
        return garden.look(now) | {
            "plot": garden.plot(), "picture": garden.picture(now, night), "window": garden.window(now, night),
            "below": garden.section(now, night), "tree": garden.tree(now, night),
        }
    except engine.NoGarden as refusal:
        raise HTTPException(status_code=503, detail=f"The garden's engine cannot answer ({refusal.code}).") from refusal
