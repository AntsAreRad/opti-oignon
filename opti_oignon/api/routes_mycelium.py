#!/usr/bin/env python3
"""API routes for the Memory page's drawing of the index (``mycelium.growth``): which corpora there are, and the files
of one with the links between them.

Every store is opened read-only and closed again; nothing here writes one. What a store holds of a secret source is
never given, and a store that cannot be read is named with no figure, never counted as empty. A project's index is
shown to whoever the projects are shown to; one made of a folder of this machine, or by its owner, to the owner alone."""

import logging
import os

from fastapi import APIRouter, Depends, HTTPException, Query

from opti_oignon.mycelium import growth, place, projects
from opti_oignon.mycelium.store import StoreError

logger = logging.getLogger(__name__)

# Every new module hardcodes this; it is never overridable.
checkpoint_before_apply = True

try:
    from .routes_auth import _get_current_user, _require_owner
    _auth_dep = [Depends(_get_current_user)]
except ImportError:
    # No route here is served without the authentication it asks: refused (503), as in routes_security.
    async def _get_current_user() -> dict:  # type: ignore[no-redef]
        raise HTTPException(status_code=503, detail="Authentication unavailable: these endpoints are disabled.")

    def _require_owner(current_user: dict) -> dict:  # type: ignore[no-redef]
        raise HTTPException(status_code=503, detail="Authentication unavailable: no owner can be told.")

    _auth_dep = [Depends(_get_current_user)]

router = APIRouter(prefix="/api/mycelium", tags=["mycelium"], dependencies=_auth_dep)


def _project_names() -> dict[str, str]:
    """The projects by their id; none when their store is away, and their corpora then keep their own names."""
    try:
        from opti_oignon.projects import project_store
        return {one.id: one.name for one in project_store.list_projects()}
    except Exception as exc:  # noqa: BLE001 - a corpus is drawn all the same, under its own name
        logger.warning("mycelium: the projects' names cannot be read (%s)", type(exc).__name__)
        return {}


def _shown_to(user: dict, corpus: str) -> bool:
    """Whether a session may be told of a corpus: a project's, as its project is; any other, the owner's session."""
    if projects.project_of(corpus) is not None:
        return True
    try:
        return bool(_require_owner(user))
    except HTTPException:
        return False


def _called(corpus: str, roots: list[str], names: dict[str, str]) -> tuple[str, str]:
    """What a corpus is called on the page, and what it is: a project, a folder, or one the owner named."""
    project = projects.project_of(corpus)
    if project is not None:
        return names.get(project, "A project"), "project"
    if corpus.startswith("code_") and roots:
        return os.path.basename(roots[0].rstrip("/")) or corpus, "folder"
    return corpus, "corpus"


def _seen(store) -> list[dict]:
    return [one for one in store.sources() if one["sensitivity"] in ("public", "private")]


@router.get("")
def list_corpora(current_user: dict = Depends(_get_current_user)) -> list[dict]:
    """Each corpus of this install: its name, what it is, and how much it holds; ``read`` False when it cannot be."""
    names, out = _project_names(), []
    for corpus in place.corpora():
        if not _shown_to(current_user, corpus):
            continue
        try:
            store = place.open_to_read(corpus)
            try:
                seen = _seen(store)
                if not seen and store.sources():
                    continue        # all it holds is secret: not told, not even by its name
                name, kind = _called(corpus, [one["root"] for one in seen], names)
                out.append({"corpus": corpus, "name": name, "kind": kind, "read": True, **growth.counts(store)})
            finally:
                store.close()
        except Exception as exc:  # noqa: BLE001 - one store that cannot be read hides no other
            logger.warning("mycelium: a store cannot be read for the page (%s)", type(exc).__name__)
            name, kind = _called(corpus, [], names)
            out.append({"corpus": corpus, "name": name, "kind": kind, "read": False})
    return out


@router.get("/{corpus}/near/{file_id}")
def files_near(corpus: str, file_id: int, current_user: dict = Depends(_get_current_user)) -> list[dict]:
    """The files of a corpus closest in meaning to one of them, by the index's own vectors; none when it has none."""
    return _read(corpus, current_user, lambda store: growth.near(store, file_id))


def _read(corpus: str, user: dict, asked):
    """What ``asked`` reads of a corpus's store, opened read-only and closed again, or why it cannot be."""
    if not _shown_to(user, corpus):
        raise HTTPException(status_code=404, detail="Nothing is indexed under that name.")
    try:
        store = place.open_to_read(corpus)
    except place.NoStore as exc:
        raise HTTPException(status_code=404, detail="Nothing is indexed under that name.") from exc
    except StoreError as exc:
        raise HTTPException(status_code=422, detail="This index cannot be read.") from exc
    try:
        found = asked(store)
    except Exception as exc:
        logger.warning("mycelium: a store could not be drawn (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="This index is being written: try again in a moment.") from exc
    finally:
        store.close()
    if projects.project_of(corpus) is not None:
        # A project's file is kept under its id and its name: the page says the name.
        for one in found["knots"] if isinstance(found, dict) else found:
            one["path"] = projects._original(one["path"])
    return found


@router.get("/{corpus}")
def draw_corpus(corpus: str, under: str = Query(default="", max_length=4096),
                current_user: dict = Depends(_get_current_user)) -> dict:
    """The files of a corpus in the order they came and the links between them, whole or under one folder."""
    return _read(corpus, current_user, lambda store: growth.growth(store, under))
