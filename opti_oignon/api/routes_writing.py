#!/usr/bin/env python3
"""API routes for a project's long documents (``writing.desk``): kept, changed by operations on named elements, their
sections written one at a time by a local model, their sources followed in the project's files.

Every change names the revision it was made from; one made from another is refused (409) and changes nothing. A shape
that is refused says why (422). The model's work is a job, one at a time: its state is read with ``GET .../job``."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field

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

router = APIRouter(prefix="/api/projects/{project_id}/documents", tags=["long documents"], dependencies=_auth_dep)

_MODEL = Field(..., min_length=1, max_length=300)


class NewDocument(BaseModel):
    """A new document: its title and what it is about."""
    title: str = Field(..., min_length=1, max_length=300)
    brief: str = Field(default="", max_length=8000)


class Change(BaseModel):
    """Operations on named elements (``writing.plan.OPERATIONS``), all done or none."""
    revision: int
    operations: list[dict[str, Any]] = Field(..., min_length=1, max_length=5000)


class BlockText(BaseModel):
    """A person's words in place of a paragraph's, none removing it; or, given a section, a paragraph at its end."""
    revision: int
    block: str = Field(default="", max_length=20)
    section: str = Field(default="", max_length=20)
    text: str = Field(..., max_length=60000)


class Owned(BaseModel):
    """A sentence with no source said to be the person's own, or no longer."""
    revision: int
    block: str = Field(..., max_length=20)
    at: int
    own: bool


class Step(BaseModel):
    """The revision the caller read, and which way: the last change undone, or ``redo``, done again."""
    revision: int
    redo: bool = False


class PlanAsked(BaseModel):
    """The model a plan is asked of."""
    model: str = _MODEL


class WriteAsked(BaseModel):
    """The model that writes, and the section; none, each one that is empty."""
    model: str = _MODEL
    section: str | None = Field(default=None, max_length=20)


def _store() -> Any:
    try:
        from opti_oignon.projects import project_store
    except ImportError:
        project_store = None
    if project_store is None or not project_store.enabled:
        raise HTTPException(status_code=503, detail="Projects are not available")
    return project_store


@contextmanager
def _answers() -> Iterator[Any]:
    """The desk; what it refuses inside is the answer it is."""
    from opti_oignon.writing import desk, plan

    try:
        yield desk
    except desk.Missing as why:
        raise HTTPException(status_code=404, detail=str(why)) from None
    except (desk.Moved, desk.Busy) as why:
        raise HTTPException(status_code=409, detail=str(why)) from None
    except plan.Refused as why:
        raise HTTPException(status_code=422, detail=str(why)) from None
    except ValueError as why:
        raise HTTPException(status_code=400, detail=str(why)) from None


def _view(desk: Any, project_id: str, document_id: str) -> dict[str, Any]:
    return {**desk.view(_store(), project_id, document_id), "job": desk.desk.job(document_id)}


def _changed(project_id: str, document_id: str, revision: int, change: Any) -> dict[str, Any]:
    with _answers() as desk:
        desk.changed(_store(), project_id, document_id, revision, lambda document: change(desk, document))
        return _view(desk, project_id, document_id)


def _started(document_id: str, start: Any) -> dict[str, Any]:
    from opti_oignon import emergency_stop

    emergency_stop.guard_http()     # refused, not hung
    with _answers() as desk:
        start(desk.desk)
        return {"job": desk.desk.job(document_id)}


@router.get("")
def list_documents(project_id: str) -> list[dict[str, Any]]:
    """The project's long documents, without their text, the last changed first."""
    return _store().list_documents(project_id)


@router.post("", status_code=201)
def create_document(project_id: str, asked: NewDocument) -> dict[str, Any]:
    """A new document, with no section yet."""
    with _answers() as desk:
        return _view(desk, project_id, desk.made(_store(), project_id, asked.title, asked.brief)["id"])


@router.get("/{document_id}")
def get_document(project_id: str, document_id: str) -> dict[str, Any]:
    """A document whole: its plan, its text, what each sentence stands on, and its last job."""
    with _answers() as desk:
        return _view(desk, project_id, document_id)


@router.delete("/{document_id}")
def delete_document(project_id: str, document_id: str) -> dict[str, Any]:
    """The document and the versions kept to undo its changes, overwritten; what could not be, named."""
    with _answers() as desk:
        desk.record(_store(), project_id, document_id)
        desk.desk.forget(document_id)
        return {"status": "deleted", "failed": _store().forget_document(document_id)[1]}


@router.get("/{document_id}/job")
def get_job(project_id: str, document_id: str) -> dict[str, Any]:
    """The document's revision and its last job: what a page asks while the model writes."""
    with _answers() as desk:
        return {"revision": desk.record(_store(), project_id, document_id)["revision"], "job": desk.desk.job(document_id)}


@router.post("/{document_id}/change")
def change_document(project_id: str, document_id: str, asked: Change) -> dict[str, Any]:
    """Operations done, all or none."""
    from opti_oignon.writing import plan

    with _answers() as desk:
        desk.changed(_store(), project_id, document_id, asked.revision, lambda held: plan.apply(held, asked.operations)[0])
        desk.desk.used(document_id, asked.operations)
        return _view(desk, project_id, document_id)


@router.post("/{document_id}/text")
def change_text(project_id: str, document_id: str, asked: BlockText) -> dict[str, Any]:
    """A paragraph in the person's words; the sentences left or reworded keep their sources."""
    return _changed(project_id, document_id, asked.revision, lambda desk, held: (
        desk.told(held, asked.section, asked.text) if asked.section else desk.retold(held, asked.block, asked.text)))


@router.post("/{document_id}/own")
def change_own(project_id: str, document_id: str, asked: Owned) -> dict[str, Any]:
    """A sentence with no source said to be the person's own, or no longer."""
    return _changed(project_id, document_id, asked.revision,
                    lambda desk, held: desk.owned(held, asked.block, asked.at, asked.own))


@router.post("/{document_id}/undo")
def undo_document(project_id: str, document_id: str, asked: Step) -> dict[str, Any]:
    """The text before the last change put back, or a change that was undone; a source seen lost since stays lost."""
    with _answers() as desk:
        if not desk.stepped(_store(), project_id, document_id, asked.revision, 1 if asked.redo else -1):
            raise HTTPException(status_code=409, detail=f"There is nothing to {'redo' if asked.redo else 'undo'}")
        return _view(desk, project_id, document_id)


@router.post("/{document_id}/plan", status_code=202)
def ask_plan(project_id: str, document_id: str, asked: PlanAsked) -> dict[str, Any]:
    """A plan asked of the model from the title and the brief: its operations are the job's, applied by nobody."""
    return _started(document_id, lambda work: work.propose(_store(), project_id, document_id, asked.model))


@router.post("/{document_id}/write", status_code=202)
def write_document(project_id: str, document_id: str, asked: WriteAsked) -> dict[str, Any]:
    """A section written from the project's passages, or each one that is empty."""
    return _started(document_id, lambda work: work.write(_store(), project_id, document_id, asked.model, asked.section))


@router.post("/{document_id}/stop")
def stop_document(project_id: str, document_id: str) -> dict[str, Any]:
    """Its job asked to end; what was written before stays."""
    with _answers() as desk:
        desk.record(_store(), project_id, document_id)
        return {"stopping": desk.desk.stop(document_id)}


@router.post("/{document_id}/sources")
def follow_sources(project_id: str, document_id: str) -> dict[str, Any]:
    """Every source sentence looked for in the project's files now: what moved, what is lost, where."""
    with _answers() as desk:
        found = desk.followed(_store(), project_id, document_id)
        return {"found": found, **_view(desk, project_id, document_id)}


@router.get("/{document_id}/clashes")
def get_clashes(project_id: str, document_id: str) -> dict[str, Any]:
    """The sentences of the document that say one thing two ways: another figure, a denial, a rise for a fall."""
    with _answers() as desk:
        return desk.clashes(_store(), project_id, document_id)


@router.get("/{document_id}/page")
def download_page(project_id: str, document_id: str) -> Response:
    """The document in Markdown, its sources listed at the end, what does not stand marked."""
    with _answers() as desk:
        from opti_oignon.writing import leaf

        _record, document = desk.opened(_store(), project_id, document_id)
        name = quote(f"{document['title'][:80]}.md", safe="")
        return Response(content=leaf.page(document).encode("utf-8"), media_type="text/markdown; charset=utf-8",
                        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{name}"})
