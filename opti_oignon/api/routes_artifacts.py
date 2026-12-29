#!/usr/bin/env python3
"""
Routes API pour la gestion des artifacts.

Endpoints pour lister, consulter, supprimer, telecharger
et exporter les artifacts detectes dans les reponses LLM.
"""

import logging
import re

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import PlainTextResponse, Response

from opti_oignon.middleware.closed_frame import headers, lets_scripts

from .deps import ARTIFACT_AVAILABLE, artifact_manager
from .schemas import ArtifactContent, ArtifactExport, ArtifactInfo

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["artifacts"])


def _check_available():
    """Check that the artifacts module is available."""
    if not ARTIFACT_AVAILABLE or artifact_manager is None:
        raise HTTPException(
            status_code=503,
            detail="Artifact module not available",
        )


@router.get(
    "/conversations/{conv_id}/artifacts",
    response_model=list[ArtifactInfo],
)
def list_artifacts(conv_id: str) -> list:
    """List a conversation's artifacts."""
    _check_available()
    artifacts = artifact_manager.get_artifacts(conv_id)
    return [
        ArtifactInfo(
            id=a.id,
            artifact_type=a.artifact_type,
            title=a.title,
            language=a.language,
            created_at=a.created_at,
            conversation_id=a.conversation_id,
            display_mode=a.display_mode,
            line_count=a.line_count,
            version=a.version,
            parent_id=a.parent_id,
        )
        for a in artifacts
    ]


@router.get("/artifacts/{artifact_id}", response_model=ArtifactContent)
def get_artifact(artifact_id: str, conv_id: str = "") -> dict:
    """Retrieve an artifact by its ID.

    Le conv_id est necessaire car les artifacts sont indexes par conversation.
    Si non fourni, on cherche dans toutes les conversations en cache.
    """
    _check_available()

    # Search dans une conversation specifique
    if conv_id:
        artifact = artifact_manager.get_artifact_by_id(conv_id, artifact_id)
        if artifact:
            return _artifact_to_content(artifact)
        raise HTTPException(status_code=404, detail="Artifact not found")

    # Search dans toutes les conversations en cache
    for cid in artifact_manager.get_conversation_ids():
        artifact = artifact_manager.get_artifact_by_id(cid, artifact_id)
        if artifact:
            return _artifact_to_content(artifact)

    raise HTTPException(status_code=404, detail="Artifact not found")


@router.get("/artifacts/{artifact_id}/content")
def get_artifact_content(artifact_id: str, conv_id: str = "") -> PlainTextResponse:
    """Retrieve the raw content of an artifact."""
    _check_available()

    artifact = _find_artifact(artifact_id, conv_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail="Artifact not found")

    # Always as text: on the app's own origin nothing a model wrote is a page
    return PlainTextResponse(content=artifact.content)


# What the closed frame draws, by its type; the page draws the others itself.
_SHOWN_AS = {"html": "text/html", "svg": "image/svg+xml"}
_SVG_ROOT = re.compile(r"<svg[\s>]")
_NAMESPACE = re.compile(r"\sxmlns\s*=")


def _named(drawing: str) -> str:
    """The drawing with its namespace: without it no picture is drawn, and models often leave it out."""
    root = _SVG_ROOT.search(drawing)
    if root is None:
        return drawing
    end = drawing.find(">", root.start())
    if _NAMESPACE.search(drawing, root.start(), end if end >= 0 else len(drawing)):
        return drawing
    after = root.start() + len("<svg")
    return f'{drawing[:after]} xmlns="http://www.w3.org/2000/svg"{drawing[after:]}'


@router.get("/artifacts/{artifact_id}/show")
def show_artifact(artifact_id: str, request: Request, conv_id: str = "") -> Response:
    """An HTML or SVG artifact as a page of its own, in the closed frame; its scripts only with ``scripts=1``."""
    _check_available()

    artifact = _find_artifact(artifact_id, conv_id)
    kind = _SHOWN_AS.get(artifact.artifact_type) if artifact is not None else None
    if kind is None:
        raise HTTPException(status_code=404, detail="Nothing to show as a page")
    content = artifact.content
    if kind == "image/svg+xml":
        content = _named(content)
    return Response(content=content, media_type=kind,
                    headers=headers(kind == "text/html" and lets_scripts(request.query_params)))


@router.get("/artifacts/{artifact_id}/download")
def download_artifact(artifact_id: str, conv_id: str = "") -> PlainTextResponse:
    """Download an artifact as a file."""
    _check_available()

    artifact = _find_artifact(artifact_id, conv_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail="Artifact not found")

    return PlainTextResponse(
        content=artifact.content,
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="{artifact.filename}"',
        },
    )


@router.delete("/artifacts/{artifact_id}")
def delete_artifact(artifact_id: str, conv_id: str = "") -> dict:
    """Delete an artifact."""
    _check_available()

    if conv_id:
        deleted = artifact_manager.delete_artifact(conv_id, artifact_id)
        if deleted:
            return {"deleted": True, "id": artifact_id}
        raise HTTPException(status_code=404, detail="Artifact not found")

    # Chercher dans toutes les conversations
    for cid in artifact_manager.get_conversation_ids():
        if artifact_manager.delete_artifact(cid, artifact_id):
            return {"deleted": True, "id": artifact_id}

    raise HTTPException(status_code=404, detail="Artifact not found")


@router.get(
    "/conversations/{conv_id}/artifacts/export",
    response_model=list[ArtifactExport],
)
def export_artifacts(conv_id: str) -> list:
    """Export all artifacts from a conversation."""
    _check_available()
    exports = artifact_manager.export_artifacts(conv_id)
    return [ArtifactExport(**e) for e in exports]


# -- Helpers --

def _find_artifact(artifact_id: str, conv_id: str = ""):
    """Search for an artifact in a conversation or in the global cache."""
    if conv_id:
        return artifact_manager.get_artifact_by_id(conv_id, artifact_id)
    for cid in artifact_manager.get_conversation_ids():
        a = artifact_manager.get_artifact_by_id(cid, artifact_id)
        if a:
            return a
    return None


def _artifact_to_content(artifact) -> ArtifactContent:
    """Convert an Artifact to ArtifactContent schema."""
    return ArtifactContent(
        id=artifact.id,
        artifact_type=artifact.artifact_type,
        title=artifact.title,
        content=artifact.content,
        language=artifact.language,
        created_at=artifact.created_at,
        display_mode=artifact.display_mode,
        line_count=artifact.line_count,
        version=artifact.version,
        parent_id=artifact.parent_id,
        filename=artifact.filename,
    )
