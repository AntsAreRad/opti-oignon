#!/usr/bin/env python3
"""
API routes for code execution.

Endpoints to execute code, extract the code blocks of a text, and
reset the persistent working directory.
"""

import base64
import logging
import os

from fastapi import APIRouter, HTTPException

from .deps import (
    CODE_EXECUTOR_AVAILABLE,
    CONVERSATION_AVAILABLE,
    code_executor,
    conversation_manager,
)
from .schemas import (
    CodeBlockInfo,
    CodeBlocksRequest,
    CodeBlocksResponse,
    CodeExecuteRequest,
    CodeExecuteResponse,
)

logger = logging.getLogger(__name__)

# Emergency-stop admission guard (a stopped system refuses honestly)
try:
    from opti_oignon import emergency_stop as _emergency_stop
except Exception:
    _emergency_stop = None

router = APIRouter(prefix="/api/code", tags=["code"])


def _held(conv_id: str | None) -> str | None:
    """``conv_id`` when the conversation store holds that conversation, else None.

    A run is kept by a conversation whose deletion will find it: an id the store does not hold -- the panel left open
    on a conversation deleted elsewhere, an address typed by hand -- keeps none, and its outputs go at the next
    deletion. A store that cannot answer holds nothing a run can be kept by.
    """
    if not conv_id or not CONVERSATION_AVAILABLE or conversation_manager is None:
        return None
    try:
        return conv_id if conversation_manager.get_conversation(conv_id) is not None else None
    except Exception:  # noqa: BLE001 - a store that cannot answer holds nothing a run can be kept by
        return None


# The pictures a run hands back whole: what a browser draws from its bytes alone, so no SVG.
_PICTURES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp"}
_PICTURE_BYTES = 8 * 1024 * 1024
_PICTURES_AT_ONCE = 12


def _images(paths: list[str]) -> list[dict]:
    """The pictures among a run's files, each as ``{name, src}``, ``src`` holding its bytes. One too heavy, or that
    cannot be read, is left to ``output_files``, which names it."""
    kept, room = [], _PICTURE_BYTES
    for path in paths or []:
        kind = _PICTURES.get(os.path.splitext(path)[1].lower())
        if kind is None or len(kept) == _PICTURES_AT_ONCE:
            continue
        try:
            with open(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb") as held:
                data = held.read(room + 1)
        except OSError as exc:
            logger.debug("a run's picture could not be read: %s", exc)
            continue
        if len(data) > room:
            continue
        room -= len(data)
        kept.append({"name": os.path.basename(path), "src": f"data:{kind};base64,{base64.b64encode(data).decode('ascii')}"})
    return kept


@router.get("/languages")
def list_languages() -> dict:
    """The languages this machine can run, and whether the user lets code run at all."""
    _check_available()
    return {"languages": code_executor.get_available_languages(), "enabled": code_executor.enabled}


def _check_available():
    """Check that the code_executor module is available."""
    if not CODE_EXECUTOR_AVAILABLE or code_executor is None:
        raise HTTPException(
            status_code=503,
            detail="Code executor module not available",
        )


@router.post("/execute", response_model=CodeExecuteResponse)
def execute_code(request: CodeExecuteRequest) -> dict:
    """Execute a code block in a sandboxed subprocess."""
    if _emergency_stop is not None:
        _emergency_stop.guard_http()  # Refused, not hung
    _check_available()

    if not request.code.strip():
        raise HTTPException(status_code=422, detail="Code cannot be empty")

    try:
        result = code_executor.execute(
            code=request.code,
            language=request.language,
            timeout=request.timeout,
            conv_id=_held(request.conv_id),
        )
        return CodeExecuteResponse(
            success=result.success,
            stdout=result.stdout,
            stderr=result.stderr,
            return_code=result.return_code,
            execution_time=result.execution_time,
            language=result.language,
            truncated=result.truncated,
            error_message=result.error_message,
            output_files=result.output_files,
            images=_images(result.output_files),
        )
    except Exception as e:
        logger.error(f"Code execution error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/blocks", response_model=CodeBlocksResponse)
def extract_code_blocks(request: CodeBlocksRequest) -> dict:
    """Extract the blocks of a text (LLM response) that a reader may run. Returns {blocks: [...]}."""
    _check_available()

    blocks = code_executor.extract_code_blocks(request.text, code_executor.SUPPORTED_LANGUAGES)
    return CodeBlocksResponse(
        blocks=[
            CodeBlockInfo(
                code=b.code,
                language=b.language,
                start_pos=b.start_pos,
                end_pos=b.end_pos,
            )
            for b in blocks
        ]
    )


@router.post("/reset-workdir")
def reset_workdir(conv_id: str = "") -> dict:
    """Reset the persistent working directory of a conversation."""
    _check_available()

    if not conv_id:
        raise HTTPException(
            status_code=422,
            detail="conv_id query parameter is required",
        )

    success = code_executor.reset_persistent_dir(conv_id)
    return {"reset": success, "conv_id": conv_id}
