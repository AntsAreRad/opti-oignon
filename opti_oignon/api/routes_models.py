#!/usr/bin/env python3
"""
API routes for Ollama models.

Exposes the list of available models and effective model
resolution (presets, routing).
"""

import logging

from fastapi import APIRouter, HTTPException, Query

from ..gguf_server import gguf_backend
from ..registry_clients import backend_for, writes_text
from .deps import (
    ANALYZER_AVAILABLE,
    PRESET_AVAILABLE,
    PROFILE_AVAILABLE,
    ROUTER_AVAILABLE,
    analyzer,
    get_ollama_models,
    preset_manager,
    profile_manager,
)
from .deps import (
    router as model_router,
)
from .schemas import (
    EffectiveModelResponse,
    ModelInfo,
    ModelListResponse,
    ModelProfileInfo,
    ModelProfilesResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/models", tags=["models"])


def _format_size(size_bytes) -> str | None:
    """Format a size in bytes as a human-readable string."""
    if not size_bytes:
        return None
    try:
        size = int(size_bytes)
        if size >= 1_000_000_000:
            return f"{size / 1_000_000_000:.1f}GB"
        elif size >= 1_000_000:
            return f"{size / 1_000_000:.1f}MB"
        return f"{size}B"
    except (ValueError, TypeError):
        return str(size_bytes)


# ---------------------------------------------------------------------------
# MTP Detection -- Multi-Token Prediction capability check
# ---------------------------------------------------------------------------

# Known MTP-capable model families/names. This list will grow as more
# models adopt MTP. Detection is by model name/family prefix matching.
_MTP_CAPABLE_PATTERNS: list[str] = [
    "deepseek-v3",
    "deepseek-r1",
    "deepseek-v2.5",
    "qwen3",
    "glm-4",
    "glm4",
]


def _detect_mtp_support(model_name: str, family: str | None = None) -> bool:
    """Detect if a model supports Multi-Token Prediction.

    Checks model name and family against known MTP-capable patterns.
    Detection only -- MTP execution is not yet supported (llama.cpp MTP
    support still in development).

    Args:
        model_name: Full model name (e.g. "deepseek-v3:latest").
        family: Model family string if available.

    Returns:
        True if the model is known to support MTP.
    """
    name_lower = model_name.lower().strip()
    family_lower = (family or "").lower().strip()

    for pattern in _MTP_CAPABLE_PATTERNS:
        if pattern in name_lower or pattern in family_lower:
            return True

    return False


def _extract_model_info(model_data, backend=None) -> ModelInfo:
    """Extract model info from a registry model record.

    The record is a BackendModelInfo: the typed fields are read directly
    and the size in bytes from ``extra`` when the backend reported it,
    the formatted size otherwise. A mapping is still folded for callers
    that hand one in.
    """
    if isinstance(model_data, dict):
        name = model_data.get("name", model_data.get("model", "unknown"))
        size = model_data.get("size")
        modified = model_data.get("modified_at")
        details = model_data.get("details", {})
        family = details.get("family") if isinstance(details, dict) else None
        param_size = details.get("parameter_size") if isinstance(details, dict) else None
        quant = details.get("quantization_level") if isinstance(details, dict) else None
    else:
        name = getattr(model_data, "name", None) or getattr(model_data, "model", "unknown")
        extra = getattr(model_data, "extra", None)
        size = extra.get("size_bytes") if isinstance(extra, dict) and extra.get("size_bytes") else None
        if size is None:
            size = getattr(model_data, "size", None)
        modified = getattr(model_data, "modified_at", None)
        family = getattr(model_data, "family", None)
        param_size = getattr(model_data, "parameter_size", None)
        quant = getattr(model_data, "quantization_level", None)

    # Convert modified_at to string if it's a datetime object
    if modified and not isinstance(modified, str):
        try:
            modified = str(modified)
        except Exception:
            modified = None

    return ModelInfo(
        name=str(name),
        size=_format_size(size),
        modified_at=modified,
        family=family,
        parameter_size=param_size,
        quantization_level=quant,
        mtp_capable=_detect_mtp_support(str(name), family),
        writes_text=writes_text(str(name), backend),
        engine=getattr(model_data, "backend", None),
    )


def _seen_here():
    """What this machine knows of its models running: their last loads, their last speeds, and the card's bytes, None
    when no card was read. Nothing is estimated."""
    try:
        from ..resource_governor import get_resource_governor

        governor = get_resource_governor()
        loads, speeds = governor.store.seen_running()
        room = governor.get_snapshot_fast().capacity_gb
        return loads, speeds, None if room is None else room * 1024**3
    except Exception as e:  # noqa: BLE001 - the models are listed without it
        logger.debug("Where the models ran could not be read: %s", type(e).__name__)
        return {}, {}, None


def _size_of(model_data) -> int | None:
    """The bytes of the model's file, as its engine reports them."""
    extra = getattr(model_data, "extra", None)
    size = extra.get("size_bytes") if isinstance(extra, dict) else None
    return size if type(size) is int and size > 0 else None


def _placed(load: tuple[int, int] | None, size: int | None, room: float | None) -> str | None:
    """Where the model's last load lay; for one never loaded, only that its file is larger than the card."""
    if load is not None:
        total, held = load
        return "processor" if held == 0 else "card" if held >= total else "split"
    return "too_large" if size is not None and room is not None and size > room else None


@router.get("", response_model=ModelListResponse)
def list_models() -> dict:
    """List the models of this machine: the active engine's, then the GGUF files."""
    raw_models = list(get_ollama_models() or [])
    backend = backend_for() if raw_models else None
    models = [_extract_model_info(m, backend) for m in raw_models]
    # The GGUF files of this machine, beside the models of the active engine.
    files = gguf_backend()
    if files is not None and backend is not files:
        held = {model.name for model in models}
        beside = [one for one in files.list_models() or [] if one.name not in held]
        models += [_extract_model_info(one, files) for one in beside]
        raw_models += beside
    loads, speeds, room = _seen_here()
    sizes = {getattr(one, "name", None): _size_of(one) for one in raw_models}
    for model in models:
        model.placed = _placed(loads.get(model.name), sizes.get(model.name), room)
        model.speed = speeds.get(model.name)

    return ModelListResponse(
        models=models,
        count=len(models),
    ).model_dump()


@router.get("/effective", response_model=EffectiveModelResponse)
def get_effective_model(
    question: str = Query("", description="Question utilisateur pour le routing"),
    preset: str | None = Query(None, description="ID du preset a utiliser"),
    force_model: str | None = Query(None, description="Modele force"),
) -> dict:
    """Resolve the effective model by priority: forced > preset > auto-routing."""

    # 1. Modele force
    if force_model:
        return EffectiveModelResponse(model=force_model, source="forced")

    # 2. Preset explicite
    if preset and PRESET_AVAILABLE and preset_manager:
        try:
            p = preset_manager.get(preset)
            if p and p.model:
                return EffectiveModelResponse(model=p.model, source="preset")
        except Exception as e:
            logger.debug(f"Preset resolution error {preset}: {e}")

    # 3. Auto-detect by preset keywords
    if question.strip() and PRESET_AVAILABLE and preset_manager:
        try:
            detected = preset_manager.find_by_keywords(question)
            if detected and detected.model:
                return EffectiveModelResponse(model=detected.model, source="auto_preset")
        except Exception as e:
            logger.debug(f"Preset auto-detection error: {e}")

    # 4. Auto-routing via analyzer + router
    if question.strip() and ANALYZER_AVAILABLE and ROUTER_AVAILABLE:
        try:
            analysis = analyzer.analyze(question)
            routing = model_router.route(analysis)
            return EffectiveModelResponse(model=routing.model, source="auto_router")
        except Exception as e:
            logger.debug(f"Auto-routing error: {e}")

    # Fallback: no model determined
    return EffectiveModelResponse(model="", source="none")


# Model profiles endpoint
@router.get("/profiles", response_model=ModelProfilesResponse)
def list_model_profiles() -> dict:
    """List model profiles loaded from YAML configuration."""
    if not PROFILE_AVAILABLE or profile_manager is None:
        return ModelProfilesResponse(profiles={}, count=0).model_dump()

    data = profile_manager.to_dict()
    profiles = {}
    for name, pdata in data.get("profiles", {}).items():
        profiles[name] = ModelProfileInfo(**pdata)

    return ModelProfilesResponse(
        profiles=profiles,
        count=len(profiles),
    ).model_dump()


@router.get("/profiles/{model_name}")
def get_model_profile(model_name: str) -> dict:
    """Return the profile for a specific model."""
    if not PROFILE_AVAILABLE or profile_manager is None:
        raise HTTPException(status_code=404, detail="Model profiles not available")

    profile = profile_manager.get_profile(model_name)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"No profile for model: {model_name}")

    return ModelProfileInfo(**profile.to_dict()).model_dump()
