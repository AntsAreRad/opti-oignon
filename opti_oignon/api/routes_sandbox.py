#!/usr/bin/env python3
"""
API routes for Sandbox management.

Provides endpoints for creating, managing, and executing tools
within sandboxed environments. All filesystem operations executed
through these endpoints run in isolation (bwrap or tempdir fallback).

Copy-out + human approval workflow endpoints:
- preview: read file content from sandbox for display
- download: download a single approved file as binary
- approve: approve specific files for copy-out
- reject: reject all files, preventing copy-out
- copy-out: batch copy approved files to host
- approval info and audit trail
"""

import errno
import io
import logging
import os
import stat

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .deps import (
    FILE_TOOLS_AVAILABLE,
    SANDBOX_AVAILABLE,
    sandbox_manager,
)
from .schemas import (
    HostBrowseEntry,
    HostBrowseResponse,
    QuickSandboxSessionInfo,
    QuickSandboxStatusResponse,
    QuickSandboxToggleRequest,
    QuickSandboxTTLRequest,
    SandboxApplyEntry,
    SandboxApplyRefusedEntry,
    SandboxApplyRequest,
    SandboxApplyResponse,
    SandboxApprovalAuditEntry,
    SandboxApprovalAuditResponse,
    SandboxApprovalInfoResponse,
    SandboxApproveRequest,
    SandboxApproveResponse,
    SandboxAuditEntry,
    SandboxAuditResponse,
    SandboxBindingResponse,
    SandboxBindRequest,
    SandboxCloneRequest,
    SandboxCloneResponse,
    SandboxConfirmDegradedResponse,
    SandboxConfirmDeletionsRefused,
    SandboxConfirmDeletionsRequest,
    SandboxConfirmDeletionsResponse,
    SandboxCopyOutEntry,
    SandboxCopyOutResponse,
    SandboxCreateRequest,
    SandboxCreateResponse,
    SandboxDestroyResponse,
    SandboxDiffEntry,
    SandboxDiffResponse,
    SandboxExecuteRequest,
    SandboxExecuteResponse,
    SandboxFileEntry,
    SandboxFilesResponse,
    SandboxInjectRequest,
    SandboxInjectResponse,
    SandboxNetworkToggleRequest,
    SandboxNetworkToggleResponse,
    SandboxPreviewResponse,
    SandboxProvisionRefusedLine,
    SandboxProvisionRequest,
    SandboxProvisionResponse,
    SandboxRejectResponse,
    SandboxSessionInfo,
    SandboxStatusResponse,
    SandboxStopResponse,
    SandboxUploadRefused,
    SandboxUploadResponse,
)

# The conversation <-> workspace binding store; guarded so the
# router still loads if the module is absent in a partial build.
try:
    from opti_oignon import sandbox_workspace as _ws
    WORKSPACE_BINDING_AVAILABLE = True
except ImportError:
    _ws = None
    WORKSPACE_BINDING_AVAILABLE = False

# The binding-layer egress gate; guarded the same way. The
# fail-secure direction is REFUSAL: with the module absent, network_allowed
# surfaces False on /status and the network/provision routes answer 503 --
# an unavailable gate never permits.
try:
    from opti_oignon import sandbox_egress as _eg
    EGRESS_AVAILABLE = True
except ImportError:
    _eg = None
    EGRESS_AVAILABLE = False

# Emergency-stop admission guard (a stopped system refuses honestly)
try:
    from opti_oignon import emergency_stop as _emergency_stop
except Exception:
    _emergency_stop = None

# The disk soft-quota refusal raised by the inject paths.
try:
    from opti_oignon.sandbox_manager import (
        WorkspaceQuotaExceeded as _QuotaError,
    )
except ImportError:
    class _QuotaError(Exception):  # type: ignore[no-redef]
        """Placeholder when the manager module is absent."""

# effective_user_id isolation pattern for workspace ownership; the
# fallback keeps the single-user posture when the module is absent.
try:
    from opti_oignon.user_isolation import effective_user_id as _effective_user_id
except ImportError:
    def _effective_user_id(user_id, single_user_mode: bool = True) -> str:  # type: ignore[misc]
        return user_id or "local"

# Quick sandbox imports
try:
    from opti_oignon.quick_sandbox import (
        QUICK_SANDBOX_AVAILABLE,
    )
    from opti_oignon.quick_sandbox import (
        quick_sandbox_manager as _qs_manager,
    )
except ImportError:
    _qs_manager = None
    QUICK_SANDBOX_AVAILABLE = False

logger = logging.getLogger(__name__)

# Audit fix: require authentication for all endpoints
try:
    from .routes_auth import _get_current_user
    _auth_dep = [Depends(_get_current_user)]
except ImportError:
    # No route here is served without the authentication it asks: refused (503), as in routes_security.
    async def _get_current_user() -> dict:  # type: ignore[no-redef]
        raise HTTPException(status_code=503, detail="Authentication unavailable: these endpoints are disabled.")

    _auth_dep = [Depends(_get_current_user)]


def _current_uid(user: dict) -> str:
    """The effective owner id of the calling user."""
    return _effective_user_id((user or {}).get("sub"))

_DEGRADED_REQUEST_REFUSED = (
    "allow_degraded is refused: a degraded (tempdir) sandbox is decided by "
    "the server configuration and confirmed by the user through "
    "POST /api/sandbox/confirm-degraded, never by a request"
)

router = APIRouter(prefix="/api/sandbox", tags=["sandbox"], dependencies=_auth_dep)

# Audit fix: restrict copy-out destination to the data directory.
# Without this, an API caller could write to arbitrary host paths
# (e.g. /etc/cron.d/, ~/.ssh/) which breaks the sandbox security model.
_ALLOWED_EXPORT_ROOT = os.path.realpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "data")
)

# Default export directory for copy-out: under the export root whatever the server's current directory (a path
# relative to it was refused by the check below wherever the server was not started from the checkout's root)
# The names a clone may be told to leave out.
_LEFT_OUT_MOST = 20000
_DEFAULT_EXPORT_DIR = os.path.join(_ALLOWED_EXPORT_ROOT, "sandbox_exports")


def _validate_dest_dir(dest: str) -> str:
    """Validate that dest_dir resolves within the allowed export root.

    Returns the validated, real path. Raises HTTPException if the path
    escapes the allowed directory.
    """
    resolved = os.path.realpath(dest)
    if (
        not resolved.startswith(_ALLOWED_EXPORT_ROOT + os.sep)
        and resolved != _ALLOWED_EXPORT_ROOT
    ):
        raise HTTPException(
            status_code=403,
            detail=(
                f"Destination directory must be within the data/ directory. "
                f"Resolved path '{resolved}' is outside '{_ALLOWED_EXPORT_ROOT}'. "
                f"This restriction prevents sandbox copy-out to arbitrary host paths."
            ),
        )
    return resolved


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _require_sandbox():
    """Raise 503 if sandbox is not available."""
    if not SANDBOX_AVAILABLE or sandbox_manager is None:
        raise HTTPException(status_code=503, detail="Sandbox not available")


def _why_not_read(exc: OSError) -> str:
    """What a refusal of ``_open_in_workspace`` says of a path, to whoever
    asked for it (the manager's wording for the export's reader)."""
    if isinstance(exc, (FileNotFoundError, NotADirectoryError)):
        return "File not found"
    if exc.errno == errno.ELOOP:
        return "A link stands there, not followed"
    if exc.errno == errno.EPERM and exc.strerror:
        return exc.strerror[:1].upper() + exc.strerror[1:]
    return exc.strerror or str(exc)


def _open_in_workspace(workspace: str, relative: str) -> int:
    """A read-only descriptor of the regular file ``relative`` names in the
    workspace, reached one component at a time beneath the workspace's real
    path without following a link and opened without waiting: a link on the
    way or at the name -- one the sandbox made, or put there after a check --
    is refused, never followed, and so is anything but a regular file with
    one name (``OSError``), as an export reads its source."""
    parts = [part for part in relative.split("/") if part not in ("", ".")]
    if not parts or ".." in parts:
        raise OSError(errno.EINVAL, "not a path in the workspace", relative)
    nofollow = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    folder = os.open(
        os.path.realpath(workspace),
        getattr(os, "O_PATH", os.O_RDONLY) | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0),
    )
    try:
        for part in parts[:-1]:
            inner = os.open(
                part,
                getattr(os, "O_PATH", os.O_RDONLY) | getattr(os, "O_DIRECTORY", 0) | nofollow,
                dir_fd=folder,
            )
            os.close(folder)
            folder = inner
        fd = os.open(
            parts[-1], os.O_RDONLY | nofollow | getattr(os, "O_NONBLOCK", 0), dir_fd=folder
        )
    finally:
        os.close(folder)
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        os.close(fd)
        why = "not a regular file" if not stat.S_ISREG(st.st_mode) else "a second name of a file (a hard link)"
        raise OSError(errno.EPERM, why, relative)
    return fd


class _HeldFileResponse(FileResponse):
    """A download of the file a descriptor holds. The response names the
    checked path, and sends -- stats and opens -- the descriptor's own file
    through ``/proc/self/fd``, whatever the name now points at; where no
    ``/proc/self/fd`` exists, it sends the file from the descriptor itself.
    It is sent while the descriptor is held: a server's offer to send the
    path itself later (``http.response.pathsend``) is declined. The
    descriptor is closed once it is sent, or when the response goes."""

    def __init__(self, fd: int, **kwargs):
        super().__init__(**kwargs)
        self._held = fd

    def _release(self) -> None:
        held, self._held = self._held, None
        if held is not None:
            os.close(held)

    async def __call__(self, scope, receive, send):
        try:
            if os.path.isdir("/proc/self/fd"):
                self.path = f"/proc/self/fd/{self._held}"
                extensions = {
                    name: value
                    for name, value in scope.get("extensions", {}).items()
                    if name != "http.response.pathsend"
                }
                await super().__call__(
                    {**scope, "extensions": extensions}, receive, send
                )
            else:
                await self._send_held(scope, send)
        finally:
            self._release()

    async def _send_held(self, scope, send) -> None:
        """The held file sent whole from its descriptor."""
        self.set_stat_headers(os.fstat(self._held))
        await send({
            "type": "http.response.start",
            "status": self.status_code,
            "headers": self.raw_headers,
        })
        offset = 0
        while scope.get("method") != "HEAD":
            chunk = os.pread(self._held, self.chunk_size, offset)
            if not chunk:
                break
            offset += len(chunk)
            await send({"type": "http.response.body", "body": chunk, "more_body": True})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    def __del__(self):
        self._release()


# ---------------------------------------------------------------------------
# System-level endpoints (no session_id in path)
# ---------------------------------------------------------------------------

@router.get("/status", response_model=SandboxStatusResponse)
def get_sandbox_status() -> dict:
    """Get overall sandbox system status."""
    if not SANDBOX_AVAILABLE or sandbox_manager is None:
        return SandboxStatusResponse(available=False)

    # The live egress-gate answer (fail-secure False when the gate is
    # absent or errors) plus the configured caps for the settings strip.
    network_allowed = False
    if EGRESS_AVAILABLE and _eg is not None:
        try:
            network_allowed = bool(_eg.network_allowed())
        except Exception:
            network_allowed = False
    cfg = sandbox_manager.config
    return SandboxStatusResponse(
        available=True,
        enabled=sandbox_manager.config.enabled,
        isolation_backend=sandbox_manager.isolation_backend.value,
        bwrap_available=sandbox_manager.bwrap_available,
        degraded_mode=sandbox_manager.degraded_mode,
        degraded_confirmed=sandbox_manager.degraded_confirmed,
        active_sessions=sandbox_manager.active_session_count,
        max_sessions=sandbox_manager.config.max_concurrent_sessions,
        network_allowed=network_allowed,
        command_timeout_default=cfg.command_timeout,
        limit_memory_bytes=cfg.limit_memory_bytes,
        nproc_room=cfg.nproc_room,
        limit_cpu_seconds=cfg.limit_cpu_seconds,
        disk_soft_limit_bytes=cfg.disk_soft_limit_bytes,
        **_vault_state(),
    )


def _vault_state() -> dict:
    """What the page says of the workspaces that last."""
    vaults = getattr(sandbox_manager, "vaults", None)
    if vaults is None:
        return {"vault_refusal": "No folder is set for them"}
    try:
        from opti_oignon import encryption
        guarded = encryption.keyfile_wrapped()
    except Exception:
        guarded = False
    return {
        "vault_refusal": vaults.refusal(),
        "vault_used_bytes": vaults.used_bytes(),
        "vault_limit_bytes": vaults.limit_bytes,
        "vault_passphrase": guarded,
    }


@router.post("/confirm-degraded", response_model=SandboxConfirmDegradedResponse)
def confirm_degraded_mode() -> dict:
    """Confirm willingness to run in degraded (tempdir) mode.

    Must be called before creating sandboxes when bwrap is unavailable
    and require_degraded_confirmation is True.
    """
    _require_sandbox()

    warning = sandbox_manager.confirm_degraded_mode()
    return SandboxConfirmDegradedResponse(
        confirmed=True,
        warning=warning,
    )


@router.post("/create", response_model=SandboxCreateResponse)
def create_sandbox(
    request: SandboxCreateRequest,
    current_user: dict = Depends(_get_current_user),
) -> dict:
    """Create a new sandbox session (workspace)."""
    if _emergency_stop is not None:
        _emergency_stop.guard_http()  # Refused, not hung
    _require_sandbox()
    if request.allow_degraded:
        raise HTTPException(status_code=400, detail=_DEGRADED_REQUEST_REFUSED)

    try:
        make = getattr(sandbox_manager, "create_kept", None) or sandbox_manager.create_sandbox
        session = make(
            session_id=request.session_id or None,
            label=request.label,
            owner_user_id=_current_uid(current_user),
            timeout_override=request.timeout,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    return SandboxCreateResponse(
        session_id=session.session_id,
        workspace_path=session.workspace_path,
        isolation_backend=session.isolation_backend.value,
        degraded=sandbox_manager.degraded_mode,
        label=session.label,
        lasts=getattr(session, "vault_id", None) is not None,
    )


@router.post("/inject", response_model=SandboxInjectResponse)
def inject_files(request: SandboxInjectRequest) -> dict:
    """Inject files from the host into a sandbox."""
    _require_sandbox()

    try:
        injected = sandbox_manager.inject_files(
            request.session_id, request.file_paths
        )
    except _QuotaError as exc:
        # The disk soft quota refuses the copy-in (413), never kills
        # the workspace.
        raise HTTPException(status_code=413, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    return SandboxInjectResponse(
        session_id=request.session_id,
        injected_count=len(injected),
        injected_paths=injected,
    )


@router.post("/execute", response_model=SandboxExecuteResponse)
def execute_sandbox_tool(request: SandboxExecuteRequest) -> dict:
    """Execute a tool within a sandbox session.

    Supported tool_name values: bash, view, create_file, str_replace.
    Arguments vary per tool -- see tool definitions.
    """
    if _emergency_stop is not None:
        _emergency_stop.guard_http()  # Refused, not hung
    _require_sandbox()
    if not FILE_TOOLS_AVAILABLE:
        raise HTTPException(
            status_code=503, detail="File tools not available"
        )

    from opti_oignon.file_tools import (
        _handle_sandbox_bash,
        _handle_sandbox_create_file,
        _handle_sandbox_str_replace,
        _handle_sandbox_view,
    )

    tool_map = {
        "bash": _handle_sandbox_bash,
        "sandbox_bash": _handle_sandbox_bash,
        "view": _handle_sandbox_view,
        "sandbox_view": _handle_sandbox_view,
        "create_file": _handle_sandbox_create_file,
        "sandbox_create_file": _handle_sandbox_create_file,
        "str_replace": _handle_sandbox_str_replace,
        "sandbox_str_replace": _handle_sandbox_str_replace,
    }

    handler = tool_map.get(request.tool_name)
    if handler is None:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown tool: {request.tool_name}. "
                f"Available: {list(tool_map.keys())}"
            ),
        )

    try:
        args = dict(request.arguments)
        args["session_id"] = request.session_id
        args["_sandbox_manager"] = sandbox_manager
        result_str = handler(**args)
    except TypeError as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid arguments: {exc}"
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    # Parse result to detect blocked/timeout status
    blocked = "BLOCKED" in result_str
    timed_out = "TIMEOUT" in result_str
    block_reason = ""
    if blocked and "Reason:" in result_str:
        lines = result_str.split("\n")
        for line in lines:
            if line.startswith("Reason:"):
                block_reason = line[len("Reason:"):].strip()
                break

    return SandboxExecuteResponse(
        session_id=request.session_id,
        tool_name=request.tool_name,
        result=result_str,
        blocked=blocked,
        block_reason=block_reason,
        timed_out=timed_out,
        isolation_backend=sandbox_manager.isolation_backend.value,
    )


@router.get("/sessions", response_model=list[SandboxSessionInfo])
def list_sessions() -> list:
    """List all sandbox sessions.

    Each row is enriched with ``has_cloned_baseline`` from the
    manifests store (guarded; absent store means False) so the settings
    strip can sharpen the exfiltration warning when host files were
    cloned in.
    """
    if not SANDBOX_AVAILABLE or sandbox_manager is None:
        return []

    rows = sandbox_manager.list_sessions()
    if WORKSPACE_BINDING_AVAILABLE and _ws is not None:
        try:
            manifests = _ws.get_workspace_manifests()
            for row in rows:
                sid = row.get("session_id", "")
                row["has_cloned_baseline"] = bool(
                    sid and manifests.get_cloned_root(
                        sid, row.get("workspace_path", "")
                    )
                )
        except Exception:  # pragma: no cover - enrichment must not break
            logger.exception("has_cloned_baseline enrichment failed")

    # bound_conversation_id (frontend contract): the explicit workspace
    # binding takes priority; otherwise fall back to the conversation that
    # created the quick-sandbox session (auto-created sessions are keyed by
    # conversation_id but never explicitly bound). None means detached.
    for row in rows:
        sid = row.get("session_id", "")
        bound: str | None = None
        if WORKSPACE_BINDING_AVAILABLE and _ws is not None:
            try:
                bound = _ws.get_workspace_bindings().get_conversation_for(sid)
            except Exception:  # pragma: no cover - enrichment must not break
                bound = None
        if (
            bound is None
            and QUICK_SANDBOX_AVAILABLE
            and _qs_manager is not None
        ):
            try:
                qs = _qs_manager.get_session(sid)
                bound = qs.conversation_id if qs is not None else None
            except Exception:  # pragma: no cover - enrichment must not break
                bound = None
        row["bound_conversation_id"] = bound

    return [SandboxSessionInfo(**s) for s in rows]


class SandboxSavedInfo(BaseModel):
    """A workspace that was put away."""
    vault_id: str
    readable: bool = True
    why: str = ""
    label: str = ""
    session_id: str = ""
    conversation_id: str | None = None
    size: int = 0
    last_activity: float = 0.0
    by_chat: bool = False


def _require_vaults():
    _require_sandbox()
    vaults = getattr(sandbox_manager, "vaults", None)
    if vaults is None:
        raise HTTPException(status_code=503, detail="No workspace is kept here")
    return vaults


def _owned_saved(vault_id: str, current_user: dict) -> dict:
    """The saved workspace of this user: 404 for one that is not there, or is another user's. One that cannot be
    read has no owner to compare; a server with several users leaves it to its keeper."""
    uid = _current_uid(current_user)
    for one in _require_vaults().saved():
        if one["vault_id"] == vault_id and (one.get("owner_user_id") == uid or (not one["readable"] and uid == "local")):
            return one
    raise HTTPException(status_code=404, detail="No such saved workspace")


@router.get("/saved", response_model=list[SandboxSavedInfo])
def list_saved_workspaces(current_user: dict = Depends(_get_current_user)) -> list:
    """The workspaces that were put away, the last used first."""
    vaults = getattr(sandbox_manager, "vaults", None) if SANDBOX_AVAILABLE else None
    if vaults is None:
        return []
    uid = _current_uid(current_user)
    return [
        SandboxSavedInfo(**{k: v for k, v in one.items() if k in SandboxSavedInfo.model_fields and v is not None})
        for one in vaults.saved()
        if one.get("owner_user_id") == uid or (not one["readable"] and uid == "local")
    ]


@router.post("/saved/{vault_id}/open", response_model=SandboxCreateResponse)
def open_saved_workspace(vault_id: str, current_user: dict = Depends(_get_current_user)) -> dict:
    """Open a saved workspace again, with its files. What was approved in it, and its network, are asked again."""
    if _emergency_stop is not None:
        _emergency_stop.guard_http()
    _owned_saved(vault_id, current_user)
    try:
        session = sandbox_manager.reopen_workspace(vault_id, _current_uid(current_user))
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return SandboxCreateResponse(
        session_id=session.session_id,
        workspace_path=session.workspace_path,
        isolation_backend=session.isolation_backend.value,
        degraded=sandbox_manager.degraded_mode,
        label=session.label,
        lasts=True,
    )


@router.delete("/saved/{vault_id}", response_model=SandboxDestroyResponse)
def delete_saved_workspace(vault_id: str, current_user: dict = Depends(_get_current_user)) -> dict:
    """Delete a saved workspace for good: its key first, then its files."""
    _owned_saved(vault_id, current_user)
    try:
        sandbox_manager.delete_saved(vault_id)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return SandboxDestroyResponse(session_id=vault_id, destroyed=True)


@router.post("/{session_id}/save", response_model=SandboxDestroyResponse)
def save_workspace(session_id: str, current_user: dict = Depends(_get_current_user)) -> dict:
    """Put a workspace away: its files are kept, encrypted, and its place is free. ``destroyed`` says that it is no
    longer open."""
    _require_vaults()
    session = _require_owned_session(session_id, current_user)
    if session.vault_id is None:
        raise HTTPException(status_code=409, detail="This workspace is a plain folder: it cannot be kept")
    try:
        closed = sandbox_manager.close_workspace(session_id)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return SandboxDestroyResponse(session_id=session_id, destroyed=closed)


@router.get("/audit", response_model=SandboxAuditResponse)
def get_audit_log(session_id: str | None = None, limit: int = 100) -> dict:
    """Get sandbox audit log entries.

    If session_id is provided, returns only that session's entries.
    Otherwise returns the most recent entries across all sessions.
    """
    if not SANDBOX_AVAILABLE or sandbox_manager is None:
        return SandboxAuditResponse()

    if session_id:
        raw = sandbox_manager.audit.get_session_log(session_id)
    else:
        raw = sandbox_manager.audit.get_all_logs(limit=limit)

    entries = [
        SandboxAuditEntry(
            id=e.get("id", 0),
            session_id=e.get("session_id", ""),
            timestamp=e.get("timestamp", 0.0),
            command=e.get("command", ""),
            return_code=e.get("return_code"),
            blocked=bool(e.get("blocked", 0)),
            block_reason=e.get("block_reason", ""),
            timed_out=bool(e.get("timed_out", 0)),
            stdout_len=e.get("stdout_len", 0),
            stderr_len=e.get("stderr_len", 0),
            isolation_backend=e.get("isolation_backend", ""),
        )
        for e in raw
    ]
    return SandboxAuditResponse(entries=entries, count=len(entries))


# ---------------------------------------------------------------------------
# Session-level endpoints: file listing with approval status
# ---------------------------------------------------------------------------

@router.get("/files/{session_id}", response_model=SandboxFilesResponse)
def list_sandbox_files(session_id: str) -> dict:
    """List files in a sandbox workspace with approval status."""
    _require_sandbox()

    try:
        files = sandbox_manager.extract_files(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    approval_info = sandbox_manager.get_approval_info(session_id)

    entries = [
        SandboxFileEntry(
            path=f["path"],
            size=f["size"],
            modified=f["modified"],
            approved=sandbox_manager.is_file_approved(session_id, f["path"]),
        )
        for f in files
    ]
    return SandboxFilesResponse(
        session_id=session_id,
        files=entries,
        count=len(entries),
        approval_state=approval_info.get("approval_state", "pending"),
    )


# ---------------------------------------------------------------------------
# Preview endpoint
# ---------------------------------------------------------------------------

@router.get(
    "/preview/{session_id}/{path:path}",
    response_model=SandboxPreviewResponse,
)
def preview_sandbox_file(session_id: str, path: str) -> dict:
    """Preview a file from a sandbox (text content, capped at 64KB).

    Binary files return a hex preview capped at 2KB.
    """
    _require_sandbox()

    try:
        preview = sandbox_manager.preview_file(session_id, path)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    return SandboxPreviewResponse(
        session_id=session_id,
        path=preview["path"],
        content=preview["content"],
        size=preview["size"],
        truncated=preview["truncated"],
        is_binary=preview["is_binary"],
    )


# ---------------------------------------------------------------------------
# Download endpoint (binary, requires approval)
# ---------------------------------------------------------------------------

@router.get("/download/{session_id}/{path:path}")
def download_sandbox_file(session_id: str, path: str) -> FileResponse:
    """Download a single approved file from the sandbox as binary.

    Returns 403 if the file has not been approved for copy-out.
    """
    _require_sandbox()

    if not sandbox_manager.is_file_approved(session_id, path):
        raise HTTPException(
            status_code=403,
            detail=(
                f"File not approved for download: {path}. "
                f"Approve it first via POST /api/sandbox/{{session_id}}/approve"
            ),
        )

    try:
        workspace = sandbox_manager._get_active_workspace(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    from opti_oignon.sandbox_manager import validate_sandbox_path

    valid, resolved, err = validate_sandbox_path(workspace, path)
    if not valid:
        raise HTTPException(status_code=400, detail=f"Invalid path: {err}")
    # The checked path is opened beneath the workspace through no link; the
    # file sent is the file opened, never what a link put after the check
    # names
    root = os.path.realpath(workspace)
    try:
        fd = _open_in_workspace(root, os.path.relpath(resolved, root))
    except OSError as exc:
        raise HTTPException(status_code=404, detail=f"{_why_not_read(exc)}: {path}")

    return _HeldFileResponse(
        fd,
        path=resolved,
        filename=os.path.basename(path),
        media_type="application/octet-stream",
    )


# ---------------------------------------------------------------------------
# Approve endpoint
# ---------------------------------------------------------------------------

@router.post(
    "/{session_id}/approve",
    response_model=SandboxApproveResponse,
)
def approve_sandbox_files(session_id: str, request: SandboxApproveRequest) -> dict:
    """Approve specific files for copy-out from the sandbox.

    No auto-approve: only the paths listed in the request are approved.
    Approval is additive (calling twice adds more paths).
    """
    _require_sandbox()

    try:
        approved = sandbox_manager.approve_files(session_id, request.paths)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    info = sandbox_manager.get_approval_info(session_id)

    return SandboxApproveResponse(
        session_id=session_id,
        approved_paths=approved,
        approved_count=len(approved),
        approval_state=info["approval_state"],
    )


# ---------------------------------------------------------------------------
# Copy-out endpoint (batch copy approved files to host)
# ---------------------------------------------------------------------------

@router.post(
    "/{session_id}/copy-out",
    response_model=SandboxCopyOutResponse,
)
def copy_out_sandbox_files(session_id: str, request: SandboxApproveRequest) -> dict:
    """Copy approved files from the sandbox to the host filesystem.

    The dest_dir is validated to stay within the data/
    directory. Copies only files that have been approved.
    """
    _require_sandbox()

    dest = request.dest_dir or _DEFAULT_EXPORT_DIR
    dest = _validate_dest_dir(dest)

    try:
        results = sandbox_manager.copy_out_batch(
            session_id, request.paths, dest,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    entries = [
        SandboxCopyOutEntry(
            src_path=r["src_path"],
            dest_path=r["dest_path"],
            size=r["size"],
        )
        for r in results
    ]

    return SandboxCopyOutResponse(
        session_id=session_id,
        copied=entries,
        copied_count=len(entries),
        dest_dir=os.path.realpath(dest),
    )


# ---------------------------------------------------------------------------
# Reject endpoint
# ---------------------------------------------------------------------------

@router.post(
    "/{session_id}/reject",
    response_model=SandboxRejectResponse,
)
def reject_sandbox_files(session_id: str) -> dict:
    """Reject all files in a sandbox, preventing any copy-out."""
    _require_sandbox()

    try:
        sandbox_manager.reject_files(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    return SandboxRejectResponse(
        session_id=session_id,
        rejected=True,
        approval_state="rejected",
    )


# ---------------------------------------------------------------------------
# Approval info endpoint
# ---------------------------------------------------------------------------

@router.get(
    "/{session_id}/approval",
    response_model=SandboxApprovalInfoResponse,
)
def get_approval_info(session_id: str) -> dict:
    """Get approval state summary for a sandbox session."""
    _require_sandbox()

    info = sandbox_manager.get_approval_info(session_id)

    return SandboxApprovalInfoResponse(
        session_id=session_id,
        approval_state=info["approval_state"],
        approved_paths=info["approved_paths"],
        approved_at=info["approved_at"],
    )


# ---------------------------------------------------------------------------
# Approval audit endpoint
# ---------------------------------------------------------------------------

@router.get(
    "/{session_id}/approval-audit",
    response_model=SandboxApprovalAuditResponse,
)
def get_approval_audit(session_id: str) -> dict:
    """Get approval audit trail for a sandbox session."""
    _require_sandbox()

    raw = sandbox_manager.audit.get_approval_log(session_id)

    entries = [
        SandboxApprovalAuditEntry(
            id=e.get("id", 0),
            session_id=e.get("session_id", ""),
            timestamp=e.get("timestamp", 0.0),
            action=e.get("action", ""),
            paths=e.get("paths", ""),
            dest_dir=e.get("dest_dir", ""),
            detail=e.get("detail", ""),
        )
        for e in raw
    ]
    return SandboxApprovalAuditResponse(
        entries=entries,
        count=len(entries),
    )


# ---------------------------------------------------------------------------
# Quick Sandbox endpoints
# ---------------------------------------------------------------------------

@router.get("/quick/status", response_model=QuickSandboxStatusResponse)
def get_quick_sandbox_status() -> dict:
    """Get quick sandbox status and configuration."""
    if not QUICK_SANDBOX_AVAILABLE or _qs_manager is None:
        return QuickSandboxStatusResponse(
            enabled=False,
            available=False,
        )
    status = _qs_manager.get_status()
    return QuickSandboxStatusResponse(**status)


@router.post("/quick/toggle", response_model=QuickSandboxStatusResponse)
def toggle_quick_sandbox(request: QuickSandboxToggleRequest) -> dict:
    """Enable or disable quick sandbox mode."""
    if not QUICK_SANDBOX_AVAILABLE or _qs_manager is None:
        raise HTTPException(
            status_code=503,
            detail="Quick sandbox not available (missing dependencies)",
        )
    _qs_manager.enabled = request.enabled
    logger.info("Quick sandbox toggled: enabled=%s", request.enabled)
    status = _qs_manager.get_status()
    return QuickSandboxStatusResponse(**status)


@router.get(
    "/quick/sessions", response_model=list[QuickSandboxSessionInfo]
)
def list_quick_sandbox_sessions() -> list:
    """List active quick sandbox sessions."""
    if not QUICK_SANDBOX_AVAILABLE or _qs_manager is None:
        return []
    sessions = _qs_manager.list_sessions()
    return [QuickSandboxSessionInfo(**s) for s in sessions]


@router.post("/quick/cleanup")
def cleanup_quick_sandbox_sessions() -> dict:
    """Destroy all expired quick sandbox sessions."""
    if not QUICK_SANDBOX_AVAILABLE or _qs_manager is None:
        return {"destroyed": 0}
    count = _qs_manager.cleanup_expired()
    return {"destroyed": count}


@router.delete("/quick/{session_id}")
def destroy_quick_sandbox_session(session_id: str) -> dict:
    """Destroy a specific quick sandbox session."""
    if not QUICK_SANDBOX_AVAILABLE or _qs_manager is None:
        raise HTTPException(
            status_code=503,
            detail="Quick sandbox not available",
        )
    destroyed = _qs_manager.destroy_session(session_id)
    if not destroyed:
        raise HTTPException(
            status_code=404,
            detail=f"Quick sandbox session not found: {session_id}",
        )
    return {"session_id": session_id, "destroyed": True}


@router.post(
    "/quick/{session_id}/ttl", response_model=QuickSandboxSessionInfo
)
def set_quick_sandbox_ttl(
    session_id: str, request: QuickSandboxTTLRequest
) -> QuickSandboxSessionInfo:
    """Change a quick sandbox session's auto-destroy (inactivity) timeout.

    The activity clock is reset so the new window starts now.
    """
    if not QUICK_SANDBOX_AVAILABLE or _qs_manager is None:
        raise HTTPException(
            status_code=503,
            detail="Quick sandbox not available",
        )
    try:
        updated = _qs_manager.set_session_auto_destroy(
            session_id, request.auto_destroy_minutes
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(
            status_code=404,
            detail=f"Quick sandbox session not found: {session_id}",
        )
    for s in _qs_manager.list_sessions():
        if s["session_id"] == session_id:
            return QuickSandboxSessionInfo(**s)
    raise HTTPException(
        status_code=404,
        detail=f"Quick sandbox session not found: {session_id}",
    )


# ---------------------------------------------------------------------------
# Parametric catch-all (MUST be LAST to avoid shadowing literal routes)
# ---------------------------------------------------------------------------

@router.post("/{session_id}/stop", response_model=SandboxStopResponse)
def stop_sandbox_command(
    session_id: str,
    current_user: dict = Depends(_get_current_user),
) -> dict:
    """SIGKILL the workspace's running command; keep the workspace.

    Honest semantics: 404 for an unknown session, 403 for a foreign owner,
    and stopped=False (200) when nothing was running -- a no-op, never an
    error that leaks state. Files persist for inspection.
    """
    _require_sandbox()

    session = sandbox_manager.get_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail=f"Session not found: {session_id}",
        )
    if session.owner_user_id != _current_uid(current_user):
        raise HTTPException(
            status_code=403,
            detail="Workspace is not owned by this user",
        )

    try:
        stopped = sandbox_manager.stop_command(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    return SandboxStopResponse(session_id=session_id, stopped=stopped)


# ---------------------------------------------------------------------------
# Conversation binding
# ---------------------------------------------------------------------------

def _require_bindings():
    """Raise 503 if the binding store is not available."""
    if not WORKSPACE_BINDING_AVAILABLE or _ws is None:
        raise HTTPException(
            status_code=503, detail="Workspace binding not available"
        )
    return _ws.get_workspace_bindings()


@router.post("/bind", response_model=SandboxBindingResponse)
def bind_conversation(
    request: SandboxBindRequest,
    current_user: dict = Depends(_get_current_user),
) -> dict:
    """Bind a conversation to a workspace (rebind allowed, audited).

    409 when the workspace is held by another conversation (at most one
    active conversation per workspace, for an unambiguous audit trail);
    403 on owner mismatch; 404 on an unknown workspace.
    """
    _require_sandbox()
    bindings = _require_bindings()

    try:
        bindings.bind(
            request.conversation_id,
            request.session_id,
            user_id=_current_uid(current_user),
            manager=sandbox_manager,
        )
    except _ws.WorkspaceNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except _ws.WorkspaceOwnerMismatch as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except _ws.WorkspaceAlreadyBound as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except _ws.WorkspaceBindingError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return SandboxBindingResponse(
        conversation_id=request.conversation_id,
        session_id=request.session_id,
        bound=True,
    )


class SandboxHandoverRequest(BaseModel):
    """Give a conversation's workspace, and what its last run left, to another conversation."""
    conversation_id: str
    to: str


@router.get("/handover")
def left_to_go_on(conversation_id: str = "", current_user: dict = Depends(_get_current_user)) -> dict:
    """What the last agent run of this conversation left in its workspace when it stopped before its end, to be read
    and gone on from; null when there is nothing, or no workspace to go on in. 403 on owner mismatch."""
    _require_sandbox()
    held = _require_bindings().get_sandbox_for(conversation_id, manager=sandbox_manager) if conversation_id else None
    if held is None:
        return {"handover": None}
    _require_owned_session(held, current_user)
    from opti_oignon.api.routes_agent import get_run_manager

    return {"handover": get_run_manager().left(conversation_id)}


@router.post("/handover", response_model=SandboxBindingResponse)
def hand_over(
    request: SandboxHandoverRequest,
    current_user: dict = Depends(_get_current_user),
) -> dict:
    """Give a conversation's workspace, and what its last agent run left, to another conversation, in one step.

    409 when that run left nothing, a run is at work, or the other conversation already has a workspace; 403 on
    owner mismatch; 404 when the first conversation has no workspace.
    """
    _require_sandbox()
    bindings = _require_bindings()
    from opti_oignon.api.routes_agent import get_run_manager

    held: list[str] = []
    try:
        moved = get_run_manager().hand_over(request.conversation_id, request.to, lambda: held.append(
            bindings.move(request.conversation_id, request.to, user_id=_current_uid(current_user),
                          manager=sandbox_manager)))
    except _ws.WorkspaceNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except _ws.WorkspaceOwnerMismatch as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except _ws.WorkspaceAlreadyBound as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except _ws.WorkspaceBindingError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    if not moved:
        raise HTTPException(status_code=409, detail="Nothing was left to go on from here, or a run is at work")
    return SandboxBindingResponse(conversation_id=request.to, session_id=held[0], bound=True)


@router.delete("/bind/{conversation_id}", response_model=SandboxBindingResponse)
def unbind_conversation(
    conversation_id: str,
    current_user: dict = Depends(_get_current_user),
) -> dict:
    """Release a conversation's workspace binding (no-op when unbound)."""
    _require_sandbox()
    bindings = _require_bindings()

    try:
        bindings.unbind(
            conversation_id,
            user_id=_current_uid(current_user),
            manager=sandbox_manager,
        )
    except _ws.WorkspaceOwnerMismatch as exc:
        raise HTTPException(status_code=403, detail=str(exc))

    return SandboxBindingResponse(
        conversation_id=conversation_id,
        session_id=None,
        bound=False,
    )


@router.get("/bind/{conversation_id}", response_model=SandboxBindingResponse)
def get_conversation_binding(conversation_id: str) -> dict:
    """The workspace currently bound to a conversation, if any."""
    _require_sandbox()
    bindings = _require_bindings()

    sid = bindings.get_sandbox_for(conversation_id, manager=sandbox_manager)
    return SandboxBindingResponse(
        conversation_id=conversation_id,
        session_id=sid,
        bound=sid is not None,
    )


# ---------------------------------------------------------------------------
# Copy-in: drag-and-drop upload, allowlisted host browse,
# symlink-safe host clone. All three are EXPLICIT user actions through the
# manager UI -- the model can trigger none of them. The baseline
# manifest (spec section 6.1, the seam the diff review consumes) is recorded
# here after a successful manager operation; the manager computes the hashes
# on the fly and never imports the manifest store (no cycle).
# ---------------------------------------------------------------------------

def _require_owned_session(session_id: str, current_user: dict):
    """404 on an unknown session, 403 on a foreign owner (the codes)."""
    session = sandbox_manager.get_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail=f"Session not found: {session_id}",
        )
    if session.owner_user_id != _current_uid(current_user):
        raise HTTPException(
            status_code=403,
            detail="Workspace is not owned by this user",
        )
    return session


def _record_manifest(
    session_id: str,
    entries: dict,
    cloned_root: str | None = None,
    cloned_mount: str | None = None,
    *,
    session: object,
) -> int:
    """Record baseline-manifest entries for the workspace of ``session``,
    the session the route checked before the copy; honest no-op when the
    store is absent (a partial build): copy-in still works, the diff review
    then simply has no baseline -- the conservative failure mode. A session
    destroyed and made again under the id meanwhile has another workspace:
    its review never reads these entries (the files they name read as
    "added", or as its own baseline has them)."""
    if not entries:
        return 0
    if not WORKSPACE_BINDING_AVAILABLE or _ws is None:
        logger.warning(
            "Baseline manifest not recorded (store unavailable) for %s",
            session_id,
        )
        return 0
    try:
        manifests = _ws.get_workspace_manifests()
        manifests.record(
            session_id,
            entries,
            cloned_root=cloned_root,
            cloned_mount=cloned_mount,
            workspace=session.workspace_path,
        )
        return len(entries)
    except Exception:  # pragma: no cover - recording must not break copy-in
        logger.exception("Baseline manifest recording failed for %s", session_id)
        return 0


@router.post("/{session_id}/upload", response_model=SandboxUploadResponse)
def upload_workspace_files(
    session_id: str,
    files: list[UploadFile] = File(...),
    dest_subdir: str = Form(""),
    current_user: dict = Depends(_get_current_user),
) -> dict:
    """Multipart drag-and-drop copy-in (spec 5.1).

    No host filesystem path is ever enumerated or read by the server on
    this path -- the browser supplies the bytes. Sizes are summed BEFORE
    any write; an exceeded cap (request file count, per-file bytes, or the
    workspace quota) refuses the WHOLE request with 413 and the
    workspace untouched. Individually invalid names and destination
    collisions are refused per file in the 200 response, never overwritten.
    """
    _require_sandbox()
    session = _require_owned_session(session_id, current_user)

    items = []
    for upload in files:
        try:
            upload.file.seek(0, os.SEEK_END)
            size = upload.file.tell()
            upload.file.seek(0)
        except OSError:
            raise HTTPException(
                status_code=400,
                detail=f"Unreadable upload stream: {upload.filename!r}",
            )
        items.append((upload.filename or "", upload.file, size))

    try:
        result = sandbox_manager.upload_files(
            session_id, items, dest_subdir=dest_subdir
        )
    except _QuotaError as exc:
        raise HTTPException(status_code=413, detail=str(exc))
    except ValueError as exc:
        # The session was validated above: a destroy that ended it while
        # the files were copied is 404; any other ValueError is a refused
        # destination subdirectory (400), as before.
        code = 404 if "was destroyed" in str(exc) else 400
        raise HTTPException(status_code=code, detail=str(exc))

    manifest_entries = {
        w["relative_path"]: w["sha256"] for w in result["written"]
    }
    manifest_files = _record_manifest(
        session_id, manifest_entries, session=session
    )

    return SandboxUploadResponse(
        session_id=session_id,
        uploaded_paths=[w["relative_path"] for w in result["written"]],
        refused=[
            SandboxUploadRefused(name=r["name"], reason=r["reason"])
            for r in result["refused"]
        ],
        uploaded_bytes=result["written_bytes"],
        manifest_files=manifest_files,
    )


@router.get("/host/browse", response_model=HostBrowseResponse)
def browse_host_directory(path: str | None = None) -> dict:
    """Allowlisted host directory listing (spec 5.2a).

    Confinement runs BEFORE any existence check: a path outside the
    allowlisted share roots answers 403 whether or not it exists (no
    existence leak); a missing or non-directory path INSIDE a root answers
    404. With no path, the roots themselves are listed. Auth rides the
    router dependency; every browse is audited by the manager.
    """
    _require_sandbox()

    try:
        listing = sandbox_manager.browse_host(path)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    return HostBrowseResponse(
        path=listing["path"],
        roots=listing["roots"],
        entries=[HostBrowseEntry(**e) for e in listing["entries"]],
    )


@router.post("/{session_id}/clone", response_model=SandboxCloneResponse)
def clone_host_directory(
    session_id: str,
    request: SandboxCloneRequest,
    current_user: dict = Depends(_get_current_user),
) -> dict:
    """Clone an allowlisted host directory into the workspace (spec 5.2b).

    Symlink-safe (links skipped and counted, targets never exposed),
    specials skipped, caps and the workspace quota enforced by an exact
    pre-walk BEFORE any copy (413), destination collisions refused (409),
    sources outside the allowlisted roots refused (403). The baseline
    manifest (6.1) is recorded from the hashes computed during the copy;
    the cloned root is write-once -- the diff review's only implicit write-back
    target. Refusals are audited as host_clone_refused.
    """
    _require_sandbox()
    session = _require_owned_session(session_id, current_user)
    if len(getattr(request, "left_out", None) or ()) > _LEFT_OUT_MOST:
        raise HTTPException(status_code=422, detail=f"At most {_LEFT_OUT_MOST} names can be left out.")

    def _audit_refusal(detail: str) -> None:
        try:
            sandbox_manager.audit.log_approval(
                session_id,
                action="host_clone_refused",
                paths=[],
                detail=detail,
            )
        except Exception:  # pragma: no cover - audit must not mask the code
            logger.debug("clone refusal audit failed", exc_info=True)

    try:
        result = sandbox_manager.clone_directory(
            session_id, request.src_path, dest_subdir=request.dest_subdir,
            **({"left_out": request.left_out} if getattr(request, "left_out", None) else {}),
        )
    except PermissionError as exc:
        _audit_refusal(str(exc))
        raise HTTPException(status_code=403, detail=str(exc))
    except _QuotaError as exc:
        _audit_refusal(str(exc))
        raise HTTPException(status_code=413, detail=str(exc))
    except FileExistsError as exc:
        _audit_refusal(str(exc))
        raise HTTPException(status_code=409, detail=str(exc))
    except ValueError as exc:
        _audit_refusal(str(exc))
        # "Invalid destination" is a caller error on the workspace side
        # (400); any other ValueError is a missing/non-directory source
        # inside the allowlisted roots, or a destroy that ended the session
        # while it cloned (404).
        code = 400 if "Invalid destination" in str(exc) else 404
        raise HTTPException(status_code=code, detail=str(exc))

    manifest_files = _record_manifest(
        session_id,
        result["manifest"],
        cloned_root=result["cloned_root"],
        cloned_mount=result["dest"],
        session=session,
    )

    return SandboxCloneResponse(
        session_id=session_id,
        dest=result["dest"],
        cloned_root=result["cloned_root"],
        copied_files=result["copied_files"],
        copied_bytes=result["copied_bytes"],
        skipped_symlinks=result["skipped_symlinks"],
        skipped_special=result["skipped_special"],
        manifest_files=manifest_files,
    )


# ---------------------------------------------------------------------------
# Diff-gated write-back -- diff, deletion confirmation, apply
# ---------------------------------------------------------------------------

def _require_workspace_module() -> None:
    """503 when the workspace module is absent (partial build).

    The diff and the apply ARE the feature here; unlike the manifest
    recording (an honest no-op), they cannot degrade.
    """
    if not WORKSPACE_BINDING_AVAILABLE or _ws is None:
        raise HTTPException(
            status_code=503,
            detail="Workspace diff/apply not available in this build",
        )


def _compute_session_diff(session_id: str):
    """Run the workspace diff with the shared exception-to-code mapping."""
    try:
        return _ws.generate_workspace_diff(session_id, manager=sandbox_manager)
    except _ws.WorkspaceDiffBoundExceeded as exc:
        raise HTTPException(status_code=413, detail=str(exc))
    except _ws.WorkspaceReviewDrift as exc:
        # The workspace changed while it was reviewed, or could not be
        # read whole: nothing is shown
        raise HTTPException(status_code=409, detail=str(exc))
    except ValueError as exc:
        # Unknown, inactive, or destroyed while it was reviewed
        raise HTTPException(status_code=404, detail=str(exc))


class _Files:
    """A workspace's files for the notebook, read and written as the agent's own tools do."""

    def __init__(self, session_id: str) -> None:
        self._session_id = session_id

    def view(self, path: str) -> str:
        from opti_oignon.file_tools import _handle_sandbox_view

        return _handle_sandbox_view(self._session_id, path, _sandbox_manager=sandbox_manager)

    def create_file(self, path: str, content: str) -> str:
        from opti_oignon.file_tools import _handle_sandbox_create_file

        return _handle_sandbox_create_file(self._session_id, path, content, _sandbox_manager=sandbox_manager)


def _notebook_of(session_id: str, current_user: dict) -> tuple:
    from opti_oignon.agent import notebook, untrusted_context

    _require_sandbox()
    _require_owned_session(session_id, current_user)
    files = _Files(session_id)
    kept = notebook.held(files)
    if kept is None:
        raise HTTPException(status_code=409, detail="The notebook of this workspace cannot be read")
    return files, notebook.Notebook(kept, untrusted_context.UNTRUSTED_SOURCES)


@router.get("/{session_id}/notebook")
def read_notebook(session_id: str, current_user: dict = Depends(_get_current_user)) -> dict:
    """What the agent noted in this workspace, the last line first. Any program run there can have written it."""
    return {"lines": _notebook_of(session_id, current_user)[1].shown()}


@router.post("/{session_id}/notebook/{number}/take-back")
def take_back_a_note(session_id: str, number: int, current_user: dict = Depends(_get_current_user)) -> dict:
    """Strike a line of the notebook that no longer stands: the next task reads that it was taken back.

    409 while a run is at work, whose own notebook would be written over this one; 404 when no such line stands.
    """
    from opti_oignon.agent import notebook
    from opti_oignon.api.routes_agent import get_run_manager

    _require_sandbox()
    _require_owned_session(session_id, current_user)
    shown: list[dict] = []

    def strike() -> None:
        files, held = _notebook_of(session_id, current_user)
        if not held.strike(number):
            raise HTTPException(status_code=404, detail="No such line stands in the notebook")
        said = files.create_file(notebook.PATH, held.file(set()))
        if said.startswith("Error"):
            raise HTTPException(status_code=409, detail="The notebook could not be written")
        shown.extend(held.shown())

    # Read and written with no run between: the last line one leaves would be written over.
    if not get_run_manager().while_idle(strike):
        raise HTTPException(status_code=409, detail="A run is at work: wait for its end")
    return {"lines": shown}


def _copied_from(session_id: str, current_user: dict) -> tuple[str, dict[str, str]]:
    """The folder this workspace was copied from, and the files the copy was made of, path in it to digest."""
    from opti_oignon.mycelium import folders
    from opti_oignon.sandbox_workspace import get_workspace_manifests

    _require_sandbox()
    session = _require_owned_session(session_id, current_user)
    kept, place = get_workspace_manifests(), session.workspace_path
    root = kept.get_cloned_root(session_id, place)
    if not root:
        raise HTTPException(status_code=409, detail="This workspace was not copied from a folder: there is none to index")
    return root, folders.files_of(kept.get_manifest(session_id, place) or {}, kept.get_cloned_mount(session_id, place))


@router.get("/{session_id}/index")
def read_folder_index(session_id: str, current_user: dict = Depends(_get_current_user)) -> dict:
    """What the Mycelium holds of the folder this workspace was copied from."""
    from opti_oignon.mycelium import folders

    return folders.state(_copied_from(session_id, current_user)[0])


@router.post("/{session_id}/index")
def index_folder(session_id: str, current_user: dict = Depends(_get_current_user)) -> dict:
    """Index the files this workspace was copied from, so that its runs can search them; the pass goes on by itself."""
    from opti_oignon.mycelium import folders

    root, files = _copied_from(session_id, current_user)
    # As when it is written back to: a share withdrawn since, or a link put in the folder's place, is not read.
    try:
        if os.path.realpath(sandbox_manager.resolve_share_target(root)) != root:
            raise PermissionError("The folder is no longer the one that was copied")
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return folders.start(root, files)


@router.delete("/{session_id}/index")
def forget_folder_index(session_id: str, current_user: dict = Depends(_get_current_user)) -> dict:
    """Remove the index made of that folder; one its owner made by hand stays."""
    from opti_oignon.mycelium import folders
    from opti_oignon.mycelium.store import StoreError

    root, _files = _copied_from(session_id, current_user)
    try:
        forgotten = folders.forget(root)
    except StoreError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail="The index could not be removed whole: ask again") from exc
    return {"forgotten": forgotten, **folders.state(root)}


@router.get("/{session_id}/diff", response_model=SandboxDiffResponse)
def get_workspace_diff(
    session_id: str,
    current_user: dict = Depends(_get_current_user),
) -> dict:
    """The live workspace classified against the baseline manifest.

    Hash-driven added/modified/deleted against the recorded 6.1 baseline;
    matching hashes count as unchanged; symlinks and specials are skipped
    and counted (never followed -- following one would read host files
    into the review). No baseline: everything classifies "added",
    baseline_present is False, and there is no implicit write-back
    target. The diff_hash in the response is the review-integrity digest
    the apply request must echo. Exceeding the diff entry or depth bound
    refuses (413) -- the review presents the whole change set or nothing.
    Read-only: reads the workspace and the in-memory baseline, never the
    host tree, so it is not in the section 9 additionally-audited set.
    """
    _require_sandbox()
    _require_workspace_module()
    session = _require_owned_session(session_id, current_user)

    diff = _compute_session_diff(session_id)

    return SandboxDiffResponse(
        session_id=session_id,
        baseline_present=diff.baseline_present,
        cloned_root=diff.cloned_root,
        cloned_mount=diff.cloned_mount,
        entries=[SandboxDiffEntry(**c.to_dict()) for c in diff.entries],
        unchanged=diff.unchanged,
        skipped_symlinks=diff.skipped_symlinks,
        skipped_special=diff.skipped_special,
        diff_hash=diff.diff_hash,
        approved_paths=sorted(session.approved_paths),
        confirmed_deletions=sorted(session.confirmed_deletions),
    )


@router.post(
    "/{session_id}/confirm-deletions",
    response_model=SandboxConfirmDeletionsResponse,
)
def confirm_workspace_deletions(
    session_id: str,
    request: SandboxConfirmDeletionsRequest,
    current_user: dict = Depends(_get_current_user),
) -> dict:
    """Explicitly confirm deletions for apply-to-host.

    Distinct from approval by design: removing a host file requires its
    own confirmation and is never bundled into a blanket approve-all.
    Each requested path is validated against the CURRENT diff's deleted
    set; anything else (live files, unknown paths) is refused per path,
    honestly, in the 200 body. The confirmation is recorded and audited
    (deletion_confirm); the load-bearing enforcement stays in the apply
    writer, which deletes only confirmed AND currently-deleted paths.
    """
    _require_sandbox()
    _require_workspace_module()
    _require_owned_session(session_id, current_user)

    diff = _compute_session_diff(session_id)
    deleted_now = {c.path for c in diff.entries if c.kind == "deleted"}

    to_confirm: list[str] = []
    refused: list[SandboxConfirmDeletionsRefused] = []
    for path in request.paths:
        if not path:
            refused.append(SandboxConfirmDeletionsRefused(
                path=path, reason="empty path",
            ))
        elif path not in deleted_now:
            refused.append(SandboxConfirmDeletionsRefused(
                path=path,
                reason="not classified as deleted by the current diff",
            ))
        else:
            to_confirm.append(path)

    confirmed: list[str] = []
    if to_confirm:
        try:
            confirmed = sandbox_manager.confirm_deletions(
                session_id, to_confirm
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    return SandboxConfirmDeletionsResponse(
        session_id=session_id,
        confirmed=confirmed,
        refused=refused,
    )


@router.post("/{session_id}/apply", response_model=SandboxApplyResponse)
def apply_workspace_changes(
    session_id: str,
    request: SandboxApplyRequest,
    current_user: dict = Depends(_get_current_user),
) -> dict:
    """Write ONLY approved changes back to the host.

    The cycle's highest-risk route; a USER action through the manager UI
    -- the model can trigger nothing here (the dispatch invariant is
    unchanged). Target: the write-once cloned_root when present
    (re-validated against the current share roots; a conflicting explicit
    target is refused), else an explicit allowlisted target_dir, else 400
    -- never guess. The request must echo the reviewed diff_hash; any
    workspace drift since the review answers 409 (re-run the diff).
    Writes go through symlink-component validation and
    temp-file-plus-rename; deletions apply only from the
    separately-confirmed set. Per-file results -- applied, deleted,
    refused -- are returned honestly and audited per file (apply_write /
    apply_delete / apply_refused) with a closing apply_summary.
    """
    _require_sandbox()
    _require_workspace_module()
    _require_owned_session(session_id, current_user)

    try:
        result = _ws.apply_workspace_changes(
            session_id,
            request.diff_hash,
            manager=sandbox_manager,
            target_dir=request.target_dir,
        )
    except _ws.WorkspaceReviewDrift as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except _ws.WorkspaceApplyTargetError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except _ws.WorkspaceDiffBoundExceeded as exc:
        raise HTTPException(status_code=413, detail=str(exc))
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    return SandboxApplyResponse(
        session_id=session_id,
        target=result["target"],
        applied=[SandboxApplyEntry(**e) for e in result["applied"]],
        deleted=[SandboxApplyEntry(**e) for e in result["deleted"]],
        refused=[SandboxApplyRefusedEntry(**e) for e in result["refused"]],
        skipped_unapproved=result["skipped_unapproved"],
        skipped_unconfirmed=result["skipped_unconfirmed"],
        diff_hash=result["diff_hash"],
    )


# -- the per-workspace network gate and the provision run --


def _require_egress() -> None:
    """503 when the egress gate module is absent (partial build).

    The gate IS the feature here (the _require_workspace_module
    precedent): an absent gate must refuse the capability, never default
    it open.
    """
    if not EGRESS_AVAILABLE or _eg is None:
        raise HTTPException(
            status_code=503,
            detail="Sandbox egress gate not available in this build",
        )


@router.post(
    "/{session_id}/network", response_model=SandboxNetworkToggleResponse
)
def toggle_workspace_network(
    session_id: str,
    request: SandboxNetworkToggleRequest,
    current_user: dict = Depends(_get_current_user),
) -> dict:
    """Flip the per-workspace network flag.

    An explicit USER action -- never a config default, never
    model-triggerable (the dispatch invariant is unchanged; no tool
    surface reaches this). Enabling is Daily-only: the binding-layer gate
    refuses with the same 403 discipline the security-mode middleware
    uses, and an unset or unknown mode is treated as Bulbe (fail-secure).
    Disabling is permitted in any mode. Both directions are audited (the
    per-session log and the hash-chain).
    """
    _require_sandbox()
    _require_egress()
    _require_owned_session(session_id, current_user)
    try:
        new_state = sandbox_manager.set_network_enabled(
            session_id,
            bool(request.enabled),
            actor=_current_uid(current_user),
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return SandboxNetworkToggleResponse(
        session_id=session_id,
        network_enabled=new_state,
    )


@router.post(
    "/{session_id}/provision", response_model=SandboxProvisionResponse
)
def provision_workspace(
    session_id: str,
    request: SandboxProvisionRequest,
    current_user: dict = Depends(_get_current_user),
) -> dict:
    """Run the provision phase: the one scoped egress.

    A USER action. Ladder: 404/403 owner, 503 partial build, 403 under
    Bulbe (the binding-layer gate; unknown mode is Bulbe), 409 when the
    per-workspace network flag is off (a state precondition, the
    collision precedent), 400 on a bad path or a requirements set that is
    not exact-and-hash-pinned (per-line refusals listed honestly; nothing
    installs on a partial validation). The command is built server-side
    only; the run goes through the manager's single gated provision seam,
    where bwrap-absence and every other refusal come back blocked and
    audited -- surfaced honestly in the 200 body, the execute posture.
    """
    if _emergency_stop is not None:
        _emergency_stop.guard_http()  # Refused, not hung
    _require_sandbox()
    _require_egress()
    session = _require_owned_session(session_id, current_user)

    def _audit_refused(detail: str) -> None:
        try:
            sandbox_manager.audit.log_approval(
                session_id, action="provision_refused", detail=detail
            )
        except Exception:  # pragma: no cover - audit must not mask the code
            logger.exception("provision_refused audit failed")

    try:
        if not _eg.network_allowed():
            _audit_refused("route gate: mode is not daily (fail-secure)")
            raise HTTPException(
                status_code=403,
                detail=(
                    "Sandbox network egress is disabled in Bulbe mode: the "
                    "provision run is a Daily-only capability. Switch to "
                    "Daily mode."
                ),
            )
    except HTTPException:
        raise
    except Exception:
        _audit_refused("route gate unreadable (fail-secure)")
        raise HTTPException(
            status_code=403,
            detail=(
                "Sandbox network egress refused: the security mode could "
                "not be determined (treated as Bulbe, fail-secure)."
            ),
        )

    if not session.network_enabled:
        _audit_refused("network flag is off for this workspace")
        raise HTTPException(
            status_code=409,
            detail=(
                "Network is not enabled for this workspace. Enable it "
                "explicitly first (per-workspace flag, default off)."
            ),
        )

    for label, rel in (
        ("requirements_path", request.requirements_path),
        ("venv_dir", request.venv_dir),
    ):
        reason = _eg.refuse_rel_path(rel)
        if reason is not None:
            _audit_refused(f"{label} refused: {reason}")
            raise HTTPException(
                status_code=400, detail=f"{label}: {reason}"
            )

    workspace = sandbox_manager.get_active_workspace_path(session_id)
    # A link inside the workspace is resolved, as the sandbox's own pip will
    # resolve it; the resolved path is then read beneath the workspace
    # through no link: a requirements file that is a link out of the
    # workspace, or lies past one, or is put there after this check, is not
    # a file in the workspace
    root = os.path.realpath(workspace)
    resolved = os.path.realpath(os.path.join(root, request.requirements_path))
    try:
        if not resolved.startswith(root + os.sep):
            raise OSError(errno.EINVAL, "not a path in the workspace", request.requirements_path)
        req_fd = _open_in_workspace(root, os.path.relpath(resolved, root))
    except OSError:
        _audit_refused("requirements file not found in workspace")
        raise HTTPException(
            status_code=400,
            detail=(
                "requirements_path does not name a file in the workspace: "
                f"{request.requirements_path}"
            ),
        )
    # Read no further than one byte past the validator's own size bound: a
    # larger file is refused whole, by its bytes, before any line is read --
    # the text the validator would see is shorter (universal newlines) than
    # the file the sandbox's pip reads
    req_bound = getattr(_eg, "_REQUIREMENTS_MAX_BYTES", 262144)
    try:
        with open(req_fd, "rb") as fh:
            req_bytes = fh.read(req_bound + 1)
        req_text = io.TextIOWrapper(
            io.BytesIO(req_bytes), encoding="utf-8", errors="replace"
        ).read()
    except OSError as exc:
        _audit_refused(f"requirements file unreadable: {exc}")
        raise HTTPException(
            status_code=400, detail="requirements file could not be read"
        )

    if len(req_bytes) > req_bound:
        accepted, refused_lines = [], [{
            "line": 0,
            "text": "",
            "reason": "requirements file exceeds the size bound",
        }]
    else:
        accepted, refused_lines = _eg.validate_requirements_text(req_text)
    if refused_lines or not accepted:
        _audit_refused(
            f"requirements validation refused {len(refused_lines)} line(s); "
            "nothing installed"
        )
        raise HTTPException(
            status_code=400,
            detail={
                "message": (
                    "Requirements set refused: every line must be an exact "
                    "name==version requirement carrying --hash=sha256: "
                    "pins; option lines are never accepted. Nothing was "
                    "installed."
                ),
                "refused": [
                    SandboxProvisionRefusedLine(**r).model_dump()
                    for r in refused_lines
                ],
            },
        )

    command = _eg.build_provision_command(
        request.requirements_path, request.venv_dir
    )
    result = sandbox_manager.execute_provision_command(session_id, command)

    sandbox_manager.audit.log_approval(
        session_id,
        action="provision_run",
        paths=[request.requirements_path, request.venv_dir],
        detail=(
            f"rc={result.return_code} blocked={result.blocked} "
            f"timed_out={result.timed_out} packages={len(accepted)} "
            f"actor={_current_uid(current_user)}"
        ),
    )

    return SandboxProvisionResponse(
        session_id=session_id,
        command=command,
        return_code=result.return_code,
        blocked=result.blocked,
        block_reason=result.block_reason,
        timed_out=result.timed_out,
        isolation_backend=result.isolation_backend,
        stdout_tail=(result.stdout or "")[-2000:],
        stderr_tail=(result.stderr or "")[-2000:],
        accepted_requirements=accepted,
    )


# DELETE /{session_id} stays the LAST registered route: the single-segment
# wildcard must not shadow the specific paths above (the catch-all ordering
# contract pinned by tests/test_sandbox_api.py::TestS116RoutesExist).
@router.delete("/{session_id}", response_model=SandboxDestroyResponse)
def destroy_sandbox(
    session_id: str,
    current_user: dict = Depends(_get_current_user),
) -> dict:
    """Destroy a sandbox session and remove all its files.

    Ownership is checked (403 on mismatch; unchanged behaviour in
    single-user mode where everything is "local"). A second destroy of the
    same id answers 404 -- the effect is idempotent and the code honest.
    """
    _require_sandbox()

    session = sandbox_manager.get_session(session_id)
    if session is not None and session.owner_user_id != _current_uid(
        current_user
    ):
        raise HTTPException(
            status_code=403,
            detail="Workspace is not owned by this user",
        )

    destroyed = sandbox_manager.destroy_sandbox(session_id)
    if not destroyed:
        if getattr(session, "vault_id", None) and sandbox_manager.get_session(session_id) is session:
            raise HTTPException(
                status_code=409,
                detail="This workspace could not be deleted: a program may still have its files open. Try again",
            )
        raise HTTPException(
            status_code=404,
            detail=f"Session not found: {session_id}",
        )

    # Forget the baseline manifest so a reused session id never
    # inherits a stale baseline (guarded; absence must not break destroy).
    if WORKSPACE_BINDING_AVAILABLE and _ws is not None:
        try:
            _ws.get_workspace_manifests().drop(session_id)
        except Exception:  # pragma: no cover - cleanup must not break destroy
            logger.debug("manifest drop failed", exc_info=True)

    return SandboxDestroyResponse(
        session_id=session_id,
        destroyed=True,
    )
