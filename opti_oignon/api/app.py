#!/usr/bin/env python3
"""
Main FastAPI application for Opti-Oignon.

Provides a REST API for the local LLM optimization suite,
served via uvicorn (default port 8001).

Heavy module imports are deferred via lazy_loader in deps.py.
Route modules are thin wrappers and load eagerly so all endpoints are
available immediately. The heavy modules (the RAG pipeline and its store,
among others) only import on first access to the relevant API endpoint.

The platform's secrets leave the environment before anything else runs:
importing the routes below starts processes (the sandbox's bubblewrap
probes, the compiler find_library runs), and each would be handed them
(opti_oignon/process_secrets.py).
"""

from opti_oignon.process_secrets import take as take_secrets

take_secrets()

import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI

from opti_oignon.__version__ import __version__

from .routes_agent import router as agent_router
from .routes_agent_eval import router as agent_eval_router
from .routes_allium import close_garden as allium_close_garden
from .routes_allium import health_flag as allium_health_flag
from .routes_allium import router as allium_router
from .routes_answer_verification import answer_verification_router
from .routes_artifacts import router as artifacts_router
from .routes_auth import router as auth_router
from .routes_backends import router as backends_router
from .routes_backup import router as backup_router
from .routes_benchmark import router as benchmark_dashboard_router
from .routes_benchmark_v2 import router as benchmark_v2_router
from .routes_branches import router as branches_router
from .routes_cache import router as cache_router
from .routes_cascading import router as cascading_router
from .routes_chat import router as chat_router
from .routes_citation_verification import citation_verification_router
from .routes_claim_verification import claim_verification_router
from .routes_code import router as code_router
from .routes_coding import router as coding_router
from .routes_compression import router as compression_router
from .routes_context import router as context_router
from .routes_context_optimizer import router as context_optimizer_router
from .routes_conversations import router as conversations_router
from .routes_exec_pipelines import router as exec_pipelines_router
from .routes_export import router as export_router
from .routes_feedback import router as feedback_router
from .routes_files import router as files_router
from .routes_fine_tune import router as fine_tune_router
from .routes_garden import router as garden_router
from .routes_governor import router as governor_router
from .routes_health import router as health_router
from .routes_humanizer import router as humanizer_router
from .routes_learned_routing import router as learned_routing_router
from .routes_live_metrics import router as live_metrics_router
from .routes_memory import memories_router
from .routes_memory import router as memory_router
from .routes_model_lifecycle import router as model_lifecycle_router
from .routes_models import router as models_router
from .routes_mycelium import router as mycelium_router
from .routes_network import router as network_router
from .routes_note_actions import note_actions_router
from .routes_note_updates import note_updates_router
from .routes_notes import notes_router
from .routes_notes_attachments import notes_attachments_router
from .routes_notes_caption import notes_caption_router
from .routes_notes_transcription import notes_transcription_router
from .routes_oo_code import router as oo_code_router
from .routes_pending_writes import pending_writes_router
from .routes_performance import router as performance_router
from .routes_pipelines import router as pipelines_router
from .routes_plugin_marketplace import router as plugin_marketplace_router
from .routes_plugins import router as plugins_router
from .routes_presets import router as presets_router
from .routes_profiler import router as profiler_router
from .routes_projects import router as projects_router
from .routes_prompt import router as prompt_router
from .routes_rag import router as rag_router
from .routes_rag_dashboard import router as rag_dashboard_router
from .routes_running import router as running_router
from .routes_sandbox import router as sandbox_router
from .routes_search import router as search_router
from .routes_security import router as security_router
from .routes_settings import router as settings_router
from .routes_smart_routing import router as smart_routing_router
from .routes_speculative import router as speculative_router
from .routes_speculative_decoding import router as speculative_decoding_router
from .routes_sync import router as sync_router
from .routes_system_presets import router as system_presets_router
from .routes_telemetry import router as telemetry_router
from .routes_tuner import router as tuner_router
from .routes_users import router as users_router
from .routes_vision import router as vision_router
from .routes_workspace_inside import router as workspace_inside_router
from .routes_writing import router as writing_router

logger = logging.getLogger(__name__)


class _PathWithoutQuery(logging.Filter):
    """uvicorn's access line and its WebSocket handshake line with the request's path alone: the query -- a
    search's words, a token a client hands -- is said to be there, never written."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        # The access line (uvicorn.access) says client, method, path, version and status; a handshake line
        # (uvicorn.error) says client, path and outcome.
        if record.name == "uvicorn.access":
            index = 2
        elif isinstance(record.msg, str) and '"WebSocket %s"' in record.msg:
            index = 1
        else:
            return True
        if isinstance(args, tuple) and len(args) > index and isinstance(args[index], str) and "?" in args[index]:
            record.args = args[:index] + (args[index].split("?", 1)[0] + "?(query)",) + args[index + 1:]
        return True


def _mode_without_checklist() -> str:
    """The security mode for a boot whose checklist does not import, read fail-secure as the checklist reads it: a
    mode that cannot be read, or is not exactly daily or bulbe, is bulbe."""
    try:
        from opti_oignon.security_mode import get_current_mode
        mode = get_current_mode()
    except Exception:  # noqa: BLE001 - a mode that cannot be read is Bulbe
        return "bulbe"
    return mode if mode in ("daily", "bulbe") else "bulbe"


def _install_log_filters() -> None:
    """The query filter on uvicorn's access logger and on the logger its WebSocket handshakes are written to,
    once each."""
    for name in ("uvicorn.access", "uvicorn.error"):
        target = logging.getLogger(name)
        if not any(isinstance(f, _PathWithoutQuery) for f in target.filters):
            target.addFilter(_PathWithoutQuery())


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle management."""
    # Startup security checklist: run every runtime guard once at boot so the
    # result is cached for GET /api/security/startup-checks and a blocked
    # verdict (a critical guard failure, e.g. Ollama exposed on a wildcard
    # address in Bulbe mode) refuses startup on every launch path -- CLI
    # launcher, UI launcher subprocess, and direct ASGI server invocation
    # alike (a server run with uvicorn's lifespan off runs none of this). A
    # checklist that does not import or cannot run refuses startup in Bulbe
    # mode and is logged in Daily mode. The refusal propagates, aborting the
    # ASGI startup phase before any service below is armed.
    _boot_guard = None
    try:
        from opti_oignon.startup_checks import enforce_boot_checks as _boot_guard
    except Exception as exc:  # noqa: BLE001 - Daily boots on; Bulbe refuses
        if _mode_without_checklist() == "bulbe":
            raise RuntimeError(
                f"boot refused: the startup security checks do not import ({type(exc).__name__}: {exc}); "
                "Bulbe mode does not start without them"
            ) from exc
        logger.warning("boot: startup security checks unavailable", exc_info=True)
    if _boot_guard is not None:
        _boot_guard()
    # Apply backends.yaml to the registry: hosts, model directories, the
    # external server, the default backend. The initialiser was complete and
    # never called, so the file was decoration on every launch path. Guarded:
    # a configuration problem degrades to the registry's built-in defaults
    # and a warning, never to a boot that does not happen.
    try:
        from opti_oignon.inference_backend import init_backends_from_config
        init_backends_from_config()
    except Exception:  # noqa: BLE001 - boot must not break on backend config
        logger.warning("boot: backends.yaml could not be applied", exc_info=True)
    # The directories GGUF files are read from and downloaded to: without this none was ever set.
    try:
        from opti_oignon.model_manager import init_model_manager
        init_model_manager()
    except Exception:  # noqa: BLE001 - boot must not break on the model directories
        logger.warning("boot: the GGUF model directories could not be read", exc_info=True)
    # The first network check: importing the network manager reaches nothing,
    # so the API runs its first health check here, off the event loop, and a
    # check that fails is an offline status, never a boot that does not happen.
    try:
        import asyncio

        from opti_oignon.network_manager import network_manager as _network

        if _network is not None:
            await asyncio.to_thread(_network.first_check)
    except Exception:  # noqa: BLE001 - boot must not break on the network check
        logger.warning("boot: the first network check could not run", exc_info=True)
    # Startup: singletons initialize on import; heavy deps lazy-loaded
    logger.info("Opti-Oignon API started")
    # Veilid sync auto-driver: armed only when explicitly opted in
    # (OPTI_SYNC_AUTORUN); a no-op otherwise, and never breaks startup. The
    # mode boundary (Bulbe hard-stop) is enforced on every pass inside the
    # driver, not here.
    from opti_oignon.veilid.sync_service import arm_if_enabled
    arm_if_enabled()
    # The legacy -> store memory move (M3a-startup): an old store never
    # migrated moves, one migrated before is emptied, and an empty or absent
    # one opens nothing. It never raises -- a migration problem must not
    # break the boot.
    try:
        from ..memory.migration import run_boot_migration
        run_boot_migration()
    except Exception:  # noqa: BLE001 - startup must not break on import/call
        logger.warning("boot: legacy memory migration call failed", exc_info=True)
    # The run journal keeps no day past its retention, on or off: the days
    # that passed it while the server was down go now, and every hour after
    # while it runs -- a server that stays up with nothing to record still
    # tends it. The pass runs off the event loop.
    retention = None
    try:
        import asyncio

        from opti_oignon import run_journal
        run_journal.tend()

        async def _journal_retention() -> None:
            while True:
                await asyncio.sleep(run_journal.PRUNE_INTERVAL_S)
                await asyncio.to_thread(run_journal.tend)

        retention = asyncio.create_task(_journal_retention())
    except Exception:  # noqa: BLE001 - startup must not break on the run journal
        logger.warning("boot: the run journal could not be tended", exc_info=True)
    # The facts' trash keeps no fact past its days, as the journal: those
    # that passed them while the server was down are erased now, and every
    # hour after. The pass runs off the event loop.
    trash = None
    try:
        import asyncio

        from opti_oignon.memory import trash as _trash
        _trash.tend()

        async def _trash_retention() -> None:
            while True:
                await asyncio.sleep(_trash.PRUNE_INTERVAL_S)
                await asyncio.to_thread(_trash.tend)

        trash = asyncio.create_task(_trash_retention())
    except Exception:  # noqa: BLE001 - startup must not break on the trash
        logger.warning("boot: the facts' trash could not be tended", exc_info=True)
    # The layers of the pinned Ollama models are hashed in the background, at
    # start and every day after: a blob rewritten in place under its name
    # keeps the manifest's digest the gate compares, so only its bytes show
    # it (MP-01). Its own low-priority thread; a check that fails is said,
    # never a boot that does not happen.
    try:
        from opti_oignon import model_provenance as _provenance
        _provenance.start_layer_checks()
    except Exception:  # noqa: BLE001 - startup must not break on the layer check
        logger.warning("boot: the check of the Ollama layers could not start", exc_info=True)
    # The sync change feed keeps one version of each record, each append
    # erasing the ones before: the versions an older build left are erased
    # now, overwritten. A feed whose file is not there is not created.
    try:
        from opti_oignon.veilid import change_feed as _feed
        _superseded = _feed.tend()
        if _superseded:
            logger.info("boot: %d superseded sync record version(s) erased", _superseded)
    except Exception:  # noqa: BLE001 - startup must not break on the sync feed
        logger.warning("boot: the sync change feed could not be tended", exc_info=True)
    # The offline queue is given no turn -- nothing ever sent one again --
    # so what an older version queued is erased now, overwritten.
    try:
        from opti_oignon.sync_queue import sync_queue as _offline
        _emptied = _offline.empty() if _offline is not None else 0
        if _emptied:
            logger.info("boot: %d offline request(s) an older version queued erased", _emptied)
    except Exception:  # noqa: BLE001 - startup must not break on the offline queue
        logger.warning("boot: the offline queue could not be emptied", exc_info=True)
    # The conversations' titles are tended now, the key loaded: those still on
    # the placeholder that hold a user turn are titled from their typed words,
    # and those still in plaintext are encrypted. Idempotent, and it never
    # raises: the boot never breaks on it.
    try:
        from opti_oignon.conversation import conversation_manager as _conversations
        _tended = _conversations.tend_titles()
        if _tended:
            logger.info("boot: %d conversation title(s) tended", _tended)
    except Exception:  # noqa: BLE001 - startup must not break on the conversations
        logger.warning("boot: the conversations' titles could not be tended", exc_info=True)
    # uvicorn's access and WebSocket handshake lines say a request's path,
    # never its query: a search's words and a token a client hands in it
    # stay out of them. Other lines uvicorn or a library writes at DEBUG
    # are not read here.
    _install_log_filters()
    # Load all enabled plugins and register their hooks, so plugin effects apply
    # during inference AFTER a restart -- not only right after enable_plugin().
    # (The registry persists "enabled" state; the loaded instances do not, so
    # without this the hooks are never re-registered on boot.) Guarded: a plugin
    # load failure must not break the boot.
    try:
        from opti_oignon.plugin_loader import plugin_loader
        if plugin_loader is not None:
            _loaded = plugin_loader.load_all_enabled()
            logger.info("plugins: loaded %d enabled plugin(s) at startup", len(_loaded))
    except Exception:  # noqa: BLE001 - startup must not break on plugin loading
        logger.warning("plugins: load_all_enabled at startup failed", exc_info=True)
    yield
    if retention is not None:
        retention.cancel()
    try:
        from opti_oignon import model_provenance as _provenance
        _provenance.stop_layer_checks()
    except Exception:  # noqa: BLE001 - shutdown goes on
        logger.warning("shutdown: the check of the Ollama layers could not be stopped", exc_info=True)
    # The live metrics' sampler, started by the first reading (the telemetry, a route), stops with the app: a lifespan
    # that ends leaves no sampler behind, and the next one starts its own (260). Never imported: nothing started.
    live = sys.modules.get("opti_oignon.live_metrics")
    if live is not None:
        try:
            live.reset_live_metrics()
        except Exception:  # noqa: BLE001 - shutdown goes on
            logger.warning("shutdown: the live metrics sampler could not be stopped", exc_info=True)
    if trash is not None:
        trash.cancel()
    # Shutdown: stop the sync driver if it was armed (a no-op otherwise).
    from opti_oignon.veilid.sync_service import reset_sync_service
    reset_sync_service()
    # Shut down loaded plugins (unload + stop the subprocess watchdog). Defensive.
    try:
        from opti_oignon.plugin_loader import plugin_loader
        if plugin_loader is not None:
            plugin_loader.shutdown_all()
    except Exception:  # noqa: BLE001 - shutdown is defensive
        logger.debug("plugins: shutdown_all failed", exc_info=True)
    # The open workspaces that last are put away; the others end with the process, as they did.
    sandboxes = getattr(sys.modules.get("opti_oignon.sandbox_manager"), "sandbox_manager", None)
    if sandboxes is not None:
        try:
            await asyncio.to_thread(sandboxes.put_away_all)
        except Exception:  # noqa: BLE001 - shutdown goes on; a watcher closes what stays
            logger.warning("shutdown: the workspaces could not all be put away", exc_info=True)
    # Close the garden's store if a status request built one; builds nothing. Defensive.
    try:
        allium_close_garden()
    except Exception:  # noqa: BLE001 - shutdown is defensive
        logger.debug("garden: closing its store at shutdown failed", exc_info=True)
    logger.info("Opti-Oignon API stopped")


app = FastAPI(
    title="Opti-Oignon API",
    description="REST API for the Opti-Oignon local LLM optimization suite",
    version=__version__,
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Security headers middleware (Phase 4)
#
# Registered BEFORE CORS so that security headers are added to every
# response without overwriting CORS headers. One that cannot be registered
# stops the app here: it never serves a page without its headers.
# ---------------------------------------------------------------------------
from .security_middleware import SecurityHeadersMiddleware  # noqa: E402

app.add_middleware(SecurityHeadersMiddleware)
logger.info("Security headers middleware registered")

# ---------------------------------------------------------------------------
# Content Security Policy middleware
#
# Nonce-based strict CSP with report-only mode (default).
# Generates a unique nonce per request, restricts connect-src to localhost.
# CSP violation reporting via /api/csp-report endpoint. One that cannot be
# registered stops the app here, as for the headers above.
# ---------------------------------------------------------------------------
from opti_oignon.middleware.csp import CSPMiddleware as _CSPMiddleware  # noqa: E402

app.add_middleware(_CSPMiddleware)
logger.info("CSP middleware registered")

# ---------------------------------------------------------------------------
# Security mode middleware
#
# Enforces Daily/Bulbe mode restrictions: blocks search when kill switch
# is engaged, rejects Bearer tokens in Bulbe, enforces plugin allowlist,
# sets SameSite=Strict cookies; a mode it cannot read is Bulbe. A middleware
# that cannot be registered stops the app here: it never starts without it.
# ---------------------------------------------------------------------------
from .security_mode_middleware import SecurityModeMiddleware  # noqa: E402

app.add_middleware(SecurityModeMiddleware)
logger.info("Security mode middleware registered")

# ---------------------------------------------------------------------------
# CSRF middleware (audit fix)
#
# Validates double-submit cookie on all POST/PUT/DELETE/PATCH requests.
# Previously _validate_csrf() was defined but never called -- this
# middleware enforces it globally. One that cannot be registered stops the
# app here.
# ---------------------------------------------------------------------------
from .csrf_middleware import CSRFMiddleware  # noqa: E402

app.add_middleware(CSRFMiddleware)
logger.info("CSRF middleware registered")

# ---------------------------------------------------------------------------
# Global auth middleware (audit fix)
#
# Deny-by-default: all endpoints require authentication except an
# explicit allowlist (login, register, health, OpenAPI).  This replaces
# the fragile per-router Depends() approach that left 37+ routers
# unprotected. One that cannot be registered stops the app here: it never
# serves a route without it.
# ---------------------------------------------------------------------------
from .auth_middleware import AuthMiddleware  # noqa: E402

app.add_middleware(AuthMiddleware)
logger.info("Global auth middleware registered (deny-by-default)")

# ---------------------------------------------------------------------------
# CORS configuration (hardened)
#
# Only the origins cors.origins of security.yaml lists (or OPTI_CORS_ORIGINS,
# when the file lists none) are answered, with credentials; "*" answers any
# origin without them. No loopback origin is added and no pattern answered:
# a page of this site needs no CORS, and a page of another port of this
# machine is another site, given no CORS header at all. The Host gate below
# takes the same list.
# ---------------------------------------------------------------------------
from .host_gate import ListedOriginsCORS, cors_settings, listed_origins  # noqa: E402

_listed_origins = listed_origins()
_cors = cors_settings(_listed_origins)
_cors_origins, _cors_credentials = _cors["allow_origins"], _cors["allow_credentials"]

app.add_middleware(ListedOriginsCORS, **_cors)

# ---------------------------------------------------------------------------
# Host gate (DNS rebinding)
#
# The API answers only the names this machine is served as: a loopback name
# or one listed under api.hosts of security.yaml. Added last, it runs first,
# outside CORS, the security headers, the authentication and CSRF. One that
# cannot be registered stops the app here.
# ---------------------------------------------------------------------------
from .host_gate import HostGateMiddleware  # noqa: E402

app.add_middleware(HostGateMiddleware, origins=_listed_origins)
logger.info("Host gate registered (loopback names, api.hosts and cors.origins)")

# Router registration
app.include_router(conversations_router)
app.include_router(models_router)
app.include_router(chat_router)
app.include_router(artifacts_router)
app.include_router(code_router)
app.include_router(memory_router)
app.include_router(memories_router)
app.include_router(notes_router)
app.include_router(note_actions_router)
app.include_router(claim_verification_router)
app.include_router(answer_verification_router)
app.include_router(citation_verification_router)
app.include_router(notes_attachments_router)
app.include_router(notes_transcription_router)
app.include_router(notes_caption_router)
app.include_router(note_updates_router)
app.include_router(pending_writes_router)
app.include_router(cache_router)
app.include_router(health_router)
app.include_router(files_router)
app.include_router(export_router)
app.include_router(presets_router)
app.include_router(pipelines_router)
app.include_router(settings_router)
app.include_router(context_router)
app.include_router(exec_pipelines_router)
app.include_router(smart_routing_router)
app.include_router(feedback_router)
app.include_router(projects_router)
app.include_router(mycelium_router)
app.include_router(oo_code_router)
app.include_router(garden_router)
app.include_router(writing_router)
app.include_router(running_router)
app.include_router(prompt_router)
app.include_router(compression_router)
app.include_router(learned_routing_router)
app.include_router(cascading_router)
app.include_router(speculative_router)
app.include_router(benchmark_dashboard_router)
app.include_router(network_router)
app.include_router(performance_router)
app.include_router(sandbox_router)
app.include_router(workspace_inside_router)
app.include_router(coding_router)
app.include_router(search_router)
app.include_router(system_presets_router)
app.include_router(humanizer_router)
app.include_router(benchmark_v2_router)
app.include_router(vision_router)
app.include_router(fine_tune_router)
app.include_router(branches_router)
app.include_router(auth_router)
app.include_router(rag_router)
app.include_router(rag_dashboard_router)
app.include_router(plugin_marketplace_router)
app.include_router(plugins_router)
app.include_router(backends_router)
app.include_router(speculative_decoding_router)
app.include_router(tuner_router)
app.include_router(live_metrics_router)
app.include_router(model_lifecycle_router)
app.include_router(telemetry_router)
app.include_router(profiler_router)
app.include_router(backup_router)
app.include_router(context_optimizer_router)
# The componion's garden, read only: always mounted, so the published surface never
# depends on the settings file; with the garden switched off its status route answers
# `disabled` and imports nothing of it. Every route carries its own Host/Origin check.
app.include_router(allium_router)
# Sandboxed agent loop: status / cancel / run / WebSocket event stream (
# Theme 3 / Odysseus Core). Guarded so a partial agent build cannot block app
# startup; Bulbe approvals reuse /api/security/tool-approval/*.
if agent_router is not None:
    app.include_router(agent_router)
# Veilid sync: list / status / watermark / run a pull round (Theme 4 /
# Veilid Sync). Guarded so a partial veilid build cannot block app startup; the
# run surface is Daily-only and refuses under Bulbe via the binding-layer gate,
# and a sensitive apply reuses /api/security/tool-approval/* through the engine.
if sync_router is not None:
    app.include_router(sync_router)
# Resource governor: status / admissions / evict / config. Guarded so a
# constrained build cannot block app startup; mode-free (it behaves
# identically in Daily and Bulbe).
if governor_router is not None:
    app.include_router(governor_router)
# Agent eval harness: run / status / results / history / cancel (AGT
# cycle Lot 3). Guarded so a partial agent_eval build cannot block app
# startup; the runner consumes the Lot 1/2 agent surface read-only and the
# admission contract rides the resource governor when present.
if agent_eval_router is not None:
    app.include_router(agent_eval_router)
app.include_router(security_router)
app.include_router(users_router)

# CSP violation report endpoint
try:
    from opti_oignon.middleware.csp import csp_router as _csp_router
    if _csp_router is not None:
        app.include_router(_csp_router)
        logger.info("CSP report endpoint registered")
except Exception as _csp_route_exc:
    logger.warning("Failed to register CSP report endpoint: %s", _csp_route_exc)

# Context ledger read-only surface: recent / stats / entry. Guarded so a
# constrained build cannot block app startup; the router only reads the
# measurement rows the execution hub records, and never writes.
try:
    from opti_oignon.api.routes_context_ledger import (
        router as _context_ledger_router,
    )
    if _context_ledger_router is not None:
        app.include_router(_context_ledger_router)
        logger.info("Context ledger routes registered")
except Exception as _ledger_route_exc:
    logger.warning(
        "Failed to register context ledger routes: %s", _ledger_route_exc
    )


def _unified_gate_open() -> bool:
    """Ask the retrieval layer's own gate statement, closed on failure.

    The optimizer owns the gate; this helper only relays it. Any failure
    to consult it reports the gate closed, because the capability table
    below must never advertise a path on a guess.
    """
    try:
        from opti_oignon.context_optimizer import unified_gate_open

        return unified_gate_open()
    except Exception:
        return False


@app.get("/api/health", tags=["health"])
def health_check():
    """Basic health check endpoint."""
    from .deps import (
        ANALYTICS_AVAILABLE,
        ARTIFACT_AVAILABLE,
        AUTH_AVAILABLE,
        AUTO_TRIGGER_AVAILABLE,
        BENCHMARK_AVAILABLE,
        BENCHMARK_HISTORY_AVAILABLE,
        BENCHMARK_JUDGE_AVAILABLE,
        BENCHMARK_RECOMMENDATIONS_AVAILABLE,
        BENCHMARK_V2_AVAILABLE,
        BRANCHES_AVAILABLE,
        CASCADING_AVAILABLE,
        CODE_EXECUTOR_AVAILABLE,
        CODING_AGENT_AVAILABLE,
        CONFIG_AVAILABLE,
        CONTEXT_OPTIMIZER_AVAILABLE,
        CONTEXT_WINDOW_AVAILABLE,
        CONVERSATION_AVAILABLE,
        CONVERSATION_COMPRESSOR_AVAILABLE,
        CUSTOM_PROFILES_AVAILABLE,
        EXTERNAL_STORES_AVAILABLE,
        FEEDBACK_AVAILABLE,
        FILE_TOOLS_AVAILABLE,
        FINE_TUNE_EXPORT_AVAILABLE,
        FINE_TUNE_TRACKER_AVAILABLE,
        FINGERPRINT_AVAILABLE,
        HUMANIZER_AVAILABLE,
        HYBRID_SEARCH_AVAILABLE,
        HYBRID_SEARCH_ROUTED,
        INFERENCE_BACKEND_AVAILABLE,
        INFERENCE_PROFILER_AVAILABLE,
        LEARNED_ROUTER_AVAILABLE,
        MEMORY_AVAILABLE,
        MODEL_HEALTH_AVAILABLE,
        MODEL_MANAGER_AVAILABLE,
        MODEL_WARMUP_AVAILABLE,
        NETWORK_MANAGER_AVAILABLE,
        PERFORMANCE_MONITOR_AVAILABLE,
        PII_SANITIZER_AVAILABLE,
        PIPELINE_AVAILABLE,
        PLUGIN_HOOKS_AVAILABLE,
        PLUGIN_INDEX_AVAILABLE,
        PLUGIN_INSTALLER_AVAILABLE,
        PLUGIN_LOADER_AVAILABLE,
        PLUGIN_REGISTRY_AVAILABLE,
        PLUGIN_REVIEWS_AVAILABLE,
        PLUGIN_TEMPLATE_AVAILABLE,
        PRE_CACHE_AVAILABLE,
        PRESET_AVAILABLE,
        PROFILE_AVAILABLE,
        PROJECT_CONTEXT_AVAILABLE,
        PROJECT_TRIGGERS_AVAILABLE,
        PROJECTS_AVAILABLE,
        PROMPT_OPTIMIZATION_AVAILABLE,
        RAG_CHUNKER_AVAILABLE,
        RAG_DASHBOARD_AVAILABLE,
        RAG_STORE_AVAILABLE,
        RESPONSE_CACHE_AVAILABLE,
        SANDBOX_AVAILABLE,
        SANDBOX_TOOLS_AVAILABLE,
        SEMANTIC_CACHE_AVAILABLE,
        SMART_ROUTER_AVAILABLE,
        SPECULATIVE_AVAILABLE,
        SYNC_QUEUE_AVAILABLE,
        SYSTEM_PRESETS_AVAILABLE,
        TELEMETRY_AVAILABLE,
        USER_SETTINGS_AVAILABLE,
        WEB_SEARCH_AVAILABLE,
    )

    return {
        "status": "ok",
        "version": __version__,
        "modules": {
            "conversation": CONVERSATION_AVAILABLE,
            "presets": PRESET_AVAILABLE,
            "system_presets": SYSTEM_PRESETS_AVAILABLE,
            "memory": MEMORY_AVAILABLE,
            "artifacts": ARTIFACT_AVAILABLE,
            "code_executor": CODE_EXECUTOR_AVAILABLE,
            "response_cache": RESPONSE_CACHE_AVAILABLE,
            "semantic_cache": SEMANTIC_CACHE_AVAILABLE,
            "pipelines": PIPELINE_AVAILABLE,
            "benchmarks": BENCHMARK_AVAILABLE,
            "model_warmup": MODEL_WARMUP_AVAILABLE,
            "config": CONFIG_AVAILABLE,
            "model_profiles": PROFILE_AVAILABLE,
            "model_health": MODEL_HEALTH_AVAILABLE,
            "context_window": CONTEXT_WINDOW_AVAILABLE,
            "smart_router": SMART_ROUTER_AVAILABLE,
            "feedback": FEEDBACK_AVAILABLE,
            "analytics": ANALYTICS_AVAILABLE,
            "projects": PROJECTS_AVAILABLE,
            "project_context": PROJECT_CONTEXT_AVAILABLE,
            "project_triggers": PROJECT_TRIGGERS_AVAILABLE,
            "benchmark_history": BENCHMARK_HISTORY_AVAILABLE,
            "prompt_optimization": PROMPT_OPTIMIZATION_AVAILABLE,
            "conversation_compressor": CONVERSATION_COMPRESSOR_AVAILABLE,
            "learned_router": LEARNED_ROUTER_AVAILABLE,
            "cascading": CASCADING_AVAILABLE,
            "speculative": SPECULATIVE_AVAILABLE,
            "network_manager": NETWORK_MANAGER_AVAILABLE,
            "sync_queue": SYNC_QUEUE_AVAILABLE,
            "pre_cache": PRE_CACHE_AVAILABLE,
            "performance_monitor": PERFORMANCE_MONITOR_AVAILABLE,
            "sandbox": SANDBOX_AVAILABLE,
            "file_tools": FILE_TOOLS_AVAILABLE,
            "sandbox_tools": SANDBOX_TOOLS_AVAILABLE,
            "coding_agent": CODING_AGENT_AVAILABLE,
            "fingerprint": FINGERPRINT_AVAILABLE,
            "web_search": WEB_SEARCH_AVAILABLE,
            "pii_sanitizer": PII_SANITIZER_AVAILABLE,
            "humanizer": HUMANIZER_AVAILABLE,
            "benchmark_v2": BENCHMARK_V2_AVAILABLE,
            "benchmark_judge": BENCHMARK_JUDGE_AVAILABLE,
            "benchmark_recommendations": BENCHMARK_RECOMMENDATIONS_AVAILABLE,
            "auto_trigger": AUTO_TRIGGER_AVAILABLE,
            "custom_profiles": CUSTOM_PROFILES_AVAILABLE,
            "fine_tune_export": FINE_TUNE_EXPORT_AVAILABLE,
            "fine_tune_tracker": FINE_TUNE_TRACKER_AVAILABLE,
            "branches": BRANCHES_AVAILABLE,
            "auth": AUTH_AVAILABLE,
            "user_settings": USER_SETTINGS_AVAILABLE,
            "rag_store": RAG_STORE_AVAILABLE,
            "rag_chunker": RAG_CHUNKER_AVAILABLE,
            # Presence is not reach: the engine imports, but the
            # capability is only real where a query can reach it -- and
            # only while the gate that routes it is open.
            "hybrid_search": HYBRID_SEARCH_AVAILABLE
            and HYBRID_SEARCH_ROUTED
            and _unified_gate_open(),
            "external_stores": EXTERNAL_STORES_AVAILABLE,
            "rag_dashboard": RAG_DASHBOARD_AVAILABLE,
            "plugin_registry": PLUGIN_REGISTRY_AVAILABLE,
            "plugin_loader": PLUGIN_LOADER_AVAILABLE,
            "plugin_hooks": PLUGIN_HOOKS_AVAILABLE,
            "plugin_index": PLUGIN_INDEX_AVAILABLE,
            "plugin_installer": PLUGIN_INSTALLER_AVAILABLE,
            "plugin_reviews": PLUGIN_REVIEWS_AVAILABLE,
            "plugin_template": PLUGIN_TEMPLATE_AVAILABLE,
            "inference_backend": INFERENCE_BACKEND_AVAILABLE,
            "model_manager": MODEL_MANAGER_AVAILABLE,
            "telemetry": TELEMETRY_AVAILABLE,
            "inference_profiler": INFERENCE_PROFILER_AVAILABLE,
            "context_optimizer": CONTEXT_OPTIMIZER_AVAILABLE,
            # The garden is switched on and its package is there; read without importing it.
            "allium": allium_health_flag(),
        },
        # Security and sandbox isolation status
        "security": _get_health_security_info(),
    }


def _get_health_security_info() -> dict:
    """Build security section for /api/health response."""
    info: dict = {}

    # Sandbox isolation status
    try:
        from .deps import SANDBOX_AVAILABLE
        if SANDBOX_AVAILABLE:
            from .deps import sandbox_manager
            if sandbox_manager is not None:
                info["sandbox"] = sandbox_manager.get_isolation_status()
    except Exception:
        info["sandbox"] = {"isolation_level": "unknown"}

    # Plugin isolation: where plugin workers run, and why
    try:
        from opti_oignon.plugin_isolation import isolation_status
        info["plugin_isolation"] = isolation_status()
    except Exception:
        info["plugin_isolation"] = {"mode": "unknown"}

    # CORS config summary
    info["cors"] = {
        "origins_count": len(_cors_origins),
        "wildcard": "*" in _cors_origins,
        "credentials": _cors_credentials,
    }

    # Security headers
    try:
        from .security_middleware import get_security_headers_config
        hdr_cfg = get_security_headers_config()
        info["headers_enabled"] = not hdr_cfg.get("_disabled", False)
    except Exception:
        info["headers_enabled"] = False

    # Rate limiting
    try:
        from opti_oignon.auth import login_rate_limiter
        info["rate_limiting_enabled"] = login_rate_limiter.enabled
    except Exception:
        info["rate_limiting_enabled"] = False

    # Red team resistance summary
    try:
        from .routes_security import _redteam_report_store
        if _redteam_report_store:
            latest_id = max(_redteam_report_store.keys())
            latest = _redteam_report_store[latest_id]
            latest_score = latest.get("score", {})
            info["redteam"] = {
                "last_run_id": latest_id,
                "last_run_timestamp": latest.get("timestamp", ""),
                "bypass_rate": latest_score.get("overall_bypass_rate", 0),
                "detection_rate": latest_score.get("overall_detection_rate", 0),
                "total_reports": len(_redteam_report_store),
            }
        else:
            info["redteam"] = {
                "last_run_id": None,
                "warning": "No red team run recorded",
            }
    except Exception:
        info["redteam"] = {"available": False}

    # Security scheduler summary
    try:
        from opti_oignon.security_scheduler import get_scheduler
        scheduler = get_scheduler()
        sched_status = scheduler.get_status()
        info["scheduler"] = {
            "enabled": sched_status.get("enabled", False),
            "running": sched_status.get("running", False),
            "redteam_interval": sched_status.get("redteam", {}).get("interval"),
            "redteam_run_count": sched_status.get("redteam", {}).get("run_count", 0),
            "dep_audit_count": sched_status.get("dep_audit", {}).get("audit_count", 0),
            "alerts_total": sched_status.get("alerts_total", 0),
            "quiet_hours_active": sched_status.get("quiet_hours", {}).get("active", False),
        }
    except Exception:
        info["scheduler"] = {"available": False}

    return info
