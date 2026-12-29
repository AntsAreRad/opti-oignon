"""What works for the person now, in one list: a reply being written, a long document, files being read into the
knowledge base, a project's files indexed, an agent's run, the coding agent's steps. ``jobs`` reads it, ``stop`` ends one.

Nothing is kept here: each entry is asked of the module that does the work, and one that is not loaded has nothing at
work and is not loaded for the asking. What the program does for itself (a title refined, the memory put in order, a
model warmed) is not the person's job and is not listed. A source that cannot answer is left out, and the others are
said all the same."""

import logging
import sys

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

logger = logging.getLogger(__name__)

LIMIT = 50


def _loaded(name, attribute):
    return getattr(sys.modules.get(f"opti_oignon.{name}"), attribute, None)


def _job(kind, id_, title="", done=0, total=0, href="", stopping=False):
    """An entry: ``done`` of ``total`` parts, 0 of 0 when they are not counted, and the page it is seen on."""
    return {"kind": kind, "id": str(id_), "title": str(title or "")[:300], "done": int(done), "total": int(total),
            "href": href, "stopping": bool(stopping)}


def _chat(conversation_id):
    """The title of a conversation and its page; '' twice for a turn of none."""
    if not conversation_id:
        return "", ""
    manager = _loaded("conversation", "conversation_manager")
    found = manager.title_of(conversation_id) if manager is not None else None
    return (found[0] if found else ""), f"/chat/{conversation_id}"


def _asking():
    """The conversations a call of which waits for the person's yes or no. A queue that cannot be read asks nothing here:
    the work is listed all the same."""
    queue = _loaded("tool_call_approval", "tool_call_approval")
    try:
        return {one["conversation_id"] for one in queue.pending()} - {""} if queue is not None else set()
    except Exception as exc:  # noqa: BLE001 - the list says less, and never fails on it
        logger.warning("what waits for an approval could not be read (%s)", type(exc).__name__)
        return set()


def _held(job, conversation_id, asking):
    """The entry, with ``waiting`` when nothing goes on until the person answers."""
    return {**job, "waiting": True} if conversation_id in asking and not job["stopping"] else job


def _replies():
    turns = _loaded("api.routes_chat", "live_chat_turns")
    asking = _asking()
    for conversation_id, stopping in turns.running() if turns is not None else ():
        title, href = _chat(conversation_id)
        yield _held(_job("reply", conversation_id, title, href=href, stopping=stopping), conversation_id, asking)


def _documents():
    desk = _loaded("writing.desk", "desk")
    now = desk.running() if desk is not None else None
    if now is None:
        return
    store = _loaded("projects", "project_store")
    held = store.list_documents(now["project"]) if store is not None else ()
    title = next((one.get("title") for one in held if one["id"] == now["document"]), "")
    # The section being written is the one after those that are.
    done = min(now["done"] + 1, now["total"]) if now["kind"] == "write" else 0
    yield _job("document" if now["kind"] == "write" else "plan", now["document"], title, done,
               now["total"] if done else 0, f"/projects/{now['project']}/write/{now['document']}", now["stopping"])


def _files():
    engine = _loaded("rag.batch_ingest", "_engine_instance")
    for one in engine.working() if engine is not None else ():
        folder = (one.source_path or "").rstrip("/").rpartition("/")[2]
        yield _job("files", one.job_id, folder or one.collection,
                   one.completed_files + one.failed_files + one.skipped_files, one.total_files, "/workshop/knowledge",
                   one.status == "cancelled")


def _indexes():
    indexer, store = _loaded("project_context", "project_indexer"), _loaded("projects", "project_store")
    for one in indexer.passing() if indexer is not None else ():
        project = store.get_project(one["project"]) if store is not None else None
        yield _job("index", one["project"], getattr(project, "name", ""), one["done"], one["total"],
                   f"/projects/{one['project']}", one["stopping"])


def _agent():
    manager = _loaded("api.routes_agent", "_MANAGER")
    now = manager.at_work() if manager is not None else None
    if now is not None:
        title, href = _chat(now["conversation"])
        yield _held(_job("agent", now["run"], title, now["rounds"], 0, href, now["stopping"]), now["conversation"], _asking())


def _coding():
    state = _loaded("api.routes_coding", "_run_state")
    if state is not None and state.is_running:
        yield _job("coding", state.run, stopping=state.should_stop)


# What each says, by the kinds a job of it may be.
SOURCES = {_replies: ("reply",), _agent: ("agent",), _coding: ("coding",), _documents: ("document", "plan"), _files: ("files",),
           _indexes: ("index",)}


def jobs(unread=None):
    """What works now, the replies first; ``LIMIT`` at most. A list given as ``unread`` takes the kinds that could not be
    read: a job of theirs may still be at work."""
    out = []
    for source, kinds in SOURCES.items():
        try:
            out += list(source())
        except Exception as exc:  # noqa: BLE001 - one that cannot say leaves the others said
            logger.warning("what works now could not be read from %s (%s)", source.__name__[1:], type(exc).__name__)
            if unread is not None:
                unread += kinds
    return out[:LIMIT]


def stop(kind, id_):
    """Ask one job to end, and no other; whether it was there to be asked. What it did before stays."""
    if kind == "reply":
        turns = _loaded("api.routes_chat", "live_chat_turns")
        return bool(turns is not None and id_ and turns.stop(id_))
    if kind in ("document", "plan"):
        desk = _loaded("writing.desk", "desk")
        return bool(desk is not None and desk.stop(id_))
    if kind == "files":
        engine = _loaded("rag.batch_ingest", "_engine_instance")
        return bool(engine is not None and engine.cancel_job(id_))
    if kind == "index":
        indexer = _loaded("project_context", "project_indexer")
        return bool(indexer is not None and indexer.stop_pass(id_))
    if kind == "agent":
        manager = _loaded("api.routes_agent", "_MANAGER")
        return bool(manager is not None and manager.cancel(id_)["cancelled"])
    if kind == "coding":
        state = _loaded("api.routes_coding", "_run_state")
        return bool(state is not None and state.stop(id_))
    return False
