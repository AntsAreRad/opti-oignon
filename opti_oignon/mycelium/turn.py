"""The chat's search of a project's Mycelium store: the passages one turn is given, in place of the knowledge base.

``passages(project_id, paths, query)`` answers a ``Turn`` whose ``state`` says where the turn's
project context comes from:

* ``none``: the project has no store (never indexed, or no file the Mycelium reads): the knowledge base serves it;
* ``rag``: the store holds none of the files the project's rows name, a secret's name aside: the knowledge base
  serves the whole project, said;
* ``both`` (262): the store holds some of them and not others (a PDF, a document, a sheet, an image, a file not
  indexed yet, one the Mycelium does not read): the passages of the files it holds, as in ``ok``, and the paths of
  the others (``uncovered``), which the knowledge base serves, said;
* ``unreadable``: the store is there and cannot be opened or searched: nothing of the Mycelium, said in the turn and
  in the log once per project, reason and process, and never the knowledge base in its place, which does not know
  what is marked secret. A store a pass is writing, past the connection's wait, says that instead: ask again;
* ``ok``: the passages, widened as the agent's tool widens them, each with the name the file was added under, its
  lines and their state now (fresh, modified, gone).

The search reads the ``public`` and ``private`` sources, never a ``secret`` one, in every mode. It keeps the bridge
(the question in English; rewritten too when its settings say so, off as shipped), the judge and the value head
(``value.shipped_head``: the files of the search ordered by it) when their settings are read. The deep search
(``deep.Deep``: the answer model choosing among the head's first files, ~8 s) is off before a turn unless the
project's settings turn it on (``deep_search_before_turn``), with a deadline of its own (``deep_search_deadline_s``,
in place of ``DEADLINE_S``) and, if they name one, its own model (``deep_search_model``), else the answer model of
the turn, either only while it is loaded (``deep.Deep``). The question's vector
waits ``VECTOR_S`` at most; the whole search ``DEADLINE_S``, counted from the store's opening: past it, a search of the
lexical stages alone (names and full text, the question's English too when the bridge had answered; no vector, no
judge) answers, said, and the first one ends on its own thread, closing its own store -- stopped (263): from the deadline on it sends nothing more to the model or the
encoder (the bridge's and the judge's next questions refused, the vector and the judging stages left out), a call
already sent running to its end, its answer unused.
Each search makes its own bridge, which keeps no question past it: nothing of a conversation's questions stays in this
process once its search ends (a search past the deadline ends after its turn). The store's vectors do stay in memory,
from a question to the next (``tool.matrices_of``). When the vectors gave nothing -- not made yet, or the encoder away --
the turn says that names and full text alone answered. Read only: nothing here writes a store."""
import logging
import threading
import time
from dataclasses import dataclass, field

from . import pages, place, projects, tool
from .store import StoreError, written_now

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

logger = logging.getLogger(__name__)

ALLOW = ("public", "private")       # never "secret", in either mode
DEFAULT_K = 8
DEADLINE_S = 10.0                   # the whole search of a turn
VECTOR_S = 5.0                      # the question's vector
LEXICAL = ("symbols", "lexical")
# A project's settings for the deep search before its turns (off unless set), its deadline and its model.
DEEP_ON, DEEP_DEADLINE, DEEP_MODEL = "deep_search_before_turn", "deep_search_deadline_s", "deep_search_model"
DEEP_DEADLINE_S = 60.0
WORDS_ONLY = "the search by meaning gave nothing: names and full text answered"
MAX_UNCOVERED_SAID = 5              # the files the knowledge base serves, named in a turn

_lock = threading.Lock()
_said = set()                       # (project, why) an unreadable store was said for


@dataclass
class Turn:
    state: str
    passages: list = field(default_factory=list)    # {"name", "first", "last", "text", "state"}
    said: str = ""
    uncovered: tuple = ()       # in "both": the paths of the project's files the store does not hold


def _settings_or_none(load, make):
    try:
        return make(load())
    except Exception as exc:  # noqa: BLE001 - a stage whose settings cannot be read is silent
        logger.info("mycelium: a stage of the chat's search is off (%s)", type(exc).__name__)
        return None


def _by_meaning():
    """Whether the settings ask for vectors: a search without them is then missing something."""
    from .vectors import load_settings

    return bool(_settings_or_none(load_settings, lambda read: read.enabled))


def _bridge():
    """A bridge of this search alone (its cache dies with it); None when its settings are off."""
    from .bridge import Bridge, load_settings

    return _settings_or_none(load_settings, Bridge)


def _reranker():
    from .rerank import Reranker, load_settings

    return _settings_or_none(load_settings, Reranker)


def _head():
    """The value head the search applies: None when its settings turn it off; a refusal the search says."""
    from .value import shipped_head

    return shipped_head()


def _deep_turn(settings):
    """(the deep search of a project's turn, the turn's deadline) when the project's settings turn it on, else None:
    a deadline that is no positive number of seconds within the deep search's bound gives DEEP_DEADLINE_S, a model
    named (a text) is asked as named; ``answer`` asks the answer model of the turn this thread composes (the
    governor's ``answer_scope``, read here, on the turn's own thread), none outside one."""
    settings = settings if isinstance(settings, dict) else {}
    if settings.get(DEEP_ON) is not True:
        return None
    from .deep import MAX_TIMEOUT_S, Deep, turn_answer_model
    from .deep import load_settings as deep_settings

    read = _settings_or_none(deep_settings, lambda found: found)
    if read is None:
        return None
    deadline = settings.get(DEEP_DEADLINE, DEEP_DEADLINE_S)
    if isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or not 0 < deadline <= MAX_TIMEOUT_S:
        deadline = DEEP_DEADLINE_S
    model = settings.get(DEEP_MODEL)
    return Deep(read, explicit=model.strip() if isinstance(model, str) and model.strip() else None,
                answer_model=turn_answer_model()), float(deadline)


def _unanswered(project_id, exc):
    """The turn of a store that did not answer: nothing takes its place, not even while a pass writes it (whether its
    source is secret cannot be read then), and the turn says which of the two it is."""
    if written_now(exc):
        return Turn("unreadable", said="the project's index is being updated: no project passage in this turn, ask "
                                       "again in a moment")
    return _unreadable(project_id, type(exc).__name__)


def _unreadable(project_id, why):
    with _lock:
        first = (project_id, why) not in _said
        _said.add((project_id, why))
    if first:
        logger.warning("project %s: its Mycelium store cannot be read (%s): its turns get no project passage",
                       project_id, why)
    return Turn("unreadable", said=f"the project's Mycelium store cannot be read ({why}): no project passage")


def _covered(corpus, paths):
    """``(how many of the files the rows name the store holds, the paths of those it does not)``, a secret's name
    or a private key written in one aside on both sides (never indexed, never searched here, never handed to the knowledge base by this rule); ``None``
    when there is no store."""
    try:
        store = place.open_to_read(corpus)
    except place.NoStore:
        return None
    from .index import kept_from_all, secret_name

    named = {}
    try:
        held = {row[0] for row in store.db.execute("SELECT path FROM file")}
        for path in paths:
            name = path.rsplit("/", 1)[-1]
            if not (secret_name(name) or secret_name(projects._original(name))
                    or (name not in held and kept_from_all(store, path))):
                named[path] = name
    finally:
        store.close()
    uncovered = tuple(sorted(path for path, name in named.items() if name not in held))
    return len(named) - len(uncovered), uncovered


class _Stopping:
    """A model's asker (the bridge's, the judge's) that sends nothing once the turn's deadline has passed (``stop``
    set): each later question raises the asker's own error, so the stage is left out and said, as when the model does
    not answer; the bridge's asker checks the stop again once admitted, just before the question leaves. A question
    already sent runs to its end: a request in flight is not cut."""

    def __init__(self, asker, stop):
        import inspect

        self.asker, self.stop = asker, stop
        try:    # the bridge's own asker checks the stop again once admitted, just before its question leaves
            self.passes_stop = "stop" in inspect.signature(asker.ask).parameters
        except (TypeError, ValueError):
            self.passes_stop = False

    def ask(self, prompt, num_predict, system=None, timeout_s=None, **asked):
        """``asked``: what else the call names (the deep search's ``schema`` and ``keep_alive``), passed on."""
        from .bridge import AskError

        if self.stop.is_set():
            raise AskError("the turn's deadline passed: not asked")
        if self.passes_stop:
            return self.asker.ask(prompt, num_predict, system=system, timeout_s=timeout_s, stop=self.stop, **asked)
        return self.asker.ask(prompt, num_predict, system=system, timeout_s=timeout_s, **asked)


def _kept(english, stop):
    """The bridge's ``english``, its answer kept on ``stop``: a search past its deadline is asked in it too."""

    def asked(query, silent=None):
        stop.english = english(query, silent)
        return stop.english

    return asked


def _search(corpus, query, k, lexical, stop=None, deep=None):
    """One search: (passages, silences) -- the store opened and closed here, on the thread that searches; ``stop``,
    once set, ends its calls to the model and the encoder (``_Stopping``, ``Searcher.stop``), and hands the lexical
    search the bridge's answer when it came before the deadline (``_kept``); ``deep``, the project's deep search, its
    asker stopped at the same deadline."""
    from .search import Searcher
    from .tool import widened

    store = place.open_to_read(corpus)
    try:
        store.share_matrices(tool.matrices_of(store))
        if lexical:
            english = getattr(stop, "english", None)
            both = None if not english or english == query else (lambda asked: f"{english}\n{asked}")
            searcher = Searcher(store, allow=ALLOW, timeout_s=VECTOR_S, lexical_query=both)
            found = searcher.find(query, k, stages=LEXICAL)
        else:
            reranker, bridge = _reranker(), _bridge()
            if stop is not None and bridge is not None:
                bridge.english = _kept(bridge.english, stop)
            if stop is not None:
                for model in (bridge, reranker):
                    if model is not None:
                        model.asker = _Stopping(model.asker, stop)
            if deep is not None and stop is not None:
                deep.wrap = lambda asker: _Stopping(asker, stop)
            searcher = Searcher(store, allow=ALLOW, timeout_s=VECTOR_S, bridge=bridge, reranker=reranker, stop=stop,
                                head=_head(), deep=deep)
            found = searcher.find(query, k, rerank=reranker is not None)
        out = []
        for span in widened(searcher, found.hits):
            if span["lines"] is None:
                continue
            out.append({"name": projects._original(span["path"].rsplit("/", 1)[-1]), "first": span["first"],
                        "last": span["last"], "text": "\n".join(span["lines"][span["first"] - 1:span["last"]]),
                        "state": span["state"],
                        "page": pages.page_said(span["path"], span["lines"], span["first"], span["last"])})
        return out, dict(found.silent)
    finally:
        store.close()


def passages(project_id, paths, query, k=DEFAULT_K, settings=None):
    """The turn's passages from the project's store (see the module's doc); never raises. ``settings``, the
    project's, which may turn the deep search on (``_deep_turn``)."""
    started = time.monotonic()      # the deadline counts the store's opening too
    query = tool.asked_of(query)
    deep = _deep_turn(settings)
    deadline = DEADLINE_S if deep is None else deep[1]
    try:
        corpus = projects.corpus_of(project_id)
    except StoreError:
        return Turn("none")
    try:
        covered = _covered(corpus, list(paths))
    except Exception as exc:  # noqa: BLE001 - a store that does not open: said once, nothing else
        return _unanswered(project_id, exc)
    if covered is None:
        return Turn("none")
    held, uncovered = covered
    if uncovered and not held:
        return Turn("rag", said="the project holds files its Mycelium store does not: the knowledge base serves it")
    done, result, stop = threading.Event(), {}, threading.Event()

    def full():
        try:
            result["full"] = _search(corpus, query, k, lexical=False, stop=stop,
                                     **({} if deep is None else {"deep": deep[0]}))
        except Exception as exc:  # noqa: BLE001 - named below
            result["error"] = exc
        finally:
            done.set()

    threading.Thread(target=full, name="mycelium-turn", daemon=True).start()
    said = ""
    if done.wait(max(0.0, deadline - (time.monotonic() - started))) and "full" in result:
        found, silent = result["full"]
    elif "error" in result:
        return _unanswered(project_id, result["error"])
    else:
        stop.set()          # the full search sends nothing more to the model or the encoder
        try:
            found, silent = _search(corpus, query, k, lexical=True, stop=stop)
        except Exception as exc:  # noqa: BLE001 - a store that does not answer: said once, nothing else
            return _unanswered(project_id, exc)
        said = f"the search took longer than {deadline:g} s: the lexical stages answered"
    if not said and "dense" in silent and _by_meaning():
        said = WORDS_ONLY
    if silent:
        logger.info("project %s: stages left out of its turn's search: %s", project_id, ", ".join(sorted(silent)))
    if uncovered:
        names = [projects._original(path.rsplit("/", 1)[-1]) for path in uncovered]
        shown = ", ".join(names[:MAX_UNCOVERED_SAID]) + (f" and {len(names) - MAX_UNCOVERED_SAID} more"
                                                          if len(names) > MAX_UNCOVERED_SAID else "")
        told = (f"the project holds {len(names)} file(s) its Mycelium store does not ({shown}): those are left to "
                "the knowledge base")
        return Turn("both", passages=found, said="; ".join(part for part in (said, told) if part), uncovered=uncovered)
    return Turn("ok", passages=found, said=said)
