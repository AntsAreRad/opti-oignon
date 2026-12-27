"""The turn index (block 280; measured before it shipped, on as shipped): every turn of a conversation, the user's and
the assistant's, kept as a part with its vector, searched by the words the user typed, and handed to the librarian
as the seeds of an excerpt it renders from its own state.

A part is one turn: ``user: <its words>`` (typed) or ``assistant: <its words>`` (which endorses nothing), headed by
its day -- the session -- as ``[Session {n}, {date}]``: ``n`` the day's rank in the conversation, ``date`` the time
of the day's first turn then its date (``1:56 pm on 8 May, 2023``, the months in English), the day cut at local
midnight. The header is part of the text scored and encoded, the day bounds a seed's neighbours, and the date is
said again where the excerpt changes day. Documents are not indexed.

The search is the rule the index was measured with, ported to the bit (the harness's ``locomo_index.py``): the BM25
of the words in lower case, accents folded (on plain ASCII, the runs ``[a-z0-9]+`` measured; k1 1.2, b 0.75), the exact cosine of the J3 v4 vectors, fused by
reciprocal ranks (1 / (60 + 1 + r)); the librarian takes the first 20 seeds and their two neighbours on each side
within their day, in time order (``peels.index_window``), its only difference the cap, counted in tokens by the
onion's counter. The question is encoded on the processor within ``query_deadline_s``; past it, or with no encoder,
the BM25 alone ranks, said.

The store is its own: one SQLCipher file (``safe_connect``) under the data folder, parts and their float16 unit
vectors under the encoder card's key (``mycelium.yaml``'s ``oo-j3v4``), no full-text table. A conversation deleted
is forgotten here; a turn withdrawn leaves at the next pass; nothing of it is synchronised or backed up. A secret
pasted in a turn becomes findable in its own conversation, and in no other.
"""
import hashlib
import logging
import math
import re
import threading
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

# New-module safety rule: any change this module drives through the system must checkpoint first. Hardcoded, never
# overridable.
checkpoint_before_apply = True

logger = logging.getLogger(__name__)

FILE = "turn_index.db"
SEEDS, NEIGHBOURS, RRF = 20, 2, 60
# A run of letters and digits of any script, "_" aside: on plain ASCII, the runs of [a-z0-9] the rule was measured on.
WORD = re.compile(r"[^\W_]+")
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
ROLES = ("user", "assistant")
QUERY_DEADLINE_S, MAX_DEADLINE_S = 5.0, 60.0
# How long a conversation's kept reading for the excerpt (``probes.Readings``) outlives its last answer: past it, the
# answer of another conversation lets it go, and the next answer reads its turns again once.
READINGS_IDLE_S = 1800.0
_CONFIG = Path(__file__).resolve().parent / "config" / "memory.yaml"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS part (
    conversation TEXT NOT NULL,
    id TEXT NOT NULL,
    role TEXT NOT NULL,
    at REAL NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (conversation, id)
);
CREATE TABLE IF NOT EXISTS vector (
    conversation TEXT NOT NULL,
    id TEXT NOT NULL,
    card TEXT NOT NULL,
    sha TEXT NOT NULL,
    blob BLOB NOT NULL,
    PRIMARY KEY (conversation, id, card)
);
"""


@dataclass(frozen=True)
class Settings:
    enabled: bool
    query_deadline_s: float
    readings_idle_s: float = READINGS_IDLE_S


def load_settings(path=None):
    """``memory.yaml``'s ``turn_index``: off, a 5 s deadline and a reading kept 1 800 s idle unless it says
    otherwise; a value out of its kind or bounds keeps the default, said."""
    raw = {}
    try:
        import yaml

        found = yaml.safe_load(Path(path or _CONFIG).read_text(encoding="utf-8")) or {}
        raw = found.get("turn_index") or {} if isinstance(found, dict) else {}
    except Exception as exc:  # noqa: BLE001 - the defaults stand, off
        logger.warning("turn index: memory.yaml unreadable (%s): off", type(exc).__name__)
    raw = raw if isinstance(raw, dict) else {}
    enabled = raw.get("enabled", False)
    deadline = raw.get("query_deadline_s", QUERY_DEADLINE_S)
    idle = raw.get("readings_idle_s", READINGS_IDLE_S)
    if not isinstance(enabled, bool):
        logger.warning("turn index: enabled %r is not true or false: off", enabled)
        enabled = False
    if isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or not 0 < deadline <= MAX_DEADLINE_S:
        logger.warning("turn index: query_deadline_s %r is no number of seconds up to %g: %g kept", deadline,
                       MAX_DEADLINE_S, QUERY_DEADLINE_S)
        deadline = QUERY_DEADLINE_S
    try:
        seconds = None if isinstance(idle, bool) or not isinstance(idle, (int, float)) else float(idle)
    except OverflowError:
        seconds = None
    if seconds is None or not (0 < seconds and math.isfinite(seconds)):
        logger.warning("turn index: readings_idle_s %r is no positive number of seconds: %g kept", idle,
                       READINGS_IDLE_S)
        seconds = READINGS_IDLE_S
    return Settings(enabled, float(deadline), seconds)


def turn_id(role, text, k=0):
    """What a turn is known by, here and in the librarian (``peels.index_turn_id``): its role, its words, and which
    of the conversation's turns of the same role and words it is (``k``, from 0, in their order) -- a short answer
    said twice is two turns."""
    return hashlib.sha256(f"{role}\x00{text}\x00{k}".encode("utf-8", "surrogatepass")).hexdigest()[:32]


def parts_of(turns):
    """``[(id, role, text, at)]`` for ``turns``, ``(role, text, at)`` in the conversation's order: each known by
    ``turn_id``, its occurrence counted in that order."""
    seen, out = Counter(), []
    for role, text, at in turns:
        k = seen[(role, text)]
        seen[(role, text)] += 1
        out.append((turn_id(role, text, k), role, text, at))
    return out


def day_of(at):
    """The local day of a moment: its date, cut at local midnight."""
    return datetime.fromtimestamp(at).date()


def date_said(at):
    """A moment as LoCoMo says a session's: ``1:56 pm on 8 May, 2023``, local time, the month in English."""
    moment = datetime.fromtimestamp(at)
    hour = moment.hour % 12 or 12
    return (f"{hour}:{moment.minute:02d} {'am' if moment.hour < 12 else 'pm'} on {moment.day} "
            f"{MONTHS[moment.month - 1]}, {moment.year}")


def sessions(parts):
    """``{id: (n, date)}`` for ``parts`` -- ``(id, role, at, text)`` in time order: each local day a session, ``n``
    its rank from 1, ``date`` the time of its first turn and its date."""
    out, days = {}, {}
    for pid, _role, at, _text in parts:
        day = day_of(at)
        if day not in days:
            days[day] = (len(days) + 1, date_said(at))
        out[pid] = days[day]
    return out


def part_text(session, role, text):
    """A part as it is scored and encoded: its day's header, then its role and its words."""
    n, date = session
    return f"[Session {n}, {date}] {role}: {text}"


def part_sha(text):
    """What a vector was encoded from: a part's text as ``part_text`` makes it, its day's header included -- a day
    whose first turn left, or a day before it gone, changes it, and the part is encoded again."""
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


# -- The rule measured, ported to the bit (locomo_index.py: bm25_rank, dense_rank, fuse) ------------------------------

def words_of(text):
    """The words of ``text`` in lower case, their accents folded: a word typed without its accents meets the same one."""
    text = text.lower()
    if not text.isascii():
        text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return WORD.findall(text)


def bm25_rank(question, docs, k1=1.2, b=0.75):
    """Indices of docs by decreasing BM25 score for the question's words (ties by index)."""
    toks = [words_of(d) for d in docs]
    n = len(docs)
    avg = sum(len(t) for t in toks) / max(n, 1)
    df = Counter(w for t in toks for w in set(t))
    q = words_of(question)
    scores = []
    for t in toks:
        tf = Counter(t)
        s = 0.0
        for w in q:
            if tf[w]:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg))
        scores.append(s)
    return sorted(range(n), key=lambda i: (-scores[i], i))


def dense_rank(qvec, dvecs):
    """Indices of dvecs by decreasing cosine with qvec, ties by index, a vector of no length scoring 0: the rule
    measured, in numpy on every turn's path -- its sums taken in another order, each score within 1e-15 of the
    measure's. Each row is summed alone, by one loop: two parts of one vector score the same, and their tie is broken
    by place as the measure breaks it (a matrix product may sum two equal rows apart)."""
    import numpy as np

    if not len(dvecs):
        return []
    d = np.asarray(dvecs, dtype=np.float64).reshape(len(dvecs), -1)
    q = np.asarray(qvec, dtype=np.float64).reshape(-1)
    nq = math.sqrt(float((q * q).sum()))
    nd = np.sqrt((d * d).sum(axis=1))
    scores = np.zeros(len(d))
    some = nd > 0
    if nq > 0 and some.any():
        scores[some] = (d[some] * q).sum(axis=1) / (nd[some] * nq)
    return sorted(range(len(d)), key=lambda i: (-scores[i], i))


def fuse(*rankings):
    score = Counter()
    for ranking in rankings:
        for r, i in enumerate(ranking):
            score[i] += 1.0 / (RRF + 1 + r)
    return sorted(score, key=lambda i: (-score[i], i))


# -- The store ------------------------------------------------------------------------------------------------------

class TurnIndexStore:
    """The parts of each conversation and their vectors, under one lock; one SQLCipher connection (``connect``, the
    measurement's plain one beside its onion store's)."""

    def __init__(self, path, connect=None):
        if connect is None:
            from opti_oignon.db_utils import safe_connect as connect

        self.path = Path(path)
        self.lock = threading.RLock()
        self.db = connect(self.path, check_same_thread=False)
        with self.lock:
            self.db.executescript(_SCHEMA)
            self.db.commit()

    def add_parts(self, conversation, parts):
        """``parts``, ``(id, role, text, at)`` (``parts_of``), kept when new; the ids added."""
        added = []
        with self.lock:
            for pid, role, text, at in parts:
                if role not in ROLES or not str(text).strip():
                    continue
                found = self.db.execute("INSERT OR IGNORE INTO part (conversation, id, role, at, text) "
                                        "VALUES (?, ?, ?, ?, ?)", (conversation, pid, role, float(at), str(text)))
                if found.rowcount:
                    added.append(pid)
            self.db.commit()
        return added

    def set_vectors(self, conversation, card, vectors):
        """Each part's vector, ``{id: (part_sha of the text it was encoded from, float16 unit blob)}``, under the
        card's key -- for a part still kept: one that left while it was encoded gets none."""
        with self.lock:
            self.db.executemany(
                "INSERT OR REPLACE INTO vector (conversation, id, card, sha, blob) SELECT ?, ?, ?, ?, ? "
                "WHERE EXISTS (SELECT 1 FROM part WHERE conversation = ? AND id = ?)",
                [(conversation, pid, card, sha, blob, conversation, pid) for pid, (sha, blob) in vectors.items()])
            self.db.commit()

    def parts(self, conversation):
        """``[(id, role, at, text)]`` in time order."""
        with self.lock:
            return [tuple(row) for row in self.db.execute(
                "SELECT id, role, at, text FROM part WHERE conversation = ? ORDER BY at, rowid", (conversation,))]

    def vectors(self, conversation, card):
        """``{id: (sha, blob)}``: each part's vector under the card, with the ``part_sha`` of its text."""
        with self.lock:
            return {pid: (sha, blob) for pid, sha, blob in self.db.execute(
                "SELECT id, sha, blob FROM vector WHERE conversation = ? AND card = ?", (conversation, card))}

    def ids(self, conversation):
        """The ids of the parts kept for a conversation."""
        with self.lock:
            return {row[0] for row in self.db.execute("SELECT id FROM part WHERE conversation = ?", (conversation,))}

    def withdraw(self, conversation, ids):
        """The parts ``ids`` and their vectors, gone: turns no longer among the conversation's current ones."""
        ids = list(ids)
        with self.lock:
            for table in ("part", "vector"):
                self.db.executemany(f"DELETE FROM {table} WHERE conversation = ? AND id = ?",
                                    [(conversation, pid) for pid in ids])
            self.db.commit()
        return len(ids)

    def forget_conversation(self, conversation):
        """Every part and vector of a conversation, gone; how many parts."""
        with self.lock:
            gone = self.db.execute("DELETE FROM part WHERE conversation = ?", (conversation,)).rowcount
            self.db.execute("DELETE FROM vector WHERE conversation = ?", (conversation,))
            self.db.commit()
        return gone

    def clear(self):
        """Every part and vector, gone: the account's wipe."""
        with self.lock:
            gone = self.db.execute("DELETE FROM part").rowcount
            self.db.execute("DELETE FROM vector")
            self.db.commit()
            self.db.execute("VACUUM")
        return gone

    def close(self):
        with self.lock:
            self.db.close()


_store = None
_store_lock = threading.Lock()


def store_path():
    import importlib

    return Path(importlib.import_module("opti_oignon.config").DATA_DIR) / FILE


def get_turn_index(create=True):
    """The process's store; None when it is not there and ``create`` is false."""
    global _store
    with _store_lock:
        if _store is None:
            path = store_path()
            if not create and not path.exists():
                return None
            _store = TurnIndexStore(path)
        return _store


def clear():
    """The account's wipe (``TurnIndexStore.clear`` on the process's store): every part and vector gone, the file
    kept; nothing made where there was no store. Raises when it is there and cannot be emptied."""
    held = get_turn_index(create=False)
    return held.clear() if held is not None else 0


def forget_conversation(conversation):
    """A conversation deleted: its parts and vectors gone. Nothing is made where there was no store."""
    held = get_turn_index(create=False)
    return held.forget_conversation(conversation) if held is not None else 0


# -- The pass after a turn, and the search ---------------------------------------------------------------------------

def _encoder():
    from opti_oignon.mycelium import vectors

    return vectors.load_settings().encoder


def ingest(conversation, messages, store=None):
    """The store made the conversation's current turns: the turns of ``messages`` -- ``{"role", "content", "at",
    "context"}``, the user's and the assistant's, the current ones -- kept as parts, and every part kept that is not
    one of them gone with its vector, a set difference: an edit, a branch left and a withdrawal (``withdrawn`` in a
    turn's context) in one gesture. The ids added."""
    store = store or get_turn_index()
    turns, withdrawn = [], []
    for message in messages:
        role, text = str(message.get("role", "")), str(message.get("content", "") or "")
        if role not in ROLES or not text.strip():
            continue
        turns.append((role, text, float(message.get("at") or time.time())))
        withdrawn.append("withdrawn" in (message.get("context") or ()))
    # Each turn known by its occurrence among all of them, a withdrawn one counted: as the librarian counts.
    parts = [part for part, out in zip(parts_of(turns), withdrawn) if not out]
    gone = store.ids(conversation) - {part[0] for part in parts}
    if gone:
        store.withdraw(conversation, sorted(gone))
    return store.add_parts(conversation, parts)


def _processor_texts():
    """The most texts a pass may send the processor: the Mycelium's (``vectors.processor_texts``, 32); 0, none, when
    its settings do not read."""
    from opti_oignon.mycelium import vectors

    try:
        return vectors.load_settings().processor_texts
    except Exception as exc:  # noqa: BLE001 - not known: no pass goes to the processor
        logger.info("turn index: the Mycelium's settings do not read (%s): no pass on the processor",
                    type(exc).__name__)
        return 0


def encode(conversation, store=None, encoder=None, embedder=None, processor_texts=None):
    """The parts of a conversation with no vector under the card, or one encoded from another text (its day's header
    moved), encoded by the Mycelium's encoder as background work; how many. As the Mycelium's indexer: a pass of at
    most ``processor_texts`` texts (its settings', 32) may place the encoder on the processor, and sends its texts
    one by one -- a question asked meanwhile waits behind one text at most; a larger pass waits for the card, and
    one the card does not take now stops, its parts encoded by a later pass. An encoder away encodes none, said."""
    from opti_oignon.mycelium import vectors

    store = store or get_turn_index()
    encoder = encoder or _encoder()
    parts = store.parts(conversation)
    days = sessions(parts)
    have = store.vectors(conversation, encoder.key)
    texts = [(pid, part_text(days[pid], role, text)) for pid, role, _at, text in parts]
    todo = [(pid, text) for pid, text in texts if pid not in have or have[pid][0] != part_sha(text)]
    if not todo:
        return 0
    bound = _processor_texts() if processor_texts is None else processor_texts
    embedder = embedder or vectors.Embedder(encoder)
    embedder.processor = 0 < len(todo) <= bound and vectors._processor_on()
    step = 1 if embedder.processor else len(todo)
    done = 0
    for at in range(0, len(todo), step):
        chunk = todo[at:at + step]
        try:
            found, _missed = embedder.texts([text for _pid, text in chunk])
        except vectors.VectorError as exc:
            logger.info("turn index: %s not encoded: %s", conversation, exc)
            break
        store.set_vectors(conversation, encoder.key, {pid: (part_sha(text), vectors.to_blob(vector))
                                                      for (pid, text), vector in zip(chunk, found)
                                                      if vector is not None})
        done += sum(vector is not None for vector in found)
    return done


def _query_vector(embedder, typed, seconds):
    """The question's vector within ``seconds`` (``Embedder.query`` on a thread of its own), or None, said."""
    result = {}

    def ask():
        try:
            result["vector"] = embedder.query(typed)
        except Exception as exc:  # noqa: BLE001 - the BM25 alone ranks
            result["error"] = exc

    thread = threading.Thread(target=ask, name="turn-index-question", daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        logger.info("turn index: the question was not encoded within %g s: the BM25 alone ranks", seconds)
        return None
    if "error" in result:
        logger.info("turn index: the question was not encoded (%s): the BM25 alone ranks",
                    type(result["error"]).__name__)
        return None
    return result.get("vector")


def rank(conversation, typed, *, store=None, encoder=None, embedder=None, deadline_s=QUERY_DEADLINE_S, query=None):
    """``(ids in rank order, {id: (n, date)})`` for the words ``typed``: the BM25 of every part and the cosine of
    every part with a vector, fused; the BM25 alone when the question has no vector. ``query``, its vector when it
    was encoded already."""
    ranking, days, _dense = ranked(conversation, typed, store=store, encoder=encoder, embedder=embedder,
                                   deadline_s=deadline_s, query=query)
    return ranking, days


def ranked(conversation, typed, *, store=None, encoder=None, embedder=None, deadline_s=QUERY_DEADLINE_S, query=None):
    """``rank``, and whether the cosine took part (the question had a vector and some part had one)."""
    from opti_oignon.mycelium import vectors

    store = store or get_turn_index()
    parts = store.parts(conversation)
    if not parts:
        return [], {}, False
    days = sessions(parts)
    docs = [part_text(days[pid], role, text) for pid, role, _at, text in parts]
    lexical = bm25_rank(typed, docs)
    if query is None and str(typed).strip():
        try:
            encoder = encoder or _encoder()
            embedder = embedder or vectors.Embedder(encoder)
            query = _query_vector(embedder, typed, deadline_s)
        except Exception as exc:  # noqa: BLE001 - no encoder: the BM25 alone ranks
            logger.info("turn index: no encoder (%s): the BM25 alone ranks", type(exc).__name__)
    ranking, dense_used = lexical, False
    if query is not None:
        encoder = encoder or _encoder()
        held = store.vectors(conversation, encoder.key)
        # A vector encoded from another text than the part's now (its day's header moved) is no vector of it.
        with_vector = [i for i, (pid, *_rest) in enumerate(parts) if pid in held and held[pid][0] == part_sha(docs[i])]
        if with_vector:
            dvecs = vectors.from_blobs([held[parts[i][0]][1] for i in with_vector], encoder.dim)
            dense = [with_vector[j] for j in dense_rank([float(x) for x in query], dvecs)]
            ranking, dense_used = fuse(dense, lexical), True
    return [parts[i][0] for i in ranking], days, dense_used


class Index:
    """What the executor hands the librarian (``plan_window(..., index=)``): called with the words typed, the seeds
    in rank order and the day of each part."""

    def __init__(self, conversation, settings, store=None):
        self.conversation, self.settings, self.store = conversation, settings, store
        # Whether the last ranking had the cosine (the question encoded within its deadline): the measure's record.
        self.dense = None

    def __call__(self, typed):
        ranking, days, self.dense = ranked(self.conversation, typed, store=self.store,
                                           deadline_s=self.settings.query_deadline_s)
        return ranking, days


def index_for(conversation, settings=None):
    """The index of a conversation when the switch is on, else None (the librarian lays no excerpt)."""
    settings = settings or load_settings()
    if not (settings.enabled and conversation):
        return None
    return Index(conversation, settings)


def _seconds(timestamp):
    """A stored message's time, in seconds; now when it does not read."""
    try:
        return datetime.fromisoformat(str(timestamp)).timestamp()
    except (TypeError, ValueError):
        return time.time()


_pass_lock = threading.Lock()


def run_pass(conversation, manager):
    """The pass after a saved turn: the conversation's current messages read from ``manager`` (the user's and the
    assistant's, with their times and contexts) and the store made them (``ingest``), then the parts without a
    vector of their text encoded. The messages are read and kept under one lock: a pass that read them earlier
    never takes back what a later one kept. Never raises."""
    try:
        with _pass_lock:
            messages = [{"role": m.role, "content": m.content, "at": _seconds(m.timestamp),
                         "context": tuple(getattr(m, "context", None) or ())}
                        for m in manager.get_messages(conversation)]
            ingest(conversation, messages)
        encode(conversation)
    except Exception as exc:  # noqa: BLE001 - a pass that fails leaves the index as it was
        logger.info("turn index: the pass of %s did not run (%s)", conversation, type(exc).__name__)


def after_turn(conversation, manager, *, wait=False):
    """The pass after a saved turn (``run_pass``), in the background; ``wait`` runs it on the caller's thread (a
    contract, a harness)."""
    if wait:
        run_pass(conversation, manager)
        return None
    thread = threading.Thread(target=run_pass, args=(conversation, manager), name="turn-index-pass", daemon=True)
    thread.start()
    return thread
