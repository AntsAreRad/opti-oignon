#!/usr/bin/env python3
"""
PROJECT CONTEXT -- Indexation + RAG Retrieval for Projects
================================================================

Provides two main classes:
- ProjectIndexer: indexes project files into per-project collections of the
  namespace ``projects`` of the knowledge base's store (opti_oignon.vector_db),
  using the existing RAG chunker/embeddings infrastructure.
- ProjectContextBuilder: retrieves relevant chunks from a project's collection
  and builds a context string within a token budget for injection into LLM calls.

Graceful degradation: if the store or Ollama embeddings are unavailable,
indexation is skipped but system_instructions are still injected.

Author: Leon
"""

import contextlib
import logging
import math
import re
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# =============================================================================
# CONDITIONAL IMPORTS
# =============================================================================

# The knowledge base's store
try:
    from opti_oignon import vector_db
    VECTOR_STORE_AVAILABLE = True
except ImportError:
    VECTOR_STORE_AVAILABLE = False
    vector_db = None

# RAG chunkers
try:
    from opti_oignon.rag.chunkers import Chunk, get_chunker
    CHUNKERS_AVAILABLE = True
except ImportError:
    CHUNKERS_AVAILABLE = False
    get_chunker = None
    Chunk = None

# RAG embeddings
try:
    from opti_oignon.rag.config import get_config as get_rag_config
    from opti_oignon.rag.embeddings import OllamaEmbeddings
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False
    OllamaEmbeddings = None
    get_rag_config = None

# ProjectStore for updating file records
try:
    from opti_oignon.projects import ProjectFile, claimed, holding, holding_project, project_store
    PROJECTS_AVAILABLE = True
except ImportError:
    PROJECTS_AVAILABLE = False
    project_store = None
    ProjectFile = None

    def holding():
        """No project store, no lock to hold: nothing lands without one."""
        return contextlib.nullcontext()

    def holding_project(project_id):
        """No project store, no project's lock to hold."""
        return contextlib.nullcontext()

    def claimed(project_id):
        """No project store, no project's lock to take."""
        return contextlib.nullcontext()

# Config
try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False

# =============================================================================
# CONSTANTS
# =============================================================================

_CONFIG_DIR = Path(__file__).parent / "config"
_DATA_DIR = Path(__file__).parent / "data"
# Where ChromaDB kept the projects' collections before the knowledge base's
# store: never made, never read here (``db_encryption migrate`` moves them).
_DEFAULT_CHROMA_BASE = _DATA_DIR / "project_chroma"
# The knowledge base's store, and the namespace the projects' collections live in.
_DEFAULT_VECTORS_DB = _DATA_DIR / "rag" / "vectors.db"
_VECTOR_NAMESPACE = "projects"


_CLIENTS: dict[tuple, Any] = {}
_CLIENTS_LOCK = threading.Lock()


def _vector_client(vectors_db: Path | None) -> Any:
    """The client of the projects' namespace in the store at ``vectors_db``: the default store's waits while
    ChromaDB's projects folder holds a store (``vector_db.MigrationPending``). One per store, shared by the indexer,
    the context builder and the deletions, so a collection deleted takes every snapshot of it."""
    if vectors_db is None:
        key = (_DEFAULT_VECTORS_DB, _DEFAULT_CHROMA_BASE)
    else:
        key = (Path(vectors_db), None)
    with _CLIENTS_LOCK:
        client = _CLIENTS.get(key)
        if client is None:
            client = _CLIENTS[key] = vector_db.Client(key[0], _VECTOR_NAMESPACE, legacy=key[1])
        return client

# Collection name pattern for per-project collections
_COLLECTION_PREFIX = "project_"

# What the account wipe's answer calls the index (``store_inventory``): what a deletion could not remove of it is
# named under it.
_INDEX_LABEL = "project indexes (chunks of the project files)"


# The Mycelium's project stores (``mycelium.projects``): a project's files indexed into its own store there too.
_MYCELIUM = "opti_oignon.mycelium.projects"


def _holds_private_key(content: str) -> bool:
    """Whether a file's text holds a private key written out, by the Mycelium's rule (``index.holds_private_key``)."""
    try:
        from .mycelium.index import holds_private_key
    except ImportError:
        return False
    return holds_private_key(content.encode("utf-8", "replace"))


def _one_in_three(first: list, second: list) -> list:
    """``first`` and ``second`` as one list, each in its order: one of ``second`` after every two of ``first``."""
    out: list = []
    rest = iter(second)
    for place, item in enumerate(first, 1):
        out.append(item)
        if place % 2 == 0:
            out.extend(next_one for next_one in [next(rest, None)] if next_one is not None)
    return out + list(rest)


def _mycelium_stores() -> Any:
    """The Mycelium's project stores, or None when this tree has none (a window that leaves the Mycelium out): then
    no project has a store there. A Mycelium that is there and fails to load raises."""
    try:
        from opti_oignon.mycelium import projects as stores
    except ModuleNotFoundError as e:
        if e.name and (e.name == _MYCELIUM or _MYCELIUM.startswith(e.name + ".")):
            return None
        raise
    return stores


def _turn_passages(project_id: str, paths: list[str], query: str, settings: dict | None = None) -> Any:
    """The turn's passages from the project's Mycelium store (``mycelium.turn.passages``); None when this tree has no
    Mycelium (the knowledge base serves, as before). A failure of the search itself reads as an unreadable store.
    ``settings``, the project's (its deep search before the turn)."""
    try:
        from opti_oignon.mycelium import turn
    except ModuleNotFoundError as e:
        name = "opti_oignon.mycelium.turn"
        if e.name and (e.name == name or name.startswith(e.name + ".")):
            return None
        raise
    try:
        if isinstance(settings, dict) and settings.get(turn.DEEP_ON) is True:     # the project's deep search
            return turn.passages(project_id, paths, query, settings=settings)
        return turn.passages(project_id, paths, query)
    except Exception as exc:  # noqa: BLE001 - never raised into the turn: said, and no project passage
        logger.warning("project %s: its Mycelium search failed: %s", project_id, type(exc).__name__)
        return turn.Turn("unreadable", said=f"the project's Mycelium search failed ({type(exc).__name__})")


def _in_mycelium(project_id: str, call: Any) -> list[str]:
    """``call`` of the Mycelium's project stores: what it could not do, named -- never raised, so the Mycelium never
    breaks the projects' index or a deletion; nothing when this tree has no Mycelium."""
    try:
        stores = _mycelium_stores()
        return [] if stores is None else list(call(stores))
    except Exception as exc:  # noqa: BLE001 - named, and the next pass or sweep takes it up again
        logger.warning("project %s: its Mycelium store was not reached: %s", project_id, type(exc).__name__)
        return [f"{_INDEX_LABEL} (project {project_id}'s Mycelium store, not reached: {type(exc).__name__})"]


def _waiting(client: Any) -> str | None:
    """What stays of the index while ChromaDB's projects folder waits for its migration: every call of the client
    refuses until then, and the chunks are in that folder."""
    if client.pending() is None:
        return None
    return (f"{_INDEX_LABEL} (in the legacy folder, which waits for `{vector_db.MIGRATE_COMMAND}`; the first "
            "deletion after it removes them)")


def _source(item_id: str, metadata: Any, project_id: str) -> str | None:
    """The path of the file a chunk was drawn from: its metadata's, else the one its id carries
    (``<project>::<path>::<index>``)."""
    named = (metadata or {}).get("source_file") if isinstance(metadata, dict) else None
    if isinstance(named, str) and named:
        return named
    prefix = f"{project_id}::"
    if item_id.startswith(prefix) and "::" in item_id[len(prefix):]:
        return item_id[len(prefix):].rsplit("::", 1)[0]
    return None


def empty_index_log(vectors_db: Path | None = None) -> list[str]:
    """Empty the index's write-ahead log after a deletion, so the pages it overwrote reach the store's file and no
    older frame keeps what it erased; what could not be, named. Never waits: a read or a write in progress keeps the
    chunks in the file and its log until it ends and the next deletion empties them."""
    if not VECTOR_STORE_AVAILABLE:
        return []
    client = _vector_client(vectors_db)
    try:
        emptied = client.empty_log()
    except Exception as exc:  # noqa: BLE001 - whatever emptying the log raised, this only says
        logger.warning("projects: a deletion's chunks removed; the index's write-ahead log could not be emptied "
                       "(%s)", type(exc).__name__)
        return [f"{_INDEX_LABEL} (the store's log not emptied: {type(exc).__name__}; the next deletion tries again)"]
    if not emptied:
        logger.warning("projects: a deletion's chunks removed; a read or a write in progress keeps them in the "
                       "index's store and its log until it ends")
        return [f"{_INDEX_LABEL} (a read or a write in progress keeps the removed chunks in the store until it ends; "
                "the next deletion empties it)"]
    return []

# File type mapping from project categories to RAG chunker types
_PROJECT_TYPE_TO_RAG_TYPE: dict[str, str] = {
    "text": "text",
    "code": "python",
    "data": "csv",
    "document": "text",
    "image": None,
    "archive": None,
    "unknown": "text",
}

# Extension-specific overrides for more precise chunker selection
_EXT_TO_RAG_TYPE: dict[str, str] = {
    ".py": "python",
    ".r": "r",
    ".R": "r",
    ".rmd": "rmarkdown",
    ".Rmd": "rmarkdown",
    ".md": "markdown",
    ".markdown": "markdown",
    ".js": "javascript",
    ".ts": "typescript",
    ".sh": "shell",
    ".bash": "shell",
    ".sql": "sql",
    ".csv": "csv",
    ".tsv": "csv",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".toml": "toml",
    ".html": "html",
    ".css": "css",
    ".txt": "text",
    ".rst": "text",
    ".log": "text",
    ".xml": "text",
    ".tex": "text",
}

# Default config values
_DEFAULT_CONTEXT_CONFIG = {
    "chroma_base_path": "project_chroma",
    "summary_max_tokens": 200,
    "key_terms_max": 20,
    "context_header": "--- Project Context ---",
    "context_footer": "--- End Project Context ---",
    "max_chunks_per_query": 10,
    "min_relevance_score": 0.25,
}


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class IndexResult:
    """Result of indexing a single project file."""

    file_id: str = ""
    filename: str = ""
    success: bool = False
    chunk_count: int = 0
    summary: str = ""
    key_terms: list[str] = field(default_factory=list)
    error: str = ""
    # What the project's Mycelium store could not be given (``ProjectIndexer.index_mycelium``), named: no words.
    mycelium: list[str] = field(default_factory=list)


@dataclass
class RetrievedChunk:
    """A chunk retrieved from the project's collection."""

    content: str = ""
    score: float = 0.0
    source_file: str = ""
    section_name: str = ""
    chunk_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


# The key that marks, in a chunk's metadata, a chunk the knowledge base served beside the project's Mycelium store.
_SERVED_BY = "served_by"


@dataclass
class ProjectContext:
    """Built context ready for injection into an LLM call."""

    context_text: str = ""
    system_instructions: str = ""
    chunks_used: int = 0
    total_tokens_estimate: int = 0
    source_files: list[str] = field(default_factory=list)
    project_id: str = ""
    project_name: str = ""
    # Where the chunks came from: "mycelium" (the project's store), "rag" (the knowledge base), or "" (none asked);
    # and what is to be said of it (a store left unread, a project the knowledge base serves), no file's words.
    source: str = ""
    said: str = ""
    # Where the words of each passage kept begin in ``context_text``, in order (after its ``[name]`` label): what a
    # cut of the text from its end sends is counted from them (``sent``).
    passage_starts: list[int] = field(default_factory=list)

    def sent(self, text: str) -> tuple[int, int]:
        """What ``text``, a cut of ``context_text`` from its end, sends: the passages whose words it reaches, and its
        tokens as the builder estimates them. A text that is not such a cut is refused: its passages cannot be
        counted from where they begin."""
        if not self.context_text.startswith(text):
            raise ValueError("not a cut of the project context's text from its end")
        return sum(1 for at in self.passage_starts if at < len(text)), _estimate_tokens(text)

    def of_files(self) -> "ProjectContext":
        """This context without the project's instructions: what came from the files alone, each passage's place moved
        with it. The instructions are the user's own words: a turn gives them to the model as such, never inside the
        envelope its files' text is quoted in."""
        lead = self.system_instructions
        if not lead or not self.context_text.startswith(lead):
            return self
        text = self.context_text[len(lead):]
        if text and not text.startswith("\n\n"):
            return self
        cut = len(lead) + 2
        return replace(self, context_text=text[2:], passage_starts=[at - cut for at in self.passage_starts],
                       total_tokens_estimate=_estimate_tokens(text[2:]))


# =============================================================================
# HELPERS
# =============================================================================

def _estimate_tokens(text: str) -> int:
    """Estimate token count (approx 1 token per 4 characters)."""
    return len(text) // 4


def _l2_normalize(vec: Any) -> list[float]:
    """L2-normalize an embedding vector.

    The retrieval score is the similarity a distance stands for in its
    collection's space (``Collection.similarity``): the cosine similarity
    in a cosine collection, whatever the vectors' length, and in a squared
    L2 collection -- ChromaDB's default before its 1.0, which a migrated
    collection may keep -- only for unit-normalized vectors (squared L2 =
    2 - 2*cos). The modern Ollama /api/embed endpoint normalizes
    server-side, so this is an idempotent no-op there; on the legacy
    /api/embeddings fallback (RST-01) vectors are unnormalized. Normalizing
    at both seams (index and query) keeps the score correct in both spaces
    and both modes.
    """
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 0.0:
        return list(vec)
    return [x / norm for x in vec]


def _get_rag_file_type(filename: str, project_file_type: str) -> str | None:
    """Map a project filename to a RAG chunker file type.

    Uses extension-specific overrides first, then falls back to
    the project category mapping.

    Args:
        filename: The file name (with extension).
        project_file_type: The project-level file type category.

    Returns:
        RAG file type string for get_chunker(), or None if not indexable.
    """
    ext = Path(filename).suffix.lower()
    if ext in _EXT_TO_RAG_TYPE:
        return _EXT_TO_RAG_TYPE[ext]
    return _PROJECT_TYPE_TO_RAG_TYPE.get(project_file_type, "text")


def _extract_key_terms(text: str, max_terms: int = 20) -> list[str]:
    """Extract key terms from text using simple frequency analysis.

    Focuses on meaningful tokens: filters out short words, common stop
    words, and returns the most frequent distinctive terms.

    Args:
        text: Source text to analyze.
        max_terms: Maximum number of terms to return.

    Returns:
        List of key term strings.
    """
    # Common English/French stop words to exclude
    stop_words = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "need", "must", "to", "of",
        "in", "for", "on", "with", "at", "by", "from", "as", "into", "through",
        "during", "before", "after", "above", "below", "between", "out", "off",
        "over", "under", "again", "further", "then", "once", "here", "there",
        "when", "where", "why", "how", "all", "each", "every", "both", "few",
        "more", "most", "other", "some", "such", "no", "not", "only", "own",
        "same", "so", "than", "too", "very", "just", "because", "but", "and",
        "or", "if", "while", "about", "up", "that", "this", "these", "those",
        "it", "its", "he", "she", "they", "them", "we", "you", "i", "my",
        "your", "his", "her", "our", "their", "what", "which", "who", "whom",
        "le", "la", "les", "un", "une", "des", "de", "du", "et", "en", "est",
        "que", "qui", "dans", "pour", "sur", "avec", "pas", "plus", "par",
        "ce", "se", "son", "sa", "ses", "au", "aux", "ne", "ou", "mais",
        "import", "def", "class", "return", "self", "none", "true",
        "false", "print", "str", "int", "float", "list", "dict",
    }

    # Tokenize: extract word-like tokens
    words = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{2,}", text)
    words_lower = [w.lower() for w in words]

    # Count frequencies, excluding stop words
    freq: dict[str, int] = {}
    for w in words_lower:
        if w not in stop_words and len(w) >= 3:
            freq[w] = freq.get(w, 0) + 1

    # Sort by frequency descending, take top terms
    sorted_terms = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    return [term for term, _ in sorted_terms[:max_terms]]


def _generate_summary(text: str, max_tokens: int = 200) -> str:
    """Generate a simple extractive summary from text.

    Takes the first few sentences up to the token budget.
    A proper LLM-based summary could be added later.

    Args:
        text: Source text.
        max_tokens: Approximate max tokens for the summary.

    Returns:
        Summary string.
    """
    max_chars = max_tokens * 4
    # Take the beginning of the text, trying to break at sentence boundaries
    if len(text) <= max_chars:
        return text.strip()

    # Find a sentence break near the limit
    truncated = text[:max_chars]
    last_period = truncated.rfind(".")
    last_newline = truncated.rfind("\n")
    break_point = max(last_period, last_newline)
    if break_point > max_chars // 2:
        return truncated[:break_point + 1].strip()
    return truncated.strip() + "..."


def _load_context_config() -> dict[str, Any]:
    """Load project context configuration from projects.yaml.

    Returns:
        Dict of context-related config values.
    """
    config = dict(_DEFAULT_CONTEXT_CONFIG)
    config_path = _CONFIG_DIR / "projects.yaml"
    if not YAML_AVAILABLE or not config_path.exists():
        return config

    try:
        with open(config_path) as f:
            raw = yaml.safe_load(f) or {}
        ctx_cfg = raw.get("projects", {}).get("context", {})
        config.update(ctx_cfg)
    except Exception as e:
        logger.warning("Failed to load project context config: %s", e)

    return config


# =============================================================================
# PROJECT INDEXER
# =============================================================================

class ProjectIndexer:
    """Indexes project files into per-project collections of the knowledge base's store.

    Each project gets its own collection named 'project_{id}'.
    Uses the existing RAG chunkers and OllamaEmbeddings for processing.
    After indexing, updates the ProjectFile record in SQLite with
    indexed=True, chunk_count, summary, and key_terms.

    Graceful degradation: if the store or embeddings are unavailable,
    returns an error IndexResult without crashing.
    """

    def __init__(
        self,
        vectors_db: Path | None = None,
        store: Any | None = None,
    ):
        """Initialize the project indexer.

        Args:
            vectors_db: The knowledge base's store (its default when None).
            store: ProjectStore instance (uses global singleton if None).
        """
        self._config = _load_context_config()
        self._vectors_db = Path(vectors_db) if vectors_db is not None else _DEFAULT_VECTORS_DB
        self._vectors_arg = None if vectors_db is None else Path(vectors_db)
        self._client = (_vector_client(self._vectors_arg)
                        if VECTOR_STORE_AVAILABLE else None)
        self._store = store if store is not None else project_store
        self._embedder: Any | None = None

        # The projects whose files are all indexed again now: how far it went, and its stop.
        self._passes: dict[str, list[dict[str, Any]]] = {}
        self._passes_lock = threading.Lock()

        # Lazy-init embedder on first use
        self._embedder_checked = False

    @property
    def available(self) -> bool:
        """Whether indexation is possible (store + chunkers + embeddings)."""
        return VECTOR_STORE_AVAILABLE and CHUNKERS_AVAILABLE and EMBEDDINGS_AVAILABLE

    def _get_embedder(self) -> Any | None:
        """Get or create the OllamaEmbeddings instance (lazy init)."""
        if self._embedder is not None:
            return self._embedder
        if not EMBEDDINGS_AVAILABLE:
            return None
        if self._embedder_checked:
            return self._embedder

        self._embedder_checked = True
        try:
            rag_config = get_rag_config()
            self._embedder = OllamaEmbeddings(rag_config.embedding)
            return self._embedder
        except Exception as e:
            logger.warning("Failed to initialize embedder: %s", e)
            return None

    def _get_collection(self, project_id: str) -> Any | None:
        """Get or create the collection for a project.

        Args:
            project_id: The project identifier.

        Returns:
            The collection, or None if unavailable.
        """
        if not VECTOR_STORE_AVAILABLE:
            return None

        try:
            collection_name = f"{_COLLECTION_PREFIX}{project_id}"
            return self._client.get_or_create_collection(
                name=collection_name,
                metadata={"project_id": project_id},
            )
        except Exception as e:
            logger.error("Failed to get the collection for project %s: %s", project_id, e)
            return None

    def _read_file_content(self, file_path: str, filename: str) -> str | None:
        """Read file content with encoding fallback.

        Supports text-based files. Binary formats (PDF, Excel, DOCX)
        are read via the existing RAG indexer helpers if available.

        Args:
            file_path: Absolute path to the file.
            filename: Original filename for type detection.

        Returns:
            Text content, or None if unreadable.
        """
        fp = Path(file_path)
        if not fp.exists():
            return None

        ext = fp.suffix.lower()

        # A PDF or a Word file is read by a program apart, bounded (``mycelium.pages``), as its Mycelium store reads
        # it; the readers below serve a tree without the Mycelium.
        if ext in (".pdf", ".docx"):
            try:
                from .mycelium import pages
            except ImportError:
                pages = None
            if pages is not None:
                try:
                    return pages.text_of(fp.read_bytes(), pages.kind_of(fp.name)) or None
                except (pages.Unread, OSError) as e:
                    logger.warning("Document not read for a project file: %s", e if isinstance(e, pages.Unread)
                                   else type(e).__name__)
                    return None

        # Binary format extraction
        if ext == ".pdf":
            try:
                from pypdf import PdfReader
                reader = PdfReader(str(fp))
                parts = []
                for i, page in enumerate(reader.pages):
                    t = page.extract_text()
                    if t:
                        parts.append(f"[Page {i + 1}]\n{t}")
                return "\n\n".join(parts) if parts else None
            except Exception as e:
                logger.warning("PDF extraction failed for a project file: %s", type(e).__name__)
                return None

        if ext in (".xlsx", ".xls"):
            try:
                import openpyxl
                wb = openpyxl.load_workbook(str(fp), data_only=True)
                parts = []
                for sheet_name in wb.sheetnames:
                    sheet = wb[sheet_name]
                    rows = []
                    for row in sheet.iter_rows(values_only=True):
                        row_str = [str(c) if c is not None else "" for c in row]
                        if any(s.strip() for s in row_str):
                            rows.append(",".join(row_str))
                    if rows:
                        parts.append(f"[Sheet: {sheet_name}]\n" + "\n".join(rows))
                return "\n\n".join(parts) if parts else None
            except Exception as e:
                logger.warning("Excel extraction failed for a project file: %s", type(e).__name__)
                return None

        if ext == ".docx":
            try:
                import docx
                doc = docx.Document(str(fp))
                parts = [p.text for p in doc.paragraphs if p.text.strip()]
                return "\n\n".join(parts) if parts else None
            except Exception as e:
                logger.warning("DOCX extraction failed for a project file: %s", type(e).__name__)
                return None

        # Text-based files: try multiple encodings
        for encoding in ("utf-8", "latin-1", "cp1252"):
            try:
                with open(fp, encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
            except Exception as e:
                logger.warning("Read error for a project file: %s", type(e).__name__)
                return None

        return None

    def index_file(
        self,
        project_id: str,
        file_id: str,
        *,
        mycelium: bool = True,
    ) -> IndexResult:
        """Index a single project file into its project's collection (``_index_file``), then, unless ``mycelium`` is
        False, pass the project's files into its Mycelium store (``index_mycelium``), whatever the collection's
        outcome, once the collection's own pass has let go of the projects' write lock; what the Mycelium could not do
        is named in ``result.mycelium`` (and in the log)."""
        result = self._index_file(project_id, file_id)
        if mycelium:
            result.mycelium = self.index_mycelium(project_id)
        return result

    def _index_file(
        self,
        project_id: str,
        file_id: str,
    ) -> IndexResult:
        """Index a single project file into its project's collection.

        Reads the file, chunks it, generates embeddings, stores in
        the per-project collection, and updates the SQLite record.

        Args:
            project_id: The project ID.
            file_id: The project file ID.

        Returns:
            IndexResult with success/failure details.
        """
        result = IndexResult(file_id=file_id)

        # Check dependencies
        if not self.available:
            missing = []
            if not VECTOR_STORE_AVAILABLE:
                missing.append("vector store")
            if not CHUNKERS_AVAILABLE:
                missing.append("chunkers")
            if not EMBEDDINGS_AVAILABLE:
                missing.append("embeddings")
            result.error = f"Missing dependencies: {', '.join(missing)}"
            return result

        # Get the file record
        if self._store is None:
            result.error = "ProjectStore not available"
            return result

        pf = self._store.get_file(file_id)
        if pf is None:
            result.error = f"File {file_id} not found"
            return result

        result.filename = pf.filename

        # Determine RAG file type
        rag_type = _get_rag_file_type(pf.filename, pf.file_type)
        if rag_type is None:
            result.error = f"File type '{pf.file_type}' not indexable (binary)"
            return result

        # Read file content
        content = self._read_file_content(pf.file_path, pf.filename)
        if not content or len(content.strip()) < 10:
            result.error = "File is empty or too short to index"
            return result
        if _holds_private_key(content):
            self.remove_file_from_index(project_id, file_id)    # what was indexed of it before goes too
            result.error = "A private key is written in this file: never indexed"
            return result

        # A store that waits for its migration takes nothing: said before the embedding is paid for.
        if _waiting(self._client) is not None:
            result.error = "Project collection unavailable"
            return result

        # Get embedder
        embedder = self._get_embedder()
        if embedder is None:
            result.error = "Embedding model unavailable"
            return result

        # Chunk the content
        try:
            chunker = get_chunker(rag_type)
            chunks = chunker.chunk(content, pf.file_path, rag_type)
        except Exception as e:
            result.error = f"Chunking failed: {e}"
            return result

        if not chunks:
            result.error = "No chunks produced"
            return result

        # Generate embeddings
        try:
            chunk_texts = [c.content for c in chunks]
            embeddings = embedder.embed(chunk_texts, show_progress=False)
        except Exception as e:
            result.error = f"Embedding failed: {e}"
            return result

        # Filter valid embeddings
        valid_chunks = []
        valid_embeddings = []
        for chunk, emb in zip(chunks, embeddings):
            if emb is not None:
                valid_chunks.append(chunk)
                valid_embeddings.append(emb)

        if not valid_chunks:
            result.error = "No valid embeddings produced"
            return result

        # Normalize before storing (see _l2_normalize).
        valid_embeddings = [_l2_normalize(e) for e in valid_embeddings]

        # Extract summary and key terms
        summary = _generate_summary(content, self._config.get("summary_max_tokens", 200))
        key_terms = _extract_key_terms(content, self._config.get("key_terms_max", 20))

        # The chunks land under the store's write lock, and only while the file's row still names the file they were
        # drawn from: a deletion that came while the file was read or embedded keeps it removed.
        with holding():
            current = self._store.get_file(file_id)
            if current is None or current.project_id != project_id or current.file_path != pf.file_path:
                result.error = "The file was removed while it was indexed: nothing kept"
                return result

            # Get the project's collection
            collection = self._get_collection(project_id)
            if collection is None:
                result.error = "Project collection unavailable"
                return result

            # Remove old chunks for this file (reindex safe)
            try:
                existing = collection.get(where={"source_file": pf.file_path})
                if existing and existing["ids"]:
                    collection.delete(ids=existing["ids"])
            except Exception:
                pass

            # Store in the knowledge base's store
            try:
                # Use project-scoped chunk IDs to avoid collisions
                chunk_ids = [
                    f"{project_id}::{pf.file_path}::{c.chunk_index}"
                    for c in valid_chunks
                ]
                metadatas = [c.metadata for c in valid_chunks]
                collection.add(
                    ids=chunk_ids,
                    embeddings=valid_embeddings,
                    documents=[c.content for c in valid_chunks],
                    metadatas=metadatas,
                )
            except Exception as e:
                result.error = f"Insertion into the knowledge base's store failed: {e}"
                return result

            result.success = True
            result.chunk_count = len(valid_chunks)
            result.summary = summary
            result.key_terms = key_terms

            # Update the SQLite record
            try:
                self._update_file_record(
                    file_id=file_id,
                    indexed=True,
                    chunk_count=len(valid_chunks),
                    summary=summary,
                    key_terms=key_terms,
                )
            except Exception as e:
                logger.warning("Failed to update file record after indexing: %s", e)

        logger.info(
            "Indexed file %s for project %s: %d chunks, %d key terms",
            file_id, project_id, len(valid_chunks), len(key_terms),
        )
        return result

    def index_mycelium(self, project_id: str, vectors: bool = True) -> list[str]:
        """The files the project's rows name, passed into its Mycelium store (``mycelium.projects.index``): the rows
        read and the pass run under the project's own lock (``projects.holding_project``), so a deletion of its files
        meanwhile is never undone (that project's deletions wait for the pass) while another project's writes and
        deletions go on, the sweep a deletion runs leaving this project to its pass (265); then the store's vector pass
        unless ``vectors`` is False, the store opened under that lock and embedded outside it. What was not done,
        named -- never raised."""
        if self._store is None:
            return []

        def own() -> Any:
            return holding_project(project_id)

        def passed(stores: Any) -> list[str]:
            with own():
                paths = [pf.file_path for pf in self._store.list_files(project_id)]
                left = stores.index(project_id, paths, vectors=False)
            if vectors and paths:
                waiting = stores.vectors(project_id, own)
                if stores.waits(waiting):
                    stores.resume_later(project_id, own)
                left += waiting
            return left

        return _in_mycelium(project_id, passed)

    def remove_file_from_index(self, project_id: str, file_id: str) -> bool:
        """Remove a file's chunks from the project's collection.

        Args:
            project_id: The project ID.
            file_id: The project file ID.

        Returns:
            True if removal succeeded.
        """
        if not VECTOR_STORE_AVAILABLE:
            return False

        if self._store is None:
            return False

        with holding():
            pf = self._store.get_file(file_id)
            if pf is None:
                return False

            collection = self._get_collection(project_id)
            if collection is None:
                return False

            try:
                existing = collection.get(where={"source_file": pf.file_path})
                if existing and existing["ids"]:
                    collection.delete(ids=existing["ids"])
                    logger.info(
                        "Removed %d chunks for file %s from project %s",
                        len(existing["ids"]), file_id, project_id,
                    )
            except Exception as e:
                logger.warning("Failed to remove chunks from index: %s", e)
                return False

            # Reset the indexed fields
            try:
                self._update_file_record(
                    file_id=file_id,
                    indexed=False,
                    chunk_count=0,
                    summary="",
                    key_terms=[],
                )
            except Exception:
                pass

        return True

    def passing(self) -> list[dict[str, Any]]:
        """The projects whose files are indexed again now: ``{project, done, total, stopping}`` each, once however many
        passes are over it."""
        with self._passes_lock:
            return [{"project": project_id, "done": sum(one["done"] for one in held), "total": sum(one["total"] for one in held),
                     "stopping": all(one["stop"].is_set() for one in held)} for project_id, held in self._passes.items()]

    def stop_pass(self, project_id: str) -> bool:
        """Ask every pass over a project's files to end after the file it is at; whether there was one."""
        with self._passes_lock:
            held = self._passes.get(project_id, ())
            for one in held:
                one["stop"].set()
            return bool(held)

    def reindex_project(self, project_id: str, left_out: list[str] | None = None) -> list[IndexResult]:
        """Reindex all files in a project; one it was stopped before keeps the index it had, and says so.

        Args:
            project_id: The project ID.
            left_out: when given, extended with what the project's Mycelium store could not be given, even for a
                project with no file (no result to carry it).

        Returns:
            List of IndexResult for each file.
        """
        results = []

        if self._store is None:
            return results

        files = self._store.list_files(project_id)
        at = {"done": 0, "total": len(files), "stop": threading.Event()}
        with self._passes_lock:
            self._passes.setdefault(project_id, []).append(at)
        try:
            for pf in files:
                if at["stop"].is_set():
                    results.append(IndexResult(file_id=pf.id, filename=pf.filename, error="Stopped before this file"))
                    continue
                results.append(self.index_file(project_id, pf.id, mycelium=False))
                at["done"] += 1
            # One pass of the Mycelium for them all, what it could not do named on the last result.
            left = (["the indexing was stopped before it"] if at["stop"].is_set() else self.index_mycelium(project_id))
        finally:
            with self._passes_lock:
                left_at = [one for one in self._passes[project_id] if one is not at]
                if left_at:
                    self._passes[project_id] = left_at
                else:
                    del self._passes[project_id]
        if results:
            results[-1].mycelium = left
        if left_out is not None:
            left_out.extend(left)

        return results

    def delete_project_index(self, project_id: str) -> bool:
        """Delete the entire collection of a project (``forget_project_index``).

        Args:
            project_id: The project ID.

        Returns:
            True when nothing of it stays.
        """
        if not VECTOR_STORE_AVAILABLE:
            return False

        with holding_project(project_id), holding():   # the project's own lock first, as a deletion takes them
            left = self.forget_project_index(project_id, self._vectors_arg)
        if not left:
            logger.info("Deleted the collection of project %s", project_id)
        return not left

    @staticmethod
    def forget_project_index(project_id: str, vectors_db: Path | None = None) -> list[str]:
        """A project's deletion's erasure of its index: the collection of its files' chunks, their metadata and
        vectors, and its store in the Mycelium (``mycelium.projects.forget``); what could not be removed, named (nothing
        when all went). A store that is not there holds none, and is not created; a project never indexed has no
        collection to remove."""
        mine = _in_mycelium(project_id, lambda stores: stores.forget(project_id))
        if not VECTOR_STORE_AVAILABLE:
            return mine
        client = _vector_client(vectors_db)
        waiting = _waiting(client)
        if waiting is not None:
            return mine + [waiting]
        if not client.path.exists():
            return mine
        try:
            client.delete_collection(f"{_COLLECTION_PREFIX}{project_id}")
        except vector_db.CollectionNotFound:
            pass
        except Exception as exc:  # noqa: BLE001 - named, and the next deletion's sweep tries again
            logger.warning("project %s: its index could not be removed: %s", project_id, type(exc).__name__)
            return mine + [f"{_INDEX_LABEL} (project {project_id}'s, not removed: {type(exc).__name__})"]
        return mine

    @staticmethod
    def forget_file_chunks(project_id: str, paths: Any, vectors_db: Path | None = None) -> list[str]:
        """A file's removal's erasure of its chunks from its project's collection, each drawn from one of ``paths``;
        what could not be removed, named; the files leave the project's Mycelium store too (``mycelium.projects.drop``).
        A store, or a collection, that is not there holds none."""
        paths = set(paths)
        mine = _in_mycelium(project_id, lambda stores: stores.drop(project_id, paths))
        if not VECTOR_STORE_AVAILABLE:
            return mine
        paths = set(paths)
        client = _vector_client(vectors_db)
        waiting = _waiting(client)
        if waiting is not None:
            return mine + [waiting]
        if not client.path.exists():
            return mine
        try:
            collection = client.get_collection(f"{_COLLECTION_PREFIX}{project_id}")
            held = collection.get(include=["metadatas"])
            doomed = [item for item, metadata in zip(held["ids"], held["metadatas"])
                      if _source(item, metadata, project_id) in paths]
            if doomed:
                collection.delete(ids=doomed)
        except vector_db.CollectionNotFound:
            pass
        except Exception as exc:  # noqa: BLE001 - named, and the next deletion's sweep tries again
            logger.warning("project %s: a removed file's chunks could not be removed: %s", project_id,
                           type(exc).__name__)
            return mine + [f"{_INDEX_LABEL} (a removed file's chunks in project {project_id}, not removed: "
                    f"{type(exc).__name__})"]
        return mine

    @staticmethod
    def sweep_index(live: dict[str, set[str]], vectors_db: Path | None = None) -> list[str]:
        """What earlier deletions left in the projects' index, removed: each collection whose project ``live`` does not
        hold, and in each project's collection the chunks drawn from no file ``live`` gives it (``project -> paths``);
        what could not be removed, named; the projects' Mycelium stores are swept the same way
        (``mycelium.projects.sweep``). A store that is not there holds none, and is not created."""
        # Each project's store swept under its own lock, taken without waiting; one whose pass runs now is left to it.
        mine = _in_mycelium("(every project)", lambda stores: stores.sweep(live, claimed))
        if not VECTOR_STORE_AVAILABLE:
            return mine
        client = _vector_client(vectors_db)
        waiting = _waiting(client)
        if waiting is not None:
            return mine + [waiting]
        if not client.path.exists():
            return mine
        try:
            for collection in client.list_collections():
                if not collection.name.startswith(_COLLECTION_PREFIX):
                    continue
                project_id = collection.name[len(_COLLECTION_PREFIX):]
                if project_id not in live:
                    client.delete_collection(collection.name)
                    continue
                held = collection.get(include=["metadatas"])
                doomed = [item for item, metadata in zip(held["ids"], held["metadatas"])
                          if _source(item, metadata, project_id) not in live[project_id]]
                if doomed:
                    collection.delete(ids=doomed)
        except Exception as exc:  # noqa: BLE001 - named, and the next deletion's sweep tries again
            logger.warning("projects: what earlier deletions left in the index could not be removed: %s",
                           type(exc).__name__)
            return mine + [f"{_INDEX_LABEL} (what earlier deletions left, not removed: {type(exc).__name__})"]
        return mine

    def _update_file_record(
        self,
        file_id: str,
        indexed: bool,
        chunk_count: int,
        summary: str,
        key_terms: list[str],
    ) -> None:
        """Update the project_files SQLite record with indexation results.

        Args:
            file_id: The file ID to update.
            indexed: Whether the file is now indexed.
            chunk_count: Number of chunks produced.
            summary: File summary text.
            key_terms: List of extracted key terms.
        """
        if self._store is None:
            return

        import json
        conn = self._store._get_conn()
        try:
            conn.execute(
                """
                UPDATE project_files
                SET indexed = ?, chunk_count = ?, summary = ?,
                    key_terms = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    int(indexed),
                    chunk_count,
                    summary,
                    json.dumps(key_terms),
                    _iso_now(),
                    file_id,
                ),
            )
            conn.commit()
        finally:
            conn.close()


# =============================================================================
# PROJECT CONTEXT BUILDER
# =============================================================================

class ProjectContextBuilder:
    """Builds context from a project's indexed files for LLM injection.

    Retrieves relevant chunks from the knowledge base's store based on a query,
    assembles them within a token budget, and prepends the project's
    system_instructions.

    Token budget is a hard limit: the builder never exceeds
    context_budget_tokens from the project settings.
    """

    def __init__(
        self,
        vectors_db: Path | None = None,
        store: Any | None = None,
    ):
        """Initialize the context builder.

        Args:
            vectors_db: The knowledge base's store (its default when None).
            store: ProjectStore instance (uses global singleton if None).
        """
        self._config = _load_context_config()
        self._vectors_db = Path(vectors_db) if vectors_db is not None else _DEFAULT_VECTORS_DB
        self._client = (_vector_client(None if vectors_db is None else Path(vectors_db))
                        if VECTOR_STORE_AVAILABLE else None)
        self._store = store if store is not None else project_store
        self._embedder: Any | None = None
        self._embedder_checked = False

    @property
    def available(self) -> bool:
        """Whether RAG retrieval is possible."""
        return VECTOR_STORE_AVAILABLE and EMBEDDINGS_AVAILABLE

    def _get_embedder(self) -> Any | None:
        """Get or create the OllamaEmbeddings instance."""
        if self._embedder is not None:
            return self._embedder
        if not EMBEDDINGS_AVAILABLE:
            return None
        if self._embedder_checked:
            return self._embedder

        self._embedder_checked = True
        try:
            rag_config = get_rag_config()
            self._embedder = OllamaEmbeddings(rag_config.embedding)
            return self._embedder
        except Exception as e:
            logger.warning("Failed to initialize embedder: %s", e)
            return None

    def _get_collection(self, project_id: str) -> Any | None:
        """Get the collection of a project (read-only)."""
        if not VECTOR_STORE_AVAILABLE:
            return None

        try:
            collection_name = f"{_COLLECTION_PREFIX}{project_id}"
            return self._client.get_collection(collection_name)
        except Exception:
            return None

    def retrieve_chunks(
        self,
        project_id: str,
        query: str,
        max_chunks: int | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve relevant chunks from a project's index.

        Args:
            project_id: The project ID.
            query: User query for semantic search.
            max_chunks: Max number of chunks to return.
            min_score: Minimum relevance score (0-1).

        Returns:
            List of RetrievedChunk sorted by relevance (best first).
        """
        if not self.available or not query.strip():
            return []

        max_chunks = max_chunks or self._config.get("max_chunks_per_query", 10)
        min_score = min_score if min_score is not None else self._config.get("min_relevance_score", 0.25)

        collection = self._get_collection(project_id)
        if collection is None:
            return []

        # Check collection has documents
        try:
            count = collection.count()
            if count == 0:
                return []
        except Exception:
            return []

        # Get query embedding
        embedder = self._get_embedder()
        if embedder is None:
            return []

        try:
            query_embedding = embedder.embed_single(query)
            if query_embedding is None:
                return []
            # Normalize the query like the stored vectors.
            query_embedding = _l2_normalize(query_embedding)
        except Exception as e:
            logger.warning("Query embedding failed: %s", e)
            return []

        # Query the knowledge base's store
        try:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=min(max_chunks * 2, 20),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.warning("Project collection query failed: %s", e)
            return []

        if not results or not results.get("documents"):
            return []

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        chunks = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            # The similarity the distance stands for in the collection's space
            score = max(0, collection.similarity(dist))
            if score < min_score:
                continue

            chunks.append(RetrievedChunk(
                content=doc,
                score=score,
                source_file=meta.get("source_file", ""),
                section_name=meta.get("section_name", ""),
                chunk_index=meta.get("chunk_index", 0),
                metadata=meta,
            ))

        # Sort by score descending, limit
        chunks.sort(key=lambda c: c.score, reverse=True)
        return chunks[:max_chunks]

    def build_context(
        self,
        project_id: str,
        query: str,
        budget_tokens: int | None = None,
    ) -> ProjectContext:
        """Build a context block for injection into the LLM prompt.

        Retrieves relevant chunks, assembles them within the token
        budget, and prepends the project's system_instructions. The
        chunks come from the project's Mycelium store when it holds every
        file of the project (``mycelium.turn``); from both when it holds some
        of them -- the store's passages, one of the knowledge base's chunks of
        the files the store does not hold, and of those alone, after every two
        (262); from the
        knowledge base when the project has no store or the store holds none
        of its files; and none when the store cannot be read (said in
        ``ctx.said``; never the knowledge base in its place).

        Args:
            project_id: The project ID.
            query: User query for semantic retrieval.
            budget_tokens: Max tokens for the entire context block.
                Uses project setting if None.

        Returns:
            ProjectContext ready for injection.
        """
        ctx = ProjectContext(project_id=project_id)

        if self._store is None:
            return ctx

        # Get project details
        project = self._store.get_project(project_id)
        if project is None:
            return ctx

        ctx.project_name = project.name
        ctx.system_instructions = project.system_instructions or ""

        # Determine token budget
        if budget_tokens is None:
            budget_tokens = project.settings.get("context_budget_tokens", 4096)

        # Reserve tokens for system_instructions
        instructions_tokens = _estimate_tokens(ctx.system_instructions)
        header = self._config.get("context_header", "--- Project Context ---")
        footer = self._config.get("context_footer", "--- End Project Context ---")
        overhead_tokens = _estimate_tokens(header + footer) + 20
        available_for_chunks = budget_tokens - instructions_tokens - overhead_tokens

        if available_for_chunks <= 0:
            # Only system_instructions fit
            ctx.context_text = ctx.system_instructions
            ctx.total_tokens_estimate = instructions_tokens
            return ctx

        # Retrieve relevant chunks: the project's Mycelium store first, the knowledge base when it does not serve.
        chunks = self._project_chunks(ctx, project_id, query, settings=project.settings)

        # Assemble chunks within budget: each part its label and its words
        selected_parts: list[tuple[str, str]] = []
        total_chunk_tokens = 0
        source_files = set()
        kept_chunks = []

        for chunk in chunks:
            chunk_tokens = _estimate_tokens(chunk.content)
            if total_chunk_tokens + chunk_tokens > available_for_chunks:
                # Try to fit a truncated version
                remaining = available_for_chunks - total_chunk_tokens
                if remaining > 50:
                    truncated = chunk.content[:remaining * 4]
                    cut_label = Path(chunk.source_file).name
                    if chunk.section_name:
                        cut_label += f" ({chunk.section_name}, cut)"
                    selected_parts.append((f"[{cut_label}] ", f"{truncated}..."))
                    source_files.add(Path(chunk.source_file).name)
                    kept_chunks.append(chunk)
                break

            source_label = Path(chunk.source_file).name
            if chunk.section_name:
                source_label += f" ({chunk.section_name})"
            selected_parts.append((f"[{source_label}]\n", chunk.content))
            total_chunk_tokens += chunk_tokens
            source_files.add(Path(chunk.source_file).name)
            kept_chunks.append(chunk)

        ctx.chunks_used = len(selected_parts)
        ctx.source_files = sorted(source_files)
        if ctx.source == "mycelium+rag":
            # Both sources were asked; the source said is where the passages kept came from: the knowledge base may
            # give none of the files the store does not hold, the budget may cut them, the store may find nothing.
            from_rag = sum(1 for c in kept_chunks if (c.metadata or {}).get(_SERVED_BY) == "rag")
            ctx.source = ("mycelium+rag" if 0 < from_rag < len(kept_chunks)
                          else "rag" if from_rag else "mycelium")

        # Build final context text, noting where each passage's words begin in it
        parts = []
        if ctx.system_instructions:
            parts.append(ctx.system_instructions)
        if selected_parts:
            parts.append(header)
            at = sum(len(part) + 2 for part in parts)  # where the next part begins, the parts joined by a blank line
            for label, words in selected_parts:
                ctx.passage_starts.append(at + len(label))
                parts.append(label + words)
                at += len(label) + len(words) + 2
            parts.append(footer)

        ctx.context_text = "\n\n".join(parts)
        ctx.total_tokens_estimate = _estimate_tokens(ctx.context_text)

        return ctx

    def _project_chunks(self, ctx: ProjectContext, project_id: str, query: str,
                        settings: dict | None = None) -> list[RetrievedChunk]:
        """The turn's chunks, ``ctx.source`` and ``ctx.said`` set (see ``build_context``)."""
        paths = [pf.file_path for pf in self._store.list_files(project_id)] if self._store is not None else []
        turn = _turn_passages(project_id, paths, query, settings=settings)
        if turn is not None and turn.state in ("ok", "both"):
            ctx.said = turn.said
            chunks = [RetrievedChunk(content=p["text"], source_file=p["name"],
                                     section_name=(f"{p['page']}, " if p.get("page") else "")
                                     + f"lines {p['first']}-{p['last']}"
                                     + ("" if p["state"] == "fresh" else f", {p['state']}"))
                      for p in turn.passages]
            if turn.state == "ok":
                ctx.source = "mycelium"
                return chunks
            # Both (262): the store's passages, and the knowledge base's chunks of the files the store does not hold,
            # and of those alone -- never a second copy of a file the store serves. One of these after every two of
            # the store's: the budget cuts from the end, and a PDF's passage put last never reached the turn.
            ctx.source = "mycelium+rag"
            wanted = set(turn.uncovered)
            kept = max(1, int(self._config.get("max_chunks_per_query", 10)) // 2)
            served = [c for c in self.retrieve_chunks(project_id, query, max_chunks=20) if c.source_file in wanted]
            # Marked, so that the source said is where the passages kept came from (see ``build_context``).
            for chunk in served[:kept]:
                chunk.metadata = {**(chunk.metadata or {}), _SERVED_BY: "rag"}
            return _one_in_three(chunks, served[:kept])
        if turn is not None and turn.state == "unreadable":
            ctx.source, ctx.said = "", turn.said
            return []
        ctx.source = "rag"
        ctx.said = turn.said if turn is not None else ""
        return self.retrieve_chunks(project_id, query)

    def build_system_instructions_only(self, project_id: str) -> ProjectContext:
        """Build a context with only system_instructions (no RAG).

        Used as fallback when the store is unavailable or when trigger
        detection determines the query is not project-relevant.

        Args:
            project_id: The project ID.

        Returns:
            ProjectContext with system_instructions only.
        """
        ctx = ProjectContext(project_id=project_id)

        if self._store is None:
            return ctx

        project = self._store.get_project(project_id)
        if project is None:
            return ctx

        ctx.project_name = project.name
        ctx.system_instructions = project.system_instructions or ""
        ctx.context_text = ctx.system_instructions
        ctx.total_tokens_estimate = _estimate_tokens(ctx.context_text)
        return ctx


# =============================================================================
# HELPER (timestamp)
# =============================================================================

def _iso_now() -> str:
    """Return current UTC time in ISO 8601 format."""
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# =============================================================================
# MODULE-LEVEL SINGLETONS
# =============================================================================

project_indexer = ProjectIndexer()
project_context_builder = ProjectContextBuilder()
