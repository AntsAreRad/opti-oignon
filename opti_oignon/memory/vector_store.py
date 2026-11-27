"""Vector layer for Opti-Oignon personal memory.

A collection named ``oo_memories`` in cosine space (``hnsw:space = cosine``),
in the namespace ``memory`` of the knowledge base's store
(``opti_oignon.vector_db``), which keeps the facts' texts and vectors
encrypted like every store; kept distinct from the RAG collections so personal
memory and document retrieval never bleed into each other. Embeddings are
precomputed by the embedding client shared with the RAG pipeline
(``opti_oignon.rag.embeddings.OllamaEmbeddings``), so memory adds no new
embedding dependency, and the store computes none of its own.

The layer mirrors the canonical CRUD (add / update / delete / get / count) and
exposes ``find_similar`` for the dedup cosine check and for hybrid retrieval.
Per-user isolation is carried in the metadata ``user_id`` and enforced on every
read. The client/collection and the embedder are injectable so the module loads
and tests in isolation without the store or ollama.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Module sentinels (project convention).
checkpoint_before_apply = True
FEATURE_AVAILABLE = True

# Guarded import of the knowledge base's store (same posture as rag_store.py).
try:
    from .. import vector_db

    _HAS_VECTOR_STORE = True
except Exception:
    vector_db = None  # type: ignore[assignment]
    _HAS_VECTOR_STORE = False

# Guarded shared embedding client (no new embedding dependency).
try:
    from ..rag.embeddings import OllamaEmbeddings

    _HAS_EMBEDDER = True
except Exception:
    OllamaEmbeddings = None  # type: ignore[assignment,misc]
    _HAS_EMBEDDER = False

COLLECTION_NAME = "oo_memories"
# The namespace of the knowledge base's store the memory's collection lives in.
VECTOR_NAMESPACE = "memory"
COLLECTION_METADATA = {
    "hnsw:space": "cosine",
    "description": "Opti-Oignon personal memory (oo_memories), distinct from RAG",
}
DEFAULT_LOCAL_USER = "local"


@dataclass
class SimilarMemory:
    """A neighbour returned by find_similar.

    similarity is cosine similarity in [-1, 1], derived from the store's cosine
    distance as ``1 - distance``.
    """

    id: str
    similarity: float
    document: str | None = None
    metadata: dict[str, Any] | None = None


def _default_vectors_db() -> tuple[Path, Path]:
    """(the knowledge base's store, the folder ChromaDB kept the memory's
    collection in before it): the documents' index's, which it shared."""
    from ..rag.config import get_config

    config = get_config()
    return Path(config.vectors_db), Path(config.chroma_dir)


def _on_this_machine(model: Any) -> bool:
    """Whether the engine that serves ``model`` keeps its requests on this machine: in the process, or to a loopback
    or unspecified address -- the Mycelium's rule (``mycelium.vectors.on_this_machine``). One that forwards them, or
    cannot say, is elsewhere."""
    try:
        from .. import inference_backend
        from ..rag.embeddings import _backend_for

        backend = _backend_for(str(model))
        if backend is None or getattr(backend, "forwards_requests", True) is not False:
            return False
        endpoint = backend.endpoint()
        return isinstance(endpoint, str) and bool(endpoint) and (
            endpoint == inference_backend.ENDPOINT_IN_PROCESS or bool(inference_backend.is_on_this_machine(endpoint)))
    except Exception:  # noqa: BLE001 - what cannot be told is elsewhere
        return False


class _HereOnly:
    """The facts' encoder, asked only while the engine that serves it is on this machine (279b): the turn's question
    and the facts written never leave it. Elsewhere, or not known, no vector -- said once, and the facts are recalled
    without their vector signal (``retrieval``)."""

    REFUSED = "the engine that serves the facts' encoder is not on this machine: no vector, canonical recall only"

    def __init__(self, embedder: Any) -> None:
        self.embedder = embedder
        self.refused = ""

    def embed_single(self, text: str) -> list[float] | None:
        config = getattr(self.embedder, "config", None)
        if not _on_this_machine(getattr(config, "model", "")):
            if not self.refused:
                logger.warning("memory facts not encoded: %s", self.REFUSED)
            self.refused = self.REFUSED
            return None
        self.refused = ""
        return self.embedder.embed_single(text)


def _default_embedder() -> Any | None:
    if not _HAS_EMBEDDER:
        return None
    try:
        return _HereOnly(OllamaEmbeddings())
    except Exception:  # pragma: no cover - depends on runtime config
        return None


def _clean_metadata(md: dict[str, Any]) -> dict[str, Any]:
    """The store's metadata is str/int/float/bool and non-null."""
    cleaned: dict[str, Any] = {}
    for key, val in md.items():
        if val is None:
            continue
        if isinstance(val, (str, int, float, bool)):
            cleaned[key] = val
        else:
            cleaned[key] = str(val)
    return cleaned


class MemoryVectorStore:
    """The oo_memories layer of the knowledge base's store, mirroring the canonical store."""

    COLLECTION_NAME = COLLECTION_NAME

    def __init__(
        self,
        *,
        vectors_db: Path | str | None = None,
        embedder: Any | None = None,
        collection: Any | None = None,
        client: Any | None = None,
    ) -> None:
        self._embedder = embedder if embedder is not None else _default_embedder()
        self._warned_no_embedder = False
        self._unavailable = "the knowledge base's store could not be opened"
        if collection is not None:
            self._collection = collection
        else:
            self._collection = self._build_collection(vectors_db, client)

    def _build_collection(self, vectors_db: Path | str | None, client: Any | None) -> Any:
        if not _HAS_VECTOR_STORE:
            logger.warning(
                "the knowledge base's store does not import; memory vector store "
                "unavailable (canonical keyword/recency recall only)"
            )
            return None
        try:
            if client is None:
                if vectors_db is not None:
                    client = vector_db.Client(Path(vectors_db), VECTOR_NAMESPACE)
                else:
                    path, legacy = _default_vectors_db()
                    client = vector_db.Client(path, VECTOR_NAMESPACE, legacy=legacy)
            return client.get_or_create_collection(
                name=COLLECTION_NAME, metadata=dict(COLLECTION_METADATA)
            )
        except Exception as exc:  # noqa: BLE001 - a broken backend degrades, never crashes
            if vector_db is not None and isinstance(exc, vector_db.MigrationPending):
                self._unavailable = f"the knowledge base's store could not be opened: {exc}"
            logger.warning(
                "memory collection unavailable (%s); memory vector store "
                "degraded to canonical recall only", exc
            )
            return None

    @property
    def collection(self) -> Any:
        return self._collection

    # Embedding (shared client)

    def embed(self, text: str) -> list[float] | None:
        if self._embedder is None:
            if not self._warned_no_embedder:
                logger.warning(
                    "memory embedder unavailable; semantic recall degraded "
                    "(keyword/canonical retrieval only)"
                )
                self._warned_no_embedder = True
            return None
        try:
            return self._embedder.embed_single(text)
        except Exception as exc:  # pragma: no cover - runtime embedding failures
            logger.warning("memory embedding failed: %s", exc)
            return None

    def health(self) -> dict[str, Any]:
        """Report the embedder state for the archive (semantic) tier.

        Returns a dict with ``status`` ("ok" | "degraded" | "unavailable"),
        ``available`` (bool), and ``dim`` / ``detail``. Never raises. "ok" means
        embeddings flow; "degraded" means an embedder is configured but not
        returning vectors (e.g. Ollama down or the embed model missing);
        "unavailable" means no embedder is configured, or the vector backend
        (the knowledge base's store) cannot be opened. In every non-ok case the
        canonical (keyword/recency) tier still works -- recall is degraded, not
        down.
        """
        if self._collection is None:
            return {
                "status": "unavailable",
                "available": False,
                "detail": f"vector store unavailable ({self._unavailable}); canonical recall only",
            }
        if self._embedder is None:
            return {
                "status": "unavailable",
                "available": False,
                "detail": "no embedder configured; semantic recall disabled",
            }
        probe = self.embed("ok")
        if isinstance(probe, list) and probe:
            return {"status": "ok", "available": True, "dim": len(probe)}
        return {
            "status": "degraded",
            "available": False,
            "detail": getattr(self._embedder, "refused", "") or "embedder configured but not returning vectors",
        }

    def _resolve_embedding(
        self, text: str, embedding: list[float] | None
    ) -> list[float]:
        if embedding is not None:
            return list(embedding)
        computed = self.embed(text)
        if computed is None:
            raise RuntimeError(
                "no embedding available: pass one explicitly or configure an embedder"
            )
        return computed

    @staticmethod
    def _where(user_id: str | None) -> dict[str, Any] | None:
        if user_id is None:
            return None
        return {"user_id": str(user_id)}

    # Create / update (mirror the canonical CRUD)

    def add(
        self,
        fact_id: str,
        text: str,
        *,
        embedding: list[float] | None = None,
        user_id: str = DEFAULT_LOCAL_USER,
        category: str = "",
        source: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        # Degraded (no vector store): the fact lives in the canonical store; the
        # vector mirror is a no-op. Short-circuit before computing an embedding.
        if self._collection is None:
            return fact_id
        emb = self._resolve_embedding(text, embedding)
        md = {"user_id": str(user_id), "category": str(category), "source": str(source)}
        if metadata:
            md.update(metadata)
        self._collection.add(
            ids=[fact_id],
            embeddings=[emb],
            documents=[text],
            metadatas=[_clean_metadata(md)],
        )
        return fact_id

    def update(
        self,
        fact_id: str,
        *,
        text: str | None = None,
        embedding: list[float] | None = None,
        user_id: str | None = None,
        category: str | None = None,
        source: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        if self._collection is None:
            return False
        existing = self.get(fact_id)
        if existing is None:
            return False
        new_text = text if text is not None else existing.get("document") or ""
        md = dict(existing.get("metadata") or {})
        if user_id is not None:
            md["user_id"] = str(user_id)
        if category is not None:
            md["category"] = str(category)
        if source is not None:
            md["source"] = str(source)
        if metadata:
            md.update(metadata)

        if embedding is not None:
            emb = list(embedding)
        elif text is not None:
            recomputed = self.embed(new_text)
            emb = recomputed if recomputed is not None else existing.get("embedding")
        else:
            emb = existing.get("embedding")
        if emb is None:
            # The store computes no vector of its own: an update with none is refused.
            raise RuntimeError(
                "no embedding available for the update: pass one explicitly or configure an embedder"
            )

        self._collection.upsert(
            ids=[fact_id],
            embeddings=[emb],
            documents=[new_text],
            metadatas=[_clean_metadata(md)],
        )
        return True

    # Delete (scoped)

    def delete(self, fact_id: str, *, user_id: str | None = None) -> bool:
        if self._collection is None:
            return False
        record = self.get(fact_id)
        if record is None:
            return False
        if user_id is not None:
            owner = (record.get("metadata") or {}).get("user_id")
            if owner != str(user_id):
                return False
        self._collection.delete(ids=[fact_id])
        return True

    def clear(self, *, user_id: str | None = None) -> int:
        if self._collection is None:
            return 0
        where = self._where(user_id)
        targets = self._collection.get(where=where, include=[]).get("ids", [])
        if targets:
            self._collection.delete(ids=list(targets))
        return len(targets)

    # Read

    def get(self, fact_id: str) -> dict[str, Any] | None:
        if self._collection is None:
            return None
        res = self._collection.get(
            ids=[fact_id], include=["documents", "metadatas", "embeddings"]
        )
        ids = res.get("ids") or []
        if not ids:
            return None
        documents = res.get("documents") or [None]
        metadatas = res.get("metadatas") or [None]
        embeddings = res.get("embeddings") or [None]
        return {
            "id": ids[0],
            "document": documents[0] if documents else None,
            "metadata": metadatas[0] if metadatas else None,
            "embedding": embeddings[0] if embeddings else None,
        }

    def count(self, *, user_id: str | None = None) -> int:
        if self._collection is None:
            return 0
        if user_id is None:
            return int(self._collection.count())
        res = self._collection.get(where=self._where(user_id), include=[])
        return len(res.get("ids") or [])

    # Similarity

    def find_similar(
        self,
        embedding: list[float],
        *,
        user_id: str | None = None,
        top_k: int = 5,
        threshold: float | None = None,
    ) -> list[SimilarMemory]:
        """Return up to top_k neighbours, optionally filtered by a similarity floor."""
        if self._collection is None:
            return []
        res = self._collection.query(
            query_embeddings=[list(embedding)],
            n_results=top_k,
            where=self._where(user_id),
            include=["distances", "documents", "metadatas"],
        )
        ids = (res.get("ids") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]
        documents = (res.get("documents") or [[]])[0] if res.get("documents") else []
        metadatas = (res.get("metadatas") or [[]])[0] if res.get("metadatas") else []

        out: list[SimilarMemory] = []
        for i, fid in enumerate(ids):
            similarity = 1.0 - float(distances[i])
            if threshold is not None and similarity < threshold:
                continue
            out.append(
                SimilarMemory(
                    id=fid,
                    similarity=similarity,
                    document=documents[i] if i < len(documents) else None,
                    metadata=metadatas[i] if i < len(metadatas) else None,
                )
            )
        return out


# Module-level singleton with a reset for test isolation.
_vector_store: MemoryVectorStore | None = None


def get_vector_store() -> MemoryVectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = MemoryVectorStore()
    return _vector_store


def reset_vector_store() -> None:
    global _vector_store
    _vector_store = None
