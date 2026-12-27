# RAG (Retrieval-Augmented Generation)

## Overview

Opti-Oignon's RAG system reads your documents in two places. A **project**
holds files its chats answer from. The **knowledge base** holds collections you search
yourself, in the Workshop or from the command line; a chat does not read
them. In both, documents are chunked,
embedded locally (via Ollama), and stored, texts and vectors alike, in the
knowledge base's vector store (`opti_oignon/data/rag/vectors.db`), encrypted
at rest like every database of the platform. A ChromaDB store left by an
earlier version is moved into it by
`python3 -m opti_oignon.db_encryption migrate`, with the platform stopped.
The command embeds every text again with the model each part of the
knowledge base is queried with -- `mxbai-embed-large` for the RAG store,
and the one `rag.yaml` names for the documents, the memory and the
projects, the same by default --, so Ollama must be running and serve
them (`ollama pull mxbai-embed-large` for the default configuration);
it refuses, writing nothing, when one is not there.

All processing stays local -- no data leaves your machine. The one
exception is ingesting a web page by URL, which fetches that page.


## Asking a chat about your files

1. Open **Projects**, create one and open its **Files** tab
2. Add the files, and wait until each one is said searchable
3. Click **New chat** in the project, and ask

The answer names the project's passages it was given.


## Creating a collection

1. Open **Workshop > Knowledge > Knowledge base**
2. Under **Create Collection**, name the collection
3. Click **Create**

In multi-user mode, collections are scoped to individual users with RBAC
enforcement.


## Ingesting documents

### From the UI

1. Under **Batch Upload**, choose the collection
2. Add files (PDF, text, markdown, code files) and click **Upload**
3. Each file is said added, or left out with the reason

Files are added in the background, which loads a model only into memory
known to be free: while a graphics card is present but cannot be read, no
file is added, and the page says so.

### From the CLI

```bash
oo rag ingest paper.pdf --collection ecology
oo rag ingest data/ --collection ecology   # directory of files
```

### From the API

```
POST /api/rag/ingest
Content-Type: multipart/form-data

file: <uploaded file>
collection: ecology
```

### From a web page

```
POST /api/rag/ingest/url
{"url": "https://example.org/article", "collection": "ecology"}
```

The page is fetched, its readable text extracted (navigation, scripts and
boilerplate stripped), chunked and ingested like a file. This is the one
ingestion that reaches the network, so it goes through the web search's
gate: refused outside Daily mode and while the search kill switch is
engaged, and when `web_ingestion.enabled` in `rag.yaml` is not true. It is
fetched only from a public address -- never this machine or its local
network -- with its redirects, size and time bounded. It connects
directly: the web search's proxy, Tor included, is not used for it. See
[Bulbe mode](../security/bulbe-mode.md#web-search).

### Parallel ingestion

Large document sets are processed in parallel using a thread pool
(default 4 workers). Each chunk is embedded independently, so a
failure in one chunk does not block the others.

Batch embedding groups chunks for efficient Ollama calls with
auto-flush and progress callbacks.


## Querying

### From the UI

In a chat of a project, the passages of its files nearest to a message are
put before it. With the onion on, they are looked for only when the message
names the files or shares their words. A collection is searched under **Query Test**.

### From the CLI

```bash
oo rag query "What is BCI?" --collection ecology --n-results 5
```

### From the API

```
POST /api/rag/query
{
  "question": "What is BCI?",
  "collection": "ecology",
  "n_results": 5
}
```

Streaming queries are available at `/api/rag/query/stream` using
chunked transfer encoding with UTF-8 safe boundaries.


## Security

RAG is protected by multiple defense layers:

- **RAGSanitizer** -- strips prompt injection markers from ingested
  content (10 injection patterns detected)
- **RAGAugmenter** -- validates retrieved chunks before injection into
  the prompt
- **SearchResultSanitizer** -- cleans web search results used for
  augmentation
- **PIISanitizer** -- optionally redacts personally identifiable
  information from ingested documents
- **Per-user isolation** -- in multi-user mode, each user's collections
  are isolated at the database level

See the [Security Guide](../security/overview.md) for details on the
prompt injection defense system.


## Connection pooling

RAG databases use a connection pool with health checks and WAL mode
for concurrent read performance. The pool is shared across the
application with a singleton registry pattern. When the pool is
unavailable, a fallback mode opens per-call connections.
