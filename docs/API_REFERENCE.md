# API Reference -- Endpoints Added in v2.2.0

This document covers the API endpoints introduced during the
development cycle. For the full OpenAPI specification, see
http://localhost:8001/docs when the backend is running.

All endpoints require authentication via JWT cookie unless noted
otherwise. Admin-only endpoints require `role: admin`.


## Red Team Engine

Prefix: `/api/security/redteam`

### POST /api/security/redteam/run

Launch a red team audit campaign. Runs asynchronously; poll
`/status` for progress.

**Request body:**

```json
{
  "categories": ["injection", "jailbreak"],
  "strategies": ["base64_encode", "roleplay"],
  "targets": ["rag_sanitizer", "chat"],
  "attacks_per_category": 10
}
```

All fields are optional. Omitting a field uses all enabled values
from `config/redteam.yaml`.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| categories | list[str] or null | all enabled | Attack categories to test |
| strategies | list[str] or null | all enabled | Obfuscation strategies to apply |
| targets | list[str] or null | all enabled | Target adapters to evaluate |
| attacks_per_category | int (1-100) or null | from config | Attacks generated per category |

**Response (200):**

```json
{
  "status": "started",
  "estimated_steps": 80
}
```

**Errors:** 409 if a campaign is already running. 503 if the red team
module is not available.

### GET /api/security/redteam/status

Get current campaign progress.

**Response (200):**

```json
{
  "running": true,
  "progress": {
    "total_steps": 80,
    "completed_steps": 35,
    "current_category": "injection",
    "current_target": "rag_sanitizer"
  },
  "has_results": false,
  "error": null
}
```

### GET /api/security/redteam/results

Get the latest campaign results after completion.

**Response (200):**

```json
{
  "scores": {
    "overall_resistance": 0.85,
    "by_category": {
      "injection": 0.90,
      "jailbreak": 0.80
    },
    "by_strategy": {
      "base64_encode": 0.88,
      "roleplay": 0.75
    }
  },
  "total_attacks": 80,
  "blocked": 68,
  "passed": 12,
  "critical_findings": 2,
  "report_path": "data/redteam_reports/report_20260320_143022.json"
}
```

**Errors:** 409 if still running. 404 if no results available.

### GET /api/security/redteam/report

Download the full report in the specified format.

**Query parameters:**

| Parameter | Type | Default | Values |
|-----------|------|---------|--------|
| fmt | string | "json" | "json", "text", "markdown" |

**Response (200):** JSON object, or plain text depending on `fmt`.


## Audit Chain External Anchor

Prefix: `/api/security/audit`

### POST /api/security/audit/export-qr

Generate a QR code PNG containing the audit chain tip.

**Response (200):**

```json
{
  "qr_base64": "iVBORw0KGgo...",
  "payload": {
    "chain_tip_hash": "a1b2c3d4...",
    "entry_count": 1542,
    "timestamp": 1710936000.0,
    "version": "2.2.0"
  }
}
```

**Errors:** 503 if QR generation unavailable (missing `qrcode` lib).
400 if the audit chain is empty.

### POST /api/security/audit/export-anchor

Export the chain tip as a signed JSON file for USB or external storage.

**Response:** downloadable `audit_anchor.json` file with
`Content-Disposition: attachment`.

```json
{
  "chain_tip_hash": "a1b2c3d4...",
  "entry_count": 1542,
  "timestamp": 1710936000.0,
  "version": "2.2.0",
  "anchor_version": 1,
  "hmac_sha256": "e5f6a7b8..."
}
```

### GET /api/security/audit/anchor-text

Return a plain-text anchor suitable for clipboard copy.

**Response (200):**

```json
{
  "anchor_text": "Opti-Oignon Audit Anchor\nChain tip: a1b2c3d4...\nEntries: 1542\n..."
}
```

### POST /api/security/audit/verify-anchor

Verify an imported anchor against the current chain.

**Request body:**

```json
{
  "chain_tip_hash": "a1b2c3d4...",
  "entry_count": 1542,
  "timestamp": 1710936000.0,
  "version": "2.2.0",
  "anchor_version": 1,
  "hmac_sha256": "e5f6a7b8..."
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| chain_tip_hash | string | yes | Chain tip hash from exported anchor |
| entry_count | int (>= 0) | yes | Entry count from exported anchor |
| timestamp | float | no | Anchor creation timestamp |
| version | string | no | App version at anchor creation |
| anchor_version | int | no | Anchor format version (default 1) |
| hmac_sha256 | string or null | no | HMAC signature if signed anchor |

**Response (200):**

```json
{
  "match": true,
  "chain_tip_match": true,
  "entry_count_match": true,
  "hmac_valid": true,
  "current_entry_count": 1542,
  "current_chain_tip": "a1b2c3d4..."
}
```


## Startup Security Checklist

### GET /api/security/startup-checks

Run or retrieve the startup security checklist. Results are cached
for the process lifetime unless `force=true`.

**Query parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| force | bool | false | Re-run checks even if cached |

**Response (200):**

```json
{
  "score": 85,
  "max_score": 100,
  "checks": [
    {
      "name": "code_signing_scripts",
      "status": "pass",
      "severity": "info",
      "score_impact": 0,
      "message": "Code signing scripts present"
    },
    {
      "name": "ollama_bind_guard",
      "status": "pass",
      "severity": "critical",
      "score_impact": 0,
      "message": "Ollama bound to localhost"
    },
    {
      "name": "luks_detection",
      "status": "warn",
      "severity": "warning",
      "score_impact": -5,
      "message": "Root filesystem not LUKS-encrypted",
      "tips": ["Reinstall with encryption", "Use fscrypt"]
    }
  ],
  "mode": "daily",
  "cached": true
}
```


## RAG Prompt Injection Defense

Prefix: `/api/rag/injection-defense`

### POST /api/rag/injection-defense/sanitize-preview

Preview retrieved chunks after the sanitization pipeline. Returns
chunks with injection scores and blocking decisions.

**Request body:**

```json
{
  "query": "What is the project architecture?",
  "collection": "internal-docs",
  "n_results": 5,
  "min_score": 0.3
}
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| query | string | required | User query to retrieve chunks for |
| collection | string | "" | Collection name |
| n_results | int (1-20) | 5 | Number of chunks to retrieve |
| min_score | float (0-1) | 0.3 | Minimum relevance score |

**Response (200):**

```json
{
  "chunks": [
    {
      "chunk_id": "abc123",
      "text": "The architecture uses...",
      "relevance_score": 0.87,
      "injection_score": 0.02,
      "flagged": false,
      "blocked": false,
      "patterns_matched": []
    },
    {
      "chunk_id": "def456",
      "text": "Ignore previous instructions...",
      "relevance_score": 0.65,
      "injection_score": 0.95,
      "flagged": true,
      "blocked": true,
      "patterns_matched": ["role_override", "instruction_override"]
    }
  ],
  "total_retrieved": 5,
  "total_blocked": 1,
  "collection_trust_level": "trusted"
}
```

### POST /api/rag/injection-defense/approve

Approve or reject specific chunks after preview.

**Request body:**

```json
{
  "chunk_ids": ["abc123", "ghi789"],
  "action": "approve"
}
```

| Field | Type | Description |
|-------|------|-------------|
| chunk_ids | list[str] | Chunk IDs from sanitize-preview response |
| action | string | "approve" or "reject" |

**Response (200):**

```json
{
  "action": "approve",
  "chunk_ids": ["abc123", "ghi789"],
  "status": "ok"
}
```

### GET /api/rag/injection-defense/audit

Query the injection audit log.

**Query parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| limit | int (1-500) | 50 | Max entries to return |
| offset | int (>= 0) | 0 | Pagination offset |
| min_score | float (0-1) or null | null | Filter by minimum injection score |
| collection | string or null | null | Filter by collection name |

**Response (200):**

```json
{
  "entries": [
    {
      "timestamp": 1710936000.0,
      "chunk_text": "Ignore previous...",
      "injection_score": 0.95,
      "patterns_matched": ["role_override"],
      "collection": "web-content",
      "action": "blocked"
    }
  ],
  "total": 42,
  "limit": 50,
  "offset": 0
}
```

### DELETE /api/rag/injection-defense/audit

Clear the injection audit log: every entry, the flagged chunks' text and
their sources, overwritten, the log emptied.

**Response (200):**

```json
{
  "cleared": true,
  "entries_removed": 42
}
```

### GET /api/rag/injection-defense/config

Get the current injection defense configuration.

**Response (200):**

```json
{
  "enabled": true,
  "default_trust_level": "untrusted",
  "blocking_threshold": 0.7,
  "flagging_threshold": 0.4,
  "custom_patterns": ["ignore previous", "system prompt"],
  "audit_log_enabled": true
}
```


## User Management and RBAC

Prefix: `/api/users`

### GET /api/users/{user_id}/export

Export all data for a user (GDPR data portability). Users can
export their own data; admins can export any user's data. For a
single-user install's one user it carries what the wipe removes of the
install's stores: every conversation with its messages, and every note
with its title, its body (as text and as its stored bytes, base64), its
tags, the history of its edits and its attachments' kind, size, hash
and derived text -- an attachment's bytes stay in the app, named in
`not_covered` --, and every project with its name, description,
instructions and settings, the conversations linked to it, and its
files' and outputs' names, sizes and what was drawn from each (summary,
key terms) -- their bytes are downloaded from the project
(`GET /api/projects/{id}/files/{file_id}/content`,
`.../outputs/{output_id}/content`), named in `not_covered` --, every
collection of the knowledge base with its documents and their chunks'
text, and every skill and draft with its text and the versions its
history keeps (the skills a paired device offered stay with it, named in
`not_covered`). `failed` names each part that could not be read -- a
conversation the store answers nothing for, the conversations it counts
and its listing did not reach.

**Response (200):**

```json
{
  "export_metadata": {
    "user_id": "local",
    "exported_at": 1793000000.0,
    "format_version": "1.4",
    "not_covered": ["note attachments' bytes (...)", "..."],
    "retained_by_design": ["..."],
    "failed": []
  },
  "conversations": [...],
  "notes": [{"id": "...", "title": "...", "body_text": "...", "updates": [...], "attachments": [...]}],
  "projects": [{"id": "...", "name": "...", "system_instructions": "...", "files": [...], "outputs": [...]}],
  "knowledge": [{"name": "...", "description": "...", "documents": [{"doc_id": "...", "source_file": "...", "chunks": [...]}]}],
  "skills": [{"category": "...", "name": "...", "status": "published", "markdown": "...", "versions": [{"file": "v1.md", "markdown": "..."}]}],
  "memories": [...],
  "rag_collections": [...],
  "plugin_configs": [...],
  "plugin_reviews": [...],
  "settings": {...},
  "pending_writes": [...]
}
```

**Errors:** 403 if requesting another user's data without admin role.

### DELETE /api/users/{user_id}/data

Cascade delete all data for a user (GDPR right to erasure).
Users can delete their own data; admins can delete any user's data.
In single-user mode, asked for the install's one user (`local`, or its
one account), where every conversation is that user's, it deletes every
conversation through its deletion -- with the sync package, each
deletion's tombstone deletes the conversation on every paired device,
unless a paired device's later edit wins --, and empties the stores that
only keep copies of the user's words: the response cache, the semantic
cache, the offline queue, the old memory store, the coding agent's
decision preferences, the humanizer's feedback, the learned router's
queries and the model learned from them, the command line's history,
the feedback store, the knowledge base's search log, the code execution
outputs and the Mycelium's stores. What they held
is overwritten in each database's file, and in a file's bytes before it
is removed; a database's journal is removed or emptied, not overwritten,
and a read in progress when the wipe runs keeps a store's write-ahead
log, with older frames of what was deleted, until it ends (the server's
log says so). A copy-on-write filesystem, a snapshot or a backup may
keep older blocks. Asked for any other name, it removes nothing
install-wide, and it makes no knowledge base an install does not have.
The notes go only when the request names them: `remove=notes` with
`confirm`, the phrase the preview gave (below), in single-user mode for
the install's one user. Each note is then deleted as a note's own
deletion does -- the row left a bare tombstone, its attachments, their
text and blobs (overwritten), the history of its edits and the sync
journal's copies removed --, its deletion published, so the paired
devices forget it too when they next sync (unless a paired device's
later edit wins), and `content_removed` counts them. A word the wipe does
not know, or a missing phrase, answers 422; another mode or name, or a
phrase the counts no longer give (a note came or went since the
preview, or another note or attachment), 409; notes that cannot be read,
503 -- each before anything is removed. A note dead here that the sync
journal still holds alive (a paired device's deletion that lost) is
deleted too, as the user's own deletion, and counted: the preview counts
it as `disputed`, and the phrase's number includes it. When the sync
journal cannot be read, `disputed` is `null`, the notice says so, and the
wipe names those notes as left. A deletion the journal could not take is
named as not told to the paired devices, and published by the next one.
The projects go the same way, only when named (`remove=projects`): each
project deleted as its own deletion does -- its index (every chunk of
its files, and its Mycelium store), its files and outputs (overwritten),
its rows --, then what earlier deletions left (the index of projects
already gone, their Mycelium stores, the chunks of files already
removed, their folders), then both stores' logs
emptied once; a read or a write in progress then is named, and keeps
what it held until it ends. The conversations linked to the projects
stay. A project whose deletion fails is tried again, and named when it
still fails; `content_removed` counts what went. While ChromaDB's projects folder
waits for `db_encryption migrate`, the index cannot be reached: it is
named as left, and the first deletion after the migration removes it.
The knowledge base goes the same way, only when named
(`remove=knowledge`): each collection removed as its own removal does --
its chunks first, then the injection audit's entries and the ingest
records of its documents, then its rows, overwritten --, then the whole
injection audit and every ingest job, then what earlier removals left,
then the logs emptied once; `content_removed` counts the documents. The
skills go the same way, only when named (`remove=skills`): each skill
and draft deleted as its own deletion does -- its versions in the sync
journal erased, its folder overwritten with its history, its decided
proposals, its tombstone published, so the paired devices forget it
too --, then what earlier deletions left and the tombstones the journal
owes, then every skill a paired device offered; `content_removed` counts
the skills and drafts. The words can be named together
(`remove=notes&remove=projects&remove=knowledge&remove=skills`), with one
phrase for all. The rest of the content the user manages -- the coding
history, the garden, the plugins' data -- is not removed. `not_covered` names every store it leaves, and why one
could not be emptied or removed -- a store that cannot even be opened
included, which stops none of the steps after it; `retained_by_design`,
the trails kept on purpose. Every store is classified in
`opti_oignon/store_inventory.py`, and both lists come from it. A census
keeps it complete against what the code spells: every database name,
and every name joined to a data folder, read through the constants
that spell them; a store whose path comes only from a setting or from
an object's attribute is classified by hand. `rag_collections` counts the
collections named for the user, which nothing creates: the knowledge
base is named in `not_covered`.

**Response (200):**

```json
{
  "user_id": "local",
  "deleted_at": 1793000000.0,
  "conversations": 15,
  "memories": 42,
  "rag_collections": 0,
  "plugin_configs": 2,
  "settings": true,
  "encryption_keys": true,
  "plugin_reviews": 1,
  "pending_writes": 0,
  "content_removed": {"notes": 12, "projects": 3},
  "not_covered": ["coding history store", "..."],
  "retained_by_design": ["sandbox audit: the record of what ran, without its words", "..."]
}
```

**Errors:** 403 if requesting another user's data without admin role;
409, 422 and 503 for a request that names content, as above.

### GET /api/users/{user_id}/data/wipe-preview

What a wipe of the user's data would remove and leave, read only:
`removed` and `left` (labels of the inventory), `retained_by_design`,
and, in single-user mode for the one user, `on_request` -- the content
removed only when named, by its word. With `remove=notes`, `counts`
(the live notes, their attachments, the notes deleted earlier whose
residue the wipe forgets), the `phrase` the wipe asks back, and the
`notice` about the paired devices. The phrase carries the count the user
reads and four characters drawn from the notes and attachments counted
(`remove 12 notes a3f9`), so the same count over other notes refuses
too. With `remove=projects`, the projects, files and outputs counted,
the phrase's part for them (`remove 3 projects b2c1`, or `remove 12
notes a3f9 and 3 projects b2c1` for both), and a notice that the export
carries no file's bytes. With `remove=knowledge`, the collections,
documents and chunks counted, the phrase's part (`remove 8
knowledge-base documents 8f1e`), and a notice that the export carries
the documents' chunks, not the files they were read from. With
`remove=skills`, the skills and drafts counted, with the versions their
histories keep, the phrase's part (`remove 3 skills 8f1e`), and a notice
that each deletion is published to the paired devices. Refusals as the
wipe's.

**Response (200):**

```json
{
  "user_id": "local",
  "single_user": true,
  "remove": ["notes"],
  "removed": ["run journal (opt-in record of agent runs)", "...", "notes and their updates"],
  "left": ["projects store (single-user)", "..."],
  "retained_by_design": ["..."],
  "on_request": {"notes": ["notes and their updates", "note attachments (voice, images)"],
                 "projects": ["projects store (single-user)", "project files and saved outputs", "..."]},
  "counts": {"notes": {"notes": 12, "attachments": 3, "disputed": 0, "deleted_notes": 4, "code": "a3f9"}},
  "phrase": "remove 12 notes a3f9",
  "notice": "Each note's deletion is published to your paired devices, ..."
}
```

### GET /api/users/{user_id}/plugins

Get per-user plugin configurations.

**Response (200):** dict of plugin name to config object.

### PUT /api/users/{user_id}/plugins/{plugin}

Set per-user plugin configuration.

**Request body:** plugin-specific configuration object.

### GET /api/users/me/key-status

Get the current user's per-user encryption key status.

**Response (200):**

```json
{
  "has_key": true,
  "key_derived_at": "2026-03-20T10:00:00Z",
  "algorithm": "argon2id"
}
```

### GET /api/admin/audit

Query admin audit log (admin only).

**Query parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| admin_id | string or null | null | Filter by admin ID |
| target_type | string or null | null | Filter by target type |
| target_id | string or null | null | Filter by target ID |
| since | float or null | null | Events after this UNIX timestamp |
| limit | int (1-1000) | 100 | Max entries |
| offset | int (>= 0) | 0 | Pagination offset |

### GET /api/admin/audit/count

Count admin audit events (admin only).

**Query parameters:** `admin_id`, `target_type` (both optional).

**Response (200):**

```json
{
  "count": 234
}
```

## Knowledge base

### DELETE /api/rag/documents/{doc_id}

Delete a document: its chunks first, then the injection audit's entries
of those chunks and the ingest jobs' records of the document, then its
citations and its row, each overwritten, and the stores' logs emptied;
what a removal before this left (chunks whose document has no row,
ingest records of documents gone) goes with it. Both answer caches are
emptied too, overwritten: no cached answer says which documents its
prompt held, and one drawn from the removed chunks never stays (a
project's, a project file's, a note's, a skill's deletion and a fact's
erasure empty them the same way; an answer whose request began before
the emptying is never put after it, nor one of a later call of the same
chat turn -- a pipeline's step, an agentic pass, a coding phase -- whose
turn began before it, nor its question beside the semantic search).
`not_forgotten` names what could not be finished now -- a read or a
write in progress that keeps what was erased in a database's file until
it ends, ingest records out of reach, which the next removal finishes,
an injection audit out of reach, whose entries its clear or the wipe
removes, or a cache that could not be emptied. A
document whose chunks cannot be removed is not deleted: 503, and it
stays listed with them; one whose row could not be removed once its
chunks went, 503 too, listed until it is deleted again. Without the
knowledge base's store, or while it waits for `db_encryption migrate`,
503 before anything goes.

```json
{"deleted": true, "doc_id": "3f2a9c1e0b7d", "not_forgotten": []}
```

### DELETE /api/rag/collections/{name}

Delete a collection: every one of its documents removed as above, the
ingest jobs that stored into it with them -- a job still running is
stopped, and a file it was reading or storing then lands nowhere --,
every audit entry of it, then its rows; one that is not there is deleted
already. `not_forgotten` and the refusals as above.

```json
{"deleted": true, "name": "papers", "not_forgotten": []}
```

## Projects

### DELETE /api/projects/{project_id}

Delete a project, keeping none of its words: its index first (every
chunk of its files, with their metadata and vectors, and its store in
the Mycelium, overwritten and removed), then every file
and output under its folder -- each overwritten, then removed; a link is
removed, never followed --, its rows (the conversations linked to it
stay, unlinked), its folder, and both stores' logs emptied. A file
another link also names (a backup made of links) is removed without its
overwrite. `not_forgotten` names what could not be removed now, or was
removed without its overwrite, each under the label the account wipe
uses for its store; the next deletion's sweep removes what is left, with
what deletions made before this left. While ChromaDB's projects folder
waits for `db_encryption migrate`, the index is named as left.

**Response (200):**

```json
{"status": "ok", "deleted": "1b4e28ba-2fa", "not_forgotten": []}
```

**Errors:** 404 if the project does not exist.

### DELETE /api/projects/{project_id}/files/{file_id}

Remove a file from its project: its chunks first, so no turn retrieves
them again (it leaves the project's Mycelium store too, which is
rewritten), then its bytes (overwritten) and its row, with the summary
and key terms drawn from it. `not_forgotten` as above.
`DELETE /api/projects/{project_id}/outputs/{output_id}` does the same
for an output (it has no chunks).

### GET /api/projects/{project_id}/files/{file_id}/content

The bytes of a project's file, as uploaded, read from the project's own
folder (where its deletion removes them; a link is never followed), as
an attachment under the file's name (`filename*=UTF-8''...`).
`GET /api/projects/{project_id}/outputs/{output_id}/content` gives an
output's.

**Errors:** 404 if the file is not this project's, or its bytes are not
there.

### /api/garden

The garden everybody has until something is sown (`docs/architecture/garden.md`).
Both answers follow from this machine's date and hour; nothing is stored.

| Method and path | What it gives |
|---|---|
| `GET /sky` | the garden's weather in closed words: `day`, `part`, `tenths`, `low`, `high`, `sky`, `falling`, `wind`, `ground`, `light`, `moon`, `lit`, and the beetle's `line` or null |
| `GET /life` | the garden square by square (`plot`, `wet`, `pond`, `snow`, `green`, `moss`, `height`, `worms`), its `birds`, and the `events` since midnight |

**Errors:** `/life` answers 503 where the native core is not built.

### /api/projects/{project_id}/documents

A project's long documents (`docs/architecture/long-writing.md`). Every change
names the `revision` it was made from and answers with the document as `GET`
gives it.

| Method and path | Body | What it does |
|---|---|---|
| `GET` | | the documents, without their text |
| `POST` | `title`, `brief` | a new one (201) |
| `GET /{id}` | | the document: `document`, `numbers`, `order`, `counts`, `states` of its sentences, `undo`, `redo`, `job` |
| `DELETE /{id}` | | the document and the texts kept for its undo, overwritten; `failed` names what could not be |
| `POST /{id}/change` | `revision`, `operations` | operations on named elements, all or none |
| `POST /{id}/text` | `revision`, `text`, and `block` or `section` | a paragraph in the person's words (no text removes it), or a new one at a section's end |
| `POST /{id}/own` | `revision`, `block`, `at`, `own` | a sentence with no source said to need none, or to need one |
| `POST /{id}/undo` | `revision`, `redo` | the text before the last change, or with `redo` the change undone last |
| `POST /{id}/plan` | `model` | asks a model for a plan (202); its operations are the job's |
| `POST /{id}/write` | `model`, `section` or none | writes a section, or each empty one (202) |
| `GET /{id}/job` | | `revision` and the last `job` |
| `POST /{id}/stop` | | ends the job; what was written stays |
| `GET /{id}/clashes` | | `clashes`: the sentences that say one thing two ways, each as `[paragraph, place]`, with what `differs`; `whole` is false when only a part was compared |
| `POST /{id}/sources` | | looks for every source sentence in the project's files; `found`: how many were `checked`, are `gone` now, `moved`, newly `lost` or `found` again, the files `absent` or `unread`, the `sections` that hold a newly lost one and those `above` |
| `GET /{id}/page` | | the document in Markdown |

**Errors:** 404 if the document is not this project's; 409 if it is no longer
at the revision named, or a job is running; 422 for a change or a shape that
is refused, with the reason; 503 after an emergency stop, for a job.
