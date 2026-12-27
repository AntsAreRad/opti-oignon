# Encryption

## Encryption at rest

Opti-Oignon encrypts sensitive data at rest. All encryption and
decryption happens locally -- keys never leave your machine.


### Database encryption (SQLCipher)

Databases are opened through the `safe_connect` wrapper, which routes
each connection through the encrypted connection factory when SQLCipher
is installed. The factory applies SQLCipher 4 settings on every
connection: a key derived from the master encryption key, a 4096-byte
cipher page, HMAC-SHA512 page authentication and 256,000 KDF
iterations. Pages are encrypted with AES-256 in CBC mode, the SQLCipher
default. Encrypted stores include:

- Conversation history
- User accounts and session data
- Audit chain entries
- Plugin index, manifests and reviews
- RAG metadata (collections, documents, citations)

When the encryption module or SQLCipher is missing, Bulbe mode refuses
to open a database in plaintext through the platform's connection layer
(`safe_connect`); a store that opens its own connection when that layer
is missing from the install altogether does not refuse yet. Daily mode
opens it in plaintext and logs a warning once per process; the startup
security checklist does not report it. An encryption module that is
there and does not import (a circular import, a dependency of its own
missing, a file half written) refuses every database, in either mode,
and the server does not start; a module that opens a database does not
import when its database layer is there and does not, but the knowledge
base dashboard (`rag_dashboard.py`), which keeps its own plaintext path
for now. A security mode that cannot be read, or whose module is there
and does not import, counts as Bulbe here. Only a tree with no security
mode module at all opens as Daily here (the HTTP gate reads it as
Bulbe). A plugin's own databases are another matter (below).

#### Turning database encryption on

Once a key loads, every connection the platform opens keys its
database, so a database still kept in plaintext no longer opens. The
databases are therefore encrypted together, with the platform stopped
-- the server, and every `oo` process:

```bash
python3 -m opti_oignon.db_encryption check     # each database's state
python3 -m opti_oignon.db_encryption encrypt   # all of them, or none
```

`encrypt` takes every `*.db` of the repository's `data/` and of
`opti_oignon/data/`, of the knowledge base's `rag/` folder -- followed
when it is a symbolic link --, and the sandbox's audit log where its
manager opens it: `audit_db_path` joined to `workspace_base`, from
`config/sandbox.yaml`. A plugin's own databases (`plugin_data/<plugin>/`)
are left in plaintext: the plugin opens them in its own process, without
the platform's key. Any other `*.db` below the data directories -- a file
added to a project, say -- is named and left as it is, and so is every
other file there that begins as a plaintext SQLite database --
ChromaDB's `chroma.sqlite3`, say --, and every such file, a `*.db`
included, below `RAG_HOME` when it is set to an absolute path (a relative
one is said, not walked): `check` and `encrypt` name each one, never
encrypted by this command, and name what they could not check -- a
symbolic link, never followed, and an entry they could not read.

A contract reads the package's sources: every binding of a directory of
databases (`DATA_DIR`, `DB_DIR` or `STORE_DIR`, with or without a leading
`_` or `DEFAULT_`) made in a module or a class, in every branch, is one
of these places or their `rag/` folder, and no environment variable moves
one; every ChromaDB directory and `RAG_HOME` lies below a place, and a
directory an environment variable moves counts only when the command
follows that variable -- it follows `RAG_HOME`. A binding made inside a
function is not read.

It refuses, changing nothing -- but each plaintext database's
write-ahead log folded into it -- while another run is under way, while
a process holds a database or runs the platform (read from `/proc`; the
shell that started the command, naming it, is not counted), when a key
file exists and does not load here (set `OPTI_KEYFILE_PASSPHRASE`), when
`OPTI_ENCRYPTION_KEY` is set and is no key -- 32 bytes, base64-encoded
with its padding: 44 characters ending in a single `=` -- (the platform
would pass over it to the key file), when a database does not open
under the key, when a
directory of databases is there and cannot be read or searched, when
the sandbox's audit log is configured below wherever the platform starts
or lies at the manager's default path while its configuration names
another (the manager opens that one only when its configuration does not
build), or when an interrupted run left something to look at first.
`check` says what it can see of these -- the processes, the key, the
directories it cannot read, the sandbox's log, what an interrupted run
left --; it does not see another run under way.

A new key is held in memory while every database is copied, encrypted,
beside itself; each copy is proved before
anything moves -- its integrity checked, its objects, each table's rows
in order and a digest of them, its `user_version`, `application_id` and
`auto_vacuum`, its file mode. (The implicit row ids of a table without
an `INTEGER PRIMARY KEY` may be renumbered, in order; the platform never
refers to them from another table.) Only then is the key written to its
key file -- wrapped under `OPTI_KEYFILE_PASSPHRASE` when it is set --
and each database switched: its plaintext linked into a
`plaintext-<time>` folder (mode 0700) inside its directory, its
encrypted copy taking its name in one rename. Just before the key file
is written, the security mode's lockfile, when it agrees with
`security.yaml`, is signed under the new key (no key file, no lockfile
verified until then), so the platform reads the same mode after the run,
which the command says; a run that undoes its key file puts the
lockfile back as it was.

SIGTERM, SIGHUP and Ctrl-C are noted -- the command says so at once --
and the run stops at its next safe point -- before a copy, before the
processes are read again, before the key is written, before a database
is switched -- putting back every database it switched and removing the
key file it wrote; one that lands once the last database's switch has
begun lets the run finish, and is said. A database is put back before
its plaintext link goes: one that cannot be put back keeps its
plaintext, its folder and the key file, and the run says where each is.
A run killed outright (`kill -9`, `Ctrl-\`) still leaves every database
whole under its name, plaintext or encrypted under the key file: run the
command again before starting the platform. It finishes, or first names
what the killed run left -- a second name for a plaintext, a key file's
temp -- and what to do with it; `check` names them too. Git ignores
each of these where the platform keeps them, as it ignores the key file
and the databases of the `plaintext-<time>` folders.

The command ends with 0 once every database is encrypted, 1 when it
refused and changed nothing, and 3 when a database could not be put
back. A directory it could not sync to the disk once every database was
switched is said: the switch stands; run `sync`.

The command says where the key file is. Every database now opens only
with it: keep a copy of it somewhere safe, off the machine and out of
any repository, before deleting the `plaintext-<time>` folders -- until
then they are the plaintext. `check` lists every such folder, and
`encrypt` names those an earlier run left too. A key taken from
`OPTI_ENCRYPTION_KEY`, or a key file wrapped under
`OPTI_KEYFILE_PASSPHRASE`, needs that variable set wherever the platform
starts. The launchers (`scripts/launch.sh`, `python -m opti_oignon`) ask
for the passphrase on their terminal when the key file is wrapped and it
is not set, and check it with `opti_oignon.keyfile_gate` before the
backend starts: `launch.sh` before it starts anything, running
`python3 -m opti_oignon.keyfile_gate` in a process of its own that reads
the passphrase on its standard input; the Python launcher in its own
process, once it has installed the frontend's dependencies and freed its
ports, which stops whatever held them once you confirm -- a passphrase
refused then leaves them stopped. A key file damaged in a way its format
shows -- cut short, of another version or length, naming a key derivation
unknown or that the Python at hand cannot run -- is said as such; a byte
changed for another in its salt, or in its wrapped key past the version
byte, fails as a wrong passphrase does, and is said as one: nothing can
tell the two apart. The backend unwraps a wrapped key file once for each
text and the passphrase it was started with, and keeps that key and that
passphrase in memory, locked where the system allows, until the key file
is replaced or the backend stops: the security mode read again, its
status, a downgrade and a plugin approval derive nothing more, and a
passphrase refused is refused again without a derivation. A passphrase
given to a command is never kept. Both
launchers hand the passphrase, and `OPTI_ENCRYPTION_KEY`, to the backend
alone: the frontend, the browser and every other command they run start
without them, and `launch.sh`, run as it is, runs itself and the
backend's script under `bash -p`, which reads no `BASH_ENV` and takes no
function from the environment. What the Python launcher's own
interpreter runs as it starts -- a `sitecustomize`, the code of a `.pth`
file -- runs before it takes the secrets out of its environment. A
passphrase given for a key file that is not wrapped, or not
there yet, goes to the backend as it was given: random-key setup wraps the
key it makes under it, while setup with a passphrase of its own wraps under
that one, and the platform must then be started again with it. A passphrase of
several lines is not taken. The backend takes the passphrase and
`OPTI_ENCRYPTION_KEY` out of its environment as it starts, before it
imports anything that runs a program (`opti_oignon/process_secrets.py`):
each value is zeroed where the backend was started with it -- what
`/proc/<pid>/environ` shows a process of the same user --, read back
there, and held in memory locked where the system allows, wiped at exit;
the caller's `BASH_ENV`, exported functions and shell options leave the
environment with them, and no program the backend runs is handed any of
them: a process start Python audits whose environment or arguments hold
a secret, or whose environment names one of those variables, is refused
as it is made, and Python code of the backend's interpreter can put
neither back into its environment. A value it could not zero is said by
the startup checklist, and every sandbox command and plugin that would
run without bubblewrap is refused until the platform is started again.
The Python launcher zeroes both in its own environment too. `launch.sh`,
started with them in its environment, keeps them there for as long as it
runs -- bash cannot zero it; the passphrase it asks for on its terminal
is never there --, and so does uvicorn's reloader under `dev_backend.sh
--reload` run with them set, which never imports the application.
Field-level encryption and the sealing of the run journal follow when
encryption is set up in the security settings once the command has run:
setup then takes the existing key and makes no new one. The settings say
so: with a key here -- a key file, or `OPTI_ENCRYPTION_KEY` -- they
offer only to enable it and ask for no passphrase, the server saying why
when it cannot open it; a success says whether the key was the one
already here or made, where, whether its key file is wrapped (the
answer's `key`, `existing` or `made`, and `wrapped`), and how many
databases are still kept in plaintext (`plaintext_stores`); a refusal
shows the server's reason.

The server never does this itself: it holds its databases open, and a
database moved under an open connection loses what that connection
writes next. `POST /api/security/db-encryption/migrate` answers 409,
and `POST /api/security/encryption/setup` makes no key -- 409 -- while
a database is kept in plaintext.

The knowledge base -- the RAG store's chunks, the memory's facts, the
projects' and the documents' indexes, their texts, metadata and vectors --
lives in `opti_oignon/data/rag/vectors.db`, a database of the `rag/`
folder that `encrypt` takes like every other. ChromaDB, which kept it
before in plaintext files, is no longer installed with the platform, which
reads nothing of its stores: it only looks whether one is left, to wait
for the migration. With the platform stopped,
`python3 -m opti_oignon.db_encryption migrate` moves every ChromaDB store
below the data directories -- `rag/chroma_v2/`, `rag/chroma_db/` (below
`RAG_HOME` when it is set) and `project_chroma/`, each into a namespace of
its own -- into it, all of them or none. Each folder's database,
`chroma.sqlite3`, is read with the standard library alone, read-only -- no
byte of ChromaDB's files is written, and a database whose layout,
migrations or values it does not know is refused by name --, each
collection in the space ChromaDB 1.3.7 measures it in. The vectors in
ChromaDB's files are not read: each text is embedded again by the embedder
its namespace is queried with, with the model those queries use, never a
fallback, so Ollama must serve that model; and a sample of each collection
-- its first and last items, the last of each request, its first ids -- is
embedded once more, alone, and must give the same vector, to within 1e-2
of the longer one's length, which proves each text paired with its vector.
An item without text is counted, said, and left in the kept copy.
Everything is written in one transaction, which commits only once every
item's document, metadata and vector read back as they were written. Then
each ChromaDB folder is kept in a `plaintext-<time>` folder beside it,
which git ignores, to delete once the platform reads its knowledge base
again. Until a folder has moved, its namespace of the store is closed: the
platform reads and writes nothing of it, each call refused by name with
the command, so nothing it deletes meanwhile comes back with the
migration. A folder waits when it holds ChromaDB's database, when it, or
that file, is a symbolic link, or when it cannot be looked at; `migrate`
reads the same test, and refuses while a folder of the platform's modules
waits in a way it cannot move -- a link, a folder it cannot look at,
ChromaDB's store in a folder its walk could not list, the documents' and
the memory's folder under a relative `RAG_HOME` (an empty one included,
which the platform reads as its own directory) --, so the platform never
waits on what the command says it has nothing to move. It runs where the
platform runs: a `RAG_HOME` the platform has and the command's shell has
not names a folder the command never sees, and the platform names it as it
waits. A vector of the memory is moved only when an active fact of the
memory holds it with the very text the vector was made of: a fact deleted
or rewritten while the migration waited keeps no stale vector -- a run
that resumes one that committed and could not move its folders removes,
for each fact a folder still names, a copy the store holds with a text the
fact no longer reads, whichever folder it came from, and keeps one with
the text the fact reads, whoever wrote it --, and the active facts left
without a vector of their text -- those too, and those added meanwhile --
are counted and found by their words. It refuses, writing nothing and
moving nothing, while another run of `encrypt` or `migrate` is under way,
while a process holds the store or a ChromaDB file or runs the platform --
read again before the commit --, when a namespace's embedder cannot embed
or would embed with another model than its queries use, when a key file
does not load here, when the store is in plaintext while a key loads
(`encrypt` first) or does not open, when the memory's facts cannot be
read, when a collection's space or dimension differs from that of a
collection the store holds with items in it -- an empty one takes the
source's --, and when a collection does not read whole; an item the store
holds already is kept, and counted, and a store or a folder the run made
is removed again. A signal before the commit stops the run, nothing
written; a folder that cannot be moved once the store has committed is
said, with what the store took from every folder, the command ends with 3,
and the next run moves it. `check` names the command beside each ChromaDB
store it moves; a ChromaDB store in another folder is named and left.


### Field-level encryption (AES-256-GCM)

Some secrets are encrypted individually with AES-256-GCM: a fresh
random 96-bit nonce for every encryption and a 128-bit tag that detects
tampering. This covers:

- Conversation messages and their titles, when field encryption is on: a
  title is content, made from the words its user typed or given by the
  user, so it is encrypted like them -- one written before is encrypted
  when the backend next starts, except one that begins as a ciphertext
  does, which stays as it is -- and a title still encrypted (the key
  absent, or another key's) is shown empty -- and so are the pages a web
  search gave an answer, their titles and their addresses, which say what
  was looked for, and the sentences an answer quotes of a project's files.
  Not covered: the first message of a chat started from
  Home, with its files, waits in clear in the tab's session storage while
  the page changes; it is erased once sent, at logout, or, ten minutes
  old, when the app next starts in that tab
- Two-factor authentication secrets (in base64, which hides nothing,
  only when encryption is off)
- Note attachments (one subkey per attachment, streamed in
  authenticated frames)
- Backup archives
- The device's Veilid signing key
- The [run journal](../agent/run-journal.md), when it is on: each line
  sealed under the journal's own subkey of the master key (a fresh nonce
  per line); with encryption off, Bulbe keeps none of it

With encryption on and no key that loads -- the key file gone or
unreadable, a wrapped one without `OPTI_KEYFILE_PASSPHRASE`, an
`OPTI_ENCRYPTION_KEY` that is no key --, the key file the key in use
came from removed or holding another key, no AES library installed, a
cipher that fails, or with a `security.yaml` that cannot say whether it
is on (it does not load, or its `encryption` section holds no mapping),
no conversation message or title, memory fact or two-factor secret is
written in clear: the chat refuses each turn before it runs and says
why; naming or renaming a conversation, giving its title back to the
automatic rule and enrolling a two-factor authenticator answer 503 with
the reason; the command line, remote inference and the benchmarks log
the save they could not make; and `GET /api/security/encryption` says it
in `refusing`. A key that loads still reads what it sealed. The platform
follows `security.yaml` and the key file while it runs: encryption
turned on is applied at the next write, and a key file put back, the
file mended or a cipher that seals again is read then;
`OPTI_ENCRYPTION_KEY` is read when the platform starts. Setting
encryption up makes a new key only where no key file is left, and a new
key does not read what a lost one sealed.

Keys are derived from passphrases with Argon2id, or with PBKDF2-SHA256
at 600,000 iterations when argon2-cffi is not installed. Each user's
encryption subkey is derived from that user's password with Argon2id.


### Key storage (SecureBytes)

Encryption keys in memory are held in `SecureBytes`, which locks their
pages with `mlock` so that the operating system does not swap key
material to disk, and overwrites the buffer with zeros when the object
is deleted or wiped explicitly. A SIGTERM handler wipes every tracked
key. Where `mlock` is unavailable, the buffer is still zeroed.


## Signatures

### Post-quantum signatures (ML-DSA-65)

ML-DSA-65 (FIPS 204, formerly CRYSTALS-Dilithium) is a post-quantum
signature scheme, designed to resist attacks by both classical and
quantum computers. Through `liboqs-python`, it covers:

- Backup exports
- The model provenance seal
- Veilid device keys and the records they sign

Without a usable liboqs, nothing falls back to a classical signature.
Veilid record signing refuses. Where a post-quantum signature is
required (the operator asked for one, or the mode demands it), a backup
export and a provenance seal are refused. Elsewhere a backup is
exported unsigned, still encrypted and authenticated with AES-256-GCM,
and the provenance seal is an HMAC-SHA512 MAC under the key file's key,
which anyone holding the key can forge and nobody else can verify. A key
file that does not load here (a wrapped one without
`OPTI_KEYFILE_PASSPHRASE`, or one holding no 32-byte key) makes and
checks no MAC -- its bytes are never a key --, and where provenance is
enforced the model is refused. Pinning a model and re-sealing carry an
entry only from a manifest whose seal verifies here, under the scheme it
names and this host's key for it; any other manifest is refused by name
and never sealed again. A manifest that is deleted reads as a host that
never enrolled.
The startup security checklist reports a missing primitive.

### What is not signed

- **The audit chain** is a SHA-512 hash chain whose anchor is keyed with
  HMAC-SHA256 under a key derived from the master encryption key. It is
  tamper-evident against anyone without that key, but it is not a
  signature: there is no public half, and a holder of the key can
  rewrite it. See [Audit Chain](audit-chain.md).
- **Releases** are signed with GPG only, when the release workflow holds
  a signing key; otherwise a release ships with SHA-256 checksums alone.
  There is no ML-DSA release signature and no Ed25519 fallback.


## Password hashing

User passwords are hashed with **bcrypt**, 12 rounds by default and
configurable in `config/auth.yaml`. Password verification uses bcrypt's
constant-time comparison.

For key derivation from passwords, **Argon2id** is used with
memory-hard parameters that resist GPU-based attacks.


## LUKS disk encryption

Opti-Oignon checks whether the underlying filesystem uses LUKS
full-disk encryption. This check is **advisory only** -- it provides
actionable tips if LUKS is not detected but never blocks startup, even
in Bulbe mode.

LUKS status is reported in the startup security checklist and the
security health endpoint.
