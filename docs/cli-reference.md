# CLI Reference

## Overview

The `oo` command-line tool is a companion for interacting with a
running Opti-Oignon backend from the terminal. Most commands communicate
via the HTTP API and never import heavy backend dependencies. Three run
in the calling process instead: `oo chat`, the interactive session;
`oo core`, the resident core daemon; and `oo garden`, the componion.

Install: `pip install -e ".[all]"` registers the `oo` console script.


## Global options

| Option | Env var | Description |
|--------|---------|-------------|
| `--api-url URL` | `OO_API_URL` | Override the backend API URL |
| `--no-color` | | Disable colored output |
| `--version` | | Show version and exit |


## Commands

### oo ask

Send a prompt to the backend and display the response.

```bash
oo ask "Summarize this dataset"
oo ask -m llama3 "Explain PCA"
cat data.csv | oo ask --pipe "Analyze this"
oo ask "Review this file" -f notes.txt
```

| Option | Description |
|--------|-------------|
| `-m, --model MODEL` | Force a specific model |
| `-f, --file PATH` | Read a file and send it after the prompt |
| `--pipe` | Read stdin and send it after the prompt (and the file) |

The prompt on the command line is what you typed. What `oo ask` reads -- the
file, standard input -- is sent beside it as a document, as a file attached
in the web chat (`notes.txt`, `standard input`): the server saves it as a
document part of the turn, a line of its own away from the prompt, so its
words never endorse a memory write, a tool call's argument or a decision,
whatever they say, and the prompt keeps its standing. A pipe with neither
prompt nor file makes a turn of that document alone. A document is held to
the bounds `config/chat.yaml` sets for attached files; a server older than
attached files drops it, so `oo ask` and its server go together. With
`--json-out`, `prompt` is the prompt you typed, and `documents`, present
when `oo ask` read any, lists their names.

When the backend holds a tool call for your answer -- in Bulbe, a call it
permits that acts outside the run; in Daily, when the policy asks, a network
call carrying an argument that is neither what you typed nor the tool's own
default -- `oo ask` shows it on stderr with the label of each argument
(typed by you, the tool's own default, or chosen by the model) and asks at
the keyboard. Each argument's name, label and length come on a row of their
own, at two spaces; every row of a value, of a name that is not a plain
identifier, or of the summary an older backend sends, starts behind a bar
(`    | `, or `    name | `), and every row is cut to the narrowest width
`oo` can learn (`COLUMNS`, and every terminal the process is attached to, so
`2>&1 | tee` still prints to the screen's width; 80 when it can learn none),
so that, on a screen at least that wide, nothing a value carries can pass
for a row of the terminal's. With `--pipe` or `--json-out`, or when standard
input is not a terminal, no keyboard answers: it shows the call and how to
answer it from another terminal. An unanswered call is refused when its time
runs out.

### oo approve, oo deny

Answer a tool call the backend holds for you.

```bash
oo approve <id>
oo deny <id>
```

### oo chat

An interactive session, one line per turn, run in this process: the
executor, the conversation store, the onion memory and the skill registry
are the local ones, and inference goes through the inference registry
configured from `backends.yaml` -- the core daemon when `core.yaml`
enables it, never a client of the session's own. It does not need the API
server. A line read from a pipe or a file rather than typed at the keyboard
is saved as pasted text, a document whose words endorse nothing, and a
command read that way is refused, but for `/help` and `/quit`, which act as
no one: commands are typed at the keyboard. Text
pasted at the interactive prompt reaches the session as typed lines, since
the terminal's own paste marking is not read yet.

```bash
oo chat
oo chat -m llama3
oo chat --conversation <conversation-id>
```

| Option | Description |
|--------|-------------|
| `-m, --model MODEL` | Force a specific model instead of routing |
| `--conversation ID` | Continue an existing conversation |

A line that does not start with `/` is a turn. A line that does is a
command, and every command is a user action:

| Command | Description |
|---------|-------------|
| `/open ID` | Find a persisted onion again and continue that conversation |
| `/close` | Evict the whole Flesh through the gate, save, and end the conversation |
| `/pin TEXT` | Pin a statement to the conversation's Core, as the user |
| `/recall KEY` | Show the verbatim span behind a receipt; the receipt stays open |
| `/resolve KEY` | Close a receipt, as the user: it leaves the digest and stays in the ledger |
| `/skill NAME ARGS` | Run `ARGS` as a turn with a published skill as the system suffix |
| `/adopt NAME [DIGEST]` | Show a skill's bytes not adopted here with their digest; with the digest, adopt exactly those bytes |
| `/review [ID [DIGEST\|decline]]` | List the agent's writes waiting for you; show one whole with its digest; accept it by that digest, or decline it |
| `/help` | List the commands |
| `/quit` | End the session |

The answer streams to stdout; every refusal goes to stderr with its
reason. The onion commands are refused while `onion.yaml` has the onion
switched off, and `/open` is refused when no persistence path is set or
the conversation was never saved. `/close` never overrides the gate: a
span it refuses stays verbatim in the Flesh and the refusal names the
probes that failed. `/skill` takes `name` or `category/name`; a draft, an
unknown name, or a name published in two categories is refused, and only
a published skill whose bytes are yours on this device reaches the system
prompt: written here by hand, or named by their digest here. It judges the
bytes on the same read it runs them from.

A skill received from a paired device is published once this device's
sync gate lets the record through, and that gate shows its provenance,
not its text. So `/skill` refuses the bytes of a received skill until they
are adopted here: `/adopt NAME` prints the text exactly as it is on disk,
every character a screen would hide written as its escape, with its
digest, and `/adopt NAME DIGEST` (twelve hex characters or more) adopts
those bytes and no others. A new version received later is refused again
until it is adopted; writing the whole skill on this device adopts what it
writes, while an edit of bytes never adopted leaves them unadopted. A
skill the agent wrote before its writes became proposals is refused the
same way, and adopted the same way.

The agent's memory, notes and skill writes that wait for you are listed by
`/review`; `/review ID` shows one whole, every character a screen would
hide written as its escape, with what it would change and its digest, and
`/review ID DIGEST` (twelve hex characters or more) accepts exactly that,
while `/review ID decline` writes nothing. A skill is accepted only by the
digest of its text, and nothing is written when the skill it would change
changed since it was proposed. Like every command, `/review` is refused on
a line read from a pipe or a file.

While you wait, one line of ASCII art on stderr shows it: an onion that
breathes from Enter until the first answer, sprouts once the executor
reports the request is with the model, sheds its peels during `/close` and
regrows during `/open`. It appears only after `animation_delay_ms`, is
erased before anything else is printed, never touches stdout -- so
`oo chat < in > out` gives the same `out` with or without it -- and writes
no escape sequence, so an interrupted session leaves the terminal as it
was. It is off when stderr is not a terminal, with `NO_COLOR` or
`--no-color`, with `TERM=dumb`, on a terminal of 32 columns or fewer, and
with `animations: false`. `/quit` answers with a one-line goodbye.

### oo code

Give the agent tasks on a copy of a folder, from the terminal. The server does
the work, in its sandbox; nothing is written back to the folder without your
yes to the change you were shown, and deletions are asked for apart. A yes
serves once: a file changed again after it was written waits for another.

The app need not be open: when nothing answers on this machine, the command
starts the server alone, asks for the passphrase if your data has one, and
stops the server when it ends -- or when the last `oo code` that uses it does.
Closing the terminal's window counts as an end. Only `oo code` is waited for: a
browser or another `oo` command on that server loses it when it stops.

```bash
oo code                                   # the current folder, from a menu
oo code --plain                           # straight to the prompt
oo code "Add a test for the parser" --dir ~/projects/tool --check "pytest -q"
oo code --empty                           # from nothing, in an empty workspace
```

As you type, what the line could become stands under it: the commands after a
`/`, the skills after `/skill`, the levels after `/think`, or the end of an
earlier task. The right arrow takes the first, Tab goes through them.

With `--empty` nothing of yours is copied. `/open` shows what the agent made in
your file explorer, to take from it what you like, and `/apply` writes what stands
in the agent's own folder there to a new one in `~/oo-code`, which is removed at the
end if nothing was written in it. A file made beside that folder is named, not
written: take it from `/open`. A check kept in the app is not run on an empty start.
`/open` and the rows under the line come with the native program.

| Option | Description |
|--------|-------------|
| `-d, --dir FOLDER` | The project's folder (default: the current one) |
| `-m, --model MODEL` | The model that works; it must be able to call tools |
| `--check COMMAND` | A command that must pass after each task; when it fails the task is given again with its output, three times at most |
| `--tries N` | With `--check`: start over from the copy as it was, up to N times in all, until an attempt passes (default: 1) |
| `--keep PATH` | A file or folder that must stay as it is, or a pattern such as `*.lock`; may be given several times |
| `--no-contract` | Do not try the check again without the change (see below) |
| `--verify` | Check each result with a second pass |
| `--think LEVEL` | How long the model may think before each reply: `off`, `low`, `medium` (default) or `high` |
| `--all` | Copy the files git ignores too; they are left out otherwise, and said to be |
| `--empty` | Start from nothing, in an empty workspace |

| Command | Description |
|---------|-------------|
| `/diff` | Show what changed since the folder was copied, or last written |
| `/apply` | Show it, then write it to your folder if you say yes |
| `/open` | Open the copy in your file explorer, after a yes: a file the agent made may run when it is opened |
| `/plan TASK` | Read and propose how to do the task; nothing can be written or run |
| `/go` | Do the last plan |
| `/continue [MORE]` | Go on from where the last task stopped before its end, in a new conversation, with the same copy; `MORE` is added to the task |
| `/notes` | What the agent noted in this workspace; `/notes drop N` takes line N back |
| `/index` | Let the agent search the whole folder through its Mycelium: the files the copy was made of are indexed, and the index follows the folder each time it is opened. It names what it left out and why, goes on by itself when the search by meaning had to wait, and makes a damaged index again; `/index forget` removes it |
| `/write PROJECT: ABOUT` | Plan a long document, write it section by section from the project's files, those not indexed yet being indexed first if you say yes, and show the sentences their source does not bear out, with what the source says: the first twelve in full, all of them marked in the page; saved in your folder if you say yes. `/write` alone lists the projects, `/write PROJECT` its documents, `/write PROJECT N` goes on with one |
| `/undo` | Put the copy back as it was before the last task |
| `/check COMMAND` | Set the check; `/check off` removes it |
| `/keep PATH` | Add a file or folder that must stay as it is; `/keep off` removes them all |
| `/contract` | Turn on or off the look at what the check saw |
| `/verify` | Turn the second pass on or off |
| `/ask` | Ask again for each call, after an `a` allowed them all |
| `/think LEVEL` | How long the model may think before each reply; `/think` alone says the level |
| `/skill NAME TASK` | Give a task with a skill to follow; `/skill` alone lists those that come with the program |
| `/new` | Forget the earlier tasks of this session; the copy stays |
| `/quit` | End the session; changes not written are asked about, and a writing that fails does not end it |

A call the agent may not make by itself, such as a web search, is shown with
who wrote each of its values, and waits for your answer: `y` allows it, `n`
or anything else refuses it, `a` allows it and every later call of this session
without asking. Each call allowed so is still printed, `/status` says that they
are, and `/ask` takes it back. An `a` never covers what is written to or deleted
from your folder, nor a command in the shared terminal: those are asked about
each time.

The colours are those of the [Nord](https://www.nordtheme.com/) theme, in the
nearest shades the terminal can show. `OO_CODE_COLOURS=terminal` keeps your
terminal's own, which is also what a terminal that says its background is light
gets; `NO_COLOR` shows none.

The whole folder is copied, less what git ignores: start from one project's
folder. One that is too large is not copied: before a server starts or a
passphrase is asked, the command lists the git projects it holds, the last
worked on first, and works in the one whose number you type. Where it holds
none, it says what weighs most in it.

A check that passes does not always show the work. Once it passes, it is run
again in a second copy, first as the task left it, then with what the task
changed put back as it was: all of it, then each of the first twelve files
alone, for 80 seconds at most. The command then says what held and what nothing
observed:

- `Held:` the check fails without the change, and passes again with it; it also
  passes with its own files (tests, their settings, the scripts it names) as
  they were before the task; the files to keep did not move.
- `Not observed:` the check passes without the change, without one of its
  files, or in an empty folder; it passes only because the task changed the
  check's own files; only the tests the task wrote see its work; it is too
  slow, does not pass in a second copy or does not say the same thing twice; or
  no check is set. It does not mean that something is wrong: nothing here shows
  that it is right.

A row under `Held` is what these runs saw, not a judgement of the work. The next
tasks of the session are told these lines. A check that acts outside the copy
is better used with `--no-contract`, since it is run several times.

The model is told how long it may think before it starts: about 400 words at
`low`, 1100 at `medium`, 3000 at `high`, and never more than an eighth of its
context. A thought that goes past is not dropped: it is let run to the end of
its paragraph, given back to the model whole, and the model is asked to act on
it. A line says so. One with no line break at all is ended where it is once it
is half as long again, and the line says that too. The application's own engine
ends the thought itself, as it is written, and the reply goes on from there.
This holds for a thought the engine hands over apart from the answer; a model
that writes its thoughts inside its answer is only told.

A skill is a short procedure the model follows for one task: `fix-bug`,
`new-feature`, `large-project`, `refactor`, `review`, `prove-tests`. A skill of
your own is named the same way, once it is published and accepted here, and
comes before one of the same name.

What `--keep` names is read when it is given: its files, their modes and
its folders. When any of it moved, by the agent or by the check, the attempt
fails and the task is given again with the names, three times at most, with or
without a check. The names are read from the project's folder: `src/api.py`,
`docs`, `*.lock` for that folder alone, `**/*.lock` for every one under it. A
name that holds nothing is said, and not held.

Ctrl+C stops the run, a check or a question, not the session; at a question it
is a no. The built program hears it at the end of a check, or of the look that
follows one. At the last one, on leaving, the copy is kept with its changes,
encrypted, among the application's saved workspaces; where the machine cannot
keep one, it goes when the server stops, and the command says so. The first of `AGENTS.md` and `OO.md`
found in the folder is given to the agent as the project's
conventions, and the last tasks of the session with their answers; both are
handed over as data and grant no permission. The folder is copied without what
git ignores in it, and files whose name says they may hold a secret are
listed before the copy. The home folder is refused.

The command runs a small program of its own when it is built
(`scripts/build_oo_code.sh`, which needs cargo), and its Python version where
it is not; that one has neither `/index` nor `/write`.

### oo models

List all models available in the connected Ollama instance.

```bash
oo models
```

Displays model name, size, quantization, and parameter count in a
formatted table.

### oo status

Show backend health and configuration summary.

```bash
oo status
```

Displays version, uptime, active model, security mode, and feature
availability flags.

### oo backup

Export and import conversation history and configuration.

```bash
oo backup export backup.json
oo backup export                    # auto-named with timestamp
oo backup import backup.json
oo backup import backup.json --strategy merge
```

| Subcommand | Description |
|------------|-------------|
| `export [OUTPUT]` | Export all data to JSON |
| `import INPUT` | Import data from JSON |

Import options:

| Option | Description |
|--------|-------------|
| `--strategy {replace,merge}` | How to handle conflicts (default: replace) |

### oo rag

Manage RAG collections from the terminal.

```bash
oo rag ingest paper.pdf --collection ecology
oo rag query "What is BCI?" --collection ecology
oo rag query "species diversity" --collection ecology --n-results 10
```

| Subcommand | Description |
|------------|-------------|
| `ingest FILE --collection NAME` | Ingest a file into a collection |
| `query QUESTION --collection NAME` | Query a collection |

Query options:

| Option | Description |
|--------|-------------|
| `--n-results N` | Number of results to return (default: 5) |

### oo redteam

Run and manage red team security audits.

```bash
oo redteam run
oo redteam run --quick
oo redteam run --categories injection,jailbreak --targets rag_sanitizer
oo redteam status
oo redteam report
oo redteam report --format json
oo redteam report --id <report-id>
oo redteam compare <id1> <id2>
```

| Subcommand | Description |
|------------|-------------|
| `run` | Launch a red team audit campaign |
| `status` | Show current campaign progress |
| `report` | Display the latest or a specific report |
| `compare ID1 ID2` | Compare two reports side by side |

Run options:

| Option | Description |
|--------|-------------|
| `--quick` | Reduced attack count for faster results |
| `--categories LIST` | Comma-separated attack categories |
| `--targets LIST` | Comma-separated target components |

Report options:

| Option | Description |
|--------|-------------|
| `--format {text,json}` | Output format (default: text) |
| `--id ID` | Specific report ID |
| `--last` | Use the most recent report |

### oo core

Serve the resident core daemon, or ask whether it answers. Both read
`core.yaml`; see the architecture page on the core and the packs.

```bash
oo core serve                      # run the daemon in the foreground
oo core status                     # exit 0 when it answers, 1 otherwise
oo core serve --config path/to/core.yaml
```

| Subcommand | Description |
|------------|-------------|
| `serve` | Run the core daemon on the loopback |
| `status` | Ask the configured daemon for its health |

### oo garden

The componion: a simulated onion whose record lives on this machine,
looked after in this process through the componion's service (see the
architecture page on the onion memory). It needs no API server. The
garden is off until `opti_oignon/config/allium.yaml` says
`enabled: true`; any other value, and a file that cannot be read, is off.
Switched off, every look and every write says so and names the file,
and nothing opens a store or reads a key, a clock or the security mode.

```bash
oo garden                          # the same as oo garden show
oo garden show --tier text         # the lines alone, without the drawing
oo garden show --json              # one line of JSON
oo garden sow --weather windowsill # the card, then a name and yes on stdin
oo garden care water
oo garden lab laws
oo garden keep verify
```

| Subtopic | Description |
|----------|-------------|
| `show [--tier text\|ascii] [--json]` | The onion as the simulation computes it now; writes nothing in its record |
| `sow [--hemisphere north\|south] [--band long\|medium\|short] [--weather garden\|windowsill]` | Sow the one seed of this garden |
| `care greet\|water\|warm\|play` | A gesture, noted in its record |
| `lab` | The doctrine, the record's event count and its labels; writes nothing in its record |
| `lab laws` | The laws of its world: born under, in force, pinned, pending, written, and your proposal; writes nothing in its record |
| `keep verify` | Verify the whole record and replay every kept state on the reference engine; writes nothing in its record |
| `keep name` | Name the onion; the name is read from stdin |
| `keep laws diff` | What a law update from your `allium.yaml` proposal would change, and its code |
| `keep laws apply CODE` | Write that law update, with the 16 hex digits the diff shows |
| `keep laws pin` / `unpin` | Keep the laws in force, or lift the pin |
| `keep resume KEPT DISCARDED` | Resume a record that failed its verification from its last verified event |
| `keep finish TAG` | Link an interrupted sowing into place |

A seed is sown only in an encrypted store (a readable master key and
SQLCipher). When no key is configured and `persistence.require_encryption`
is false, it can live in a glass jar instead, in Daily mode only; a jar is
labelled on every form. There is one seed per account, sown under the
newest law the engine carries for sowing; every law in this version is a
prototype, and every form says so. Before its question, `sow` prints a
card that says what the seed is, where its hemisphere, daylight band and
weather come from (the option, `allium.yaml`, or the default), that
learning your rhythm is not offered, and that there is no way yet to
compost it or put it to rest.

Text is never read from the command line. Every parameter is a closed
choice, a count or a fixed number of hex digits, and a refusal names the
shape it expects, never the value given; words left over, unknown
options and unknown subtopics are refused without being repeated. The
name and the confirmation of `sow`, and the name of `keep name`, are read
from stdin, one line each of at most 255 bytes of UTF-8, and every
question is printed on stdout before its line is read. A name is 1 to 32
letters, digits, spaces, hyphens, apostrophes or periods, starts with a
letter or a digit and not with the word Beetle, and stays in the record
for good. `sow`, `keep name`, `keep laws apply`, `pin`, `unpin`,
`keep resume`, `keep finish` and the hidden `share confirm` run only from
an interactive terminal in the foreground.

Forms go to stdout. A refusal, and the form of a store that cannot be
opened or an onion that cannot be computed now, go to stderr: its first
line after `Error:` says what was refused, and the labels of the onion
concerned follow it. A refusal that comes after a write says that the
write was done. `show --json` always prints on stdout, with the exit of
the form it projects. The exit is 0 when it was done or the state was
said, 1 when it could not be done, and 2 for a usage or set-up error
(text on the command line, a malformed answer or name, or no soil yet).
The garden's own lines are printable ASCII, wrapped at 78 columns (the
drawing, 32 columns by 9 rows, and a file's path are never broken); its
only colour is the `Error:` prefix, which follows `--no-color`,
`NO_COLOR` and `color: false`. Click prints its own usage lines for a
command line it cannot parse. `show --json` prints one line: the
text-tier lines with their keys, then the status, labels, habitat and
law, the onion's day, name, place, season, light, soil, life and stage,
the local time shown, and `"source": "simulation"`; nothing else of its
state is served. No log record of the platform reaches the terminal
while a garden command runs.

In Bulbe mode, or when the mode cannot be read, its life goes on and a
label says so; a glass jar stays sealed and nothing of it is shown.
`keep verify` names a kept state that disagrees with the replay by its day
and law version and replaces nothing. An engine that stops on a fault
shows the onion as of its last kept state, labelled, with exit 1.

`python3 scripts/allium_garden_gallery.py [--tier text|ascii]` prints
sample forms from fixed values, without a store, to see how a terminal
draws them. Hidden subtopics of later versions (`lang`, `tray`, `share`,
`keep celebrate`, `keep bury`) say that they are not in this version and
write nothing; `share confirm` looks at the onion first and is always
refused.

The terminal's account comes from the single-user answer, which is read
from the auth settings and, when the auth store exists, from one count of
its accounts. That store is opened so that nothing in it is written: read
only while a WAL file or a journal lies beside it (pending frames are read
and never checkpointed, and a hot journal is never rolled back -- the
answer is then "not single-user"), otherwise as usual with SQL writes
refused.

### oo config

View and modify CLI configuration.

```bash
oo config                          # show current config
oo config set api_url http://remote:8000   # the server lists `remote` under api.hosts in security.yaml
oo config set animations false
oo config set animation_interval_ms 200
oo config reset                    # reset to defaults
```

| Key | Default | Description |
|-----|---------|-------------|
| `api_url` | `http://localhost:8001` | Backend API URL |
| `default_model` | (none) | Model to use when `-m` is not given |
| `output_format` | `text` | `text`, `json` or `markdown` |
| `color` | `true` | Colour output; `NO_COLOR` and `--no-color` turn it off |
| `timeout` | `120` | HTTP request timeout in seconds |
| `animations` | `true` | The wait animation of `oo chat` |
| `animation_interval_ms` | `150` | Time between two frames, 50 to 1000 |
| `animation_delay_ms` | `400` | Wait before the first frame, 100 to 5000 |
| `animation_stop_ms` | `100` | Longest the chat waits to erase a frame, 10 to 1000 |

`oo config set` refuses by name a value it cannot read -- an animation
value outside its range, a switch that is not true or false (yes/no,
on/off and 1/0 are read too), a timeout that is not a positive whole
number of seconds, an output format it does not know -- and leaves the
file as it was; it refuses as well to edit a file that is not a mapping of
settings. It writes what the file already holds plus the key it was given:
`NO_COLOR`, `--no-color`, `--api-url` and `OO_API_URL` change a run, never
the file, and `oo config reset` writes the defaults whatever the
environment says. In the file, every key is read alone: a value that
cannot be read falls back to its own default and leaves the others as
they are, and an unreadable `animations` is off.

| Subcommand | Description |
|------------|-------------|
| (none) | Show current configuration |
| `set KEY VALUE` | Set a configuration value |
| `reset` | Reset all settings to defaults |

Configuration is stored in `~/.config/opti-oignon/cli.yaml`.

## Programs you share with the agent

Two windows of your own machine can be shared with a run whose task you typed.
Neither is offered in Bulbe mode or in a plan, and closing the window ends it.
Both use a socket file of your user, never a port.

**`oo terminal [-d FOLDER] [--window]`** shares one terminal (`--window` opens
it in Alacritty). It needs the built program (`scripts/build_oo_code.sh`).
Each command is read before it is shown to you:

| What it is | What it needs |
|------------|---------------|
| Known readers only, such as `ls` or `cat` | `y` |
| Deletes, writes, may reach the network, may read a secret or outside the folder (through a link too), or is not known | The code of four digits shown beside its reasons and targets |
| Deletes by pattern or outside the folder, runs a download, asks for the machine's rights, would outlive the command, or cannot be read as written | Refused; you can type it yourself elsewhere |

What a command wrote goes to the model only on a second yes. A command has no
terminal to ask a password on, and ends after two minutes, with whatever it
started. The examination
reads the command, not the inside of a program or script it starts: that is
why those always need the code.

**Blender**: install `opti_oignon/bridges/blender_oo.py` as an add-on, then
press "Share with the agent" in the sidebar (N). Simple actions are shown in
words; a script is opened whole in the text editor, since it can do anything
you can. "Allow every simple action" never covers a script or a deletion. An
answer is to the request shown: one that took its place, or a script changed
in the editor, is shown again first.
