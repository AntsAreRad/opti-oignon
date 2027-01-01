# Chat

## Sending messages

Type your message in the input area and press `Ctrl+Enter` to send.
Responses stream in real time via WebSocket.

The chat interface supports:

- **Markdown rendering** of replies: headings, lists and task lists,
  quotes, tables, links and code blocks. Your own messages are shown as you
  typed them. Raw HTML in a reply is shown as text, images are never
  loaded (a reply shows "Image: alt (url)"), and links open in a new tab.
- **Code blocks** with their language, keywords and defined names coloured
  for Python, JavaScript and TypeScript, Rust, shell and SQL, and a Copy
  button in each block
- **Long messages** collapse: a long reply shows its first whole blocks, a
  long message of yours its first lines, each with "Show the rest"
- **Multi-turn conversations** with full history context
- **Conversation branching** -- fork a conversation at any message to
  explore alternative paths: select the message, then fork it from the
  branch explorer above the thread


## Questions before a search

In Daily mode, a call that would send words you did not type out of the
machine waits for your yes: a search the model words its own way, or words
it read in a page, a file or a tool result. The question stands in the
conversation, under your message, and in the approval drawer; both show the
call as it would run, each value whole with where it came from. A call
whose every value is one you typed, whole, or the tool's own default goes
without a question. A no, or no answer
within 30 seconds, refuses the call, and the reply goes on without tools
for the rest of that turn. The network policy that asks is
`ask_unendorsed`, in `config/provenance.yaml`; `refuse_unendorsed` refuses
such calls without asking, and `free` sends them unasked.


## Stopping a reply

Stop ends this conversation's reply and nothing else. Replies in other
conversations, and requests from a paired phone, go on.

- The reply on screen stops at once. The reasoning, consensus,
  self-correction and tool stages stop before their next model call. With
  Ollama, the call in flight is closed at the next words the model
  writes, and Ollama stops working on it; while the model loads or reads,
  nothing is written and the stop waits. On another engine a call in
  flight is not cut short: the stop takes effect when it returns.
- What was written stays on the page, marked stopped, and is not saved:
  a reload loses it. "Ask again" sends the same question again.
- The coding agent stops between phases and never writes files from a
  stopped reply. A test command already running finishes. The turn is
  recorded as stopped, with the files it wrote. A new `/code` message in
  the same conversation waits until the previous one has stopped. A reply
  that has no conversation does not run the coding agent.
- A tool waiting for your approval -- every tool call in Bulbe mode, and in
  Daily a network call carrying words you did not type -- is denied and
  withdrawn from the approval list when its reply is stopped, and an
  approval given after the Stop does not run the tool.
- Tools that already ran stay in the conversation's tool history, so the
  next reply knows what they did.
- Closing the tab stops the reply as Stop does.
- A stopped reply is not saved; the page keeps the partial text. Two
  exceptions remain: in self-correction, the first draft, written before
  the correction starts and not shown, is saved even when the correction
  is stopped; in a pipeline of several steps, each step that finished
  before the Stop keeps its output.
- The emergency stop still stops everything at once.


## Pipelines

Opti-Oignon routes each query through one of nine pipeline types,
selected automatically based on query analysis:

- **Direct** -- simple question-answer, single model call
- **Chain-of-thought** -- step-by-step reasoning before answering
- **Tools** -- function calling with sandboxed filesystem tools
- **Think+tools** -- reasoning followed by tool use
- **Code verification** -- generates code then validates it
- **Web search** -- augments the response with web results. The query
  goes through the ddgs package, which sends it to Wikipedia and to one
  or more search engines it picks at random. The results reach the model
  wrapped as untrusted data, in front of your question, never in a system
  message. It sends the words you typed and nothing else; words you pasted,
  or a hook's rewrite of yours, wait for your yes first. Refused in Bulbe
  mode and while the search kill switch is engaged.
- **Reasoning** -- advanced strategies (Decompose-and-Solve,
  Tree-of-Thought, Self-Consistency)
- **Consensus** -- multiple models vote on the best answer
  (Best-of-N, Weighted Vote, LLM Merge)
- **Self-correction** -- iterative refinement loop

The pipeline is shown in the response header. The pipelines themselves
are managed in the chat's **Pipelines** panel.


## Questions with something to compute

Models count badly, small ones most of all. When a message gives figures
and asks for a result, the model first writes a short program from them;
it runs in a sandbox with no network and none of your files, and the
answer is written with its output in view. The card **Worked out by a
program** shows the program and what it printed. If the answer still
gives other figures, what was printed is added under it. This adds a
few seconds to such a question, and none to the others; turn it off with
**Work answers out with a program** in Preferences, under Chats.


## Smart routing

The smart router selects which model handles each query. It considers:

- **Capability profiles** -- 15+ numeric dimensions per model (coding,
  math, creativity, reasoning, etc.)
- **Context window** -- ensures the conversation fits the model's limit
- **Model health** -- excludes slow or unresponsive models
- **Learned preferences** -- ML-based routing trained on your feedback
  history (thumbs up/down)

In Balanced and Power presets, routing enables **cascading inference**:
a fast small model handles simple queries, and only complex ones are
escalated to larger models.


## Coding agent

For code-related tasks, Opti-Oignon can activate its autonomous coding
agent. The agent operates in a sandboxed environment and follows this
loop:

1. Plans the task based on your request
2. Generates code
3. Runs tests in the sandbox
4. Auto-fixes failures (up to a configurable retry limit)
5. Presents unified diffs for your review

The apply phase always requires explicit human approval. No code
changes reach your filesystem without your confirmation.

Working memory persists context across steps, and cascading
auto-escalates to stronger models on repeated failures.


## Conversation management

- **New chat:** `Ctrl+N`
- **Search chats, pages, commands and settings:** `Ctrl+K` (the command
  palette; the sidebar's Search opens it too)
- **Export conversation:** `Ctrl+Shift+E`
- **Toggle sidebar:** `Ctrl+B`

Conversations are stored locally in SQLite (encrypted with SQLCipher
when available). You can export and import conversations via the
backup system (Workshop > Devices and copies > Backup & restore, or the `oo backup`
CLI).

Deleting a conversation from the app stops its live replies -- even when
the deletion is then refused --, removes its messages and forgets what
the platform drew from it: the onion memory's copy, the facts the model
drew from it -- by the extraction you asked of it, or by the automatic
capture --, its branches and their turns, the facts proposed in it, the
feedback given in it, what the semantic cache kept of it, under the
global scope too, the answers the response cache kept of it, its links
to projects -- the outputs it gave stay with the project --, the
artifacts, tool calls, coding session and code sandbox the process held
of it, the workspace bound to it (the workspace stays yours), the words
of the commands its sandboxes ran -- the sandbox's audit keeps the
record of what ran, without them --, with the sync package every version
of it the change feed kept -- erased before the deletion's commit, so
its words leave this device even when the tombstone that tells the
paired devices cannot be written, and then they are not told --, and the
agent runs it started. While another process writes to the conversation
store, the deletion fails before anything is forgotten. What the
databases delete is overwritten, whichever write freed it, and the
write-ahead logs that held its words are emptied (a read in progress
keeps one until the next deletion); the run journal writes its days
again without the conversation's runs. Within the process, the stores
then refuse anything new about the conversation, a write already on its
way included, and its tool calls are no longer recorded; a coding
session a reply that outlived the deletion opens again expires with its
sandbox; another process sharing the stores is not held back. A store
that keeps the conversation's words and cannot forget -- locked by
another process, or not opened -- refuses the deletion and names itself;
the conversation stays, every store takes its writes again -- what a
store had already forgotten is not brought back --, and a deletion asked
again finishes the work. A conversation that comes back under its id, a
peer's later edit winning over its deletion, is taken again by every
store. The facts you made yours stay: written by hand, asked of the
agent, a proposal you accepted, or a fact drawn from it that you wrote
again, edited or confirmed; so do the facts of the memory store of
earlier versions, and those the automatic capture kept before it said
which conversation it drew from -- where they came from is not known.
The sandbox's audit is asked by the process that runs the sandbox, the
server: a deletion from another process leaves it, and a session that
ran for no conversation (an agent run's tools) keeps its commands whole.
The images and PDFs a run of code writes (the code execution outputs)
are kept by the conversation the code panel is open on when it runs,
and go with that conversation, overwritten, then removed, together with
those of runs that kept no conversation -- a panel open on no
conversation or on one this server no longer holds, and runs of an
older version, its checks of an answer's code among them -- whose
conversation is not known. A check of an answer's code keeps none:
its result names no file, and its images go with the check's sandbox.
A run another process makes for a conversation while it is deleted may
still keep its files: the deletion is told to this process only. When
the outputs cannot be removed, the deletion is refused and says so. The
account wipe of a single-user install empties them all; on an install
of several users it names them, kept by conversation, not by user. The
files copied out of a sandbox on purpose (the sandbox's exports) are
kept by no conversation: a deletion leaves them, and the account wipe
names them.
A conversation an older version deleted keeps what these stores drew
from it, its words perhaps still in their free pages: nothing sweeps
them yet.

A turn asked while the inference engine cannot be reached is not sent,
and kept nowhere: ask it again once the engine is back.


## Memory

The memory panel lists the facts the assistant keeps about you; each
turn's memory block is composed from them alone. Deleting a fact moves
it to the trash: it leaves the window at once, and the panel's trash
shows it with the day it is erased, until you restore it. After 30 days
(`trash_days` in `opti_oignon/config/memory.yaml`) it is erased for
good: its text overwritten, and paired devices told. A fact in the trash
is restored before it is edited. You can erase a fact in the trash at
once, or empty the trash; Clear all moves every fact to the trash. A
fact deleted more than 30 days before this version is erased at its
first start.

The memory store of earlier versions (`memories.db`) is moved into the
facts at the first start, and then emptied: a fact deleted since never
comes back from it. A fact that store kept out of service lands in the
trash, unless that store also kept it in service, or you confirmed it as
yours since.


Within a conversation, the onion memory keeps the thread. What was said
stays word for word in the model's window while there is room, and the
window grows with the conversation, up to 32768 tokens; past that, the
oldest turns are summed up, and looked up again when a question needs
them. A document you attach or paste is given whole when it fits, and so
is a long message; past that, the model is shown the parts your question
is about, and told so. To turn it off, write `onion: {enabled: false}` in `opti_oignon/config/local.yaml`.

## Conversation branches

Fork any conversation at a specific message to explore alternative
responses without losing the original thread: select the message, then
use Fork in the branch explorer above the thread. Branches are listed
there and can be merged or deleted independently.
