"""The long documents of a project, worked on: read and saved in the projects' store, their sections written by a
model on a thread of its own, one job at a time, with the passages the project's search gives.

A section's text is written over the document as it stands when the model ends: what the person changed meanwhile
stays, and a section they changed themselves keeps their words, said. The model's plan is given back as operations and
applied by nobody but the person."""
import json
import logging
import pathlib
import threading
import time

from . import leaf, plan, proofs, recall, support

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

logger = logging.getLogger(__name__)

PASSAGE_TOKENS = 7000               # what a section's passages may take, asked of the project's search
ANSWER_TOKENS = 4096                # what a section, or a plan, may take
LOOK_S = 1.0                        # a job looks again whether its document is still there
TRIES = 5                           # a save refused because the document moved is done again over it


class Missing(LookupError):
    """No such document in this project."""


class Moved(RuntimeError):
    """The document is no longer at the revision the caller read."""


class Busy(RuntimeError):
    """A job is running already."""


class Unsearched(RuntimeError):
    """The project's files could not be searched: why."""


# -- Reading and saving ----------------------------------------------------------------------------------------------


def record(store, project_id, document_id):
    """What the store keeps of a document; ``Missing`` when the project holds no such one."""
    found = store.get_document(document_id)
    if found is None or found["project_id"] != project_id:
        raise Missing("No such document in this project")
    return found


def opened(store, project_id, document_id):
    """``(record, document)``; ``Missing``, or ``plan.Refused`` when what is kept is no document."""
    held = record(store, project_id, document_id)
    try:
        return held, plan.checked(json.loads(held["body"]))
    except ValueError as why:
        raise plan.Refused(f"the document kept cannot be read: {why}") from None


def saved(store, held, document, change=True):
    """``document`` saved over the record ``held``: its new revision. ``change`` False when no word of it moved: there
    is nothing to put back."""
    revision = store.save_document(held["id"], held["revision"], document["title"], _json(document), change=change)
    if revision is None:
        raise Moved("The document changed since it was read")
    return revision


def _json(document):
    return json.dumps(document, ensure_ascii=False, separators=(",", ":"))


def made(store, project_id, title, brief):
    """A new document of the project: its record."""
    document = plan.new(title, brief)
    if not document["title"]:
        raise plan.Refused("the document has no title")
    return store.add_document(project_id, document["title"], _json(document))


def view(store, project_id, document_id):
    """A document as a page shows it: its record, the document, its sections' numbers, the order to write them in, and
    what each sentence stands on."""
    held, document = opened(store, project_id, document_id)
    return {**{key: value for key, value in held.items() if key != "body"}, "document": document,
            "numbers": plan.numbers(document), "order": plan.order(document), "counts": plan.counts(document),
            "states": {name: [plan.state(one) for one in block["sentences"]] for name, block in document["blocks"].items()}}


def changed(store, project_id, document_id, revision, change):
    """The document with ``change(document)`` saved, if it still is at ``revision``."""
    held, document = opened(store, project_id, document_id)
    if held["revision"] != revision:
        raise Moved("The document changed since it was read")
    after = change(document)
    if after != document:
        saved(store, held, after)


def stepped(store, project_id, document_id, revision, by):
    """The text before the last change put back (``by`` -1), or that change again (1); whether there was one. A source
    seen lost since stays lost: the files did not go back with the text. One the document no longer held is looked for
    now. No name given since is given again."""
    held, document = opened(store, project_id, document_id)
    if held["revision"] != revision:
        raise Moved("The document changed since it was read")
    version = store.document_version(document_id, by)
    if version is None:
        return False
    seen = {(source["file"], source["said"]): source["lost"] for block in document["blocks"].values()
            for one in block["sentences"] for source in one["supports"]}
    after = plan.checked(json.loads(version["body"]))
    for block in after["blocks"].values():
        for one in block["sentences"]:
            for source in one["supports"]:
                source["lost"] = seen.get((source["file"], source["said"]), source["lost"])
    if any((source["file"], source["said"]) not in seen for block in after["blocks"].values()
           for one in block["sentences"] for source in one["supports"]):
        after = support.follow(after, reader(store, project_id, after))[0]
    after["next"] = max(after["next"], document["next"])
    if store.step_document(document_id, revision, by, after["title"], _json(after)) is None:
        raise Moved("The document changed since it was read")
    return True


def _following(document, after, section, paragraphs):
    """``document`` with ``paragraphs`` put after the block ``after`` of ``section``, in their order."""
    return plan.apply(document, [{"op": "add_block", "in": section, "after": f"@{number}" if number else after,
                                  "sentences": sentences} for number, sentences in enumerate(paragraphs)])[0]


def retold(document, block, text):
    """``document`` with the words of ``block`` replaced by a person's: a sentence left as it was, or only reworded,
    keeps its sources; what an empty line parts is a paragraph more. No words, and the block goes."""
    if block not in document["blocks"]:
        raise plan.Refused(f"no block is named {str(block)[:40]!r}")
    paragraphs = support.retold(document["blocks"][block]["sentences"], text)
    if not paragraphs:
        return plan.apply(document, [{"op": "remove_block", "id": block}])[0]
    after = plan.apply(document, [{"op": "replace_block", "id": block, "sentences": paragraphs[0]}])[0]
    return _following(after, block, plan.homes(after)[block], paragraphs[1:])


def told(document, section, text):
    """``document`` with a person's words put at the end of ``section``, a paragraph or several."""
    paragraphs = support.retold([], text)
    if not paragraphs:
        raise plan.Refused("there are no words to add")
    return _following(document, (document["sections"].get(section, {}).get("blocks") or [None])[-1], section, paragraphs)


def owned(document, block, at, own):
    """``document`` with a sentence that has no source said to be the person's own, or no longer."""
    sentences = [dict(one) for one in document["blocks"].get(block, {"sentences": ()})["sentences"]]
    if not 0 <= at < len(sentences) or sentences[at]["supports"]:
        raise plan.Refused("no sentence without a source is there")
    sentences[at]["own"] = own
    return plan.apply(document, [{"op": "replace_block", "id": block, "sentences": sentences}])[0]


# -- The project's files ---------------------------------------------------------------------------------------------


def _reading(model):
    """The project's search asks its own questions of ``model`` too, which is loaded to write."""
    from ..mycelium import bridge

    return bridge.read_by(model)


def passages(project_id, query):
    """The passages the project's search gives for ``query``, as a chat's turn is given them; ``Unsearched`` when it
    gives none because it could not look."""
    from .. import quotations
    from ..project_context import project_context_builder

    context = project_context_builder.build_context(project_id, query, budget_tokens=PASSAGE_TOKENS)
    starts = getattr(context, "passage_starts", None) or []
    held = quotations.labels(context.context_text, starts) if starts else None
    found = quotations.given([{"role": "user", "content": context.context_text}], held) if held else []
    said = getattr(context, "said", "")
    if not found and said:
        raise Unsearched(f"The project's files could not be searched: {said}")
    return found


def reader(store, project_id, document):
    """``read_file(name)`` for ``support.follow``: a file's text as its passages are read from it, '' when the project
    has no such file any more, None when it is there twice or cannot be read. A document the knowledge base served
    without its lines is not looked into: its text was drawn another way."""
    from ..mycelium import pages

    named, unlined = {}, {source["file"] for block in document["blocks"].values() for one in block["sentences"]
                          for source in one["supports"] if not source["first"]}
    for file in store.list_files(project_id):
        # A passage of the knowledge base names the file as it is stored.
        for name in {file.filename, pathlib.PurePath(file.file_path).name}:
            named.setdefault(name, []).append(file.id)

    def read_file(name):
        held, kind = named.get(name, ()), pages.kind_of(name)
        if not held:
            return ""
        if len(held) != 1 or (kind and name in unlined):
            return None
        data = store.read_file_content(held[0])
        if data is None:
            return None
        return pages.text_of(data, kind) if kind else data.decode("utf-8")

    return read_file


def _liner(store, project_id, document):
    """``lines(name)`` for ``proofs.units``: the lines of a file of text, each read once; None for one whose text is
    drawn (a PDF, a word processor's), missing, there twice, or that cannot be read."""
    from ..mycelium import pages

    known, read = {}, None

    def lines(name):
        nonlocal read
        if name not in known:
            known[name] = None
            try:
                if not pages.kind_of(name):
                    read = read or reader(store, project_id, document)
                    known[name] = (read(name) or "").split("\n") or None
            except (OSError, ValueError, AttributeError):
                logger.debug("a file's lines could not be read: its passages' edges are left out")
        return known[name]

    return lines


def followed(store, project_id, document_id):
    """Every source sentence looked for in the project's files now, and the document saved with what was found: the
    report of ``support.follow``, with the files no longer in the project (``absent``), the sections that hold a
    sentence newly lost and those above them."""
    for _ in range(TRIES):
        held, document = opened(store, project_id, document_id)
        read_file, absent = reader(store, project_id, document), []

        def look(name, read_file=read_file, absent=absent):
            text = read_file(name)
            if text == "":
                absent.append(name)
            return text

        after, report = support.follow(document, look)
        try:
            if after != document:
                saved(store, held, after, change=False)
        except Moved:
            continue
        lost, above = support.touched(after, [one[0] for one in report["lost"]])
        return {**{key: len(report[key]) for key in ("moved", "lost", "found")}, "checked": report["checked"],
                "gone": report["gone"], "absent": absent, "unread": report["unread"], "sections": lost, "above": above}
    raise Moved("The document keeps changing")


def clashes(store, project_id, document_id):
    """The document's sentences that do not say the same of one thing (``recall.clashes``), read as it is now:
    ``{revision, clashes, whole}``; ``whole`` False when it was too long to be compared all through."""
    held, document = opened(store, project_id, document_id)
    found, whole = recall.clashes(document)
    return {"revision": held["revision"], "clashes": found, "whole": whole}


# -- The model -------------------------------------------------------------------------------------------------------


def speaker(model, stopped):
    """``say(messages, tokens)`` for the model named: its text, in a context that holds the whole request, or an error;
    ``say.cut`` is whether the last answer ended at its limit. An answer of a few ``tokens`` is always the same."""
    from ..inference_backend import CallStoppedError, InferenceBackend, turn_call
    from ..registry_clients import backend_for
    from ..tool_executor import _tokens_sent, _with_context

    def engine():
        backend = backend_for(model)
        if backend is None:
            raise RuntimeError("no engine answers for this model")
        return backend

    def chances(messages, among):
        """The chance of each word ``among`` to open the answer; None where the engine does not say."""
        backend = engine()
        if not isinstance(backend, InferenceBackend):
            return None
        with _with_context(model, messages, {"temperature": 0.0, "num_predict": 1}) as admitted, turn_call(think=False, stopped=stopped):
            need = _tokens_sent(messages, {}) + 1
            if (admitted.get("num_ctx") or need) < need:
                raise RuntimeError(f"the model has {admitted['num_ctx']} tokens of context here, less than a section needs")
            try:
                return backend.chances(model, messages, among, {**admitted, "num_ctx": admitted.get("num_ctx") or need})
            except CallStoppedError:
                return None

    def say(messages, tokens=None):
        room = tokens or ANSWER_TOKENS
        backend = engine()
        options = {"temperature": 0.0, "seed": 0, "num_predict": room} if tokens else {
            "temperature": 0.2, "num_predict": room}
        said, need, say.cut = [], _tokens_sent(messages, {}), False
        with _with_context(model, messages, options) as admitted:
            if not admitted.get("num_ctx"):
                # Nobody said a context: the engine's own would drop the start of the request without a word.
                admitted = {**admitted, "num_ctx": need + room}
            if admitted["num_ctx"] < need + room // 4:
                raise RuntimeError(f"the model has {admitted['num_ctx']} tokens of context here, less than a section needs")
            try:
                with turn_call(think=False, stopped=stopped):
                    for piece in backend.stream(model=model, messages=messages, options=admitted):
                        if stopped():
                            break
                        said.append(getattr(piece, "content", "") or "")
                        ended = getattr(piece, "extra", None) or {}
                        say.cut = ended.get("done_reason") == "length" or (ended.get("eval_count") or 0) >= room
            except CallStoppedError:
                pass
        return "".join(said)

    say.cut, say.chances = False, chances
    return say


def _words(document, name):
    """What a person may have changed in the section ``name``: its blocks, their words and what is said to need none."""
    return [(block, [(one["text"], one["own"]) for one in document["blocks"][block]["sentences"]])
            for block in document["sections"][name]["blocks"]]


def _halted():
    """Whether the emergency stop is on, then what it last did: another object after each stop and each resume."""
    from .. import emergency_stop

    now = emergency_stop.status()
    return now["stopped"], now["last_stop"], now["last_resume"]


class Desk:
    """The one job at a time: a plan proposed, or sections written. ``job()`` is what a page is shown of it. A stop, an
    emergency stop even resumed since, or the document gone (with its project or alone) ends it."""

    def __init__(self, find=passages, speak=speaker, halted=_halted):
        self._find, self._speak, self._halted = find, speak, halted
        self._lock, self._stop, self._job, self._thread = threading.Lock(), threading.Event(), None, None
        self._project = ""

    def job(self, document_id):
        """The last job of this document: ``{kind, state, section, done, total, reports, operations, said,
        unread}``, ``unread`` the project's files that are not indexed; None."""
        with self._lock:
            return json.loads(json.dumps(self._job[1])) if self._job and self._job[0] == document_id else None

    def running(self):
        """The job at work: ``{project, document, kind, done, total, stopping}``; None when there is none."""
        with self._lock:
            if not self._job or self._job[1]["state"] != "running" or not self._job[0]:
                return None
            return {"project": self._project, "document": self._job[0], "stopping": self._stop.is_set(),
                    **{key: self._job[1][key] for key in ("kind", "done", "total")}}

    def busy(self):
        """Whether a job is running."""
        with self._lock:
            return bool(self._job and self._job[1]["state"] == "running")

    def stop(self, document_id):
        """Ask this document's job to end; whether one was running."""
        with self._lock:
            running = bool(self._job and self._job[0] == document_id and self._job[1]["state"] == "running")
            if running:
                self._stop.set()
            return running

    def forget(self, document_id):
        """A document goes: its job ends, and nothing of it is kept."""
        self.stop(document_id)
        with self._lock:
            if self._job and self._job[0] == document_id:
                self._job = ("", self._job[1]) if self._job[1]["state"] == "running" else None

    def wait(self, seconds=None):
        """The running job ended, or ``seconds`` passed."""
        thread = self._thread
        if thread is not None:
            thread.join(seconds)

    def used(self, document_id, operations):
        """The plan a job proposed was made the document's: it is not proposed again."""
        with self._lock:
            if self._job and self._job[0] == document_id and self._job[1]["operations"] == operations:
                self._job[1]["operations"] = []

    def _start(self, store, project_id, document_id, kind, total, work):
        with self._lock:
            if self._job and self._job[1]["state"] == "running":
                raise Busy("The model is already writing: wait for it, or stop it")
            stop = self._stop = threading.Event()
            job = {"kind": kind, "state": "running", "section": "", "done": 0, "total": total, "reports": {},
                   "operations": [], "said": "", "unread": 0}
            self._job, self._project = (document_id, job), project_id

        began, looked = self._halted(), [time.monotonic()]

        def there():
            try:
                return any(one["id"] == document_id for one in store.list_documents(project_id))
            except Exception:  # noqa: BLE001 - a store that cannot be read now says nothing of the document
                return True

        def stopped():
            if not stop.is_set():
                now = self._halted()
                if now[0] or any(one is not other for one, other in zip(now[1:], began[1:], strict=True)):
                    stop.set()
                elif time.monotonic() - looked[0] >= LOOK_S:
                    looked[0] = time.monotonic()
                    if not there():
                        stop.set()
            return stop.is_set()

        def run():
            state, said = "done", ""
            try:
                work(stopped, lambda **told: self._tell(job, told))
                state = "stopped" if stopped() else "done"
            except (plan.Refused, Missing, Unsearched) as why:
                state, said = "failed", str(why)
            except Exception as exc:  # noqa: BLE001 - said on the page, whatever it is
                logger.warning("a long document's job failed", exc_info=True)
                state, said = "failed", f"{type(exc).__name__}: {str(exc)[:300]}"
            self._tell(job, {"state": state, "section": "", **({"said": said} if said else {})})
            if not there():
                self.forget(document_id)

        self._thread = threading.Thread(target=run, name="long-writing", daemon=True)
        self._thread.start()

    def _tell(self, job, told):
        with self._lock:
            job["reports"].update(told.pop("reports", {}))
            job.update(told)

    def propose(self, store, project_id, document_id, model):
        """A plan asked of ``model`` from the document's title and brief: the job's ``operations``, applied by none."""
        _record, document = opened(store, project_id, document_id)
        asked = "\n\n".join(part for part in (document["title"], document["brief"]) if part)

        def work(stopped, tell):
            try:
                with _reading(model):
                    given = self._find(project_id, asked)
            except RuntimeError:
                # A plan can be made without the files; writing from them will say why they cannot be searched.
                logger.warning("the plan is made without the project's files", exc_info=True)
                given = []
            operations = leaf.propose(asked, self._speak(model, stopped), given) if not stopped() else []
            if not stopped():
                tell(operations=operations, done=1, **({} if operations else {"said": "The model gave no plan"}))

        self._start(store, project_id, document_id, "plan", 1, work)

    def write(self, store, project_id, document_id, model, section=None):
        """One section written, over its text if it has some; without ``section``, each leaf that has none, in the
        order they need each other."""
        _record, document = opened(store, project_id, document_id)
        if section is None:
            names = [name for name in plan.order(document) if not document["sections"][name]["blocks"]]
        else:
            names = [name for name in plan.order(document) if name == section]
        if not names:
            raise plan.Refused("there is no section to write" if section is None else
                               f"no section with no other inside is named {str(section)[:40]!r}")

        files = store.list_files(project_id)
        unread = sum(not file.indexed for file in files)
        if files and unread == len(files):
            raise plan.Refused("None of the project's files is indexed yet: index them on the project's page first")

        def work(stopped, tell):
            tell(unread=unread)
            say = self._speak(model, stopped)
            for done, name in enumerate(names):
                if stopped():
                    return
                tell(section=name, done=done)
                with _reading(model):
                    report = self._section(store, project_id, document_id, name, say, stopped, section is None)
                if report is not None:
                    tell(reports={name: report})
            if not stopped():
                tell(done=len(names))

        self._start(store, project_id, document_id, "write", len(names), work)

    def _section(self, store, project_id, document_id, name, say, stopped, empty):
        """The report of a section written, with ``said`` when it was not; None when it was stopped. ``empty``: it was
        asked for because it had no words, and those it has since are the person's."""
        _record, document = opened(store, project_id, document_id)
        section = document["sections"].get(name)
        if section is None or section["children"]:
            return {"said": "gone"}
        if empty and section["blocks"]:
            return {"said": "changed"}
        held = _words(document, name)
        given = []

        def find(question):
            found = self._find(project_id, question)
            given.extend(one for one in found if one not in given)
            return found

        def look(word):
            try:
                return self._find(project_id, word)
            except Unsearched:
                return None         # not found, or not looked for: the word is not said to be in no file

        operations, report = proofs.write(document, name, find, say, stopped, look, _liner(store, project_id, document))
        code = [] if any(proofs.reads(one) for one in given) else given
        if not operations and code and not stopped():
            # Its files are code, which has no sentences to choose from.
            operations, report = leaf.write(document, name, code, say, stopped)
        if stopped():
            return None
        if not given:
            return {"said": "no_passage"}
        if not operations:
            return {**report, "said": "nothing" if code else "mute" if report["mute"] else "no_answer"}
        for _ in range(TRIES):
            kept, now = opened(store, project_id, document_id)
            if name not in now["sections"] or now["sections"][name]["children"]:
                return {"said": "gone"}
            if _words(now, name) != held:
                return {"said": "changed"}
            try:
                saved(store, kept, plan.apply(now, operations)[0])
                return {**report, "said": ""}
            except Moved:
                continue
        return {"said": "changed"}


desk = Desk()
