"""Contracts of a file's way to an answer: added, named, and read by a turn that has tools.

  * FC1 -- a tool turn this executor lays itself reads the conversation's project: one message before the question,
    told to the run, carried by the answer's label; a conversation of no project keeps its messages as they were;
  * FC2 -- a file added with others keeps its own name, two of one name included, and never leaves its folder;
  * FC2b -- the copies an upload leaves in the temporary folder go when its job ends, however it ends;
  * FC3 -- a job that ended says what was added, and why a file was left out is said in words;
  * FC4 -- Enter confirms a dialog of several fields.
"""
import asyncio
import importlib
import re
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_navigation_contracts as _nav  # noqa: E402
from _frontend import REPO, run_ts, ssr  # noqa: E402

BUDGET_S = {
    "test_fc1_a_tool_turn_reads_the_project": 2.0,
    "test_fc1c_the_passages_need_no_trigger": 2.0,
    "test_fc1d_the_answer_keeps_what_its_own_pass_read[0-5-5]": 2.0,
    "test_fc1d_the_answer_keeps_what_its_own_pass_read[1-5-5]": 2.0,
    "test_fc1d_the_answer_keeps_what_its_own_pass_read[1-0-2]": 2.0,
    "test_fc1d_the_answer_keeps_what_its_own_pass_read[0-0-0]": 2.0,
    "test_fc1b_without_a_project_nothing_changes[no-project]": 2.0,
    "test_fc1b_without_a_project_nothing_changes[unread]": 2.0,
    "test_fc2_a_file_keeps_its_name": 2.0,
    "test_fc2b_no_copy_is_left[whole]": 2.0,
    "test_fc2b_no_copy_is_left[no-store]": 2.0,
    "test_fc2b_no_copy_is_left[raises]": 2.0,
    "test_fc2c_a_job_that_never_starts_leaves_no_copy[engine]": 2.0,
    "test_fc2c_a_job_that_never_starts_leaves_no_copy[create]": 2.0,
    "test_fc2c_a_job_that_never_starts_leaves_no_copy[start]": 2.0,
    "test_fc3_the_end_of_a_job_in_words": 2.0,
    "test_fc3b_the_card_and_its_dismissal": 2.0,
    "test_fc4_enter_confirms_a_dialog_of_several_fields": 2.0,
}

_LIB = "frontend/src/lib"
_LABEL = (["file"], ["file:abc"])


class _Tools:
    """A tool executor that keeps what it was handed and answers in one piece."""

    def __init__(self):
        self.handed = []

    def stream_with_tools(self, **kwargs):
        self.handed.append(kwargs)
        yield "Odile"
        return SimpleNamespace(tool_calls=[], response="Odile", verification_hints=0)


def _asked(monkeypatch, part):
    agentic = importlib.import_module("opti_oignon.agentic_executor")
    tools, asked = _Tools(), []

    def compose(question, conversation, on_status, results, answer_model=None, always=False):
        asked.append((question, conversation, answer_model, always))
        if isinstance(part, Exception):
            raise part
        if part is not None:
            results["project_context"] = {"source": "mycelium", "passages": 1}
        return part

    engine = agentic.AgenticExecutor(executor=SimpleNamespace(_project_part=compose), tool_executor=tools)
    before = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    monkeypatch.setattr(engine, "_get_conversation_context", lambda conversation: list(before))
    monkeypatch.setattr(engine, "_journal_switch", lambda conversation: False)
    saved = []
    monkeypatch.setattr(engine, "_save_to_conversation", lambda *args, **kwargs: saved.append(args))
    turn = agentic._Turn()
    said = "".join(engine._execute_tools_pipeline("who?", SimpleNamespace(model="m"), "c1", None, turn=turn))
    assert said == "Odile" and saved[0][:2] == ("c1", "who?"), "the question is stored as it was asked"
    return tools.handed[0], before, turn.results, asked


def test_fc1_a_tool_turn_reads_the_project(monkeypatch):
    handed, before, results, asked = _asked(monkeypatch, ("\n\n<untrusted>the key: Odile</untrusted>", _LABEL))
    assert asked == [("who?", "c1", "m", True)]
    assert handed["message"] == "who?"
    assert handed["conversation_messages"] == [*before, {"role": "user", "content": "<untrusted>the key: Odile</untrusted>"}]
    assert results["project_context"]["passages"] == 1
    assert results["context_label"] is not None and "file" in results["context_label"][0], results["context_label"]
    code = (REPO / "opti_oignon/agentic_executor.py").read_text(encoding="utf-8")
    assert code.count("conv_messages += self._project_messages(") == 2, "with or without thinking first"


def test_fc1c_the_passages_need_no_trigger(monkeypatch):
    """The real composer: a question that shares no word with the files' key terms still reads the passages."""
    executor = importlib.import_module("opti_oignon.executor")
    context = SimpleNamespace(context_text="the key: Odile", chunks_used=1, total_tokens_estimate=4, source="rag", said="")
    bare = SimpleNamespace(context_text="rules", chunks_used=0, total_tokens_estimate=1, source="", said="")
    monkeypatch.setattr(executor, "PROJECT_CONTEXT_AVAILABLE", True)
    monkeypatch.setattr(executor, "_project_store", SimpleNamespace(get_project_for_conversation=lambda _c: "p"))
    monkeypatch.setattr(executor, "_trigger_detector", SimpleNamespace(detect=lambda *_a, **_k: SimpleNamespace(relevant=False)))
    monkeypatch.setattr(executor, "_project_context_builder", SimpleNamespace(
        available=True, build_context=lambda *_a, **_k: context, build_system_instructions_only=lambda _p: bare))
    engine = object.__new__(executor.Executor)
    for always, words, passages in ((True, "the key: Odile", 1), (False, "rules", 0)):
        results = {}
        text, _label = engine._project_part("who holds the shed key?", "c1", lambda _s: None, results, always=always)
        assert words in text and results["project_context"]["passages"] == passages, (always, text, results)


@pytest.mark.parametrize("calls, first, kept", ((0, 5, 5), (1, 5, 5), (1, 0, 2), (0, 0, 0)))
def test_fc1d_the_answer_keeps_what_its_own_pass_read(monkeypatch, calls, first, kept):
    agentic = importlib.import_module("opti_oignon.agentic_executor")

    class First:
        def execute(self, run=None, **_kwargs):
            run.results["project_context"] = {"passages": first}
            yield "thought"

        def _project_part(self, _q, _c, on_status, results, answer_model=None, always=False):
            results["project_context"] = {"passages": 2}
            on_status("read")
            return "\n\nfiles", _LABEL

    handed, said = [], []

    class Tools:
        should_use_tools = staticmethod(lambda *_a: True)

        def execute_with_tools(self, **kwargs):
            handed.append(kwargs["conversation_messages"])
            return SimpleNamespace(tool_calls=[SimpleNamespace(tool_name="t")] * calls, response="tooled", verification_hints=0)

    engine = agentic.AgenticExecutor(executor=First(), tool_executor=Tools())
    monkeypatch.setattr(engine, "_get_conversation_context", lambda _c: [])
    monkeypatch.setattr(engine, "_journal_switch", lambda _c: False)
    monkeypatch.setattr(engine, "_record_tool_calls", lambda *_a: None)
    monkeypatch.setattr(engine, "_save_to_conversation", lambda *_a, **_k: None)
    monkeypatch.setattr(agentic, "_phase2_tools_armed", lambda *_a: True)
    monkeypatch.setattr(agentic, "_no_answer", lambda *_a: None)
    turn = agentic._Turn()
    answer = "".join(engine._execute_think_tools_pipeline("q", SimpleNamespace(model="m"), "c1", said.append, turn=turn))
    assert ("tooled" in answer) == bool(calls) and handed == [[{"role": "user", "content": "files"}]]
    assert turn.results["project_context"]["passages"] == kept and said == [], (turn.results, said)


@pytest.mark.parametrize("part", (None, RuntimeError("store down")), ids=("no-project", "unread"))
def test_fc1b_without_a_project_nothing_changes(monkeypatch, part):
    handed, before, results, _asked_of = _asked(monkeypatch, part)
    assert handed["conversation_messages"] == before
    assert "context_label" not in results and "project_context" not in results


def test_fc2_a_file_keeps_its_name(monkeypatch, tmp_path):
    routes = importlib.import_module("opti_oignon.api.routes_rag")
    kept, started = [], []

    class Engine:
        def create_batch_job(self, filepaths, collection):
            kept.extend(Path(one) for one in filepaths)
            return SimpleNamespace(job_id="j")

        def start_job(self, job, scratch=None):
            started.append(scratch)
            return True

        get_job = staticmethod(lambda _job: None)

    monkeypatch.setattr(routes, "_get_batch_engine", Engine)
    monkeypatch.setattr(routes, "_job_to_response", lambda job: job)
    monkeypatch.setattr(routes.tempfile, "mkdtemp", lambda prefix: str(tmp_path / "up"))

    def upload(name, text):
        async def read():
            return text
        return SimpleNamespace(filename=name, read=read)

    asyncio.run(routes.ingest_batch([upload("rules.md", b"one"), upload("rules.md", b"two"), upload("../../out.md", b"three"),
                                     upload("C:\\docs\\w.md", b"four"), upload("..", b"five")], "garden"))
    assert [one.name for one in kept] == ["rules.md", "rules.md", "out.md", "w.md"]
    assert [one.read_bytes() for one in kept] == [b"one", b"two", b"three", b"four"]
    assert started == [str(tmp_path / "up")], "the job is told what to clear"
    assert all((tmp_path / "up") in one.resolve().parents for one in kept), kept


@pytest.mark.parametrize("ends", ("whole", "no-store", "raises"))
def test_fc2b_no_copy_is_left(monkeypatch, tmp_path, ends):
    ingest = importlib.import_module("opti_oignon.rag.batch_ingest")
    engine = ingest.BatchIngestEngine(data_dir=tmp_path / "jobs")
    up = tmp_path / "up" / "0000"
    up.mkdir(parents=True)
    (up / "rules.md").write_text("the key", encoding="utf-8")
    read = []

    def files(*_args, **_kwargs):
        read.append((up / "rules.md").read_text(encoding="utf-8"))
        if ends == "raises":
            raise RuntimeError("broken")

    monkeypatch.setattr(engine, "_get_rag_store", lambda: None if ends == "no-store" else SimpleNamespace())
    monkeypatch.setattr(engine, "_run_files", files)
    job = engine.create_batch_job(filepaths=[str(up / "rules.md")], collection="g")
    assert engine.start_job(job.job_id, scratch=str(tmp_path / "up")) is True
    for thread in [one for one in threading.enumerate() if one.name == f"batch-ingest-{job.job_id}"]:
        thread.join(10)
    assert read == ([] if ends == "no-store" else ["the key"]), "gone only once it was read"
    assert not (tmp_path / "up").exists(), "a copy in clear beside an encrypted base"
    folder = tmp_path / "mine"
    folder.mkdir()
    (folder / "a.md").write_text("a", encoding="utf-8")
    job = engine.create_folder_job(folder, collection="g")
    engine.start_job(job.job_id)
    for thread in [one for one in threading.enumerate() if one.name == f"batch-ingest-{job.job_id}"]:
        thread.join(10)
    assert (folder / "a.md").is_file(), "the reader's own folder is never touched"


@pytest.mark.parametrize("breaks", ("engine", "create", "start"))
def test_fc2c_a_job_that_never_starts_leaves_no_copy(monkeypatch, tmp_path, breaks):
    routes = importlib.import_module("opti_oignon.api.routes_rag")

    def broken(*_a, **_k):
        raise RuntimeError("locked")

    engine = SimpleNamespace(create_batch_job=broken if breaks == "create" else lambda **_k: SimpleNamespace(job_id="j"),
                             start_job=broken)
    monkeypatch.setattr(routes, "_get_batch_engine", broken if breaks == "engine" else lambda: engine)
    monkeypatch.setattr(routes.tempfile, "mkdtemp", lambda prefix: str(tmp_path / "up"))

    async def read():
        return b"one"

    with pytest.raises(RuntimeError):
        asyncio.run(routes.ingest_batch([SimpleNamespace(filename="a.md", read=read)], "g"))
    assert not (tmp_path / "up").exists()


def test_fc3_the_end_of_a_job_in_words():
    run_ts({"OO_WORDS": str(REPO / f"{_LIB}/rag/words.ts")}, """
        const { jobSaid, leftOut } = await import(process.env.OO_WORDS);
        const job = (status, added, total = 2) => Object.values(jobSaid({ status, completed_files: added, total_files: total })).join('/');
        const got = [job('completed', 2), job('completed', 1), job('completed', 0), job('failed', 1), job('completed', 1, 1),
            job('cancelled', 1), job('running', 0)];
        const held = 'held by the resource governor: ';
        const why = [leftOut('File not found'), leftOut(held + 'background_capacity_unknown').includes('graphics card cannot be read'),
            leftOut(held + 'ram_insufficient').includes('not enough free memory'), leftOut(held + 'x').includes('governor'),
            leftOut(held + 'emergency_stopped').includes('Resume')];
        console.log(JSON.stringify([got, why]));
        const wanted = [['2 files added/good', '1 of 2 added/bad', 'Nothing was added/bad', '1 of 2 added/bad', 'Added/good',
            'Stopped, 1 of 2 added/quiet', 'Reading/busy'], ['File not found', true, true, false, true]];
        if (JSON.stringify([got, why]) !== JSON.stringify(wanted)) process.exit(1);
        console.log('PASS FC3');
    """, "FC3")


def test_fc3b_the_card_and_its_dismissal():
    path = f"{_LIB}/components/rag/__contract_ingest.svelte"
    job = """{ job_id: 'j', status: 'completed', collection: 'g', total_files: 1, completed_files: 0, failed_files: 1,
        skipped_files: 0, total_chunks: 0, progress: 1, started_at: 1, completed_at: 2, error_message: null, disks: [],
        files: [{ file_id: 'f', filename: 'rules.md', file_size: 3, status: 'error', chunk_count: 0,
            error_message: 'held by the resource governor: background_capacity_unknown' }] }"""
    ssr().plant(path, f"<script>\n\timport IngestProgress from './IngestProgress.svelte';\n\tconst job = {job};\n</script>\n"
                      "<IngestProgress jobId=\"j\" initialJob={job} />\n")
    said = " ".join(re.sub(r"<[^>]+>", " ", ssr().render(path, {}).html).split())
    assert "Nothing was added" in said and "Completed" not in said, said
    assert "graphics card cannot be read" in said and "background_capacity_unknown" not in said, said
    upload = _nav._code(f"{_LIB}/components/rag/BatchUpload.svelte").split("function validateFile(", 1)[1].split("\n\t}\n", 1)[0]
    assert "if (file.size === 0) return" in upload, "an empty file is refused aloud: the server only drops it"
    panel = _nav._code(f"{_LIB}/components/settings/KnowledgeBasePanel.svelte")
    ended = panel.split("function handleJobCompleted(", 1)[1].split("\n\t}\n", 1)[0]
    assert "one.job_id === job.job_id ? job : one" in ended, "the list learns that it ended: only then can it be dismissed"


def test_fc4_enter_confirms_a_dialog_of_several_fields():
    form = re.search(r"<form on:submit\|preventDefault=\{accept\}>.*?</form>", _nav._markup(f"{_LIB}/ds/ConfirmDialog.svelte"), re.S)
    assert form and '<input type="submit" hidden />' in form.group(0), "a form of two fields needs a submit of its own"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
