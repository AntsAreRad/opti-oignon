"""Contracts of the installed models: adding one, following its download, using it, deleting it.

  * IM1 -- a download's progress is the whole model's, over its parts; it is done only when the engine says so, one cut
    short or refused says why, and one stopped lets go of the engine's stream, which ends the download;
  * IM2 -- a model has one download at a time, asked again or not, and the ended ones kept are few;
  * IM3 -- a model added can answer at once and one deleted no longer: the router reads the list again;
  * IM4 -- a name is held to one rule on both sides, and what the page says of a model and a download is true to them;
  * IM5 -- the page: one field, the downloads, the models with what can be done of each; deleting asks, over a stop;
  * IM6 -- a download is followed from any page to its end, which is said once.
"""
import json
import re
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_navigation_contracts as _nav  # noqa: E402
import test_shell_contracts as _sh  # noqa: E402
from _frontend import run_ts, ssr  # noqa: E402

BUDGET_S = {
    "test_im1_a_download_says_where_it_stands": 2.0,
    "test_im2_one_download_a_model": 2.0,
    "test_im3_the_router_reads_the_models_again": 2.0,
    "test_im4_what_is_said_is_so": 2.0,
    "test_im5_the_page": 2.0,
    "test_im6_a_download_is_followed_to_its_end": 8.0,
}

_LIB = "frontend/src/lib"
_PAGE = f"{_LIB}/components/workshop"


class _Engine:
    """The engine's pull: the lines it sends, each a dict or a callable run where the line would come."""

    def __init__(self, lines, status=200, said=None):
        self.lines, self.status_code, self.said, self.closed, self.asked = lines, status, said, False, []

    ok = property(lambda self: self.status_code < 400)

    def post(self, url, json=None, stream=False, timeout=None):  # noqa: A002 - the client's own name
        self.asked.append((url, json["name"]))
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True

    def json(self):
        if self.said is None:
            raise ValueError("no body")
        return {"error": self.said}

    def iter_lines(self):
        for line in self.lines:
            if callable(line):
                line()
            else:
                yield json.dumps(line).encode()


def _manager(monkeypatch, tmp_path, engine):
    import opti_oignon.model_lifecycle as ml
    read = []
    monkeypatch.setattr(ml, "_requests_lib", engine)
    monkeypatch.setattr(ml, "REQUESTS_AVAILABLE", True)
    monkeypatch.setattr(ml, "_models_changed", lambda: read.append(1))
    client = SimpleNamespace(deleted=[], delete=lambda name: client.deleted.append(name))
    held = ml.ModelLifecycleManager(config=ml.LifecycleConfig(), aliases_path=tmp_path / "aliases.json", ollama_module=client)
    return held, read, client


def _ended(job):
    for _ in range(400):
        if job.completed_at:
            return job
        time.sleep(0.01)
    raise AssertionError(f"the download never ended: {job}")


def _part(digest, total, completed):
    return {"status": "pulling", "digest": digest, "total": total, "completed": completed}


def test_im1_a_download_says_where_it_stands(monkeypatch, tmp_path):
    seen = []
    engine = _Engine([{"status": "pulling manifest"}, _part("a", 100, 100), _part("b", 300, 0),
                      lambda: seen.append(job.progress.to_dict()), _part("b", 300, 300), {"status": "verifying sha256 digest"},
                      lambda: seen.append(job.status), {"status": "success"}])
    held, read, _ = _manager(monkeypatch, tmp_path, engine)
    gate = threading.Event()
    engine.lines.insert(0, lambda: gate.wait(5))
    job = held.start_pull("m")
    gate.set()
    _ended(job)
    assert (seen[0]["completed_bytes"], seen[0]["total_bytes"], seen[0]["percent"]) == (100, 400, 25.0), seen
    assert seen[1] == "verifying" and job.status == "complete" and job.progress.percent == 100.0 and read == [1]
    assert engine.closed and engine.asked == [("http://localhost:11434/api/pull", "m")]
    for lines, status, said, why in (
        ([_part("a", 9, 3)], 200, None, "stopped before its end"), ([{"error": "file does not exist"}], 200, None, "file does not exist"),
        ([], 412, "a newer engine is needed", "a newer engine is needed"), ([], 500, None, "HTTP 500"),
    ):
        held, read, _ = _manager(monkeypatch, tmp_path, _Engine(lines, status, said))
        job = _ended(held.start_pull("m"))
        assert job.status == "failed" and why in job.error and read == [], job
    engine = _Engine([_part("a", 9, 3), lambda: held.cancel_pull(job.job_id), _part("a", 9, 4), lambda: seen.append("read on")])
    held, read, _ = _manager(monkeypatch, tmp_path, engine)
    gate.clear()
    engine.lines.insert(0, lambda: gate.wait(5))
    job = held.start_pull("m")
    gate.set()
    assert _ended(job).status == "cancelled" and engine.closed and "read on" not in seen and read == []


def test_im2_one_download_a_model(monkeypatch, tmp_path):
    gate = threading.Event()
    held, _, _ = _manager(monkeypatch, tmp_path, _Engine([lambda: gate.wait(5), {"status": "success"}]))
    first = held.start_pull("m")
    assert held.start_pull("m") is first and held.start_pull("m:latest") is first and held.start_pull("other") is not first
    gate.set()
    _ended(first)
    for _ in range(30):
        _ended(held.start_pull("m"))
    jobs = held.list_pull_jobs()
    assert 1 < len(jobs) <= 21 and "_parts" not in jobs[0], len(jobs)


def test_im3_the_router_reads_the_models_again(monkeypatch, tmp_path):
    import opti_oignon.model_lifecycle as ml
    from opti_oignon.router import ModelRouter
    asked = []
    module = sys.modules["opti_oignon.router"]
    assert isinstance(module.router, ModelRouter), "the name the turns are routed by"
    stand_in = SimpleNamespace(get_available_models=lambda force_refresh=False: asked.append(force_refresh))
    monkeypatch.setattr(module, "router", stand_in)
    ml._models_changed()
    assert asked == [True]
    monkeypatch.setattr(module, "router", None)
    ml._models_changed()
    held, read, client = _manager(monkeypatch, tmp_path, _Engine([]))
    assert held.delete_model("m")["success"] and client.deleted == ["m"] and read == [1]
    client.delete = lambda name: 1 / 0
    assert not held.delete_model("m")["success"] and read == [1]


_NAMES = {"qwen3:4b": True, "hf.co/a/b-GGUF:Q4_K_M": True, "a" * 256: False, "": False, "qwen3 4b": False, "-x": False, "a;b": False,
          "a\nb": False, "a\n": False}
_DRIVER = r"""
const W = await import(process.env.OO_WORDS);
const job = (status, more = {}) => ({ job_id: status, model_name: 'm', status, started_at: 1, error: '', progress: {}, ...more });
const at = (completed_bytes, total_bytes) => ({ progress: { completed_bytes, total_bytes } });
console.log('RESULT ' + JSON.stringify({
  names: JSON.parse(process.env.OO_NAMES).map((name) => W.nameProblem(name) === null),
  wanted: [' ollama pull qwen3:4b ', 'ollama run a', 'b'].map(W.wantedName),
  sizes: [0, 999, 1500, 45_960_996, 4_300_000_000, 120_000_000_000].map(W.sized),
  models: [{ parameter_size: '4B', quantization_level: 'Q4', size: '2.5GB' }, { size: '1GB', writes_text: false }, {}].map(W.aboutModel),
  jobs: [job('pending'), job('downloading', at(50e6, 200e6)), job('verifying'), job('complete'), job('failed', { error: 'no such model' }),
    job('failed'), job('cancelled')].map(W.aboutJob),
  shown: W.shownJobs([job('failed', { job_id: '1' }), job('complete', { job_id: '2', started_at: 2 }), job('cancelled', { job_id: '3', model_name: 'n' }),
    job('failed', { job_id: '4', model_name: 'o' }), job('downloading', { job_id: '5', model_name: 'o', started_at: 3 })], new Set(['3'])).map((j) => j.job_id)
}));
console.log('PASS words');
"""


def test_im4_what_is_said_is_so():
    from pydantic import ValidationError

    from opti_oignon.api.schemas import ModelPullRequest
    out = run_ts({"OO_WORDS": f"{_LIB}/models/words.ts"}, _DRIVER, "words", env={"OO_NAMES": json.dumps(list(_NAMES))})
    out = json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[len("RESULT "):])
    assert out["names"] == list(_NAMES.values()), out["names"]
    for name, good in _NAMES.items():
        if good:
            assert ModelPullRequest(model_name=name).model_name == name
        else:
            with pytest.raises(ValidationError):
                ModelPullRequest(model_name=name)
    assert out["wanted"] == ["qwen3:4b", "a", "b"]
    assert out["sizes"] == ["0 B", "999 B", "2 KB", "46.0 MB", "4.3 GB", "120 GB"], out["sizes"]
    assert out["models"] == ["4B, Q4, 2.5GB", "1GB, does not write answers", ""]
    assert out["jobs"] == ["Starting", "50.0 MB of 200 MB", "Checking what was downloaded", "Ready", "Not added: no such model",
                           "Not added: no reason was given", "Stopped. Asked again, it goes on from there."], out["jobs"]
    assert out["shown"] == ["5"], "the last download of each model, but those that came through or were hidden"


def _drawn(name, models, jobs=(), silent=False):
    path = f"{_PAGE}/__contract_models_{name}.svelte"
    ssr().plant(path, (
        "<script>\n\timport InstalledModels from './InstalledModels.svelte';\n\timport { isPhone } from '$lib/stores/ui';\n"
        "\timport { estop } from '$lib/stores/estop';\n\timport { availableModels } from '$lib/stores/chatOptions';\n"
        "\timport { pullJobs, pullsSilent } from '$lib/stores/modelPulls';\n"
        f"\t{_sh._estop(True)}\n\tisPhone.set(false);\n\tavailableModels.set({json.dumps(models)});\n"
        f"\tpullJobs.set({json.dumps(list(jobs))});\n\tpullsSilent.set({json.dumps(silent)});\n</script>\n<InstalledModels />\n"))
    return ssr().render(path, {}).html


def _words(html):
    return re.sub(r"\s+", " ", re.sub(r"<!--.*?-->|<[^>]+>", " ", html)).strip()


def _job(name, status, **progress):
    return {"job_id": name, "model_name": name, "status": status, "started_at": 1, "completed_at": 0, "error": "no such model",
            "progress": progress}


def test_im5_the_page():
    models = [{"name": "embed:4b", "size": "2GB", "writes_text": False}, {"name": "small:1b", "size": "1GB"}]
    html = _drawn("full", models, [_job("new:4b", "downloading", completed_bytes=50, total_bytes=200, percent=25), _job("bad", "failed")], True)
    words = _words(html)
    assert html.count("oo-field-control") == 1 and "Add a model" in words and "does not say where the downloads stand" in words
    assert re.search(r'<progress aria-label="Download of new:4b" max="100" value="25"', html), html[:3000]
    assert "50 B of 200 B" in words and 'aria-label="Stop the download of new:4b"' in html
    assert "Not added: no such model" in words and 'aria-label="Download bad again"' in html and "Download of bad" not in html
    assert 'aria-label="Use small:1b in a chat"' in html and "Use embed:4b" not in html and "does not write answers" in words
    assert 0 < html.index("Actions for small:1b") < html.index("Actions for embed:4b"), "those that answer come first"
    assert not re.search(r"<progress[^>]*value=", _drawn("start", models, [_job("new:4b", "pending")])), "no fraction before one is known"
    source = _nav._code(f"{_PAGE}/InstalledModels.svelte")
    bars = re.findall(r"<progress[^>]*>", source)
    known = re.search(r"\{#if job\.progress\?\.total_bytes\}\s*<progress[^>]*value=\{job\.progress\.percent\}", source)
    assert len(bars) == 2 and known and sum("value=" in bar for bar in bars) == 1, "a browser refuses an absent value"
    assert "<StopAllButton" in source.split("<ConfirmDialog", 1)[1].split("</ConfirmDialog>", 1)[0]
    act = source.split("function act(", 1)[1].split("\n\t}\n", 1)[0]
    assert "deleting = model" in act and "deleteModel" not in act, "deleting asks first"
    assert "httpRefusal(error)?.detail" in source.split("const why", 1)[1].split("\n", 1)[0], "the server's own words"
    assert "InstalledModels: () => import(" in _nav._code(f"{_LIB}/components/settings/SettingsHub.svelte")


_STORY = r"""
<script context="module">
	import { get } from 'svelte/store';
	import * as P from '$lib/stores/modelPulls';
	import { availableModels } from '$lib/stores/chatOptions';
	import { toasts } from '$lib/stores/notifications';

	const answer = (status, value) => new Response(JSON.stringify(value), { status, headers: { 'Content-Type': 'application/json' } });
	const later = (ms) => new Promise((yes) => setTimeout(yes, ms));
	async function story() {
		const out = {}, before = [globalThis.fetch, globalThis.window];
		const job = { job_id: 'j', model_name: 'm', status: 'downloading', started_at: 1, error: '', progress: {} };
		let reads = 0, models = 0;
		globalThis.window = { location: { origin: 'http://here', pathname: '/' } };
		globalThis.fetch = async (url, options = {}) => {
			if (String(url).endsWith('/pull')) return answer(200, job);
			if (String(url).endsWith('/pull-jobs')) {
				reads += 1;
				return answer(200, { jobs: [{ ...job, status: reads < 2 ? 'downloading' : 'complete' }], count: 1 });
			}
			if (String(url).endsWith('/api/models')) { models += 1; return answer(200, { models: [{ name: 'm' }], count: 1 }); }
			// The renderer keeps its stores for the suites after this one.
			return answer(200, String(url).endsWith('/presets') ? [] : {});
		};
		try {
			await P.pull('m');
			out.first = [reads, get(P.pullJobs)[0].status];
			await later(3400);
			out.end = [reads, get(P.pullJobs)[0].status, models, get(availableModels).map((one) => one.name)];
			out.said = get(toasts).filter((one) => one.message === 'm is ready').length;
			// The server is started again: it no longer knows of a download. Two pages follow at once.
			reads = -9;
			let gone = false;
			const known = globalThis.fetch;
			globalThis.fetch = async (url, options) => (gone && String(url).endsWith('/pull-jobs')
				? ((reads += 1), answer(200, { jobs: [], count: 0 })) : known(url, options));
			await P.pull('m'); gone = true; reads = 0;
			await Promise.all([later(1500), P.followPulls(), P.followPulls()]);
			out.gone = [reads, get(P.pullJobs).length, get(toasts).filter((one) => one.message.startsWith('The download of m stopped')).length];
			// Nothing followed, two readers at once: one reading.
			reads = 0;
			await Promise.all([P.followPulls(), P.followPulls()]);
			out.once = reads;
		} catch (error) {
			out.error = String(error?.stack ?? error);
		} finally {
			[globalThis.fetch, globalThis.window] = before;
		}
		globalThis.__ooPullStory = out;
	}
</script>
<script>
	export let go = false;
	if (go) { globalThis.__ooPullStory = null; void story(); }
</script>
<pre>{JSON.stringify(globalThis.__ooPullStory)}</pre>
"""


def test_im6_a_download_is_followed_to_its_end():
    path = f"{_PAGE}/__contract_models_story.svelte"
    ssr().plant(path, _STORY)
    ssr().render(path, {"go": True})
    out = None
    for _ in range(120):
        time.sleep(0.1)
        text = re.search(r"<pre>(.*?)</pre>", ssr().render(path, {}).html, re.S).group(1)
        out = json.loads(text.replace("&quot;", '"').replace("&lt;", "<").replace("&amp;", "&"))
        if out is not None:
            break
    assert out and "error" not in out, out
    assert out["first"] == [1, "downloading"], out
    assert out["end"] == [2, "complete", 1, ["m"]], "read until the end, then no more, and the models read again"
    assert out["said"] == 1, out
    assert out["gone"] == [1, 0, 1], "a download the server lost is said, and asked about no more"
    assert out["once"] == 1, "one reader at a time"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
