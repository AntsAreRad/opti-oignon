"""What a model made is shown as what it is, in a frame that reaches nothing.

  * AS1 -- A PAGE IS CLOSED: an origin of its own, no network, no form, no frame inside, no script unless the reader let
    them run; whatever the route answers at that address is closed, a refusal included, from afar too, and with the
    app's own headers switched off.
  * AS2 -- THE APP'S OWN PAGES KEEP THEIR POLICY, and the raw content of an artifact is text on the app's origin.
  * AS3 -- ONLY A PAGE OR A DRAWING IS SERVED TO THE FRAME, and never one of another conversation; a drawing gets the
    namespace a browser needs, and never its scripts.
  * AS4 -- EACH KIND HAS ITS VIEW, and the frame's address says what the reader allowed; a table is read cell by cell.
  * AS5 -- THE PANEL ASKS BEFORE A SCRIPT RUNS, for each artifact again, and no frame of the app leads outside.

The routes are the real ones, behind the real headers and policy middlewares. Local-only. Needs Node >= 22.6.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _frontend import read, run_ts  # noqa: E402
from _isolation import isolate, source  # noqa: E402

BUDGET_S = {
    "test_as1_a_page_is_closed": 6.0,
    "test_as2_the_apps_own_pages_keep_their_policy": 6.0,
    "test_as3_only_a_page_or_a_drawing_is_served_to_the_frame": 6.0,
    "test_as4_each_kind_has_its_view": 6.0,
    "test_as5_the_panel_asks_before_a_script_runs": 4.0,
}

_PAGE = "<!DOCTYPE html>\n<html><body><script>document.title = 'ran'</script></body></html>"
_DRAWN = '<svg viewBox="0 0 9 9">\n<script>1</script><path d="M0 0H9"/></svg>'
_NAMED = '<svg viewBox="0 0 9 9"\n xmlns="http://www.w3.org/2000/svg"><path d="M0 0H9"/></svg>'
_HELD = {
    "one": {"page": ("html", _PAGE), "drawn": ("svg", _DRAWN), "named": ("svg", _NAMED), "code": ("python", "print(1)")},
    "two": {"other": ("html", _PAGE)},
}


class _Made:
    def get_artifact_by_id(self, conversation, name):
        held = _HELD.get(conversation, {}).get(name)
        return held and SimpleNamespace(id=name, artifact_type=held[0], content=held[1],
                                        file_extension={"html": ".html", "svg": ".svg"}.get(held[0], ".py"))

    def get_conversation_ids(self):
        return list(_HELD)


@pytest.fixture
def served():
    """The artifacts' real routes behind the two real policies, as the app stacks them: ``(client of a host, close)``."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    deps = types.ModuleType("opti_oignon.api.deps")
    deps.ARTIFACT_AVAILABLE, deps.artifact_manager = True, _Made()
    schemas = types.ModuleType("opti_oignon.api.schemas")
    schemas.ArtifactContent = schemas.ArtifactExport = schemas.ArtifactInfo = dict
    loaded, restore = isolate(
        targets={
            "opti_oignon.middleware.closed_frame": source("middleware", "closed_frame.py"),
            "opti_oignon.middleware.csp": source("middleware", "csp.py"),
            "opti_oignon.remote_session_guard": source("remote_session_guard.py"),
            "opti_oignon.api.security_middleware": source("api", "security_middleware.py"),
            "opti_oignon.api.routes_artifacts": source("api", "routes_artifacts.py"),
        },
        seeded={"opti_oignon.api.deps": deps, "opti_oignon.api.schemas": schemas},
        packages=("opti_oignon.api", "opti_oignon.middleware"),
    )
    csp, security = loaded["opti_oignon.middleware.csp"], loaded["opti_oignon.api.security_middleware"]

    def client(host="127.0.0.1", headers_on=True, enforced=False):
        app = FastAPI()
        app.include_router(loaded["opti_oignon.api.routes_artifacts"].router)
        config = dict(security._DEFAULT_HEADERS)
        if not headers_on:
            config["_disabled"] = True
        app.add_middleware(security.SecurityHeadersMiddleware, config=config)
        app.add_middleware(csp.CSPMiddleware, config=csp.CSPConfig(report_only=not enforced))
        return TestClient(app, client=(host, 5000))

    try:
        yield client
    finally:
        restore()


def _policy(answer):
    said = [one.strip().split(" ", 1) for one in answer.headers["content-security-policy"].split(";")]
    return {name[0]: name[1] if len(name) > 1 else "" for name in said}


_SHUT = {"default-src", "connect-src", "frame-src", "object-src", "form-action", "base-uri"}


def _closed(answer, scripts):
    policy = _policy(answer)
    assert {name for name in _SHUT if policy.get(name) == "'none'"} == _SHUT, policy
    assert policy["sandbox"] == ("allow-scripts" if scripts else ""), policy
    assert policy["script-src"] == ("'unsafe-inline'" if scripts else "'none'"), policy
    assert policy["frame-ancestors"] == "'self'" and answer.headers["x-frame-options"] == "SAMEORIGIN"
    assert not any("http" in value or "*" in value for value in policy.values()), policy
    assert "content-security-policy-report-only" not in answer.headers
    assert (answer.headers["x-content-type-options"], answer.headers["referrer-policy"]) == ("nosniff", "no-referrer")


def test_as1_a_page_is_closed(served):
    stacks = [served(), served(host="203.0.113.7"), served(headers_on=False), served(enforced=True)]
    for client in stacks:
        plain = client.get("/api/artifacts/page/show", params={"conv_id": "one"})
        assert (plain.status_code, plain.text) == (200, _PAGE) and plain.headers["content-type"].startswith("text/html")
        _closed(plain, scripts=False)
        _closed(client.get("/api/artifacts/page/show", params={"conv_id": "one", "scripts": "1"}), scripts=True)
        for unsaid in ("0", "true", "", "11"):
            _closed(client.get("/api/artifacts/page/show", params={"conv_id": "one", "scripts": unsaid}), scripts=False)
    refused = stacks[0].get("/api/artifacts/none/show", params={"conv_id": "one"})
    assert refused.status_code == 404
    _closed(refused, scripts=False)


def test_as2_the_apps_own_pages_keep_their_policy(served):
    for path in ("/api/artifacts/page/content", "/api/artifacts/page/show/more", "/api/other"):
        answer = served().get(path, params={"conv_id": "one"})
        policy = _policy(answer)
        assert (policy["default-src"], policy["frame-ancestors"]) == ("'self'", "'none'"), (path, policy)
        assert "sandbox" not in policy and answer.headers["x-frame-options"] == "DENY"
        assert "content-security-policy-report-only" in answer.headers
    raw = served().get("/api/artifacts/page/content", params={"conv_id": "one"})
    assert raw.text == _PAGE and raw.headers["content-type"].startswith("text/plain")


def test_as3_only_a_page_or_a_drawing_is_served_to_the_frame(served):
    client = served()
    asked = lambda name, conversation="one": client.get(f"/api/artifacts/{name}/show", params={"conv_id": conversation, "scripts": "1"})  # noqa: E731
    assert [asked("code").status_code, asked("other").status_code, asked("other", "two").status_code] == [404, 404, 200]
    drawn, named = asked("drawn"), asked("named")
    assert drawn.headers["content-type"].startswith("image/svg+xml")
    assert drawn.text == _DRAWN.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    assert named.text == _NAMED
    # A drawing asked for with its scripts is shut all the same.
    _closed(drawn, scripts=False)


_DRIVER = """
const v = await import(process.env.OO_VIEWS);
const wide = v.tableOf('a;b\\n' + Array.from({ length: 230 }, (_, i) => `${i};x`).join('\\n'));
console.log('RESULT ' + JSON.stringify({
	views: ['html', 'svg', 'markdown', 'csv', 'python', 'constructor'].map((one) => { const view = v.shownAs(one); return view === null ? null : String(view); }),
	at: [v.frameOf('a/b', 'c&scripts=1'), v.frameOf('a', 'c', true)],
	runs: ['<p>on time = 3</p>', '<script>1</script>', '<SCRIPT src=x>', '<a onclick="x()">', '<p>described</p>'].map(v.hasScripts),
	plain: v.tableOf('day,height\\r\\n1,2.5\\r\\n\\r\\n2,3\\n'),
	quoted: v.tableOf('name,said\\n"Lin, A","one ""two""\\nthree"\\n'),
	empty: v.tableOf(''), wide: [wide.head, wide.rows.length, wide.more], tabs: v.tableOf('a\\tb\\n1\\t2').rows
}));
const began = performance.now();
for (const one of ['"', ',', 'on', '<script', ' ona', '"a,']) { v.tableOf(one.repeat(60000)); v.hasScripts(one.repeat(60000)); }
console.log('LONGEST ' + (performance.now() - began));
console.log('PASS ' + process.argv[2]);
"""


def test_as4_each_kind_has_its_view():
    out = run_ts({"OO_VIEWS": "frontend/src/lib/chat/artifactViews.ts"}, _DRIVER, "views")
    told = {line.split(" ", 1)[0]: line.split(" ", 1)[1] for line in out.splitlines() if " " in line}
    assert json.loads(told["RESULT"]) == {
        "views": ["page", "drawing", "text", "table", None, None],
        "at": ["/api/artifacts/a%2Fb/show?conv_id=c%26scripts%3D1", "/api/artifacts/a/show?conv_id=c&scripts=1"],
        "runs": [False, True, True, True, False],
        "plain": {"head": ["day", "height"], "rows": [["1", "2.5"], ["2", "3"]], "more": 0},
        "quoted": {"head": ["name", "said"], "rows": [["Lin, A", 'one "two"\nthree']], "more": 0},
        "empty": {"head": [], "rows": [], "more": 0}, "wide": [["a", "b"], 200, 30], "tabs": [["1", "2"]],
    }
    assert float(told["LONGEST"]) < 2000


def test_as5_the_panel_asks_before_a_script_runs():
    view, page = read("frontend/src/lib/components/panels/ArtifactView.svelte"), read("frontend/src/app.html")
    assert "let scripts = false;" in view and "$: begin(artifact.id);" in view
    begun = view[view.index("function begin("):view.index("</script>")]
    assert "scripts = false;" in begun
    assert view.count("scripts = true") == 1 and "on:click={() => (scripts = true)}>Let them run</Button>" in view
    assert "sandbox={scripts ? 'allow-scripts' : ''}" in view and "allow-same-origin" not in view
    assert "{@html" not in view
    assert '<meta http-equiv="Content-Security-Policy" content="frame-src \'self\'" />' in page
    # The frame of the view is the app's only one: another would need its own look.
    import subprocess
    listed = subprocess.run(["git", "grep", "-lE", "<iframe|<embed|<object", "--", "frontend/src"], capture_output=True,
                            text=True, cwd=Path(__file__).resolve().parents[1], check=False).stdout.split()
    assert set(listed) <= {"frontend/src/lib/components/panels/ArtifactView.svelte"}, listed
