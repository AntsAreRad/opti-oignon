"""The Code tab runs more than three languages, and reads which one from the code.

  * ML1 -- EACH LANGUAGE THIS MACHINE HOLDS RUNS, by the commands a sandbox runs it with, compiled ones too, and what it
    leaves behind is not told as a file it made.
  * ML2 -- WHAT THE SANDBOX CANNOT RUN IS NOT OFFERED: a program that is not there, one outside the tree it sees, and
    rustup's stand-in, whose compiler stays in the reader's own folder.
  * ML3 -- THE CHECK OF AN ANSWER KEEPS TO ITS THREE: a page's script or a part of a C program is run by a reader alone.
  * ML4 -- THE LANGUAGE IS READ FROM THE CODE, and said unknown rather than guessed when nothing tells it.
  * ML5 -- THE TAB DETECTS BY ITSELF, says what it found, and runs nothing it could not name; it knows each language the
    server runs, by the same names.
  * ML6 -- A BLOCK OF A CHAT IS OFFERED TO THE TAB IN EACH OF THEM (MK6b again): a script too, now that it runs.

The runs are real, on the sandbox manager's tempdir backend, and inside bubblewrap where this machine has it. Local-only.
Needs Node >= 22.6.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _frontend import read, run_ts  # noqa: E402
from _isolation import source  # noqa: E402
from test_code_execution_in_the_sandbox_contracts import _ON, _manager, _window  # noqa: E402

BUDGET_S = {
    "test_ml1_each_language_runs[held]": 25.0,
    "test_ml1_each_language_runs[bubblewrap]": 25.0,
    "test_ml2_what_the_sandbox_cannot_run_is_not_offered": 4.0,
    "test_ml3_the_check_of_an_answer_keeps_to_its_three": 4.0,
    "test_ml4_the_language_is_read_from_the_code": 6.0,
    "test_ml5_the_tab_detects_by_itself": 6.0,
    "test_ml6_a_block_of_a_chat_is_offered_to_the_tab": 6.0,
}

_RUNS = "frontend/src/lib/chat/runnable.ts"
_HELLO = {
    "python": "print(6 * 7)",
    "r": "cat(6 * 7)",
    "bash": "echo $((6 * 7))",
    "javascript": "console.log(6 * 7);",
    "perl": 'print 6 * 7, "\\n";',
    "ruby": "puts 6 * 7",
    "php": "<?php echo 6 * 7;",
    "c": '#include <stdio.h>\n#include <math.h>\nint main(void) { printf("%.0f\\n", floor(42.5)); return 0; }',
    "cpp": '#include <iostream>\nint main() { std::cout << 6 * 7 << "\\n"; }',
    "java": 'public class Hello { public static void main(String[] a) { System.out.println(6 * 7); } }',
    "rust": 'fn main() { println!("{}", 6 * 7); }',
}


def _seccomp(monkeypatch):
    """The real filter, which the window does not hold: without it nothing is launched."""
    spec = importlib.util.spec_from_file_location("opti_oignon.sandbox_seccomp", source("sandbox_seccomp.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "opti_oignon.sandbox_seccomp", module)
    monkeypatch.setattr(sys.modules["opti_oignon"], "sandbox_seccomp", module, raising=False)


@pytest.mark.parametrize("where", ["held", "bubblewrap"])
def test_ml1_each_language_runs(tmp_path, monkeypatch, where):
    sm, ce, restore = _window(tmp_path, _ON)
    try:
        if where == "bubblewrap":
            _seccomp(monkeypatch)
            works, why = sm._detect_bwrap()
            if not works:
                pytest.skip(f"no bubblewrap here: {why}")
            manager = sm.SandboxManager(sm.SandboxConfig(
                isolation_backend="auto", workspace_base=str(tmp_path / "workspaces"), reconcile_on_start=False))
        else:
            manager = _manager(sm, tmp_path)
        runner = ce.CodeExecutor(sandbox_mgr=manager)
        held = runner.get_available_languages()
        assert {"python", "bash"} <= set(held) <= set(_HELLO)
        gave = {}
        for language in held:
            said = runner.execute(_HELLO[language], language, timeout=20)
            gave[language] = (said.success, said.stdout.strip(), said.output_files, said.stderr[-300:] if not said.success else "")
        assert gave == {language: (True, "42", [], "") for language in held}
    finally:
        restore()


def test_ml2_what_the_sandbox_cannot_run_is_not_offered(tmp_path, monkeypatch):
    _sm, ce, restore = _window(tmp_path, _ON)
    try:
        rustup, tree = tmp_path / "usr" / "bin" / "rustup", str(tmp_path / "usr") + "/"
        rustup.parent.mkdir(parents=True)
        outside = tmp_path / "home" / "ruby"
        outside.parent.mkdir()
        for path in (rustup, outside, rustup.parent / "node"):
            path.write_text("#!/bin/sh\n")
            path.chmod(0o755)
        (rustup.parent / "rustc").symlink_to(rustup)
        (rustup.parent / "ruby").symlink_to(outside)
        monkeypatch.setattr(ce, "_SANDBOX_PATH", str(rustup.parent))
        monkeypatch.setattr(ce, "_SANDBOX_TREE", tree)
        # The reader's own path holds more than the sandbox's: it is not asked.
        monkeypatch.setenv("PATH", f"{outside.parent}{os.pathsep}{os.environ['PATH']}")
        runner = ce.CodeExecutor(sandbox_mgr=object())
        assert set(runner.get_available_languages()) - ce.CodeExecutor.CHECKED_LANGUAGES == {"javascript"}
        said = runner.execute("fn main() {}", "rust")
        assert (said.ran, said.success) == (False, False) and "rust" in said.error_message
    finally:
        restore()


def test_ml3_the_check_of_an_answer_keeps_to_its_three(tmp_path):
    _sm, ce, restore = _window(tmp_path, _ON)
    try:
        runner = ce.CodeExecutor(sandbox_mgr=object())
        answer = "\n".join(f"```{tag}\nsome code here\n```" for tag in ("py", "js", "c++", "R", "html", "sh", "rs", "sql"))
        checked = [block.language for block in runner.extract_code_blocks(answer)]
        asked = [block.language for block in runner.extract_code_blocks(answer, runner.SUPPORTED_LANGUAGES)]
        assert checked == ["python", "r", "bash"]
        assert asked == ["python", "javascript", "cpp", "r", "bash", "rust"]
        assert "extract_code_blocks(request.text, code_executor.SUPPORTED_LANGUAGES)" in read("opti_oignon/api/routes_code.py")
    finally:
        restore()


_SAMPLES = [
    ["python", "import numpy as np\nprint(np.mean([1, 2]))"], ["python", "for i in range(3):\n    print(i)"],
    ["python", "x = [n * 2 for n in range(4)]\nprint(x)"], ["python", "from math import pi\npi"],
    ["r", "x <- c(1, 2, 3)\nmean(x)"], ["r", "library(ggplot2)\nggplot(d, aes(a, b)) + geom_point()"], ["r", "d |> summary()"],
    ["bash", "echo hello\nls -la"], ["bash", 'for f in *.txt; do\n  wc -l "$f"\ndone'], ["bash", "#!/usr/bin/env bash\nset -e"],
    ["javascript", "const a = [1, 2].map((x) => x * 2);\nconsole.log(a);"], ["javascript", "import fs from 'fs';\nlet n = 3;"],
    ["c", '#include <stdio.h>\nint main(void) {\n  printf("hi");\n}'], ["cpp", '#include <iostream>\nint main() {\n  std::cout << "hi";\n}'],
    ["cpp", "#include <vector>\nusing namespace std;\nint main() { vector<int> v; }"],
    ["java", 'public class A {\n  public static void main(String[] a) {\n    System.out.println("hi");\n  }\n}'],
    ["rust", 'fn main() {\n    println!("hi");\n}'], ["php", '<?php\necho "hi";'],
    ["ruby", "[1, 2].each do |n|\n  puts n\nend"], ["ruby", "def add(a, b)\n  a + b\nend\nputs add(1, 2)"],
    ["perl", 'use strict;\nmy $x = 3;\nprint "$x";'],
    [None, "hello there"], [None, ""], [None, "1 + 1"], [None, "print(x)"],
]
_DRIVER = """
const { runsAs, SAID, writtenIn } = await import(process.env.OO_RUNS);
const samples = JSON.parse(process.env.OO_SAMPLES);
console.log('RESULT ' + JSON.stringify(samples.map(([, code]) => writtenIn(code))));
let longest = 0;
for (const one of [' ', 'def a(', 'if ', 'import a ', 'a', '$', '#include ', 'my $', ' for a in ']) {
	const began = performance.now(); writtenIn(one.repeat(200000)); longest = Math.max(longest, performance.now() - began);
}
console.log('LONGEST ' + longest);
console.log('SAID ' + JSON.stringify([Object.keys(SAID).sort(), Object.keys(SAID).map(runsAs).sort(), [runsAs('C++'), runsAs('JS'), runsAs('html')]]));
console.log('PASS ' + process.argv[2]);
"""


def _told(kind):
    out = run_ts({"OO_RUNS": _RUNS}, _DRIVER, "languages", env={"OO_SAMPLES": json.dumps(_SAMPLES)})
    return json.loads(next(line for line in out.splitlines() if line.startswith(kind + " "))[len(kind) + 1:])


def test_ml4_the_language_is_read_from_the_code():
    assert [[got, code] for got, (_want, code) in zip(_told("RESULT"), _SAMPLES, strict=True)] == _SAMPLES
    assert _told("LONGEST") < 500


def test_ml5_the_tab_detects_by_itself(tmp_path):
    _sm, ce, restore = _window(tmp_path, _ON)
    try:
        served = sorted(ce.CodeExecutor.SUPPORTED_LANGUAGES)
    finally:
        restore()
    assert _told("SAID") == [served, served, ["cpp", "javascript", None]]
    panel, draft = read("frontend/src/lib/components/panels/CodePanel.svelte"), read("frontend/src/lib/stores/codeDraft.ts")
    assert "{ code: '', language: DETECT }" in draft
    assert "$: language = detects ? writtenIn($codeDraft.code) : $codeDraft.language;" in panel
    assert "detects && language ? `Detected: ${named(language)}` : 'Detect'" in panel
    # What runs is the language found, never the word "auto"; and none found, none run.
    assert "executeCode({ code: $codeDraft.code, language, conv_id" in panel and "&& language !== null && written;" in panel
    assert "The language is not plain from the code. Choose it above." in panel


def test_ml6_a_block_of_a_chat_is_offered_to_the_tab():
    import test_markdown_render_contracts as rendered
    import test_sheet_style_contracts as sheet

    sheet._again(rendered, "test_mk6b_code_this_machine_can_run_is_offered_to_the_code_panel", {
        '"terminated": ["Copy code"],': '"terminated": ["Open to run the code", "Copy code"],'})()
