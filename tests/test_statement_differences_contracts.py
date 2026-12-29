#!/usr/bin/env python3
"""Contracts for what an answer states and the sentence it quotes does not, found by rules and shown side by side.

  * VX1 -- A NUMBER THE SENTENCE DOES NOT HOLD IS NAMED, with the sentence's own when only one stands against it.
  * VX2 -- THE SAME NUMBER WRITTEN OTHERWISE IS NONE: digit groups, dates, units, percent, letters, a rounding, a bound
    the sentence respects, a name's number, a list's mark, a year or a day the sentence leaves out.
  * VX3 -- A DENIAL, A LOST RESERVE are named of two sentences of the same words only; A RISE FOR A FALL, A CAUSE FOR A
    LINK whenever each side says its own; of a line of code, the numbers alone.
  * VX4 -- UNDER THE ANSWER: a cited sentence is set beside the statement just before it; the sentences quoted for one
    statement are read together, none when one was not found; words that cite nothing are left alone.
  * VX5 -- STORED CLOSED AND SHOWN: each side in its own words, and the quotations are given when the rules cannot load.
  * VX6 -- THE AGENT'S GATE SAYS IT after its answer; the numbers stay its alert's.
  * VX7 -- THE CORE'S WORDS AND WALLS, in place of VK1: every clause it held, and the application reads ``compare``
    alone, from ``quotations`` and ``mycelium/gate``.
  * VX8 -- A COUNT THE SIZE OF A YEAR is a number, a text read in part or a table is not compared, and a comparison
    that fails takes neither the quotations nor the gate's verdict with it.

Local-only (the public distribution ships no tests). No engine, no network."""
import ast
import re
import shutil
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_answer_quotations_contracts as aq  # noqa: E402
import test_citation_gate_contracts as ci  # noqa: E402
import test_factcheck_vocabulary_contracts as vk  # noqa: E402
from _frontend import ssr  # noqa: E402
from _isolation import REPO  # noqa: E402
from test_citation_gate_contracts import no_engine, owned  # noqa: E402,F401

from opti_oignon import quotations  # noqa: E402
from opti_oignon.factcheck import compare, vocabulary  # noqa: E402
from opti_oignon.mycelium import gate  # noqa: E402

BUDGET_S = {
    "test_vx1_a_number_not_held": 2.0,
    "test_vx2_the_same_number_written_otherwise": 2.0,
    "test_vx3_the_other_kinds": 2.0,
    "test_vx4_under_the_answer": 2.0,
    "test_vx5_stored_closed_and_shown": 12.0,
    "test_vx6_the_gate_says_it": 6.0,
    "test_vx7_the_cores_words_and_walls": 4.0,
    "test_vx8_a_count_is_no_year_and_nothing_breaks": 6.0,
}
NB, TIMES, TEN, NINE, EN = chr(0x202F), chr(0xD7), "10", chr(0x2079), chr(0x2013)


def _found(statement, sentence, **kw):
    return [(one["kind"], one["statement"], one["sentence"]) for one in compare.differences(statement, sentence, **kw)]


def test_vx1_a_number_not_held():
    for statement, sentence, want in (
            ("The roost held 50 animals.", "The roost held 54 animals.", [("number", "50", "54")]),
            ("The Moon is 999,999 km away.", "The Moon is 384,400 km away.", [("number", "999,999 km", "384,400 km")]),
            ("Mortality fell by 30 %.", "Mortality fell by 3 % in 40 wards.", [("number", "30 %", "3 %")]),
            ("It weighs 5 g.", "It weighs 5 kg.", [("number", "5 g", "5 kg")]),
            ("Il y a 12 cas.", "Il y a 25 cas dans 3 villes.", [("number", "12", "")]),
            ("More than 60 animals were seen.", "The roost held 54 animals.", [("number", "60", "54")]),
            ("Released on 2 June 2026.", "It was released on 2026-07-02.", [("number", "2 June 2026", "2026-07-02")]),
            ("Le roi est mort en 1824.", "Le roi est mort en 1793.", [("number", "1824", "1793")]),
            ("Version 2.0.1 does it.", "Version 2.0.2 does it.", [("number", "2.0.1", "")]),
            ("There were 40 animals.", "The calls were loud.", [("number", "40", "")])):
        assert _found(statement, sentence) == want, (statement, _found(statement, sentence))


def test_vx2_the_same_number_written_otherwise():
    for statement, sentence in (
            ("The Moon is 384 000 km away.", "The Moon is 384,400 km away."),
            (f"Il y a 67{NB}390{NB}000 habitants.", "France has 67.39 million inhabitants."),
            ("Released on 2 June 2026.", "It was released on 2026-06-02."),
            ("Released in June 2026.", "It was released on 2 June 2026."),
            ("Released on 2 June 2026.", "It was released on 2 June."),
            ("It is 5 km away.", "It is 5000 m away."),
            ("30 % of them left.", "A share of 0.30 left."),
            ("There were 3 trials.", "Three trials were run."),
            ("Il y avait 21 patients.", "Twenty-one patients were seen."),
            ("Half, or 50 %, left.", "Half of them left."),
            ("More than 50 animals were seen.", "The roost held 54 animals."),
            ("Less than 60 animals were seen.", "The roost held 54 animals."),
            ("After 1985, he moved.", "He moved in 1989."),
            ("About 10 animals were seen.", "The roost held 12 animals."),
            (f"It has 2 {TIMES} {TEN}{NINE} cells.", "It has 2 billion cells."),
            ("IL-18 and COVID-19 are studied.", "Both are studied."),
            ("The film Halo Part 2 was praised.", "The film was praised."),
            ("She plays in The Equalizer 2 that year.", "She stars in the film."),
            ("1. The roost was full.", "The roost was full."),
            ("The 2019-20 season was short.", "The season was short in 2019."),
            ("It grew from 10 to 20.", f"It grew by 10{EN}20 units.")):
        assert _found(statement, sentence) == [], (statement, _found(statement, sentence))
    assert compare.differences(None, "x 3") == [] == compare.differences("3 of them", "")


def test_vx3_the_other_kinds():
    same = "The drug reduced deaths in older patients."
    for statement, sentence, want in (
            ("The drug is effective in older patients.", "The drug is not effective in older patients.",
             [("negation", "", "not")]),
            ("Le traitement n'est pas efficace chez les patients.", "Le traitement est efficace chez les patients.",
             [("negation", "pas", "")]),
            ("Bats sleep by day in caves.", "It was not raining when the bats, asleep by day, left the caves of the north.", []),
            ("The drug reduces deaths in older patients.", "The drug may reduce deaths in older patients.",
             [("hedged", "", "may")]),
            ("The drug may reduce deaths in older patients.", "The drug reduces deaths in older patients.", []),
            ("The drug could reduce deaths in older patients.", "The drug may reduce deaths in older patients.", []),
            ("The drug was given to older patients.", "The drug was given in May to older patients.", []),
            ("Deaths increased.", "Mortality fell in every ward.", [("direction", "increased", "fell")]),
            ("La mortalite baisse.", "Mortality rose in every ward.", [("direction", "baisse", "rose")]),
            ("Deaths fell while costs rose.", "Costs rose as deaths fell.", []),
            ("Deaths fell while costs rose.", "Mortality rose in every ward.", []),
            ("Smoking causes the illness.", "Smoking is associated with the illness.",
             [("cause", "causes", "associated with")]),
            ("Smoking is linked to the illness.", "Smoking causes the illness.", []),
            (same, same, [])):
        assert _found(statement, sentence) == want, (statement, _found(statement, sentence))
    line = "limit = 4096  # may not increase"
    assert _found("The limit decreases to 512.", line, code=True) == [("number", "512", "4096")]
    assert {one[0] for one in _found("The limit decreases to 512.", line)} == {"number", "direction"}
    assert len(compare.differences(" ".join(f"{n}." for n in range(100, 900, 60)), "Nothing 7.")) == compare.MAX_ENTRIES


PAPER = "My paper (v2).pdf"


def _differs(answer):
    return [(one["said"], one.get("stated"), [(d["kind"], d["statement"], d["sentence"]) for d in one.get("differs", ())])
            for one in quotations.check(answer, quotations.given(aq._messages()))]


def test_vx4_under_the_answer():
    held, loud, night = "The roost held forty animals.", "The calls were loud.", "They fly at night."
    for answer, want in (
            (f'There were 50. "{held}" [{PAPER}, lines 10-11]', [(held, "There were 50.", [("number", "50", "")])]),
            (f'Hello. There were 40. "{held}" [{PAPER}, lines 10-11]', [(held, None, [])]),
            (f'In 90 caves. The roost was full: "{held}" [{PAPER}, lines 10-11]', [(held, None, [])]),
            # The statement is the one just before the quotation, never one a citation already served.
            (f'It was 50 "{held}" [{PAPER}]. "{loud}" [{PAPER}, page 4]',
             [(held, "It was 50", [("number", "50", "")]), (loud, None, [])]),
            # Two sentences for one statement are read together.
            (f'The 40 were loud. "{loud}" [{PAPER}] "{held}" [{PAPER}]', [(loud, None, []), (held, None, [])]),
            (f'The 70 were loud. "{loud}" [{PAPER}] "{held}" [{PAPER}]',
             [(loud, "The 70 were loud.", [("number", "70", "")]), (held, None, [])]),
            # One of them not found: what it held is not known.
            (f'The 70 were loud. "{loud}" [{PAPER}] "seventy were there that day" [{PAPER}]',
             [(loud, None, []), ("seventy were there that day", None, [])]),
            # Words that cite nothing are the answer's own business.
            (f'There were 50. "{night}"', [(night, None, [])]),
            (f'"{held}" [{PAPER}, lines 10-11]', [(held, None, [])]),
            ('The cap is 512. "limit = 4096" [cap.py, line 1]',
             [("limit = 4096", "The cap is 512.", [("number", "512", "4096")])])):
        assert _differs(answer) == want, (answer, _differs(answer))


def test_vx5_stored_closed_and_shown(monkeypatch):
    kept = quotations.check(f'There were 50. "The roost held forty animals." [{PAPER}, lines 10-11]',
                            quotations.given(aq._messages()))
    assert quotations.clean(kept) == kept and kept[0]["stated"] == "There were 50."
    plain = [{**aq.KEPT[0], "at": [0, 14]}]      # "There were 50.", where the answer has it
    dirty = [{**kept[0], "stated": "a\nb" + "x" * 900, "differs": [
        {"kind": "verdict", "statement": "x", "sentence": ""}, {"kind": "number", "statement": 5, "sentence": None}, "x",
        {"kind": "number", "statement": "5\n0" + "y" * 90, "sentence": "", "more": 1}]}]
    entry = quotations.clean(dirty)[0]
    assert entry["differs"] == [{"kind": "number", "statement": ("5 0" + "y" * 90)[:quotations.MAX_SIDE], "sentence": ""}]
    assert entry["stated"] == ("a b" + "x" * 900)[:quotations.MAX_SAID]
    assert quotations.clean([{**kept[0], "differs": "x"}]) == plain == quotations.clean([{**kept[0], "differs": []}])

    def shown(entries):
        html = ssr().render("frontend/src/lib/components/chat/Quotations.svelte", {"entries": entries}).html
        return " ".join(re.sub(r"<[^>]+>", " ", re.sub(r"<!--.*?-->", "", html)).split())

    both = {"kind": "direction", "statement": "rose", "sentence": "<b>fell"}
    lost = {"kind": "hedged", "statement": "", "sentence": "may"}
    text = shown([{**kept[0], "differs": [*kept[0]["differs"], both, lost, None, {"kind": "number"}]}])
    assert text == ("1 source sentence found, 1 to check The roost held forty animals. My paper (v2).pdf, page 3, lines "
                    '10-11 The answer: There were 50. The answer says "50", this sentence does not. The answer says '
                    '"rose", this sentence "&lt;b>fell". This sentence says "may", the answer does not.'), text
    assert "The answer:" not in shown(aq.KEPT) and shown(aq.KEPT).startswith("1 source sentence found The roost")

    # The quotations found are given when the rules cannot load, and a stored difference is then left out.
    monkeypatch.setitem(sys.modules, "opti_oignon.factcheck", None)
    assert quotations.check(f'There were 50. "The roost held forty animals." [{PAPER}, lines 10-11]',
                            quotations.given(aq._messages())) == plain == quotations.clean(kept)


NOTES = "# Results\n\nThe drug may reduce deaths in older patients. Costs fell in every ward.\n\nTrials ran in 12 wards.\n"


def test_vx6_the_gate_says_it(owned, tmp_path):  # noqa: F811
    from opti_oignon.mycelium.index import file_lines

    handle, _answer, _root = ci._shown_run(owned, tmp_path, files={"notes.md": NOTES}, query="drug deaths wards")

    def said(text):
        got = gate.check(text, handle.shown, file_lines)
        return [item.get("differs") for item in got["checked"]], gate.said(got)

    lost, words = said('The drug reduces deaths in older patients. "The drug may reduce deaths in older patients." '
                       "[notes.md:3-3]")
    assert lost == [[{"kind": "hedged", "statement": "", "sentence": "may"}]], lost
    assert ("The answer and the sentence it quotes do not say the same (a mechanical alert):\n- notes.md:3: the source "
            'says "may", the answer does not') in words.replace("notes.md:3-3", "notes.md:3"), words
    rise, words = said('Costs rose "Costs fell in every ward." [notes.md:3]')
    assert rise == [[{"kind": "direction", "statement": "rose", "sentence": "fell"}]], rise
    assert 'the answer says "rose", the source "fell"' in words
    # A number is the alert's, against the cited lines; a sentence quoted right says nothing more.
    for text in ('It ran in 40 wards. "Trials ran in 12 wards." [notes.md:5]',
                 'Costs went down "Costs fell in every ward." [notes.md:3]'):
        same, words = said(text)
        assert same == [None] and "do not say the same" not in words, (text, same)
    assert "40" in said('It ran in 40 wards. "Trials ran in 12 wards." [notes.md:5]')[1]


def test_vx7_the_cores_words_and_walls(tmp_path):
    vocab = vocabulary
    codes = set(vocab.all_codes())
    assert codes >= set(vk.SPEC_VERDICTS) | set(vk.SPEC_BASES) and len(codes) >= 80
    words = {part for code in codes | set(compare.KINDS) for part in code.split("_")}
    assert not (words & vk.TRUTH_WORDS), sorted(words & vk.TRUTH_WORDS)
    assert tuple(vocab.VERDICTS) == vk.SPEC_VERDICTS and tuple(vocab.BASES) == vk.SPEC_BASES
    assert {k: tuple(v) for k, v in vocab.REASONS.items()} == vk.SPEC_REASONS
    assert tuple(vocab.REFUSALS) == vk.SPEC_REFUSALS and tuple(vocab.FLAGS) == vk.SPEC_FLAGS
    assert tuple(vocab.WRAPPERS) == vk.SPEC_WRAPPERS
    good = vocab.Verdict("supported", "deterministic", ("verbatim_sentence",))
    assert good.value == "supported" and good.leading == "verbatim_sentence"
    for value, basis, reasons in (
            ("likely", "deterministic", ("verbatim_sentence",)), ("supported", "hunch", ("verbatim_sentence",)),
            ("supported", "deterministic", ("plausible",)), ("supported", "deterministic", ("no_judge",)),
            ("not_enough_evidence", "none", ("verbatim_sentence",)),
            ("conflicting", "deterministic", ("no_longer_held",)), ("out_of_scope", "none", ("superseded",)),
            ("not_enough_evidence", "none", ()), ("not_enough_evidence", "deterministic", ("no_judge",))):
        with pytest.raises(ValueError):
            vocab.Verdict(value, basis, reasons)

    package, tree = vk.PACKAGE_DIR, REPO / "opti_oignon"
    module_level, forbidden, native, importers, scanned, outside = vk.census(package, tree)
    assert scanned >= 10 and outside >= 100, (scanned, outside)
    assert module_level == [] == forbidden == native, (module_level, forbidden, native)
    assert sorted(importers) == ["mycelium/gate", "quotations", "writing/proofs", "writing/recall", "writing/support"], importers
    for name in importers:
        found = [(node.module or "", [alias.name for alias in node.names])
                 for node in ast.walk(ast.parse((tree / f"{name}.py").read_text(encoding="utf-8")))
                 if isinstance(node, ast.ImportFrom) and "factcheck" in (node.module or "")]
        assert found == [("factcheck", ["compare"])], (name, found)

    # Witness: a planted import and a planted importer are found by the same helper.
    planted = tmp_path / "opti_oignon" / "factcheck"
    shutil.copytree(package, planted, ignore=shutil.ignore_patterns("__pycache__"))
    (planted / "planted.py").write_text(
        "from .. import registry_clients\nimport yaml\nfrom ..native import load\n", encoding="utf-8")
    (tmp_path / "opti_oignon" / "planted_route.py").write_text(
        "from opti_oignon.factcheck import decide\n", encoding="utf-8")
    (planted / "planted_late.py").write_text(
        "import importlib\n\n\nclass _Late:\n    import yaml as _yaml\n\n\n"
        "def _reach():\n    return importlib.import_module(\"opti_oignon.inference_backend\")\n", encoding="utf-8")
    ml, fb, nt, im, _, _ = vk.census(planted, tmp_path / "opti_oignon")
    assert ("planted.py", "yaml") in ml and ("planted.py", "opti_oignon.registry_clients") in fb, (ml, fb)
    assert ("planted.py", "opti_oignon.native") in nt and im == ["planted_route"], (nt, im)
    assert ("planted_late.py", "yaml") in ml and ("planted_late.py", "opti_oignon.inference_backend") in fb, (ml, fb)
    assert ("planted_late.py", "importlib") not in ml, ml


def test_vx8_a_count_is_no_year_and_nothing_breaks(owned, tmp_path, monkeypatch):  # noqa: F811
    for statement, sentence, want in (
            ("A total of 1500 patients were seen.", "A total of 900 patients were seen.", [("number", "1500", "900")]),
            ("Un total de 1200 malades.", "Un total de 300 malades.", [("number", "1200", "300")]),
            ("It was 1 g.", "It was a dose of 1000 mg.", []), ("There were 1500.", "A cohort of 1500 patients.", []),
            ("In 2020 this fell.", "It fell.", []), ("The 2020 elections were held.", "Elections were held.", []),
            ("En 2019 dans la vallee, il y en avait 3.", "Il y en avait 3.", []),
            ("It grew in 2019.", "It grew in 2018.", [("number", "2019", "2018")])):
        assert _found(statement, sentence) == want, (statement, _found(statement, sentence))
    odd = "It cost 5 m" + chr(0x131) + "llion, 3 million" + chr(0x17F) + "."
    assert compare.differences(odd, odd) == [], "a letter that looks like another"
    long = "The roost held 54 animals. " * 90
    assert compare.differences("It held 12.", long) == [] == compare.differences(long, "It held 12."), "read in part"
    table = " ".join(str(n * 7 + 3) for n in range(400))
    start = time.perf_counter()
    assert compare.differences(table, table[::-1]) == []
    assert time.perf_counter() - start < 0.3, "a table costs a second"

    def broken(*args, **kwargs):
        raise KeyError("odd")

    monkeypatch.setattr(compare, "differences", broken)
    held = quotations.given(aq._messages())
    assert quotations.check(aq.ANSWER, held) == aq.KEPT, "one failure took every quotation"
    line = ci.BUDGET.splitlines()[5].strip()
    [done], _manager = ci._run(owned, tmp_path, monkeypatch, f'It is set: "{line}" [budget.py:6].')
    assert "1 of 1 point to lines the search gave" in done["data"]["final_text"], done
