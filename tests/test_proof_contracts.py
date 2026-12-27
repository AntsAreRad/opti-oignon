"""Whatever is taken from a source comes with the complete sentence that justifies it, and where it stands: the model
is told so, and rules -- never a model -- say whether it did.

  * PR1 -- A SENTENCE IS READ BY RULES: abbreviations, initials, decimals and a reference's number end none; a list's
    item, a heading, a title line, a table row and a blank line do; a line's end or a page's does not.
  * PR2 -- WHOLE IS THE WHOLE SENTENCE, one or several; words of one are cut, and the complete one is given.
  * PR3 -- EACH CITATION SAYS ITS PROOF: whole, cut or none, with the lines where the sentence stands, even when the
    citation names only some of them; a quotation serves its own statement alone.
  * PR4 -- THE STATEMENT BEFORE A QUOTATION is the one compared with the cited lines.
  * PR5 -- IN CODE A COMPLETE LINE is a proof, between quotation marks or as code; a piece of one is not.
  * PR6 -- THE VERDICT SAYS IT, in one line, then which citation lacks what; words that stand on other lines of the
    file are given their place.
  * PR7 -- THE AGENT IS TOLD, by its card and by its tool's own words.
  * PR8 -- A DOCUMENT'S PASSAGE HOLDS ITS SENTENCES WHOLE: what is to be quoted whole was given whole.
  * PR9 -- A TRUE QUOTATION IS NEVER CALLED ABSENT for the way its page is written: an accent written apart, words in
    bold, a word cut at a line's end, a sentence of a few letters; and nothing else is let through by it.
  * PR10 -- "NO" AND A LONE CAPITAL end a sentence where a sentence starts after them, not before a number or a name.
  * PR11 -- THE CHECK IS FAST on many wide citations with nothing true in them, and the fast words are the slow ones."""
import pytest

from opti_oignon.mycelium import gate, passage

BUDGET_S = {
    "test_pr1_a_sentence_is_read_by_rules": 2.0,
    "test_pr2_whole_is_the_whole_sentence": 2.0,
    "test_pr3_each_citation_says_its_proof": 2.0,
    "test_pr4_the_statement_before_a_quotation[wrong]": 2.0,
    "test_pr4_the_statement_before_a_quotation[right]": 2.0,
    "test_pr5_in_code_a_complete_line": 2.0,
    "test_pr6_the_verdict_says_it": 2.0,
    "test_pr7_the_agent_is_told": 5.0,
    "test_pr8_a_passage_holds_its_sentences_whole": 2.0,
    "test_pr9_a_true_quotation_is_never_absent": 2.0,
    "test_pr10_no_and_a_lone_capital": 2.0,
    "test_pr11_the_check_is_fast": 6.0,
}
TEXT = """Results
The zanzibar roost held forty animals at dusk, and it was
then left (Smith et al. 2010), e.g. at Fig. 3 of J. Doe.12 A mass of 3.5 kg was seen [4, 5]. It was
[Page 4]
Dr. Smith who left. Was it?

- First item without a mark
- Second item is here. With two
# Heading of a part
| a row | of three | cells |
Last words of the file"""
LINES = TEXT.split("\n")


def _said(claim, lines=LINES, path="bats.pdf", at="2-4"):
    shown = gate.Shown()
    shown.keep("/r", path, 1, lines)
    result = gate.check(claim.replace("@", f"[{path}:{at}]"), shown, lambda root, name: lines)
    return result["checked"], gate.said(result, True)


def test_pr1_a_sentence_is_read_by_rules():
    """PR1 -- a sentence ended by an abbreviation, a decimal, a line or a page, or one that runs into the next block
    -> RED."""
    text = passage.paged(TEXT)
    assert len(text) == len(TEXT) and "[Page" not in text
    assert [passage.said(text[a:b]) for a, b in passage.sentences(text)] == [
        "Results",
        "The zanzibar roost held forty animals at dusk, and it was then left (Smith et al. 2010), e.g. at Fig. 3 of "
        "J. Doe.12", "A mass of 3.5 kg was seen [4, 5].", "It was Dr. Smith who left.", "Was it?",
        "First item without a mark", "Second item is here.", "With two", "Heading of a part",
        "| a row | of three | cells |", "Last words of the file"]


def test_pr2_whole_is_the_whole_sentence():
    """PR2 -- a sentence short of its start, its end or a digit taken for whole, or a whole one refused -> RED."""
    text = passage.paged(TEXT)
    for quote in ("A mass of 3.5 kg was seen.", "a mass of 3.5 kg was seen [4, 5]", "It was Dr. Smith who left. Was it?",
                  "First item without a mark", "Last words of the file"):
        assert passage.judged(text, quote)[0] == "whole", quote
    for quote in ("mass of 3.5 kg was seen", "The zanzibar roost held forty animals at dusk", "Smith who left. Was it?",
                  "A mass of 3.5 kg was"):
        state, start, end = passage.judged(text, quote)
        assert state == "cut" and passage.judged(text, passage.said(text[start:end]))[0] == "whole", quote
    assert passage.judged("The mean of the group was 3.5.", "The mean of the group was 3")[0] == "cut"
    assert passage.judged(text, "The zanzibar roost [...] it was then left")[0] == "cut"
    assert passage.judged(text, "The zanzibar roost held fifty animals")[0] == "absent"
    assert passage.judged(text, "Was it?")[0] == "whole" and passage.judged(text, "Results") is None
    assert passage.judged(text, "at Fig") is None and passage.judged(text, "was") is None


def test_pr3_each_citation_says_its_proof():
    """PR3 -- a proof not seen, one given to a citation that quotes nothing, or its lines wrong -> RED."""
    [item], _ = _said('It left in the evening. "It was Dr. Smith who left." @')
    assert (item["proof"], item["at"], item["sentence"]) == ("whole", "3-5", "It was Dr. Smith who left."), item
    [item], _ = _said('The mass is given: "mass of 3.5 kg was seen" @.')
    assert (item["proof"], item["at"], item["sentence"]) == ("cut", "3", "A mass of 3.5 kg was seen [4, 5]."), item
    first, second = _said('It says "A mass of 3.5 kg was seen." @. The roost was left @.')[0]
    assert (first["proof"], second["proof"]) == ("whole", "none"), (first, second)
    [item], _ = _said('It says "A mass of 3.5 kg was seen." @', at="5")
    assert item["proof"] == "none" and item["misquoted"], item
    held = ['He said "leave the roost. Go now" to all of them.', "Then he left."]
    [item], _ = _said('They were told. "He said "leave the roost. Go now" to all of them." @', lines=held, at="1")
    assert item["proof"] == "whole" and "misquoted" not in item, item


@pytest.mark.parametrize("claim, missing", [('The mass was 4.7 kg. "A mass of 3.5 kg was seen." @', ["4.7"]),
                                            ('The mass was 3.5 kg. "A mass of 3.5 kg was seen." @', None)],
                         ids=("wrong", "right"))
def test_pr4_the_statement_before_a_quotation(claim, missing):
    """PR4 -- a statement whose number is not the source's passed because a true sentence follows it -> RED."""
    [item], _ = _said(claim)
    assert item["proof"] == "whole" and item.get("missing") == missing, item


def test_pr5_in_code_a_complete_line():
    """PR5 -- a complete line of code not a proof, or a piece of one taken for it -> RED."""
    code = ["def turn(tokens):", "    limit = min(tokens, 4096)  # the cap", "    return limit"]
    for claim, proof in (("The cap is 4096: `limit = min(tokens, 4096)  # the cap` @.", "whole"),
                         ('The cap is 4096: "limit = min(tokens, 4096) # the cap" @.', "whole"),
                         ("The cap is 4096.\n```python\nlimit = min(tokens, 4096)  # the cap\n```\n@", "whole"),
                         ("The cap is 4096: `min(tokens, 4096)` @.", "cut"), ("`turn` caps the tokens @.", "none")):
        [item], _ = _said(claim, lines=code, path="budget.py", at="1-3")
        assert item["proof"] == proof, (claim, item)


def test_pr6_the_verdict_says_it():
    """PR6 -- a citation with no sentence, or with a piece of one, passed without a word -> RED."""
    _, said = _said('It says "A mass of 3.5 kg was seen." @. The roost was left @. It notes "mass of 3.5 kg was seen" @.')
    assert "1 of 3 quote the complete sentence they stand on, word for word" in said, said
    assert "\nNo sentence quoted: bats.pdf:2-4." in said, said
    assert ('\nQuoted, but not to the end of the sentence:\n- bats.pdf:2-4: the complete sentence, line 3, is "A mass of '
            '3.5 kg was seen [4, 5]."') in said, said
    _, said = _said('It says "First item without a mark" @.')
    assert '- bats.pdf:2-4 (they stand at line 7): "First item without a mark"' in said, said


def test_pr7_the_agent_is_told():
    """PR7 -- the agent's card or its tool silent on the complete sentence and its place -> RED."""
    from opti_oignon.agent import tools
    from opti_oignon.mycelium import tool

    told = tool.cited()
    assert "quote the complete source sentence that justifies it, word for word" in told and "[path:first-last]" in told
    schema = next(s for s in vars(tools).values() if getattr(s, "name", None) == tools.TOOL_MYCELIUM_SEARCH)
    assert "complete sentence" in schema.description, schema.description


def test_pr8_a_passage_holds_its_sentences_whole():
    """PR8 -- a document's passage that starts or ends inside a sentence, or one of code moved -> RED."""
    from opti_oignon.mycelium import tool

    lines = ["One is over.", "The roost was", "found at dusk", "by the river.", "It was full", "of bats.", "Last one."]
    assert tool._to_sentences(lines, "a.pdf", 3, 5) == (2, 6)
    assert tool._to_sentences(lines, "a.pdf", 2, 4) == (2, 4) and tool._to_sentences(lines, "a.py", 3, 5) == (3, 5)
    long = ["word " * 5] * 100
    first, last = tool._to_sentences(long, "a.pdf", 50, 60)
    assert (50 - first, last - 60) == (tool.MORE_LINES, tool.MORE_LINES), (first, last)


def test_pr9_a_true_quotation_is_never_absent():
    """PR9 -- a sentence of the source called absent for an accent, a mark or a hyphen, or a false one let through
    -> RED."""
    apart = "Le cafe" + chr(0x301) + " est servi chaud ici. It is so. No."
    bold = "**The fee** is ten `euros` a _month_. The rate is 2 * 3 * 4 of it."
    cut = "The represen-\ntation of the well-\nknown mid-term model is com-\n[Page 4]\nplete. It holds."
    for text, quote in ((apart, "Le caf" + chr(0xE9) + " est servi chaud ici."), (apart, "It is so."),
                        (bold, "The fee is ten euros a month."), (bold, "**The fee** is ten `euros` a _month_."),
                        (cut, "The representation of the well-known mid-term model is complete."),
                        (cut, "The represen- tation of the well- known mid-term model is com- plete.")):
        text = passage.paged(text)
        state, start, end = passage.judged(text, quote)
        assert state == "whole", (quote, state)
        assert (start == 0 or text[start - 1].isspace()) and text[end - 1] == ".", text[start:end]
    text = passage.paged(cut)
    for quote in ("The representation of the well-known midterm model is complete.", "The rate is 2 3 4 of it.",
                  "The representation of the well-known mid-term mo-del is complete."):
        assert passage.judged(text if "model" in quote or "mo-" in quote else bold, quote)[0] == "absent", quote
    code = "total = call(**given)\nx = a + b\nx = a + b + c"
    assert passage.judged(code, "x = a + b", document=False) == ("whole", 22, 31)
    assert passage.judged(code, "total = call(given)", document=False)[0] == "absent"
    assert passage.judged(code, "a + b", document=False) is None
    assert passage.judged("n = 2  # *twice* the cap", "n = 2  # twice the cap", document=False)[0] == "absent"


def test_pr10_no_and_a_lone_capital():
    """PR10 -- a complete sentence called cut for the word it ends with, or one ended by an initial -> RED."""
    for text, first in (("The answer to it is no. The drug failed.", "The answer to it is no."),
                        ("Patients received vitamin C. They got better.", "Patients received vitamin C."),
                        ("It is written in no. 5 of the list.", "It is written in no. 5 of the list."),
                        ("It was seen by J. Smith and A. Le Goff.", "It was seen by J. Smith and A. Le Goff.")):
        a, b = passage.sentences(text)[0]
        assert text[a:b] == first, text[a:b]
        assert passage.judged(text, first)[0] == "whole"


def test_pr11_the_check_is_fast():
    """PR11 -- a check that takes seconds on an answer of false quotations, or fast words that are others -> RED."""
    import time

    lines = [f"The site {n} held {n * 3} animals at dusk, and it was left by the group in the evening of the day."
             for n in range(4000)]
    shown = gate.Shown()
    shown.keep("/r", "a.md", 1, lines)
    said = "\n\n".join(
        " ".join(f'"The place {n} {k} never held any of the animals that were named" and' for k in range(5))
        + f" more [a.md:{n * 60 + 1}-{n * 60 + 400}]." for n in range(50))
    begun = time.perf_counter()
    result = gate.check(said, shown, lambda root, name: lines)
    assert all(len(item["misquoted"]) == 5 for item in result["checked"]) and time.perf_counter() - begun < 2.0
    odd = "a" + chr(0x200B) + " \n**b c**" + chr(0xA0) + chr(0x2019) + "d-\ne" + chr(0x301) + " _f_ `g` * h" + chr(0xFB01)
    for text in (TEXT, passage.paged(TEXT), odd, "\n ".join(lines[:9])):
        for document in (True, False):
            assert passage._words(text, document) == passage.folded(text, document)[0], (text[:40], document)
