"""A quotation is the source's own words, or said not to be.

  * QT1 -- THE FOLD IS ITS TABLE: a page's typography, its line ends and ligatures meet the plain characters; case,
    accents, digits and raised digits never fold.
  * QT2 -- THE PLACE IS THE TEXT'S OWN: in its characters as written; none inside a ligature.
  * QT3 -- A QUOTATION NOT IN THE CITED LINES IS NAMED, one faithful is not, one with words left out is read by its
    pieces in order; a name between quotation marks, and code, are no quotation.
  * QT4 -- NOTHING IS SAID OF WHAT WAS NOT READ: with a citation of the sentence unread, no quotation is judged.
  * QT5 -- A DOCUMENT'S NAME in a sentence is no word to find in its lines."""
from opti_oignon.mycelium import gate, passage

BUDGET_S = {
    "test_qt1_the_fold_is_its_table": 2.0,
    "test_qt2_the_place_is_the_texts_own": 2.0,
    "test_qt3_a_quotation_not_in_the_cited_lines": 2.0,
    "test_qt4_nothing_said_of_what_was_not_read": 2.0,
    "test_qt5_a_documents_name": 2.0,
}
LINES = ["The zanzibar roost held forty animals at dusk,", "and the colony\u2019s calls rose above ninety kilohertz.",
         "A mass of 10\u2079 kg was \ufb01rst reported in 1998."]


def _checked(claim, lines=LINES, cited="[bats.pdf:1-3]", kept=None):
    shown = gate.Shown()
    shown.keep("/r", "bats.pdf", 1, lines if kept is None else kept)
    result = gate.check(f"{claim} {cited}.", shown, lambda root, path: lines)
    return result, gate.said(result, True)


def test_qt1_the_fold_is_its_table():
    """QT1 -- a quotation lost to the page's typography, or one met that differs by a digit, a case or an accent ->
    RED."""
    text = "\n".join(LINES)
    for quote in ("held forty animals at dusk, and the colony's calls rose", "kg was first reported in 1998",
                  "held  forty\tanimals at dusk", "The zanzibar roost held forty", "the zanzibar roost held forty.",
                  "a mass of 10\u2079 kg was"):
        assert passage.locate(text, quote), quote
    for quote in ("a mass of 109 kg was first", "held fourty animals at dusk", "The Zanzibar roost held forty",
                  "above ninety kilohertz. A mass of 10 kg"):
        assert passage.locate(text, quote) == [], quote
    assert passage.locate("l'\u00e9t\u00e9 fut tr\u00e8s chaud", "l\u2019\u00e9te\u0301 fut tre\u0300s chaud"), "NFC"
    assert passage.locate("l'\u00e9t\u00e9 fut tr\u00e8s chaud", "l'ete fut tres chaud") == []
    pairs = (("\u201c", '"'), ("\u00ab", '"'), ("\u2013", "-"), ("\u2212", "-"), ("\u2026", "..."), ("\u00ad", ""),
             ("\ufb03", "ffi"), ("\u00a0", " "))
    assert [passage.folded(a)[0] for a, _b in pairs] == [b for _a, b in pairs]


def test_qt2_the_place_is_the_texts_own():
    """QT2 -- a place counted in folded characters or in bytes, a passage starting inside a ligature, an occurrence
    lost -> RED."""
    text = "\u00e9t\u00e9 \u2026 the \ufb01rst\u00ad  roost held forty, the first roost held forty"
    found = passage.locate(text, "first roost held forty")
    assert [text[a:b] for a, b in found] == ["\ufb01rst\u00ad  roost held forty", "first roost held forty"], found
    assert [text[a:b] for a, b in passage.locate(text, "irst roost held forty")] == ["irst roost held forty"]
    assert passage.locate(text, "too short") is None and passage.locate(text, "") is None


def test_qt3_a_quotation_not_in_the_cited_lines():
    """QT3 -- an altered quotation passed without a word, or a faithful one named -> RED."""
    for claim in ('The paper says "the zanzibar roost held forty animals"', 'It notes \u201cthe colony\'s calls rose above '
                  'ninety kilohertz.\u201d', 'Selon eux, \u00ab\u00a0held forty animals [...] above ninety kilohertz\u00a0\u00bb',
                  'The option "zanzibar" is named', 'It calls `"no such words are here"`', 'No quotation at all'):
        result, said = _checked(claim)
        assert "misquoted" not in result["checked"][0] and "Between quotation" not in said, (claim, said)
    for claim in ('The paper says "the zanzibar roost held fifty animals"',
                  'It notes \u00ab\u00a0above ninety kilohertz [...] held forty animals\u00a0\u00bb',
                  'It says \u201cthe roost was empty at dawn\u201d'):
        result, said = _checked(claim)
        assert result["checked"][0]["verdict"] == "shown" and len(result["checked"][0]["misquoted"]) == 1, claim
        assert "Between quotation marks, but not word for word in the cited lines:\n- bats.pdf:1-3: " in said, said


def test_qt4_nothing_said_of_what_was_not_read():
    """QT4 -- a quotation said altered while one of the sentence's citations could not be read -> RED."""
    claim = 'The paper says "the roost was empty at dawn"'
    result, _said = _checked(claim, cited="[bats.pdf:1-3] [other.pdf:4]")
    assert [i["verdict"] for i in result["checked"]] == ["shown", "unseen"]
    assert not [i for i in result["checked"] if "misquoted" in i], result
    result, _said = _checked(claim, cited="[bats.pdf:1] [bats.pdf:2-3]")
    assert all(i["misquoted"] for i in result["checked"]), result
    result, _said = _checked('It says "held forty animals at dusk"', cited="[bats.pdf:1] [bats.pdf:2-3]")
    assert not [i for i in result["checked"] if "misquoted" in i], result


def test_qt5_a_documents_name():
    """QT5 -- the name of the PDF or the Word file a sentence speaks of said missing from its lines -> RED."""
    for name in ("bats.pdf", "field_notes.docx"):
        result, said = _checked(f"As {name} says, the roost held animals")
        assert "missing" not in result["checked"][0], said
