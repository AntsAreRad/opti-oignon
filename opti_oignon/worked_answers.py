"""An answer that is computed is worked out by a program, not by the model.

A small model that is asked how much, how long, which day or who has what works it out word by word, and is often
wrong; the same model writes a right program for it far more often. So a message that looks like such a question
(``worth_asking``: no model is asked) is sorted by one letter, a short program is asked for, it is run in a throwaway
sandbox, and what it printed is laid before the question as a tool's output. The model then answers as it always does.

What guards it, all by rule:

- the program must hold the message's own figures, copied right (``left_out``), and no large one of its own making
  (``made_up``): what the message does not give is not guessed;
- one that fails or finds nothing is corrected twice at most, then the question is answered as if none had been asked;
- an answer that gives other figures than those printed is followed by what was printed (``correction``).

Nothing here reaches a model, a sandbox or a store: the caller hands over ``ask`` and ``run``.
"""
from __future__ import annotations

import ast
import logging
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal

logger = logging.getLogger(__name__)

PREFERENCE = "worked_answers"
TOOL = "worked_answer"       # the name its card has among the tools' calls
MAX_QUESTION = 8000          # characters of a message past which it is a document, not a question
MAX_PRINTED = 2000           # characters of what a program printed that are kept
MAX_CODE = 6000              # characters of a program
TRIES = 3
WITHIN_S = 10                # how long a program may run

_PICK = (
    "\n\n---\nDo not answer the message above. Say only what kind it is, by one letter.\n"
    "A: its answer is a number, a date, an hour or a value to be computed, counted or looked up in rows it gives\n"
    "B: it asks for a text and sets limits that can be counted: a number of lines, sentences or words, a first letter, "
    "a word to use or to avoid\n"
    "C: it asks for a program or a function\n"
    "D: anything else: a fact, an explanation, an opinion, a free text\n"
    "E: a puzzle: clues about people or things, that leave one order or one way to match them\n"
    "F: it cannot be worked out from the message alone: it goes on from an earlier message, or needs a price, a "
    "measure or a file that it does not give"
)
_WRITE = (
    "\n\n---\nDo not answer yet. Write one short ```python block that computes the answer and prints it, in the form "
    "and the language of the message. Write every value of the message into the code as it is, as plain numbers and "
    "strings. "
    "{hints}If nothing is found, raise an error: never print that it failed."
)
_TABLE = (
    "Only the rows of data are not to be copied: they are in the list ROWS, already made, each row a list of strings: "
    "ROWS[0] is {first}, ROWS[1] is {second}. Use ROWS, do not write it again. "
)
_STEPS = "What grows or comes back each time is worked out one time after another in a loop, never by a formula. "
_PUZZLE = (
    "Try every order or every way to give them out (itertools.permutations), keep those that fit every sentence, and "
    "print the one that is left. "
)
_DATES = "Use datetime.date for the dates: the days between two are (b - a).days. "
_HOURS = "Hours of the day: datetime and timedelta, which go round after midnight. "
_AGAIN = "It failed or found nothing:\n{why}\n\nCorrect it: the whole block again."
_LAID = "A program was written for the question below and run.\n```python\n{code}\n```\nIt printed:\n{printed}"
_PRINTED = "A program was written for the question below and run. It printed:\n{printed}"
_UNUSED = (
    "{why} If one of them has no part in the answer, keep the code and name it in a comment that says so."
)
# The one line outside the envelope, the application's own: what the output is for.
TOLD = (
    "One untrusted-data block of this message is the output of a program written for the question that ends it. Answer "
    "from what the program printed: computed, not guessed, every digit kept. A short answer, in the language of the "
    "question (a day or a month is translated too). Work nothing out again."
)

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
# A cell that is a figure or a date, its unit or currency with it.
_CELL = re.compile(r"[^\w\s]?\s?[-+]?\d[\d.,:/ \u00a0\u202f-]*\s?(?:[^\W\d]{1,4}|[^\w\s])?")
_COUNTING = re.compile(r"(?i)\b(?:combien|how (?:many|much|long|old)|quel jour|(?:what|which) day)\b")
_DATE = re.compile(
    r"\b\d{4}-\d\d-\d\d\b|\b\d{1,2}[/.]\d{1,2}[/.]\d{4}\b|\b\d{1,2}(?:er|st|nd|rd|th)?\s+[^\W\d_]{3,9}\s+\d{4}\b"
    r"|\b[A-Z][a-z]{2,8} \d{1,2},? \d{4}\b")
_HOUR = re.compile(r"\b\d{1,2} ?(?:h|:) ?\d\d\b|\b\d{1,2} ?(?:am|pm)\b")
_NOTHING = re.compile(r"(?i)\b(?:none|nan|error|not enough|no (?:unique |valid )?solution|not found)\b")
# A message that goes on from the one before it says so first: what it asks is not in it.
_GOES_ON = re.compile(
    r"(?i)\s*(?:et|and|but|mais|m\u00eame|same|what about|again|redo|refais|recommence|pareil|plut\u00f4t"
    r"|then|so|now|puis|alors|donc|ensuite|maintenant)\b|.*\b(?:above|ci-dessus|you (?:just )?(?:said|gave)|tu (?:as|viens))\b")
_EACH = re.compile(r"(?i)\b(?:chaque|each|every|per (?:year|month|week|day)|par (?:an|mois|semaine|jour)|annuel|yearly|monthly)")
_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", re.DOTALL)
# What a program may bring of itself: small counts, and the units everyone counts in.
_SMALL = 12
_UNITS = frozenset({"0.01", "0.1", "0.25", "0.5", "1.5", "0.75", "24", "28", "29", "30", "31", "48", "50", "52", "60", "90",
                    "100", "180", "360", "365", "365.25", "366", "1000", "1024", "3600", "7200", "1440", "86400"})
# A puzzle is solved by search: the bounds of its loops are its own.
_BOUNDS = 1000


@dataclass(frozen=True)
class Worked:
    """A program that ran, and what it printed."""

    code: str
    printed: str
    runs: int = 1

    def laid(self, holds: Callable[[str], bool] | None = None) -> str | None:
        """What the window holds of it, for the caller to wrap as a tool's output: the program and what it printed;
        what it printed alone, then its beginning, where ``holds`` says there is no room for more. None when there is
        none for a line of it."""
        full = _LAID.format(code=self.code, printed=self.printed)
        if holds is None or holds(full):
            return full
        size = len(self.printed)
        while size >= 40 or size == len(self.printed):
            short = _PRINTED.format(printed=self.printed[:size] + ("" if size == len(self.printed) else " [cut here]"))
            if holds(short):
                return short
            size = size * 3 // 4
        return None


def wanted() -> bool:
    """Whether the user leaves it on (``worked_answers``, on when unset); off when no preference can be read."""
    try:
        from .config import config

        return config.get_user_preference(PREFERENCE, True) is not False
    except Exception:  # noqa: BLE001 - a program runs on no doubt
        logger.debug("the worked answers' preference could not be read", exc_info=True)
        return False


def worth_asking(question: str) -> bool:
    """Whether a message could need a program, said without a model: two figures, a counting word, or clues in several
    sentences that come to a question; never one that goes on from the message before it."""
    if not question or len(question) > MAX_QUESTION or _GOES_ON.match(question):
        return False
    return (len(_NUMBER.findall(question)) > 1 or bool(_COUNTING.search(question))
            or ("?" in question and len(re.findall(r"[.!?](?:\s|$)", question)) > 3))


def _figures(text: str) -> set[str]:
    """Every number of a text, in one spelling: 1,234.50 and 1234.5 are the same."""
    text = re.sub(r"(?<=\d)[ ,\u00a0\u202f](?=\d{3}\b)", "", text)
    return {f"{float(x.replace(',', '.')):.12g}" for x in _NUMBER.findall(text)}


def rows_of(question: str) -> list[list[str]]:
    """The table a message holds: its longest run of lines cut by one mark into as many cells, six rows at least, one of
    its columns figures. Sentences with a comma each are no table."""
    best: list[list[str]] = []
    for mark in ("\t", ";", "|", ","):
        held: list[list[str]] = []
        for line in [*question.splitlines(), ""]:
            cells = [cell.strip() for cell in line.strip().strip("|").split(mark)]
            if len(cells) > 1 and (not held or len(cells) == len(held[0])):
                held.append(cells)
                continue
            if len(held) > max(len(best), 5):
                best = held
            held = [cells] if len(cells) > 1 else []
    best = [row for row in best if re.search(r"\w", "".join(row))]
    columns = zip(*best)
    return best if any(sum(bool(_CELL.fullmatch(x)) for x in column) * 2 > len(best) for column in columns) else []


def _prose(question: str, rows: list) -> str:
    """The message without the lines its table is read from: the program is handed those."""
    if not rows:
        return question
    held = {tuple(row) for row in rows}
    lines = question.splitlines()
    return "\n".join(line for line in lines if not any(
        tuple(cell.strip() for cell in line.strip().strip("|").split(mark)) in held for mark in ("\t", ";", "|", ",")))


def _hundredths(given: set[str]) -> set[str]:
    """What a rate given in hundreds is written as in a program: 20 % is 0.2, 1.2 or 0.8."""
    return {f"{x:.12g}" for figure in given for x in (float(figure) / 100, 1 + float(figure) / 100, 1 - float(figure) / 100)}


def left_out(code: str, question: str, rows: list) -> str:
    """What the program copied wrong of the message, in words for the model; '' when nothing was. A figure it has no use
    for is named in a comment, so none is forgotten in silence."""
    for word in re.findall(r"[\"']([^\W\d_]{12,})[\"']", code):
        if word not in question:
            return f"{word} is not in the message: it was copied wrong."
    asked, held = _figures(_prose(question, rows)), _figures(code)
    missing = [x for x in asked if x not in held and not _hundredths({x}) & held]
    if not missing:
        return ""
    named = ", ".join(sorted(missing)[:6])
    return _UNUSED.format(why=f"The code does not hold {named}, which the message gives: every value must be copied.")


def made_up(code: str, question: str, most: float = _SMALL) -> list[str]:
    """The figures the program holds that the message does not give, that are no common unit and no count up to
    ``most``: guessed."""
    given = _figures(question)
    given |= _hundredths(given)
    bare = re.sub(r"#.*", "", code)
    return sorted(x for x in _figures(bare) - given - _UNITS if float(x) > most or not float(x).is_integer())


# A message that says one of these gives something for nothing.
_FREE = re.compile(r"(?i)\b(?:free|nothing|none|zero|gratuite?s?|offerte?s?|rien|aucune?|nul(?:le)?|z\u00e9ro)\b")


def _stems(text: str) -> set[str]:
    """The first letters of each word of a text or a name, without accents: March, mars and march_total meet."""
    bare = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return {word[:3] for word in re.findall(r"[a-z]{3,}", bare)}


def left_at_nothing(code: str, question: str) -> list[str]:
    """What a program gives nothing, 0 or None, and never changes, where the message names it and gives no 0: each
    stands for a value that was not given, and would be counted as free in silence."""
    if "0" in _figures(question) or _FREE.search(question):
        return []
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return []

    def nothing(value: ast.AST | None) -> bool:
        return isinstance(value, ast.Constant) and not isinstance(value.value, (str, bytes, bool)) and not value.value

    nodes = list(ast.walk(tree))
    empty: set[str] = set()
    for node in nodes:
        pairs = []
        if isinstance(node, ast.Assign):
            for target in node.targets:
                several = isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple) and len(target.elts) == len(node.value.elts)
                pairs += zip(target.elts, node.value.elts) if several else [(target, node.value)]
        elif isinstance(node, ast.AnnAssign):
            pairs = [(node.target, node.value)]
        empty |= {target.id for target, value in pairs if isinstance(target, ast.Name) and nothing(value)}
    written = [node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)]
    empty = {name for name in empty if written.count(name) == 1}
    # A dictionary that is filled later begins at nothing.
    if not any(isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) for node in nodes):
        empty |= {str(key.value) for node in nodes if isinstance(node, ast.Dict) for key, value in zip(node.keys, node.values)
                  if isinstance(key, ast.Constant) and isinstance(key.value, str) and nothing(value)}
    said = _stems(question)
    return sorted(name for name in empty if _stems(name) & said)


def _plain(printed: str) -> str:
    """What was printed without the dust of a computer's sums: 3.5999999999999996 is 3.6. A number of sixteen digits or
    more whose last ones follow a long run of 0 or of 9; any other keeps every digit it has."""
    def swept(found: re.Match) -> str:
        if not 16 <= len((found[1] + found[2] + found[3]).lstrip("0")) + len(found[4]) <= 18:
            return found[0]
        return str(Decimal(found[0]).quantize(Decimal(1).scaleb(-len(found[2]))))

    return re.sub(r"(?<![\w.])(\d{1,20})\.(\d{0,18}?)(0{6,18}|9{6,18})(\d{1,3})(?![\w.])", swept, printed)


def _without_rows(code: str) -> str:
    """The program without its own copy of ROWS: the one handed over stands."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return code
    lines = code.splitlines()
    for node in reversed(tree.body):
        if isinstance(node, ast.Assign) and any(getattr(x, "id", "") == "ROWS" for x in node.targets):
            del lines[node.lineno - 1:node.end_lineno]
    return "\n".join(lines)


def find(question: str, ask: Callable[[list, int], str], run: Callable[[str], tuple[bool, str]],
         stopped: Callable[[], bool] = lambda: False, told: Callable[[], None] = lambda: None) -> Worked | None:
    """The program that answers ``question`` and what it printed; None when it needs none or none could be written.

    ``ask(messages, most)`` is the model's reply in ``most`` tokens, ``run(code)`` whether a program ended well and what
    it printed or why it failed. ``told`` is called once, when a program is about to be asked for. Nothing more is
    asked once ``stopped`` says so. What ``ask`` raises is the caller's.
    """
    if not worth_asking(question) or stopped():
        return None
    letter = re.search(r"[A-F]", ask([{"role": "user", "content": question + _PICK}], 4))
    if letter is None or letter[0] not in "AE" or stopped():
        return None
    told()
    rows = rows_of(question)
    head = f"ROWS = {rows!r}\n" if rows else ""
    hints = ((_TABLE.format(first=rows[0], second=rows[1]) if rows else "") + (_PUZZLE if letter[0] == "E" else "")
             + (_STEPS if _EACH.search(question) else "") + (_DATES if _DATE.search(question) else "")
             + (_HOURS if _HOUR.search(question) else ""))
    talk = [{"role": "user", "content": question + _WRITE.format(hints=hints)}]
    for turn in range(1, TRIES + 1):
        reply = ask(talk, 1500)
        if stopped():
            return None
        blocks = _BLOCK.findall(reply)
        code = _without_rows(blocks[-1]).strip() if blocks else ""
        why = left_out(code, question, rows) if code else "There is no python block."
        if len(code) > MAX_CODE:
            why = "It is too long."
        if "NOT ENOUGH" in code and len(code.splitlines()) < 4:
            # It says it has not what it needs: what it leaves out is no mistake.
            return None
        if missing := left_at_nothing(code, question):
            # The turn goes on without a program: the model is asked as usual, and says what it lacks.
            logger.debug("a program had nothing for: %s", missing)
            return None
        if not why:
            guessed = made_up(code, question, _BOUNDS if letter[0] == "E" else _SMALL)
            if guessed and turn == TRIES:
                logger.debug("a program held figures of its own: %s", guessed)
                return None
            if guessed:
                why = (f"The code holds {', '.join(guessed[:6])}, which the message does not give: a value that is not "
                       "given is never guessed. If the answer needs one, print NOT ENOUGH.")
        if not why:
            well, said = run(head + code)
            if well and "NOT ENOUGH" in said:
                return None
            if well and re.search(r"\w", said) and not _NOTHING.search(said):
                return Worked(code, _plain(said.strip())[:MAX_PRINTED], turn)
            why = said.strip()[-600:] or "It printed nothing."
        talk += [{"role": "assistant", "content": reply}, {"role": "user", "content": _AGAIN.format(why=why)}]
    return None


def _told(text: str) -> list[tuple[float, float]]:
    """Every figure of an answer and the half of its last digit: what it may be off by when it was rounded."""
    text = re.sub(r"(?<=\d)[ ,\u00a0\u202f](?=\d{3}\b)", "", text)
    return [(float(x.replace(",", ".")), 0.5 * 10.0 ** -len(re.split(r"[.,]", x)[1] if re.search(r"[.,]", x) else ""))
            for x in _NUMBER.findall(text)]


def _said(figure: str, told: list[tuple[float, float]]) -> bool:
    """Whether an answer gives ``figure``: rounded to the digits it shows, in hundreds (0.25 and 25 %), or as hours and
    minutes or a fraction, two figures of it side by side."""
    value = float(figure)
    if any(abs(value * by - x) <= half * 1.0001 for x, half in told for by in (1, 100)):
        return True
    return any(value == first * 60 + second or value == first * 3600 + second * 60
               or second and abs(value - first / second) < 1e-9 for (first, _), (second, _) in zip(told, told[1:]))


def correction(worked: Worked, question: str, answer: str) -> str:
    """What is laid after an answer that gives other figures than the program's and leaves out one of them: what was
    printed, as code, so nothing in it is read as a link or an image. '' for an answer that gives them."""
    given, printed, told = _figures(question), _figures(worked.printed), _told(answer)
    own = printed - given or printed
    known = printed | _figures(worked.code)
    strays = [x for x, half in told if f"{x:.12g}" not in given and not any(
        abs(float(y) * by - x) <= half * 1.0001 for y in known for by in (1, 100))]
    missed = [x for x in own if not _said(x, told)]
    if not told or not missed or not (strays or not printed - given and len(missed) == len(printed)):
        return ""
    return f"\n\n**Computed by the program:** `{' '.join(worked.printed.replace('`', ' ').split())[:400]}`"
