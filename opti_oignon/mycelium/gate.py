"""The citation gate: the citations an agent's final answer gives, checked against the lines the run's
``mycelium_search`` gave the model -- mechanically, with no model.

A citation is ``[path:first-last]`` or ``[path:line]``, the form the tool gives; a path the search showed is read as
it was given, spaces and brackets included. Each citation gets one verdict, on its PROVENANCE only:

* ``unseen``: no passage the Mycelium's search gave this run holds these lines of this path (lines the run read
  with another tool are not counted);
* ``gone``: the file cannot be read now under the root it was shown from (``index.file_lines``: never a link,
  never a path out of the root);
* ``modified``: a cited line no longer reads as it did when it was shown;
* ``empty``: the cited lines hold no word;
* ``shown`` otherwise: the citation points to lines the run was shown, unchanged.

The gate never says a claim is right. Words the claim puts between quotation marks, three at least, are looked for in
its lines word for word (``passage.holds``): a quotation they do not hold is named, with the lines of the file that
do when some do. Each citation is owed its PROOF, the complete sentence of the source it stands on (a complete line in
code), quoted: ``whole`` when a quotation of its claim is one, word for word; ``cut`` when it is only words of one,
the complete sentence then given; ``none`` when nothing is quoted. A claim and the sentences it
quotes are set side by side (``factcheck.compare``): a denial, a rise, a cause or a certainty one has and not the other
is named. Beside the verdict it gives an
ALERT: the identifiers and numbers of the
citing claim that are in none of the lines its claim cites (a word the gate does not read is not compared, so a
missing alert proves nothing). The claim of a citation is the whole sentence that holds it (an abbreviation's period
does not end one), the citations of that sentence checked together against all their lines; a citation that stands
alone carries the sentence before it, or the code block just before it. Read as words: names with an underscore, an
inner capital, a leading acronym, or dots (each part found, in the lines or the cited path); backquoted code token by
token; numbers of two digits or more and decimals, digit separators and thousands groups dropped. Not read: one-digit
integers, paths and URLs, file names, domains, abbreviations (``e.g.``), the line numbers a sentence names or a
citation's range starts and ends at, a number after ``path:``.

What a run was shown is kept by its handler (``Shown``), bounded; a run past the bound is said, never guessed. A line
counts as shown only once the agent loop handed the model the text that holds it whole -- the answer as the loop's
message holds it, clipped by its caps and defanged by the untrusted wrapper (``Shown.delivered``): an answer cut keeps
the lines before the cut or the first change, an answer that never reached the model counts nothing. A line longer
than the tool's MAX_LINE_CHARS is given cut, its cut said, and counts as given. What the engine does with a prompt
longer than its context is not seen."""
import bisect
import hashlib
import logging
import re
import threading

from . import passage

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

logger = logging.getLogger(__name__)

MAX_TEXT = 200_000          # characters of an answer read for citations
MAX_CHECKED = 50            # citations checked; the others counted
MAX_KEPT_LINES = 20_000     # shown lines a run keeps (a hash each)
MAX_PATHS = 2_000           # shown paths a run keeps
MAX_PENDING = 64            # answers a run's search gave that wait for the loop to say what reached the model
MAX_BODY = 200_000          # characters of a claim's cited lines read for its words
MAX_CLAIM = 2_000           # characters around a citation read for its sentence, on each side
MAX_NAMED_WORDS = 5         # missing words named in a verdict
MAX_SAID_QUOTE = 120        # characters of a quotation named in a verdict
MAX_SAID = 4000             # characters of the verdict paragraph

CITATION = re.compile(r"\[([^\[\]\s:]{1,300}):(\d{1,7})(?:-(\d{1,7}))?\]")
LINES = re.compile(r":(\d{1,7})(?:-(\d{1,7}))?\]")
BACKQUOTED = re.compile(r"`([^`\n]{1,200})`")
CODE_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*|\d[\d_]*(?:\.\d+)?")
IDENTIFIER = re.compile(r"\b(?:[A-Za-z_][A-Za-z0-9_]*\.)+[A-Za-z_][A-Za-z0-9_]*\b|\b[A-Za-z0-9]*_[A-Za-z0-9_]+\b"
                        r"|\b[a-z]+[A-Z][A-Za-z0-9]*\b|\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*\b"
                        r"|\b[A-Z]{2,}[a-z]{2,}[A-Za-z0-9]*\b")
NUMBER = re.compile(r"(?<![A-Za-z0-9_.])\d[\d_]*(?:\.\d+)?")
BODY_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
BODY_NUMBER = re.compile(r"(?<![A-Za-z0-9_.])\d[\d_]*(?:\.\d+)?")     # not the digits of a name
SENTENCE_END = re.compile(r"[.!?](?=\s|$)|\n")
LINE_WORDS = re.compile(r"\b(?:lines?|lignes?|l\.)\s*\d{1,7}(?:\s*-\s*\d{1,7})?", re.IGNORECASE)
# A period after one of these does not end a sentence.
ABBREVIATIONS = frozenset({"i.e", "e.g", "etc", "cf", "vs", "resp", "approx", "ie", "eg", "fig", "no", "nr"})
# A dotted name that is a file's name is no word to find in its lines: the closed list of the suffixes the tool
# shows.
FILE_SUFFIXES = (".py", ".md", ".ts", ".js", ".json", ".yaml", ".yml", ".toml", ".txt", ".rs", ".svelte", ".sh",
                 ".html", ".css", ".cfg", ".ini", ".rst", ".tsx", ".jsx", ".sql", ".pdf", ".docx")
FENCE = "```"
# What an answer puts between quotation marks: the typographic pairs, the straight ones on one line. Written by code,
# as this file is ASCII: a pair's marks, and neither inside.
MARKS = (chr(0x201C) + chr(0x201D), chr(0xAB) + chr(0xBB), chr(0x201E) + chr(0x201C), '""')
MAX_SENTENCE = 400          # characters of a source's sentence given back in a verdict
QUOTED = re.compile(chr(0x201C) + "([^" + chr(0x201C) + chr(0x201D) + "]{1,2000})" + chr(0x201D) + "|"
                    + chr(0xAB) + "([^" + chr(0xAB) + chr(0xBB) + "]{1,2000})" + chr(0xBB) + "|"
                    + chr(0x201E) + "([^" + chr(0x201E) + chr(0x201C) + "]{1,2000})" + chr(0x201C)
                    + r'|(?<!\w)"([^"\n]{1,2000})"(?!\w)')
AROUND_LINES = 60           # lines read around the cited ones for the sentence that holds a quotation
MAX_QUOTED = 20             # quotations of a claim looked for

# What a model is told, wherever it is given passages: the agent's card and the turn of a project's conversation.
CITE = ("For everything you take from a source, quote the complete source sentence that justifies it, word for word, "
        "between double quotation marks, right after your statement, then where it is, as {where}. For code, quote the "
        "complete line. Never shorten, merge or reword a quoted sentence; when no sentence of the passages justifies a "
        "statement, say that the sources do not say it.")

NO_CITATION = ("This answer gives no citation in the form [path:first-last]: nothing of it was checked against the "
               "passages this run's Mycelium search gave it.")
VERDICTS = ("shown", "empty", "modified", "gone", "unseen")
REASONS = {
    "unseen": "no passage this run's Mycelium search gave holds these lines (lines read with another tool are not "
              "counted)",
    "gone": "the file cannot be read now",
    "modified": "the lines changed since they were shown",
    "empty": "the cited lines hold no word",
}
# What a citation that points to its lines may still lack, as it is asked for again.
LACKS = {"cut": "the sentence is quoted in part only", "none": "no complete sentence is quoted"}
MAX_ASKED = 12              # citations asked for again
# Top-level domains: a dotted word ending with one is an address, not a name of the code.
DOMAINS = frozenset({"com", "org", "net", "io", "dev", "fr", "de", "uk", "eu", "ai", "app", "edu", "gov"})
THOUSANDS = re.compile(r"(?<![\d.,])(\d{1,3})((?:[ ,]\d{3})+)(?![\d,])")


def _compare():
    """The rules that set a claim beside its sentence, asked for by an answer that quotes one."""
    from ..factcheck import compare

    return compare


def _differences(stated, proved, code):
    """What the comparison finds; nothing when it cannot load or fails, the citations' verdicts standing without it."""
    try:
        return _compare().differences(stated, proved, code=code)
    except Exception:  # noqa: BLE001 - the verdicts are given all the same
        logger.warning("an answer's statements could not be compared with their sentences", exc_info=True)
        return []


def _hash(line):
    return hashlib.sha256(line.encode("utf-8")).hexdigest()


class Shown:
    """What one run's ``mycelium_search`` gave the model: per (root, path), the hash of each line given. A search's
    answer is OFFERED by the handler (``offer``) and its lines count only once the agent loop says what of it the
    model was given (``delivered``: the answer as the loop's message holds it): a line counts when that text holds
    it whole, its newline too; an answer the loop cut or changed keeps the lines before the cut or the change, and an
    answer never delivered counts nothing. Bounded: past MAX_KEPT_LINES lines or MAX_PATHS paths nothing more is
    kept, and ``full`` says so; past MAX_PENDING answers waiting, the oldest is dropped (it counts nothing)."""

    def __init__(self):
        self.lines = {}         # (root, path) -> {line number: hash}
        self.count = 0
        self.full = False
        self.pending = []       # (answer, [(root, path, first, lines, ends)]), oldest first
        self.lock = threading.Lock()

    def offer(self, answer, records):
        """An answer the handler gave, and its lines: ``records`` of ``(root, path, first, lines, ends)``, ``ends``
        the offset in ``answer`` just past each line as given. Nothing counts before ``delivered``."""
        with self.lock:
            self.pending.append((answer, list(records)))
            del self.pending[:-MAX_PENDING]

    def delivered(self, answer, given):
        """The loop gave the model ``given`` for the handler's ``answer``: the whole answer, or its head before a
        cut and the loop's note. The lines ``given`` holds whole are kept; an answer the handler never offered
        (another tool's text) is ignored."""
        with self.lock:
            at = next((n for n, (text, _records) in enumerate(self.pending) if text == answer), None)
            if at is None:
                return
            _text, records = self.pending.pop(at)
        held = len(answer) if given == answer else _common(answer, given)
        for root, path, first, lines, ends in records:
            # A line given whole: its newline given too, or it ends the answer given whole.
            whole = [line for line, end in zip(lines, ends) if end < held or end == held == len(answer)]
            if whole:
                self.keep(root, path, first, whole)

    def keep(self, root, path, first, lines):
        with self.lock:
            if (root, path) not in self.lines and len(self.lines) >= MAX_PATHS:
                self.full = True
                return
            held = self.lines.setdefault((root, path), {})
            for number, line in enumerate(lines, first):
                if number in held:
                    held[number] = _hash(line)
                    continue
                if self.count >= MAX_KEPT_LINES:
                    self.full = True
                    return
                held[number] = _hash(line)
                self.count += 1

    def any(self):
        with self.lock:
            return bool(self.lines)

    def paths(self):
        with self.lock:
            return {path for _root, path in self.lines}

    def find(self, path, first, last):
        """``(root, {number: hash})`` of the shown file named ``path`` that holds every line first..last, or None."""
        with self.lock:
            for (root, shown_path), held in self.lines.items():
                if shown_path == path and all(n in held for n in range(first, last + 1)):
                    return root, {n: held[n] for n in range(first, last + 1)}
        return None


def _common(a, b):
    """The length of the longest common head of ``a`` and ``b``."""
    low, high = 0, min(len(a), len(b))
    while low < high:
        mid = (low + high + 1) // 2
        if a[:mid] == b[:mid]:
            low = mid
        else:
            high = mid - 1
    return low


def citations(text, known=()):
    """The citations of ``text`` (MAX_TEXT characters read): ``(start, end, path, first, last)``, lines in order. A
    path in ``known`` (the paths the search showed) is read as it is spelled there; any other by ``CITATION``."""
    text = text[:MAX_TEXT]
    known = {path for path in known if path}
    longest = max(map(len, known), default=0)
    # Where a known path may end: just before a ``:lines]`` (no two of them overlap: each holds one colon).
    ends = [match.start() for match in LINES.finditer(text)] if known else []
    out = []
    at = text.find("[")
    while at != -1:
        found = None
        if ends:
            low = bisect.bisect_right(ends, at + 1)
            high = bisect.bisect_right(ends, at + 1 + longest)
            for end in reversed(ends[low:high]):        # the longest known path first
                if text[at + 1:end] in known:
                    lines = LINES.match(text, end)
                    found = (at, lines.end(), text[at + 1:end], lines.group(1), lines.group(2))
                    break
        if found is None:
            match = CITATION.match(text, at)
            if match:
                found = (at, match.end(), match.group(1), match.group(2), match.group(3))
        if found is not None:
            start, end, path, first, last = found
            first = int(first)
            last = int(last or first)
            if 1 <= first <= last:
                out.append((start, end, path, first, last))
                at = text.find("[", end)
                continue
        at = text.find("[", at + 1)
    return out


def _ends(text, low, high):
    """The sentence ends in text[low:high]: positions just past a ``.``, ``!`` or ``?`` before a space (not after an
    abbreviation or a single letter), or past a newline."""
    out = []
    for match in SENTENCE_END.finditer(text, low, high):
        if match.group(0) == ".":
            word = text[max(low, match.start() - 8):match.start()].split()
            word = word[-1].lower().lstrip("(") if word else ""
            if word in ABBREVIATIONS or (len(word) == 1 and word.isalpha()):
                continue
        out.append(match.end())
    return out


def _sentence(text, start, end):
    """``(low, high)``: the whole sentence that holds text[start:end]."""
    before = _ends(text, max(0, start - MAX_CLAIM), start)
    low = before[-1] if before else max(0, start - MAX_CLAIM)
    after = _ends(text, end, min(len(text), end + MAX_CLAIM))
    high = after[0] if after else min(len(text), end + MAX_CLAIM)
    return low, high


def _words_of(text):
    """The identifiers and numbers a claim's text says, in order, once each: backquoted code read token by token
    (a call's parentheses dropped), the rest by ``IDENTIFIER`` and ``NUMBER``; no path's words, no line number
    named as one, no file's name."""
    words = []
    for match in BACKQUOTED.finditer(text):
        code = match.group(1)
        if "/" in code or code.lower().rstrip(".,;:)").endswith(FILE_SUFFIXES):
            continue        # a path between backquotes
        words += [m.group(0) for m in CODE_TOKEN.finditer(_grouped(code)) if len(m.group(0)) >= 2]
    rest = _grouped(LINE_WORDS.sub(" ", BACKQUOTED.sub(" ", text)))
    kept = []
    for token in rest.split():
        if "://" in token or token.startswith(("/", "./", "../", "~/")):
            continue
        if "/" in token:
            if any(part.lower().rstrip(".,;:)").endswith(FILE_SUFFIXES) for part in token.split("/")):
                continue        # a path
            token = token.replace("/", " ")
        kept.append(token)
    rest = " ".join(kept)
    words += [m.group(0) for m in IDENTIFIER.finditer(rest)]
    words += [m.group(0) for m in NUMBER.finditer(rest) if not _after_colon(rest, m.start())]
    seen, out = set(), []
    for word in words:
        if word.lower().endswith(FILE_SUFFIXES) or word in seen:
            continue
        if word[0].isdigit() and "." not in word and len(word.replace("_", "")) < 2:
            continue        # a one-digit integer: a list's, a count's
        if "." in word and not word[0].isdigit():
            parts = word.split(".")
            if all(len(part) <= 2 for part in parts) or parts[-1].lower() in DOMAINS:
                continue    # an abbreviation (e.g., i.e.), a domain
        seen.add(word)
        out.append(word)
    return out


def _grouped(text):
    """``text`` with its thousands groups joined: 4,096 and 4 096 read 4096."""
    return THOUSANDS.sub(lambda m: m.group(1) + m.group(2).replace(",", "").replace(" ", ""), text)


def _after_colon(text, at):
    """Whether the number at ``at`` follows ``path:`` -- a file's name and a colon -- as a line number does."""
    if at <= 0 or text[at - 1] != ":":
        return False
    head = text[max(0, at - 301):at - 1].split()
    return bool(head) and head[-1].lower().endswith(FILE_SUFFIXES)


def _number(word):
    return word.replace("_", "")


def _quotations(claim):
    """What ``claim`` puts between quotation marks, of three words at least (a shorter one names more than it quotes),
    out of its backquoted code."""
    found = ("".join(filter(None, match.groups())) for match in QUOTED.finditer(BACKQUOTED.sub(" ", claim)))
    return [said for said in found if len(re.findall(r"\w+", said)) >= 3][:MAX_QUOTED]


def quoted_before(text, at, low=0):
    """The places ``(start, end)``, inside their marks, of what may be quoted just before ``at`` (a citation's start):
    the sentence a citation stands on may hold marks and sentence ends of its own, so each opening mark before is a
    candidate, the nearest first."""
    head = text[max(low, at - MAX_CLAIM):at]
    floor = at - len(head)
    body = head.rstrip(" \t\n(,.;:")
    for pair in MARKS:
        if body.endswith(pair[1]):
            end = len(body) - 1
            found, start = [], body.rfind(pair[0], 0, end)
            while start != -1 and len(found) < MAX_QUOTED:
                if start == 0 or not body[start - 1].isalnum():
                    found.append((floor + start + 1, floor + end))
                start = body.rfind(pair[0], 0, start)
            return found
    return []


def _proofs(text, low, start, claim, code):
    """What is quoted for the citation at ``start``: the candidates just before it, the quotations of its claim, and,
    for a file of code, what its claim gives between backquotes or as a block."""
    out = [text[a:b] for a, b in quoted_before(text, start, low)] + _quotations(claim)
    if code:
        out += [match.group(1) for match in BACKQUOTED.finditer(claim)]
        if claim and claim in text and FENCE in text[:text.find(claim)][-20:]:
            body = claim.split("\n", 1)
            out.append(body[1] if len(body) == 2 else claim)
    return list(dict.fromkeys(words for words in out if re.search(r"\w", words)))


def prove(path, lines, first, last, quotes):
    """The proof ``quotes`` give for lines ``first``..``last`` of a file whose lines are ``lines``: ``{"proof": whole
    | cut | none}``, with the ``sentence`` and the lines ``at`` where it stands (``first-last``) when one was found.
    A quotation counts where the cited lines hold a part of it."""
    best = {"proof": "none"}
    if not quotes:
        return best
    above = max(0, first - 1 - AROUND_LINES)
    lines = lines[above:last + AROUND_LINES]
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line) + 1)
    document = _document(path)
    # The cited lines are read whole up to MAX_BODY, those before them as far as a sentence can start.
    low = max(0, starts[first - 1 - above] - passage.AROUND)
    near = passage.paged("\n".join(lines))[low:low + passage.AROUND + MAX_BODY]
    for words in quotes:
        found = passage.judged(near, words, document)
        if found is None or found[1] is None:
            if found is not None and found[0] == "cut" and best["proof"] == "none":
                best = {"proof": "cut"}
            continue
        state, start, end = found
        a = above + bisect.bisect_right(starts, low + start)
        b = above + bisect.bisect_right(starts, low + end - 1)
        if b < first or a > last:
            continue
        item = {"proof": state, "sentence": passage.said(near[start:end])[:MAX_SENTENCE],
                "at": f"{a}-{b}" if b != a else str(a)}
        if state == "whole":
            return item
        if "sentence" not in best:
            best = item
    return best


def _document(path):
    return path.lower().endswith(passage.DOCUMENTS)


def _lines_of(lines, words, document):
    """Where ``words`` first stand in a file, as ``first-last``; '' when nowhere."""
    text = passage.paged("\n".join(lines))
    for start, end in passage.locate(text, words, document) or ():
        first, last = text.count("\n", 0, start) + 1, text.count("\n", 0, end) + 1
        return f"{first}-{last}" if last != first else str(first)
    return ""


def _tokens(body):
    names = set(BODY_NAME.findall(body))
    # Both readings of a body: its numbers as written (a list's "100,200") and with thousands joined ("4,096").
    numbers = {_number(n) for text in (body, _grouped(body)) for n in BODY_NUMBER.findall(text)}
    return names, numbers


def _found(word, names, numbers, path_words=frozenset()):
    """Whether a word of the claim is a whole token of the cited lines: a number with its separators dropped; a
    dotted name by each of its parts, a part found in the lines or in the cited paths (``budget.turn_budget`` of
    budget.py)."""
    if word[0].isdigit():
        return _number(word) in numbers
    if "." in word:
        return all(part in names or part in path_words for part in word.split("."))
    return word in names


def _claims(text, found):
    """The citations grouped by the sentence that holds them: ``[(indexes, claim text)]``, in order. A sentence
    whose own words are none (its citations taken out) takes the sentence before it, or the code block before it."""
    groups = []
    for index, (start, end, *_rest) in enumerate(found):
        low, high = _sentence(text, start, end)
        if groups and groups[-1][1] == (low, high):
            groups[-1][0].append(index)
        else:
            groups.append(([index], (low, high)))
    out = []
    for indexes, (low, high) in groups:
        pieces, at = [], low
        for index in indexes:
            start, end = found[index][:2]
            pieces.append(text[at:start])
            at = end
        pieces.append(text[at:high])
        claim = " ".join(pieces)
        if not re.search(r"[A-Za-z0-9]", claim):
            claim = _before(text, low, found)
        elif not re.search(r"[A-Za-z0-9]", QUOTED.sub("", claim)):
            # A quotation alone: the statement it justifies is the sentence before its opening mark.
            first = found[indexes[0]][0]
            opened = min([a for a, _b in quoted_before(text, first, first - MAX_CLAIM)] + [low + 1])
            claim = _before(text, opened - 1, found) + "\n" + claim
        out.append((indexes, claim))
    return out


def _before(text, low, found):
    """The claim a lone citation carries: the code block that closes just before it, else the sentence before."""
    floor = max(0, low - MAX_CLAIM)
    head = text[floor:low].rstrip()
    if head.endswith(FENCE):
        opening = head.rfind(FENCE, 0, len(head) - len(FENCE))
        if opening != -1:
            return head[opening + len(FENCE):len(head) - len(FENCE)]
    stop = floor + len(head)        # past the sentence before's last character, its end mark included
    ends = _ends(text, floor, max(floor, stop - 1))
    start = ends[-1] if ends else floor
    for c_start, _c_end, *_rest in found:
        if start <= c_start < stop:
            return ""       # the sentence before has a citation of its own
    return text[start:stop]


def check(text, shown, read_lines):
    """The verdicts of ``text``'s citations against ``shown``; ``read_lines(root, path)`` gives a file's lines now
    (None when it cannot be read). ``{"checked": [...], "more": n, "full": bool}``."""
    text = text if isinstance(text, str) else ""
    found = citations(text, shown.paths())
    kept = found[:MAX_CHECKED]
    items, bodies, files = [], {}, {}
    for _start, _end, path, first, last in kept:
        item = {"citation": f"{path}:{first}-{last}" if last != first else f"{path}:{first}"}
        held = shown.find(path, first, last)
        if held is None:
            item["verdict"] = "unseen"
        else:
            root, hashes = held
            lines = read_lines(root, path)
            if lines is None or last > len(lines):
                item["verdict"] = "gone" if lines is None else "modified"
            else:
                cited = lines[first - 1:last]
                if any(_hash(line) != hashes[n] for n, line in enumerate(cited, first)):
                    item["verdict"] = "modified"
                elif not any(re.search(r"\w", line) for line in cited):
                    item["verdict"] = "empty"
                else:
                    item["verdict"] = "shown"
                    bodies[len(items)] = passage.paged("\n".join(cited))[:MAX_BODY]
                    files[len(items)] = lines
        items.append(item)
    for indexes, claim in _claims(text, kept):
        open_ = [i for i in indexes if i in bodies]
        if not open_:
            continue
        names, numbers, path_words = set(), set(), set()
        for i in open_:
            more_names, more_numbers = _tokens(bodies[i])
            names |= more_names
            numbers |= more_numbers
            path_words |= set(re.split(r"[/.]", kept[i][2]))
        cited_numbers = set()
        for i in indexes:
            cited_numbers |= {str(kept[i][3]), str(kept[i][4])}      # a range's own ends, not the numbers inside it
        words = [w for w in _words_of(claim) if not (w[0].isdigit() and _number(w) in cited_numbers)]
        missing = [w for w in words if not _found(w, names, numbers, path_words)]
        # Every citation of the sentence read, or a quotation not found may be in the lines of the one that is not.
        said_so = _quotations(claim) if len(open_) == len(indexes) else []
        misquoted = [words for words in said_so
                     if all(passage.holds(bodies[i], words, _document(kept[i][2])) is False
                            and "sentence" not in prove(kept[i][2], files[i], *kept[i][3:], [words]) for i in open_)]
        for i in open_:
            _start, _end, path, first, last = kept[i]
            floor = kept[indexes[0] - 1][1] if indexes[0] else 0        # past the citations of the claims before
            code = not _document(path)
            quotes = [words for n in indexes if n <= i for words in _proofs(text, floor, kept[n][0], claim, code)]
            items[i].update(prove(path, files[i], first, last, quotes))
            if misquoted:
                items[i]["misquoted"] = [words[:MAX_SAID_QUOTE] for words in misquoted]
                items[i]["elsewhere"] = [_lines_of(files[i], words, not code) for words in misquoted]
            items[i]["compared"] = len(words)
            if missing:
                items[i]["missing"] = missing[:MAX_NAMED_WORDS]
        # The sentences quoted for one claim are read together; its numbers are the alert's.
        proved = [items[i].get("sentence", "") for i in open_]
        if len(open_) == len(indexes) and all(0 < len(text) < MAX_SENTENCE for text in proved):
            stated = LINE_WORDS.sub(" ", QUOTED.sub(" ", claim))
            differs = [one for one in _differences(stated, "\n".join(dict.fromkeys(proved)),
                                                   not all(_document(kept[i][2]) for i in open_))
                       if one["kind"] != "number"]
            if differs:
                items[open_[0]]["differs"] = differs
    return {"checked": items, "more": max(0, len(found) - MAX_CHECKED), "full": shown.full}


def _lack(item):
    """What a citation lacks, '' when nothing: one no search gave (``unseen``) may be of lines read another way, and is
    none."""
    if item["verdict"] != "shown":
        return "" if item["verdict"] == "unseen" else REASONS[item["verdict"]]
    if item.get("misquoted"):
        return "the words between quotation marks are not in these lines"
    return LACKS.get(item.get("proof"), "")


def ask(result, shown_any=False):
    """What a run's model is asked, once, when citations of its answer do not hold; '' when each does. It names the
    citations and what each lacks, never a word of the files: those are data, and this is the application's."""
    lines = [f"- your citation number {number}, lines {item['citation'].rpartition(':')[2]}: {_lack(item)}"
             for number, item in enumerate(result["checked"], 1) if _lack(item)]
    if not lines:
        if result["checked"] or not shown_any:
            return ""
        lines = ["- the answer cites nothing"]
    return ("Your answer was read back by rules, against the lines your searches gave you. These citations do not hold:\n"
            + "\n".join(lines[:MAX_ASKED]) + "\n\nGive your whole answer once more, the same except for these. "
            + CITE.format(where="[path:first-last]"))


def better(first, second):
    """Whether the ``second`` answer's citations hold better than the ``first``'s: one more is proved, fewer lack
    something, and each that lacked nothing is still there and still lacks nothing. An answer that only dropped what
    did not hold is no better."""
    def read(result):
        checked = result["checked"]
        return ({item["citation"] for item in checked if not _lack(item)}, sum(1 for item in checked if _lack(item)),
                sum(1 for item in checked if item["verdict"] == "shown" and not _lack(item)))

    (held, wrong, proved), (held_now, wrong_now, proved_now) = read(first), read(second)
    return held <= held_now and proved_now > proved and (wrong_now < wrong or not first["checked"])


def said(result, shown_any=False):
    """The paragraph a run's final answer is given after it: how many citations point to lines the run was shown,
    unchanged, each other one with its reason; then, apart, the words of a citing sentence its cited lines do not
    hold. It never says an answer is right. When the answer cites none and the run was shown passages, that it cites
    none; else ''."""
    checked = result["checked"]
    if not checked:
        return NO_CITATION if shown_any else ""
    good = sum(1 for item in checked if item["verdict"] == "shown")
    out = [f"Citations checked against the lines this run's Mycelium search gave it: {good} of {len(checked)} point to "
           "lines the search gave, unchanged (where they point, not whether the answer is right; a line read with "
           "another tool is not counted)."]
    for item in checked:
        if item["verdict"] != "shown":
            out.append(f"- {item['citation']}: {REASONS[item['verdict']]}")
    good = [item for item in checked if item["verdict"] == "shown"]
    if good:
        proved = sum(1 for item in good if item.get("proof") == "whole")
        out.append(f"{proved} of {len(good)} quote the complete sentence they stand on, word for word (a complete line "
                   "in code).")
    bare = [item["citation"] for item in good if item.get("proof") == "none" and not item.get("misquoted")]
    if bare:
        out.append("No sentence quoted: " + ", ".join(bare) + ".")
    cut = [item for item in good if item.get("proof") == "cut"]
    if cut:
        out.append("Quoted, but not to the end of the sentence:")
        out += [f"- {item['citation']}" + (f": the complete sentence, line {item['at']}, is \"{item['sentence']}\""
                                           if item.get("sentence") else "") for item in cut]
    misquoted = {}
    for item in checked:
        for words, at in zip(item.get("misquoted", ()), item.get("elsewhere", ())):
            misquoted.setdefault(words, []).append(item["citation"] + (f" (they stand at line {at})" if at else ""))
    if misquoted:
        out.append("Between quotation marks, but not word for word in the cited lines:")
        out += [f'- {", ".join(cited)}: "{words}"' for words, cited in misquoted.items()]
    differ = [(item["citation"], one) for item in checked for one in item.get("differs", ())]
    if differ:
        out.append("The answer and the sentence it quotes do not say the same (a mechanical alert):")
        out += [f"- {cited}: {_compare().told(one)}" for cited, one in differ]
    alerts = [item for item in checked if item.get("missing")]
    if alerts:
        out.append("Words of a citing sentence that its cited lines do not hold (a mechanical alert; a word not "
                   "listed may not have been compared):")
        out += [f"- {item['citation']}: {', '.join(item['missing'])}" for item in alerts]
    if result["more"]:
        out.append(f"{result['more']} more citations were not checked.")
    if result["full"]:
        out.append("This run was given more lines than the gate keeps: a citation of the last ones reads unseen.")
    paragraph = "\n".join(out)
    return paragraph if len(paragraph) <= MAX_SAID else paragraph[:MAX_SAID] + " [...]"
