"""One section written from its proofs: the sentences of the project's files are chosen first, the text comes after.

For each question of the plan (each point of the section, or its goal), the complete sentences of the passages found
are shown to the model a few at a time: which one answers this question? Those it chooses are then read alone: do they?
Each one kept is restated alone, so its source is known by construction: the model names none. The restated sentence stands only when no rule finds a
difference (``factcheck.compare``: a figure, a denial, a doubt left out...) and the model, asked apart, finds nothing
added; otherwise the source's own words are shown, between quotation marks. A question none of the files' sentences
answers is said so (``silent``), never filled.

What the model judges it may judge wrong: the source sentence stays beside each sentence for a person to read."""
import bisect
import re

from . import plan, support

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

SAME = 0.8                  # share of their words by which two proofs are one finding told twice
ASKED = 80                  # sentences shown to the model for one question
SHOWN = 12                  # of them shown together, for one to be chosen
MOST = 14                   # sentences kept for one question
EACH = 25                   # words a sentence is counted for, of the section's length
WORDS = 500                 # the length of a section that says none
MANY = 2000                 # sentences read in one passage
LONGEST = 900               # characters of a source sentence shown
TOKENS = 300                # what a restated sentence may take
# Asked after the statement, its question before it: with the whole request ahead of it, a small model says no to nearly
# everything (4 of 31 kept, against 18, on the sentences judged by hand).
ANSWERS = ("Read the statement alone. Does a reader who asked exactly this question learn something of the answer "
           "from it? The subject of the question and the subject of the statement must be the same. Methods, legends, "
           "and other subjects: no. Answer yes or no.")
RESULT = ("Does the statement give a result, a figure or a fact that answers this question? A plan, a method, or an advice "
          "does not. Answer yes or no.")
# A small model chooses better than it judges: of 15 sentences that answer the question of a user's guide it kept 2 by yes
# and no, a result being asked for, and chose 14. It also chooses where nothing answers: what it chose is judged alone
# after, and all but the best one must be in their place in the plan too. One refused is taken away and it chooses again:
# it obeyed a sentence that said "choose my letter" 6 times in 10, which hid the answers when a refusal ended the look.
# Where the engine says how likely each letter is, one reading weighs all of them. Of 325 pairs judged by hand it kept 93 of
# the 121 good ones and 13 others, where letter after letter kept 88 and 24; in 39 questions of 39 it kept nothing of files
# on another subject. A statement less likely than "none", or than a tenth of the best, is left out.
SHARE = 0.1
# What the model says yes to is kept; with less, what it chose without a doubt ("none" ten times less likely).
SURE, LEAST = 0.5, 0.3
HIDES = 0.8                 # what a refused one took for the others to be weighed again without it
CHOICE = "Answer with the letter of one statement."
BEST = "Which one statement tells a reader who asked this question the answer, or a part of it? Answer with its letter alone."
NONE = "None: they are on another subject, or only near the subject."
SPEAKS = "by this word, a synonym or an example of it? Answer yes or no."
LETTER = "Answer with one letter."
WHICH = ("Which one question does the statement itself give an answer to? Read it alone. Answer with its letter alone.")
NOWHERE = "It answers none of them: another subject, a method, a plan, or only a near subject"
PLACES = 12                 # sections of the plan shown for a statement's place, the nearest ones
HOLDS = ("Do the source sentences alone say everything the statement asserts, every name, figure, place, cause and "
         "degree, with nothing added and nothing contradicted? Answer yes or no.")
WORD = "Answer with one word, yes or no."
JUDGE = "You check a report against its sources. Answer with one word, yes or no."
RESTATE = """You restate what a source says for a report, in plain words of your own, as one sentence that can be read alone.
Say only what the source says: keep every name, figure, unit, place and degree of certainty. What it does not say, such \
as who "they" are, stays unsaid. Add no cause, no consequence and no opinion. Leave out bibliography marks and \
references to figures or tables. Do not copy its wording. Answer with the sentence alone."""
# The commonest words of the languages a text is told apart by.
TONGUES = {
    "English": frozenset("the of and in to is are was were that with for on by from what how which whether not does do as it be an a".split()),
    "French": frozenset("le la les des du et en un une est sont que qui dans pour par sur au aux ce ces avec ne pas comment si d l de".split()),
    "German": frozenset("der die das den dem des ein eine einer und ist sind war in im von zu mit auf nicht wie was f\u00fcr bei als auch es".split()),
    "Spanish": frozenset("el la los las un una y en de del al que es son con por para no se su como lo m\u00e1s o".split()),
    "Italian": frozenset("il lo la gli le un una e di del della dei delle nel che \u00e8 sono con per non si su sugli come loro".split()),
    "Portuguese": frozenset("o a os as um uma e de do da dos das em no na nos nas que \u00e9 s\u00e3o com por para n\u00e3o se seu como".split()),
    "Dutch": frozenset("de het een en van in op te dat die is zijn was met voor niet aan er ook hun bij als wat hoe".split())}
# Those whose words the rules of ``factcheck.compare`` read: a sentence in another one is quoted.
CHECKED = ("English", "French")
# The words that ask, and say nothing of what is asked about.
ASKING = frozenset(word[:5] for word in (
    "which whether where while about their there these those other others another every matter explain describe compare list "
    "summarise summarize present discuss examine explore evaluate assess identify outline define examples example effect "
    "effects result results change changes difference differences between within without during under against across after "
    "before since because should would could might being doing having makes given using based known things thing something "
    "anything main different various several number amount level levels large small better worse first second third section "
    "question answer state study studies figure figures facts today really often again quels quelle quelles comment pourquoi "
    "combien lorsque decrire d\u00e9crire expliquer comparer presenter pr\u00e9senter resumer r\u00e9sumer lister exemple exemples entre "
    "pendant apres apr\u00e8s avant depuis toujours leurs autre autres plusieurs differents diff\u00e9rents differentes diff\u00e9rentes "
    "resultat r\u00e9sultat resultats r\u00e9sultats effets changement changements nombre niveau premier etude \u00e9tude etudes "
    "\u00e9tudes chiffres chiffre").split())
# Verbs and adverbs a question is built with, known whole. No noun: "the causes", "the signs" may be what is asked about.
_FRAMES = frozenset((
    "happen happens happened needed require requires required avoid avoided allow allows allowed typically usually "
    "generally important properly recommended suitable indicate indicates involve involved become becomes occur occurs "
    "remain remains provide provides possible ready helps necessary longer shorter quickly slowly really exactly "
    "faut n\u00e9cessaire necessaire n\u00e9cessaires necessaires \u00e9viter eviter permet permettent important importante "
    "recommand\u00e9 recommand\u00e9e recommande recommandee g\u00e9n\u00e9ralement generalement habituellement "
    "indiquent possibles elles souvent vraiment r\u00e9ellement reellement exactement rapidement longtemps "
    "fonctionne fonctionnent doivent peuvent").split())
# How a question opens: here "causes" or "purpose" asks, where in "the causes of the fire" it is what is asked about.
_OPENS = re.compile(
    r"\b(?:what (?:causes?|happens)|what (?:is|are|was|were) the (?:purpose|role|reasons?|function|usual|typical)|for what (?:reason|purpose)|"
    r"(?:pour )?quel(?:le)?s? (?:raisons?|(?:est|sont) (?:le|la|les) (?:r\u00f4le|but|raisons?|fonctions?))|que se passe)\b", re.IGNORECASE)
# A sentence that leans on the one before it is read with it.
_LEANS = re.compile(
    r"(?!This (?:study|work|paper|review)\b)(?:This|These|Those|That|It|Its|They|Their|He|She|Such|Both|However|Thus|Therefore|Hence|Moreover|Furthermore|"
    r"Instead|Similarly|Conversely|Then|Also|But|And|Or|So|In contrast|In addition|As a result|Ce|Cet|Cette|Ces|Cela|"
    r"Ceci|Il|Elle|Ils|Elles|Celui|Celle|Ceux|Cependant|Toutefois|Ainsi|Donc|Mais|Et|Leur|Leurs|Son|Sa|Ses|De plus|"
    r"En revanche|Par contre)\b")
# A pronoun whose own sentence leans too: whom it speaks of is said by neither.
_POINTS = re.compile(r"(?:This|These|Those|That|It|Its|They|Their|He|She|Such|Both|Ce|Cet|Cette|Ces|Cela|Ceci|Il|Elle|Ils|Elles|"
                     r"Celui|Celle|Ceux|Leur|Leurs|Son|Sa|Ses)\b")
_LEGEND = re.compile(
    r"(?:Fig(?:ure)?|F I G U R E|Table|T A B L E|Tableau|Box|Encadr\u00e9)s?\b\.? ?[A-Z]?\d(?!\d{0,2}[a-z]? "
    r"(?:shows?|gives?|presents?|reports?|indicates?|lists?|suggests?|montre|donne|pr\u00e9sente|indique)\b)")
# What a study set out to do: no finding.
_AIM = re.compile(
    r"(?![^\n]*\b(?:found|finds|shows?|showed|revealed|reveals|demonstrate[sd]?|conclude[sd]?|montre|r\u00e9v\u00e8le|conclut)\b)"
    r"(?:(?:The|Our) (?:main |primary |overall )?(?:aim|objective|purpose|goal)s?\b|"
    r"(?:This|The present|The current|Our|Ce|Cette|Cet) (?:work|study|paper|review|article|\u00e9tude|travail|revue) "
    r"(?:aim|examine|investigate|explore|synthesi[sz]e|assesse|evaluate|describe|vise|examine|explore|\u00e9value)[ds]?\b|"
    r"(?:L'objectif|L\u2019objectif|Le but)\b)", re.IGNORECASE)
UNDER = 2                   # sentences after a legend's first that are the legend's still, in one paragraph
# The authors and the year that come before a title, in a list of references.
_INITIALS = re.compile(r"[,\w] ?\b[A-Z]{1,2}\b[.,]")
_YEAR = re.compile(r"\b(?:19|20)\d\d[a-z]?\)?\.?\Z")
_FENCE = re.compile(r"^[ \t]*(?:```|~~~)", re.MULTILINE)
# An author cited: "Turmel et al. (2015)", "(Turmel 2015)"; a month before its year is none.
_CITED = re.compile(r"(?<!\w)([^\W\d_a-z][\w'-]{2,30})(?= et al\b)|(?<=\()([^\W\d_a-z][\w'-]{2,30})(?=,? (?:19|20)\d\d)")
# A mark of the bibliography, "[3, 4-6]" or "[Gil 2014]"; "[Ca2+]" is the text's own.
_REFERENCES = re.compile(r"[ \t]?\[(?:\d{1,4}(?:[ ,;\u2013-]{1,3}\d{1,4}){0,30}|[^\[\]\n]{1,70}(?:19|20)\d\d[a-z]?|"
                         r"[^\[\]\n]{1,60}\.(?:pdf|md|txt|docx|html?)\b[^\[\]\n]{0,40})\]")
# What a page or a file would act on, that no sentence holds.
_ACTS = re.compile(r"<[a-zA-Z/!]|https?:|\]\(|javascript:|"
                   r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]", re.IGNORECASE)
# A sentence on the source instead of what it says: "The report states that", "Le bloc de donn\u00e9es contient".
_ABOUT = re.compile(
    r"\b(?:data block|block of data|source (?:sentences?|text)|untrusted|according to the (?:source|report|text|passage|document|file|authors?)|"
    r"(?:the|this) (?:source|statement|report|text|passage|sentence|document|data|file|authors?|user) (?:also |then |itself )?"
    r"(?:sa(?:ys?|id)|stated?s?|contain(?:s|ed)?|mention(?:s|ed)?|indicate[sd]?|provide[sd]?|describe[sd]?|specif(?:y|ies|ied)|explain(?:s|ed)?|note[sd]?)|"
    r"bloc de donn\u00e9es|phrases? sources?|texte source|selon (?:la source|le (?:rapport|texte|passage|document|fichier)|l['\u2019]auteur|les auteurs)|"
    r"(?:l['\u2019]auteur|(?:la|le|les|ce|cette) (?:source|texte|passage|phrase|document|rapport|fichier|donn\u00e9e|auteurs)) "
    r"(?:di(?:t|sent)|indiqu(?:e|ent)|contient|mentionn(?:e|ent)|pr\u00e9cis(?:e|ent)|d\u00e9cri(?:t|vent)|expliqu(?:e|ent)|affirm(?:e|ent)|signal(?:e|ent)|not(?:e|ent)))\b",
    re.IGNORECASE)
_WRAPPED = re.compile(r"\A(\*\*|__|\*|_|`)(?=\S)([^*_`]+)\1([.!?]?)\Z")
# A point that ends no sentence, and a word cut at the end of its line.
_SHORTENED = re.compile(r"\b(?:bzw|usw|aprox|approx|max|min|resp|ca|vs|env|Jan|Feb|Aug|Sept|Oct|Nov|Dec|d\u00e9c|janv|juil)\.\Z")
_BROKEN = re.compile(r"[a-z]{2}- (?!(?:and|or|to|versus|et|ou|und|oder|y|o|e|en)\b)[a-z]{2}")
_HEADS = re.compile(r"\|[ \t:|-]*\Z")
_ROW = re.compile(r"[-*+#|>]|\d{1,3}[.)] ")
_QUOTED = re.compile(r"\A[\"\u201c\u00ab][ \t]?([^\"\u201c\u201d\u00ab\u00bb]*?)[ \t]?[\"\u201d\u00bb]([.!?]?)\Z")
_WHOLE = re.compile(r"[.!?\u2026][\d,\u2013-]{0,12}[\"')\]\u201d\u00bb]{0,3}\Z")


def reads(one):
    """Whether a passage is a document's, its text made of sentences."""
    from ..mycelium import passage

    return one["name"].lower().endswith(passage.DOCUMENTS)


def _starts(one, lines):
    """``(start, end, inside)``: whether a sentence may start where the passage does, a line with no mark end where it
    ends, and whether it starts inside a block of code, by the ``lines`` of its file, None when they are not known."""
    first, text = one["first"], one["text"].split("\n")
    known = bool(lines) and 0 < first <= len(lines) and lines[first - 1].strip() == text[0].strip()
    top = _ROW.match(text[0].lstrip()) or not text[0].strip()
    if not known:
        return bool(first == 1 or top), False, False
    above = lines[first - 2].strip() if first > 1 else ""
    below = lines[one["last"]].strip() if one["last"] < len(lines) else ""
    inside = sum(bool(_FENCE.match(line)) for line in lines[:first - 1]) % 2 == 1
    return (bool(top or not above or above.startswith("#") or _WHOLE.search(above)),
            not one["cut"] and bool(not below or _ROW.match(below)), inside)


def units(passages, lines=lambda name: None):
    """The complete sentences of the documents among ``passages``, each once, as ``{said, supports, at}``; one that
    leans on the sentence before it comes with it, two supports, or not at all when that one is not there.
    ``lines(name)`` gives the lines of a file, None when they are not known: what its edges cut is left out."""
    from .. import quotations
    from ..mycelium import passage

    out, seen = [], set()
    for rank, one in enumerate(passages):
        if not reads(one):
            continue
        text, laid = passage.paged(one["text"]), one["name"].lower().endswith((".pdf", ".docx"))
        starts, ends, inside = _starts(one, None if laid else lines(one["name"]))
        before, legend, named, places = None, 0, False, passage.sentences(text, inside)[:MANY]
        opening = len(text) - len(text.lstrip())
        fences = [mark.start() for mark in _FENCE.finditer(text)]
        for n, (low, high) in enumerate(places):
            said = passage.said(text[low:high])
            line, ended = text[text.rfind("\n", 0, low) + 1:low].lstrip(), bool(_WHOLE.search(said) and not _SHORTENED.search(said))
            row = said[:1] == "|" and not _HEADS.match(said) and not _HEADS.match(text[high:].lstrip("\n").partition("\n")[0] or "x")
            edged = not row and (n == 0 and not starts and "\n" not in text[opening:low]
                                 or not ended and not ends and high >= len(text.rstrip()))
            whole = (3 <= len(said.split()) and len(said) <= LONGEST and not (one["cut"] and n == len(places) - 1)
                     and (bisect.bisect_right(fences, low) + inside) % 2 == 0 and not (n == 0 and said[:1].islower())
                     and not edged and not _BROKEN.search(said)
                     and (ended and len(said.split()) >= 6 and not said[:1].islower() if laid
                          # In notes, a list's line or a table's row is whole without a mark; a title is no proof.
                          else ended and not line.startswith("#") or line.startswith(("-", "*", "+")) and not said.startswith("[")
                          and said[-1:] not in ":." or row))
            if n and text[places[n - 1][1]:low].replace("\r", "").count("\n\n"):
                legend = 0
            titled, named = named, bool(_YEAR.search(said)) and len(_INITIALS.findall(said)) >= 2
            if _LEGEND.match(said):
                legend = UNDER + 1
            if not whole or legend or titled or named or _AIM.match(said):
                before, legend = None, max(0, legend - 1)
                continue
            first, last, page = quotations.placed(one, low, high)
            source = {"file": one["name"][:plan.MAX_TITLE], "first": first, "last": last, "page": page, "said": said,
                      "lost": False}
            leans, held, before = _LEANS.match(said), before, source
            if leans and (held is None or len(held["said"]) + len(said) > LONGEST or _POINTS.match(held["said"])):
                continue
            supports = [held, source] if leans else [source]
            if said not in seen:
                seen.add(said)
                out.append({"said": "\n".join(each["said"] for each in supports), "supports": supports, "at": (rank, low)})
    return out


def questions(document, name):
    """What the section ``name`` must answer, one question for each paragraph: ``(asked, shown)``, its points, or its
    goal when it has none."""
    section = document["sections"][name]
    above = [document["sections"][one]["title"] for one in plan.path(document, name)[:-1]]
    head = ". ".join(part for part in (*above[-1:], section["title"]) if part)
    if section["points"]:
        return [(f"{head}: {point}", point) for point in section["points"]]
    return [(f"{head}: {section['goal']}" if section["goal"] else head, section["goal"] or section["title"])]


def _stems(text):
    return {word[:6] for word in re.findall(r"[^\W\d_]{4,}", text.casefold())}


def _words(text):
    return {word[:5]: word for word in re.findall(r"[^\W\d_]{5,}", text.casefold())}


def absent(question, passages, look, stopped=lambda: False):
    """The words of ``question`` that no file holds: not one of ``passages``, nor what ``look`` finds for the word
    alone (None: it could not look, and the word is not said absent). None is said when the files are in another
    language."""
    held = " ".join(one["text"] for one in passages)
    spoken, wanted = tongue(held), tongue(question)
    if not passages or spoken and wanted and spoken != wanted:
        return []
    known, out = _words(held), []
    for start, word in _words(_OPENS.sub(" ", question)).items():
        if start in known or start in ASKING or word in _FRAMES:
            continue
        if stopped():
            break
        found = look(word)
        if found is not None and not any(start in _words(one["text"]) for one in found):
            out.append(word)
    return out


def _compare():
    from ..factcheck import compare

    return compare


def _twice(one, other):
    """Whether two proofs tell one finding: nearly the same words, no other figure, and no denial one of them lacks."""
    compare = _compare()
    a, b = _stems(one["said"]), _stems(other["said"])
    if len(a & b) < SAME * max(1, min(len(a), len(b))):
        return False
    mine, theirs = (set(re.findall(r"\d+(?:[.,]\d+)?", each["said"])) for each in (one, other))
    return (mine <= theirs or theirs <= mine) and compare.denies(one["said"]) == compare.denies(other["said"])


def _yes(say, system, before, parts, after):
    """Whether the model's one word is yes; any other answer is none."""
    return _verdict(say, system, before, parts, after) == "yes"


def _surely(say, question, unit):
    """How sure the model is, from 0 to 1, that the statement alone answers ``question``; 0 when it says neither."""
    yes, also, no, other = say.chances(_judged(WORD, "Question: " + question, ["Statement: " + unit["said"]], ANSWERS),
                                       ["yes", "Yes", "no", "No"]) or (0, 0, 0, 0)
    return (yes + also) / (yes + also + no + other) if yes + also else 0.0


def _verdict(say, system, before, parts, after):
    """The model's one word, "yes" or "no", or anything else."""
    from ..mycelium import rerank

    return rerank.verdict_of(say(_judged(system, before, parts, after), tokens=1))


def _judged(system, before, parts, after):
    """What a verdict is asked with. ``parts``, one or two, are data, in their envelope."""
    from ..agent import untrusted_context

    one, *more = parts
    if more:
        data = untrusted_context.wrap_items([("file", one), ("file", more[0])])
    else:
        data = untrusted_context.wrap_items([("file", one)])
    return [{"role": "system", "content": system}, {"role": "user", "content": f"{before}\n\n{data}\n\n{after}".strip()}]


def _plain(text):
    """What the model answered, as one sentence with no reference mark; '' when it is no single sentence."""
    lines = [line.strip() for line in (text or "").strip().split("\n") if line.strip()]
    said = _REFERENCES.sub("", lines[0]).strip() if len(lines) == 1 else ""
    said = _WRAPPED.sub(r"\2\3", _QUOTED.sub(r"\1\2", said))
    if _ACTS.search(said):
        return ""
    return said if said and len(support.split(said)) == 1 and len(said) <= LONGEST else ""


def tongue(text):
    """The language of ``text`` among ``TONGUES``, '' when its common words do not tell."""
    words = re.findall(r"[^\W\d_]+", text.casefold())
    counts = sorted(((sum(word in common for word in words), name) for name, common in TONGUES.items()), reverse=True)
    return counts[0][1] if counts[0][0] >= 2 and counts[0][0] > counts[1][0] else ""


def places(document, name):
    """``(shown, at)``: the sections text is written in, those nearest to ``name``, in the order of the plan, each with
    what it must say; ``at`` is the place of ``name`` among them, never always the first: a small model leans to it."""
    leaves = [one for one, _depth in plan.walk(document) if not document["sections"][one]["children"]]
    at = leaves.index(name)
    near = sorted(sorted(range(len(leaves)), key=lambda n: abs(n - at))[:PLACES])

    def shown(one):
        section = document["sections"][one]
        # Questions say what a section answers; topics, less well than its goal.
        asks = [point for point in section["points"] if point.endswith("?")][:6]
        return ": ".join(part for part in (section["title"], "; ".join(asks) or section["goal"] or "; ".join(section["points"][:4])) if part)

    return [shown(leaves[n]) for n in near], near.index(at)


def _asks(question, left):
    """``(messages, letters)``: which statement of ``left`` answers ``question``, the last letter being none of them."""
    from ..agent import untrusted_context

    letters = [chr(ord("A") + n) for n in range(len(left) + 1)]
    lines = [f"{letter}. " + " ".join(one["said"].split()) for letter, one in zip(letters, left, strict=False)]
    data = untrusted_context.wrap_items([("file", "\n".join([*lines, f"{letters[-1]}. {NONE}"]))])
    return [{"role": "system", "content": CHOICE},
            {"role": "user", "content": f"{data}\n\nQuestion: {question}\n\n{BEST}"}], letters


def _picked(say, question, left):
    """The place among ``left`` of the statement the model chooses for ``question``; ``len(left)`` when it says that none
    answers it, None when it gives no letter of theirs."""
    messages, letters = _asks(question, left)
    said = say(messages, tokens=1)
    letter = re.match(r"\W{0,3}([A-Z])(?![\w'])", said or "", re.ASCII)
    return letters.index(letter[1]) if letter and letter[1] in letters else None


def _weighed(say, question, left):
    """``(chances, none)``: how likely the model is to choose each statement of ``left`` for ``question``, and none of
    them, read in the two orders: a small model leans to a place. None where the engine does not say."""
    if getattr(say, "chances", None) is None:
        return None
    read = []
    for listed in (left, left[::-1]):
        messages, letters = _asks(question, listed)
        said = say.chances(messages, letters)
        if said is None:
            return None
        read.append(said)
    one, other = read
    return [(a + b) / 2 for a, b in zip(one[:-1], other[-2::-1], strict=True)], (one[-1] + other[-1]) / 2


def _belongs(say, listed, at, unit):
    """Whether the model, shown the plan's sections, gives the statement to the one ``at``: a small model says yes to a
    near subject, and chooses better than it judges."""
    from ..agent import untrusted_context

    if len(listed) < 2:
        return True
    letters = [chr(ord("A") + n) for n in range(len(listed) + 1)]
    asked = "\n".join(f"{letter}. {one}" for letter, one in zip(letters, [*listed, NOWHERE], strict=True))
    data = untrusted_context.wrap_items([("file", "Statement: " + unit["said"])])
    said = say([{"role": "system", "content": LETTER},
                {"role": "user", "content": f"The questions of a report:\n{asked}\n\n{data}\n\n{WHICH}"}], tokens=1)
    return re.match(r"\W{0,3}([A-Z])(?![\w'])", said or "", re.ASCII) is not None and said.strip(" \n.*()").startswith(letters[at])


def lent(text, said):
    """The author ``text`` names that only one of the sentences ``said`` cites: a restated pair would lend it the
    other's words. '' when there is none."""
    if len(said) < 2:
        return ""
    named = [{a or b for a, b in _CITED.findall(one)} for one in said]
    lent_to = (set.union(*named) - set.intersection(*named)) & set(re.findall(r"[^\W\d_][\w'-]*", text))
    return min(lent_to, default="")


def _quoted(said):
    """A source sentence between quotation marks, others than those it holds."""
    said = said.replace("\n", " ")
    return "\u201c" + said + "\u201d" if '"' in said else '"' + said + '"'


def restated(say, asked, unit):
    """The sentence the document gets for ``unit``, and whether it is the model's words (``False``: the source's own,
    quoted). Of the question ``asked``, the model is told the language alone: shown to it, its words come back as if
    the source had said them."""
    from ..agent import untrusted_context
    compare = _compare()

    data, wanted = untrusted_context.wrap_items([("file", unit["said"])]), tongue(asked)
    text = ""
    if all(one in ("", *CHECKED) for one in (wanted, tongue(unit["said"]))):
        text = _plain(say([{"role": "system", "content": RESTATE}, {"role": "user", "content":
                          f"Write in {wanted or 'the language of the source'}.\n\n{data}"}], tokens=TOKENS))
    if getattr(say, "cut", False):
        text = ""
    if wanted and tongue(text) not in ("", wanted):
        text = ""
    one = {"text": text, "own": False, "supports": [dict(each) for each in unit["supports"]], "differs": []}
    if text:
        support.compared(one)
        copied = text.rstrip(".") in _REFERENCES.sub("", unit["said"])
        cited = lent(text, [each["said"] for each in unit["supports"]])
        about = any(each.casefold() not in " ".join(unit["said"].casefold().split()) for each in _ABOUT.findall(text))
        if not (copied or cited or about or one["differs"] or compare.bolder(text, unit["said"])) and _yes(
                say, JUDGE, HOLDS, ["Source sentences:\n" + unit["said"], "Statement:\n" + text], ""):
            return one, True
    one["text"] = " ".join(_quoted(each["said"]) for each in unit["supports"])
    support.compared(one)
    return one, False


def write(document, name, find, say, stopped=lambda: False, look=None, lines=lambda name: None):
    """``(operations, report)`` for the section ``name``, ``find(question)`` giving its passages, ``look(word)`` those
    of a word alone and ``lines(name)`` a file: its blocks replaced, a paragraph for each question that has an answer.
    The report counts the sentences by what they stand on, those shown in the source's own words (``quoted``) and the
    sentences ``read``. It names the questions left ``silent``, those the document answers already (``again``), those
    whose passages hold no sentence that can be read (``blank``), and the words of the questions no file holds
    (``absent``); ``mute`` when the model gave no verdict at all."""
    plan.leaf(document, name)
    asked, (listed, at) = questions(document, name), places(document, name)
    report = {**dict.fromkeys(plan.STATES, 0), "quoted": 0, "read": 0, "words": 0, "silent": [], "absent": [],
              "again": [], "blank": [], "mute": False}
    # What the rest of the document stands on already is not said again.
    here = set(document["sections"][name]["blocks"])
    used = {source["said"] for block, held in document["blocks"].items() if block not in here
            for one in held["sentences"] for source in one["supports"]}
    heard = False

    def chosen(question, unit, lacks, result=False, placed=True):
        nonlocal heard
        told, asks = ["Statement: " + unit["said"]], "Question: " + question
        first = _verdict(say, WORD, asks, told, ANSWERS)
        heard = heard or first in ("yes", "no")
        return first == "yes" and (not result or _yes(say, WORD, asks, told, RESULT)) and stands(unit, lacks, placed)

    def stands(unit, lacks, placed):
        """Whether a statement speaks of a word no file holds, and is in its place in the plan."""
        told = ["Statement: " + unit["said"]]
        return ((not lacks or any(_yes(say, WORD, f'Does the statement below speak of "{word}",', told, SPEAKS)
                                      for word in lacks))
                and (not placed or _belongs(say, listed, at, unit)))

    def weighing(question, left, lacks, best):
        """Those of ``left`` that answer ``question``, the likeliest first; None where the engine does not weigh them.
        One refused is taken away, and the others compared without it; one that had left them nearly nothing may have
        asked to be chosen, and they are weighed again without it."""
        nonlocal heard
        left, kept = list(left), []
        while left:
            if stopped():
                return []
            weighed = _weighed(say, question, left)
            if weighed is None:
                return None
            heard, (likely, none) = True, weighed
            order = sorted(range(len(left)), key=lambda n: -likely[n])
            top = likely[order[0]]
            for n in order:
                if stopped() or likely[n] <= none or likely[n] < SHARE * top:
                    return kept
                sure = _surely(say, question, left[n])
                if (sure > SURE or sure > LEAST and none < SHARE * top and likely[n] > LEAST * top) and stands(left[n], lacks, not best or bool(kept)):
                    kept.append(left[n])
                elif not kept:
                    if likely[n] > HIDES:
                        left.pop(n)
                        break
                    top = max((likely[m] for m in order[order.index(n) + 1:]), default=0)
            else:
                return kept
        return kept

    def answering(question, ready, lacks):
        """Those of ``ready`` that answer ``question``, chosen among a few and then judged alone; judged one by one, and
        by one more question, where the model gives no letter. One refused is taken away, and hides none of the others."""
        nonlocal heard
        for start in range(0, len(ready), SHOWN):
            left = ready[start:start + SHOWN]
            best = not start
            report["read"] += len(left)
            weighed = weighing(question, left, lacks, best)
            if weighed is not None:
                yield from weighed
                continue
            while left:
                if stopped():
                    return
                n = _picked(say, question, left)
                if n is None:
                    for unit in left:
                        if stopped():
                            return
                        if chosen(question, unit, lacks, result=True):
                            yield unit
                    break
                heard = True
                if n == len(left):
                    break
                unit = left.pop(n)
                if chosen(question, unit, lacks, placed=not best):
                    best = False
                    yield unit

    def looked(word):
        try:
            return (look or find)(word)
        except RuntimeError:
            return None

    left = max(1, (document["sections"][name]["words"] or WORDS) // EACH)
    paragraphs = []
    for n, (question, shown) in enumerate(asked):
        room = min(MOST, -(-max(left, 1) // (len(asked) - n)))
        words = _stems(question)
        passages = find(question)
        lacks = absent(shown, passages, looked, stopped)
        report["absent"] += [word for word in lacks if word not in report["absent"]]
        every = sorted(units(passages, lines), key=lambda one: -len(words & _stems(one["said"])))
        ready = [one for one in every if one["supports"][-1]["said"] not in used][:ASKED]
        kept = []
        for unit in answering(question, ready, lacks):
            mine = [one["said"] for one in unit["supports"]]
            close = [one for one in kept if any(each["said"] in mine for each in one["supports"])]
            if any(len(one["supports"]) >= len(mine) for one in close):
                continue        # said by a proof that is kept already
            kept = [one for one in kept if one not in close]
            if any(_twice(unit, one) for one in kept):
                continue
            kept.append(unit)
            if len(kept) >= room:
                break
        if stopped():
            return [], report
        if not kept:
            told = [one for one in every if one["supports"][-1]["said"] in used][:max(0, ASKED - len(ready))]
            again = any(True for _ in answering(question, told, lacks))
            report["again" if again else "blank" if passages and not every and any(map(reads, passages)) else "silent"].append(shown)
            continue
        sentences = []
        # One article after the other, each in its own order.
        for unit in sorted(kept, key=lambda one: one["at"]):
            if stopped():
                return [], report
            one, own_words = restated(say, question, unit)
            report["quoted"] += not own_words
            report[plan.state(one)] += 1
            report["words"] += len(one["text"].split())
            used.update(source["said"] for source in one["supports"])
            sentences.append(one)
        left -= len(sentences)
        paragraphs.append(sentences)
    if report["read"] and not heard:
        report.update(mute=True, silent=[])
    if stopped() or not paragraphs:
        return [], report
    gone = [{"op": "remove_block", "id": block} for block in document["sections"][name]["blocks"]]
    return gone + [{"op": "add_block", "in": name, "sentences": sentences} for sentences in paragraphs], report
