# Long writing

`opti_oignon/writing/` holds a long document as a plan and its text, and ties
each sentence to the source sentence that justifies it. A project's page opens
its long documents.

Measured on 27 December 2026 with a model of 4 billion parameters, on four
subjects of 13 to 25 open articles the rules had not seen, each sentence read by
hand by one reader. The rules grew between the subjects, and those added after
the last one, for the errors it showed, have not been measured. The sentences
were then judged one by one; since 28 December they are chosen among a few (see
below), which this table does not measure.

| Subject | Restated | Supported | In part | False | On the question |
|---|---|---|---|---|---|
| microplastics | 33 | 25 | 8 | 0 | 47 of 62 |
| sleep at school | 43 | 41 | 2 | 0 | 49 of 65 |
| trees in towns | 19 | 18 | 1 | 0 | 16 of 27 |
| soil erosion | 38 | 33 | 3 | 2 | 43 of 52 |

The other sentences are the source's own words, between quotation marks.

## The document

One closed JSON value: a tree of sections (title, goal, points to cover,
length, the sections it needs written before it) and the text in blocks of
sentences. Sections and blocks have names that are never given twice; the
numbers a person reads are counted from the order. A change is a list of
operations on named elements (`plan.apply`), done whole or not at all.
`plan.order` gives the order to write the sections in.

## A sentence and its source

A sentence carries up to eight supports: a complete source sentence, its file
and its lines. The rules are those of a chat's citations: a quotation is kept
only when a passage holds it, and a part of a sentence is completed from the
passage. What a sentence stands on is one of six states:

| State | Meaning |
|---|---|
| `sourced` | each source sentence was found in its file |
| `lost` | a source sentence is no longer in its file |
| `differs` | the sentence states what its source does not (`factcheck.compare`) |
| `link` | the model says it states no fact and only links two ideas; nothing checks it; never one with a figure |
| `own` | the person said it needs no source |
| `bare` | no source |

`sourced` does not mean that the source proves the sentence: the rules name
only some of the faults. The source is shown so that a person can judge.

## The register of lost sources

`support.follow` looks for every source sentence in its file as it stands now.
A sentence that moved keeps its support, its lines updated; one that changed
or left is `lost`, and so are those of a file taken out of the project; a file
that cannot be read says nothing of its sentences. The sentence must be the
same to its sign, its unit and its last mark; its emphasis, its quotation marks
(but after a figure, where they may be feet or inches) and its line breaks do
not count. A source still lost is said at every look.
`support.touched` names the sections that hold a lost sentence and those above
them, and no other. On 100 sentences of this repository's own files, each file
changed around the sentence and then in it, every changed sentence was seen
lost, twice, on two draws. A sentence laid out on other lines is sometimes
called lost when it has no end of its own (a row of a table, a line of code, a
heading): 3 of 140. The error asks for a look; it hides nothing.

## One section, written from its proofs

`writing/proofs.py` chooses the source sentences first and writes after. For
each point of the section, or its goal when it has none:

1. The project's search gives passages, and their complete sentences are
   listed, each with its lines. A sentence that starts with "This", "However"
   and the like comes with the one before it. Figure legends, titles, entries of
   a bibliography, the aims of a study and sentences cut by the edge of a
   passage or a page are left out.
2. The model is shown twelve sentences at a time (80 at most) and names the one
   that answers best, or none. That one is judged alone: does it answer the
   question, and, for all but the best one, which section of the plan does it
   answer. Kept or refused, it is taken away and the model chooses again, so a
   sentence that talks the model into choosing it hides none of the others. The
   ones kept make one paragraph; a finding told twice in nearly the same words
   is kept once. A model that gives no letter is asked about each sentence by
   itself, and also whether it is a result rather than a method or a plan.
3. Each sentence kept is restated alone, in the language of the question. The
   model never names a source, so it cannot invent one: the link is known by
   construction. It is not shown the question, whose words would come back as
   the source's.
4. The restated sentence stands only when `factcheck.compare` finds no
   difference, nothing says more than the source (a "may" or a "linked to"
   left out, a rise, a fall or a cause added: `compare.bolder`), it does not
   speak of its source ("the report states"), and the model,
   asked apart, finds nothing added. Otherwise the source's own words are shown
   between quotation marks.

A question that no sentence answers is named on the page and left empty, with
the words of it that the search found in no file; for such a question a sentence
is kept only if the model finds that it speaks of one of them. A source used
once in the document is not used again: a question it alone would answer is said
to be answered already. When no complete sentence can be read in what was found
(a language that marks its sentences another way, such as Chinese, or a web
page), when the model gives no readable answer, or when no file of the project
is indexed yet, the page says that and nothing is written.

The rules of step 4 read English and French. For a question or a file in another
language, the source's own words are shown. They catch the differences they
have a word for: a sentence that changes its source without one of them rests on
the model's yes alone, which is why the source stays beside it. A section is
written from code only when the search finds nothing but code.

The yes or no comes from a local model and may be wrong, and a restated
sentence may still miss a shade of its source. The source sentence stays
beside each one for a person to read.

Files of code have no sentences to choose from. A section that finds only
code is written by `leaf.write`: the model writes and quotes in one answer,
each quotation is looked for in the passages, and a sentence with no source
is asked for once more, then left marked. `leaf.outline` reads a proposed plan
as operations, and `leaf.page` gives the document in Markdown with its list
of sources.

## What the document already says

A section far from another is written without seeing it, so `writing/recall.py`
searches the document itself. Before each section it finds the paragraphs that
hold the rarest words of the section's title, goal and points, wherever they
are, and gives the model the best ones within 6,000 characters, with the
section each is in. The search table is made in memory from the document as it
is saved at that moment, so a paragraph is found as soon as it is written, and
nothing is kept beside the document. The window stays the same size however
long the document grows. These paragraphs are there to keep the names and the
figures. They are never a source: a quotation is kept only from the project's
passages, so an error on one page is no proof on another.

`recall.clashes` sets the document against itself. It looks for two sentences
that name the same things and hold the same words, but one more in one of the
two, where one gives another figure, denies, or says a fall for a rise. Two
sentences that each have a word the other has not ("the Lyon site", "the Paris
site"), or that are dated of two years, may speak of two things and are left
out. So are a sentence with a web address and one said with more than three
figures, which is a series or a log. The page shows both under "Said two ways"
and leaves to the person whether they speak of the same thing. Past 50 pairs,
or 2,000 comparisons among sentences of the same words, it stops and says that
only a part was compared.

Measured without a model. A paragraph is found with half of its words for 195
of 200 sentences of English documents and 199 of 200 of French notes. For the
clashes, the limit written before was one sentence in a hundred wrongly shown,
and 60 % of the made contradictions seen (a figure changed or a denial added,
and a word dropped):

| | English | French |
|---|---|---|
| first fresh texts, logs and change lists: shown | 1.85 %, too many | 1.06 %, too many |
| other fresh texts, once series were left out: shown | 0.39 % of 19,849 | 0.86 % of 68,297 |
| in these, a figure changed, seen | 12 of 68, too few | 114 of 141 |
| in these, a denial added, seen | 91 of 110 | 8 of 9 |

The 12 of 68 is of lists of links, whose addresses the rule leaves out; on the
other English texts it was 44 of 61 and 16 of 22, which had served to set the
rule. The contradictions were made by changing real sentences. One said in
other words, with a figure written in letters, or whose verb changes with the
denial ("counted", "did not count") is not seen, and a paragraph that says the
same in other words is not found.

## In a project

The documents live in the projects' database (`projects.py`), encrypted,
exported and erased with their project. Each keeps the texts its last 30
changes replaced, within 32 MB, to undo them one after the other and do them
again. A look at the files is no change to undo. A source sentence that an undo
brings back is looked for again, or stays lost if it was seen lost. A change names the revision it was made from; one made
from another is refused and changes nothing.

`writing/desk.py` does the work. A section's passages come from the project's
own search. One job runs at a time, on a thread of its own: a plan, or the
sections one after the other, each saved as it comes. A job can be stopped,
ends with the emergency stop, even one resumed before the engine answered, or
with its project deleted, and keeps what it wrote before. A section the person
changed while it was being written, or filled while it waited, keeps their
words. A search that could not look is said, and is not a search that found
nothing. A proposed plan is
shown and applied only when the person says so. The model that proposes it is
shown the passages the project's search gives for the title and the brief, and
asked for questions those passages answer: a plan made without them asks for
what no file says, and its sections stay empty. With no passage, the plan is
made from the brief alone.

A paragraph changed by hand is read sentence by sentence. A sentence left as it
was keeps its source, one that is reworded keeps it and is compared again, and
a new one has none; an empty line parts two paragraphs. What is typed is saved
before another paragraph is opened or the page is left. It is never written over
words that another page changed: the page says so and keeps what was typed. The page shows each state beside its sentence, and the
complete source sentence, with its file and lines, when it is opened. The
sources are looked for again when the person asks. A PDF or a Word file that
the knowledge base read, without lines, is said to be unread rather than
compared with a text drawn another way.
