# Changelog

All notable changes to Opti-Oignon are documented in this file.
Security-relevant changes are marked with [SECURITY].

## Unreleased

The merge guards learn to say what they cannot prove, rather than reporting an
absence of proof as a verdict, and a new one measures what importing the
package costs.

### Added

- A question with something to compute is worked out by a program before it is answered.
  The model writes a short one from the figures of the message, it runs in a throwaway
  sandbox with no network and no file of yours, and its output is laid before the answer
  as a tool's. A program that holds a figure the message does not give, or leaves one of
  the message's out without saying so, is written again, never run; a question that goes on from an earlier one is left alone; an answer
  that gives other figures than the program is followed by what was printed. It shows as a
  card in the conversation. It runs under bubblewrap alone, whatever `code_execution`
  says, and **Work answers out with a program**, in Preferences under Chats, turns it off (contracts
  WA1-WA12).
- The onion memory is on as shipped; `onion: {enabled: false}` in `config/local.yaml` turns
  it off. Where the machine names no model for its summaries, they are asked of the model the
  conversation is already talking to (contracts ON1-ON4).
- A conversation's window grows with it, from 16384 to 32768 tokens (`grow_rung`), before
  anything leaves it for a summary, within the model's own context and the room the machine
  has. A document handed over is laid whole while there is room for it, and is still there
  at the next question; a message longer than its cap is sent whole instead of refused, and
  past what the window keeps it is laid by its ends and the parts a question finds. A machine
  short of memory for one turn costs the conversation nothing
  (contracts GR1-GR13, LG1-LG10).
- The garden begins to live, under its page's drawing. It has a sky of its own, with
  the habits of real days (made from thirty-three years of the German weather
  service's station of Potsdam), and the real moon. Its earth drinks the rain and
  dries in the sun, square by square; its lawn browns in a drought and greens after
  it; its worms rise in the rain, its blackbirds come down for them, a downpour or a
  crow sends them into the hedge. Black ants nest in it, fly on a warm afternoon after
  rain and keep the elder's aphids from the ladybirds; a young queen digs in the open,
  and a downpour may save her from a bird. The plot shows its ground, its birds and
  its ants as they are now and tells the day so far; the beetle says a line of the sky when one is true, at the foot of the
  plot, once it is asked: no band of words is left under the views (GM7).
  It is one garden for everybody until something is sown, follows from the date
  alone, and stores nothing (contracts JV1-JV9, JD1-JD6, JL1-JL8, GV1-GV9, GI1-GI6; AO4 gives
  way to JV9).
- The garden has its year. Each plant opens when enough warmth has come, by laws fitted
  on sixty-four years of the German weather service's field observers near Potsdam;
  frost can take the apple's blossom, bees fly on the days they can, and apples and
  elderberries feed the birds. Its wood, hedge, apple tree and elder are drawn at
  random under a few rules, with a conifer in every wood, and very seldom a ginkgo
  nobody planted comes up (contracts GY1-GY8, GZ1-GZ4, JL9).
- The garden has its wild side. Eleven flowers open by the year's warmth, are visited
  by honeybees, bumblebees, mining bees and hoverflies, set seed by it and sow
  themselves, handing on when they open, how tall they are and their pale colour.
  Mushrooms come up after the rain, a hedgehog walks by night and sleeps the winter,
  some autumns with her young behind her, a song thrush breaks snails on its stone,
  glow-worms light on warm nights, and seedlings come up from the trees near (contracts
  WF1-WF4, WP1, WP2, WM1, WH1-WH3, WS1, WG1-WG3, JL11).
- The plot is drawn as it is now, by day and by night: its trees through the year,
  its flowers where they grow, its fruit, its snow, its animals where they are; the
  page tells what is in flower and what came. By night the moon over it is the true
  one, and the drawing stays in view while the lists are read (contracts VW1-VW8, JL10,
  JL12, JL13, GM4). The trees are drawn to their tops and the plot is whole in any
  window, the buttons of the views in a bubble over it (GM5, GM6; GM1 gives way, and
  GM3 for the plot's sky). By night the sky goes into the ground dot by dot, along a
  soft arc, and on the light page the garden stands on charcoal; the stars go down to
  the foot of the page. The lists stand in a bubble of that ground (GM8-GM10; GP4,
  which held a bare sky by day, gives way).
- The garden cut open is drawn as it is now too: its earth pale and cracked in a dry
  month, dark after rain, frozen as deep as the cold has gone; the worm, the ants and
  their young, the young queen, the mining bees and the hedgehog where the season has
  sent them. The page says in words how wet and how warm the earth is and who lives in
  it (contracts VB1-VB6, JL14). The window looks out on the same plot, with its own
  trees, its flowers and the rain of the moment, and the low branch is on the garden's
  own apple tree (contracts VB7, VG1-VG5, JL15). What one view shows no other denies:
  snow, fog, flowers, worms and ants go by the same rules in all four (contracts
  VA1-VA6).
- The onion of the garden has its year: leaves in spring, a bulb when the days are
  long, leaves that lie down, a rest, new ones, a sleep through the winter, and every
  other year a stem and a ball of flowers. It stands in its bed in every view, and takes
  nothing from the garden. The beetle rolls its ball along the path on dry warm days,
  climbs on it under the stars, and is below with it while the earth is cold; no
  creature meets it (contracts ON1-ON3, VO1-VO5, JL16).
- The componion's shape grows. Thirty-four genes each set a rule of growth within
  bounds, for its bulb, hat, leaves, beard and moustache, and its drawing comes of
  them: no list of shapes, no two alike, a plait now and then. Home shows a new
  specimen drawn so, its beard moving a little in the wind; it holds still where
  less motion is asked for (contracts FL10-FL14, PO1-PO6; GN12 and GN14 give way).
- `oo code` offers what the line could become as it is typed: the commands after a
  `/` and what each does, the skills, the levels of thinking, an earlier task. The
  right arrow takes the first, Tab goes through them (contracts SG1-SG7).
- `oo code --empty`, and the oo code page with no folder given, start from nothing
  in an empty workspace. `/open` shows what was made in the file explorer, after a
  yes; `/apply` writes it to a new folder in `~/oo-code`, which goes with the session
  when nothing was written there (contracts EM1-EM7, MN1, CO30).
- Preferences, Appearance, Theme, offers a second night, Nord: the colours of the
  Nord theme on a matte ground, its yellow and its green kept for context bars,
  states and code. Match system wears the night picked last (contracts NN1-NN4).
- A theme of your own, beside the others: a ground, an accent, the titles and
  the sections, picked on a colour wheel, under the name you give it. Every other
  colour is worked out from those four, and one that could not be read is moved
  until it can, which is said (contracts OT1-OT6).
- Preferences, Appearance, keeps every choice of the page and your own theme in
  one file, and puts them back from it, here or on another device (contract OT5).
- The Code tab of the Inspector runs JavaScript, C, C++, Java, Rust, PHP, Ruby
  and Perl beside Python, R and Bash, those this machine holds, in the same
  sandbox; it reads which language the code is in, and asks when that is not
  plain. The check of an answer's code keeps to its three (contracts ML1-ML5).
- What the model made in a chat is shown as what it is: a page, a drawing, a
  text or a table, beside its source. A page is shown in a closed frame, with no
  network and nothing of the app, and its scripts run only when you let them
  (contracts AS1-AS5).
- Memory has its page, in the menu under Projects: the onion of the open chat
  cut in its length, and under it the index drawn as a mycelium, moved by hand.
  Each file is a knot, each folder a cord, each link of the index a thread; a
  file added while the page is open grows, one taken out draws back. A knot says
  what its file is, which files it names and which name it (contracts GR1-GR7).
- A file chosen on the mycelium says which ones are the closest to it in meaning,
  by the index's own vectors (contract GR8).
- A workspace of the sandbox can be seen from inside: its files as a tree with
  what is new or changed, a file read or written, its pictures, the commands that
  ran, and a command line of one's own, held as the agent's are. Its folder opens
  in this PC's file explorer once confirmed (contracts IN1-IN5).
- The Workshop is six pages instead of ten: an overview with what is worth a
  look, Models, Extensions, Safety, Devices and copies, Activity. Each shows what
  is used first and keeps the rest under Fine settings; the speed test is a part
  of Models, checking a text a part of Memory. The old addresses land where their
  content went (contracts WK1-WK5).
- `oo code` has its page in the menu: the model it opens with, how long it
  thinks, the command that must pass after a change, a second look and its
  colours are chosen there and read by the command, which still does what its own
  line says. On the PC itself a button opens it in a terminal, on the folder
  named (contracts OC1-OC5).
- The parts of the context, on its bar and in its settings, have four colours that
  are told apart, by day and by night (contracts CP1-CP3).
- A built-in pipeline can be edited: it opens as one of your own, made when you
  save it, and stays as it was (contract CP4).
- In `oo code`, a call of the agent that waits for your answer takes `y`, `n` or
  `a`: `a` allows it and every later one of the session. Each is still printed,
  `/status` says so and `/ask` takes it back; what is written to or deleted from
  the folder, and a command in the shared terminal, are still asked about each
  time (contracts CO29, SA4).
- The composer's list of models says what this machine saw of each one: whether
  its last load lay on the card, and how fast its last reply was written, by
  the engine's own counts. Nothing is estimated: a model never run here says
  nothing, or that its file is larger than the card (contracts MS1-MS3).
- In winter, Home's sheet draws the ground around the componion: a bare apple
  tree with a robin, knapweed gone to seed and a leaf pile, with their names.
  It is a drawing only; the componion still opens the search, and a narrow
  sheet or drawings turned off keep it as it was (contracts HP1-HP3).
- The garden has its page, in the menu under Projects: the plot, the window,
  below ground and the low branch, by day and by night, each name shown where
  it is drawn. It is a drawing for now, and says so: the garden does not live
  yet. Putting the componion away puts its garden away (contracts GP1-GP5).
- A chat can be pinned, from its actions in Chats: it is then kept before the
  others, whatever its date. The others are grouped by day or, with "By
  project", by the project they are in (contracts PN1-PN4).
- When a long job ends and the app is not in front of you, a notification of the
  computer can say so: off until it is turned on in Preferences, Chats. It says
  which kind of job ended and nothing of yours, neither a title nor a file's
  name (contracts TE1-TE3).
- A finished reply can be kept elsewhere from its actions: as a new note, which
  says who wrote it, or at the end of a long document of the chat's project,
  where its sentences stand with no source until one is found (contracts
  KR1-KR3).
- Above the message field, one line says what a next message goes with: the
  chat, how many files of its project can be looked in, and whether the chat
  has grown longer than the model reads at once. What a question finds in the
  files is only known once it is asked, and is not promised (contracts IH1-IH3).
- From five questions on, a chat has its outline in the left margin where there
  is room: each question by its first line, the one being read in bold, a click
  going to it (contracts OL1-OL3).
- The left column says what works now: a long document and its section, files
  being read, a project's files being indexed, an agent's run, the reply of
  another chat. Each has its own stop and leads to its page. Indexing a project
  can be stopped between two files; those not read keep the index they had. A
  reply or a run that waits for your approval says that instead (contracts
  RL1-RL11).
- On a wide page, the sentences of the project's files that a reply quotes stand
  beside the statements they bear out, which are underlined, and what the two
  say differently is told there. The place of a statement is counted by the
  server in the reply's text; one that cannot be found again on the page stays
  in the list under the reply, as on a narrow page (contracts PB1-PB5, AQ2).
- What is typed for a chat and not sent stays with the chat and is there on the
  way back, its pasted parts still held as pasted. The server keeps it with the
  conversation, encrypted as the messages are, and it goes with it; no export,
  search or peer is told. Home's composer and a project's hold theirs while the
  tab stays open, as do attached files and a command for a plugin. In Bulbe the
  server keeps none. Until now, words typed in one chat followed the reader into
  the next. A question sent and never answered, because the page was closed or
  read again before the first word, is back there too (contracts CD1-CD8).
- The engine of the application looks at pictures by itself, with a model of the
  Qwen 3.5 kind and the file that sees for it: PNG, JPEG, GIF, BMP and WebP, on
  the card when there is room, else on the processor. Another kind of eyes still
  goes through llama.cpp (contracts EY1-EY6, AN11, TK8).
- The engine of the application writes ahead the words it repeats from its
  context, checked by the model itself, and stops where that is no faster
  and where a seed is given; `llama_server.write_ahead` turns it off (contracts RD6, RD7, TK12).
- `/index` in `oo code` has the folder indexed in its Mycelium: the files the
  copy was made of and no other, brought up to date each time the folder is
  opened, removed by `/index forget` (contracts FI1-FI8, IX1).
- `/write` in `oo code` plans a long document, writes it section by section from
  a project's files, and shows the sentences their source does not bear out with
  what that source says, then what the text says two ways. It is saved in the
  folder after a yes, never over a file. Files of the project that are not
  indexed are indexed first, after a yes (contracts WL1-WL5).
- The plan of a long document is proposed from what the project's files say, as
  questions they answer: planned from its title alone, most of its sections
  found nothing to stand on (contracts PF10, WK6).
- A section is written from the sentences its model chooses among a few, each
  then judged alone. They were judged one by one, for "a result or a figure":
  right for a study, it left out most of what a user's guide or a note answers.
  A restated sentence that speaks of its source ("the report states") gives way
  to the source's own words, in the usual turns of English and French
  (contracts PF11, PF12).
- An agent's answer that names code or a file found nowhere in its copy, nor in
  what its model was given, says so after it (contracts NA1-NA6).
- A GGUF file runs with words written ahead and checked by the model itself:
  those it repeats from its context, and those a file made for it guesses. On a
  27B, 3.5 times faster to give a corrected file back, 1.35 on new code, 1.09 on
  free thinking. `llama_server.write_ahead` turns it off; a server that cannot
  do it serves as before (contract GG11).
- `per_model_overrides` in `backends.yaml`, documented and never read, chooses
  the engine of a model. A model of Ollama's given to `llama_server` runs there
  from Ollama's own file, with its settings (contracts GG12, GG12b).
- `oo code` says what a run is doing while it does it: reading, thinking or
  writing and how fast, each tool as it begins and on what, how full the
  context is, and each change to a file as it is made. `/tools` lists what the
  agent can use, `/status` how the session is set (contracts LV1-LV6,
  CO24-CO26).
- A chat is renamed from the sidebar, from its own title and from its menu, as
  it was from the chats index (contract CN2).
- `oo code` without a task opens on an onion that grows and a menu: work, plan
  first, the model, its thinking, the check, an introduction. A run shows that
  it goes on. `--plain` goes straight to the prompt; NO_COLOR is
  heeded (contracts LK1, LK2, MN1-MN5).
- A model that runs in a process of its own never takes the machine down: it is
  not started without room, is the first the system would stop, and is ended,
  with the reason told, when memory runs short because of it (contracts MM1-MM4).
- `oo code` works with the application closed: it starts the server for the
  session and stops it at the end (contracts CO21, UL16).
- An agent run is told when the user's files are all in one folder of its
  workspace, and a path given from inside it is answered with where it is
  (contract BF6).
- What the agent noted in a workspace can be read, and a line that no longer
  stands taken back, on the Agent page and with `/notes` in `oo code`
  (contracts NR1-NR3).
- An agent run may say how a command will end before it runs it; the harness
  compares, tells the model when it was wrong, and keeps a row of each round in
  the workspace (contracts FC1-FC5).
- An agent run whose thread has no room left is told so and wraps up; what it
  did, what it decided and what comes next are kept, and it goes on in a new
  chat with the same files, from the Agent page or with `/continue` in
  `oo code`. A reply the engine cut for want of room is no longer taken for the
  answer.
- A run keeps a notebook for you to read: what its replies say they decided, and
  why, what failed and what is open, taken by rule, dated, and set beside what
  the run had just seen; `/undo` takes it back with the copy. A command that
  fails twice the same way is noted without the model, and a run whose rounds
  bring nothing new is told so, then ended. With `notebook.enabled` in
  `opti_oignon/agent/config.yaml` the model is asked for these lines, and handed
  them as untrusted data in the record of a long run and in the next task; it is
  off, for a small trial did not show that it works better with them (contracts
  NB1-NB12).
- The agent page offers how long the model may think, the coding skills by plain
  names, and a plan alone, shown to be read and then done for the task and the
  chat it was made for: the server keeps it until then (contracts AR1-AR9). The
  run's own list of steps stays in view, and a run that ends without a word is
  said so. A run's model that lists or searches
  skills is told of those that come with the program (contract CS6).
- A command run in the sandbox no longer leaves Python's caches among the
  changes offered to be written back (contract IM11).
- A run's model is told how long it may think before each reply (contracts
  TB1-TB8): `--think` and `/think`, off, low, medium or high, never more than
  an eighth of its context. A thought past it is ended at the end of a
  paragraph, given back to the model whole, and acted on. A run's stop now
  closes the request at the model's next word instead of waiting for its end.
- Coding skills come with the program (contracts CS1-CS5): fix a bug, add a
  feature, write a large project, refactor, review, prove the tests.
  `/skill NAME TASK` gives one to a task in `oo code`, and the agent can open
  them itself. Every run that can write is told briefly how code is written
  here: a test seen red first, small steps, the whole suite at the end.
- A GGUF file is asked how much it can read. The agent took its window for
  unknown, never compacted, and failed once 8192 tokens were full; its window is
  now the file's own, up to 32768, as the memory governor grants it (contract
  GG13).
- The agent's commands have no keyboard: a server started by hand no longer lends
  them its terminal, an editor such as `view` is answered at once wherever a
  command calls it, and the caches of pytest, ruff and mypy are no changes to
  write back (contracts IM12-IM14).
- GGUF files run in the application's own engine, once it is built
  (`scripts/build_oo_engine.sh`), and with llama-server until then
  (contract GG16).
- The llama-server Ollama ships did not see the graphics card when started from
  here, and ran files on the processor alone: it is told where the card's
  library is (contract GG15).
- A GGUF file on the card counts for the place it holds there. It counted for
  none, so opening it again for a longer text left more than half of it to the
  processor, on a card with room for all of it (contract OE18).
- A chat with a GGUF file asks for its context by steps: each turn asked for a
  little more, and loaded the file again (contract GG14).
- While a long document is written, the search asks its own questions of the
  model that writes: a second one was loaded beside it, and neither had room on
  the card (contract MB22).
- The application's own engine saves a reading only where another question will
  start from: three to four times faster on many short questions, 39 ms each
  where they took 138 (contract RD8).
- `oo code` started in a folder too large to copy says so at once, before a
  server starts and a passphrase is asked, and offers the projects it holds: one
  is chosen by its number. They are looked for nearest first, so a heavy folder
  no longer hides one (contracts CO27, CO28).
- `oo code` says what weighs in a folder too large to copy, and which projects
  it holds, instead of the server's own refusal (contract CO23).
- `oo code` says what a check that passes saw of the work (contracts IM1-IM10).
  The check is run again without the change, then without each file of it: a
  check that passes all the same is said not to show the work. So is one that
  passes only because the task changed its tests, its settings or its script,
  and a task with no check.
  `--keep PATH` names what must stay as it is; an attempt that moves it fails.
  `--no-contract` turns the second look off.
- Long documents in a project (contracts WD1-WD10, WK1-WK11): a report or a
  review as a plan and its sections, written one at a time by a local model
  from the project's files. Each sentence is tied to the complete source
  sentence that justifies it, or marked as having none; one that states
  another figure than its source is marked to check. The sources can be looked
  for again when the files change. A paragraph can be changed by hand, a
  section written again, the last changes undone and done again, the whole
  downloaded in Markdown. The documents are kept in the projects' encrypted database,
  exported and erased with their project.
  `docs/architecture/long-writing.md` describes it.
- A section is written from its proofs (contracts PF1-PF6). The sentences of
  the project's files are chosen first, by the questions of the plan; each one
  is then restated alone, so its source is known without the model naming it.
  A restated sentence that says more than its source is replaced by the
  source's own words, between quotation marks. A question the files do not
  answer is left empty, and a word none of them holds is named.
- A long document reads itself (contracts SX1-SX5). Before each section, the
  paragraphs already written that bear on it are found anywhere in the document
  and given to the model, to keep the same names and figures; they are never a
  source. Two sentences of nearly the same words, with another figure or a
  denial, are shown side by side.
- A model that cites without its complete sentence is asked for it once more
  (contracts WA1-WA9), in the project chat, with tools or not, and in an agent
  run. The chat's answer keeps its words; only a sentence found in the
  passages is added under it. An agent run keeps the better of its two
  answers. A switch in the conversation defaults turns it off. `oo code` now
  prints the citation check, which it did not show.
- What an answer states is set beside the sentence it quotes (contracts
  VX1-VX8). Rules, with no model, name a number the sentence does not hold, a
  denial or a "may" one has and the other has not, a rise for a fall, a cause
  for a link. The project chat shows both sides under the answer; the agent's
  citation gate says them after its answer. Nothing found is never said to be
  support. `docs/architecture/fact-check.md` gives the false alarms measured.
- `oo code` gives the agent tasks on a copy of a folder, from the terminal
  (contracts CO1-CO18). The change is shown and written back on a yes, a check
  of yours runs after each task and gives it again while it fails, `/plan`
  reads without being able to write, and `/undo` puts the copy back. A yes
  serves once: a file the sandbox changed after it was written waits for a yes
  of its own, in the app too, and what was written is no longer listed. A
  writing that fails, or Ctrl+C, loses nothing. The
  project's instructions and the earlier tasks reach the model as untrusted
  data, apart from the task. The command is a Rust program (`rust/oo_code`),
  with its Python version where it is not built.

- **A terminal and Blender the user can share with the agent.** `oo terminal`
  shares one window: each command is examined, shown, and run only on an
  answer typed there; deletions, downloads and unknown programs need a code,
  and what cannot be examined is refused. The Blender add-on asks in Blender's
  own sidebar. Daily mode only, by a socket file, never a port (contracts
  LK1-LK7, TM1-TM11).
- An agent run knows its harness and stays inside its model's window
  (contracts BF1-BF5, CP1-CP11). A card built from the run itself tells the
  model when each tool is the right one, the rounds it has, what its results
  are held to, the programs its workspace holds, what waits for the user and
  whether learned procedures exist. The run asks the engine for a context, the
  model's own up to 32768 tokens as the memory governor grants it, where it
  took the engine's default. When that window is nearly full by the engine's
  own count, the oldest tool results give way first, then the oldest rounds
  become a record of files changed, commands and refusals, written from the
  calls and never by a model. All of it stays readable in the workspace, and
  the record is untrusted data: no text a tool read can come out of it as the
  user's word.

- A pipeline's work stays with its answer (contracts QE1-QE23). The
  conversation gets one exchange, the message and the last answer, where each
  step used to save its own; the answer keeps what every step wrote, encrypted
  with the message, and opens it again later. While it runs, each step's words
  show as a draft. A step carries instructions of its own, the eight built-in
  pipelines say what each of theirs does, and a new Runs tab lists the replies
  a pipeline wrote (`GET /api/execution-pipelines/runs`). The model picked in
  the chat answers every step that names none, and the automatic choice only
  takes a model that is installed. A step whose engine is away or whose call
  fails is a failed step, and the run keeps the answers it has. Retry runs the
  same pipeline again, and says so when it is not there any more.

- The pictures of the garden lead somewhere and move (contracts GD1-GD15). The
  drawings of Home open a page each: the mushroom opens Memory, and the
  earthworm, drawn among the threads of the mycelium, Knowledge. While a
  pipeline runs the componion waters one plant a step, on a plain ground
  line, and a plant grows only on what the server says; under a plain reply,
  while its words come, a small dung beetle rolls its ball. Reduced motion
  holds every one of them still.

- Preferences, Appearance, offers five accents besides the style's own: sage,
  moss, cornflower, heather and bark, in both styles, by day and by night.
  High contrast keeps its own. Linen has its own palettes now, a warm paper
  and the matte charcoal, and its own two typefaces, shipped with the app
  under the SIL Open Font License.

- The interface has a new look, Sheet, and keeps the plainer one, Linen
  (contracts ST1-ST14). Sheet is paper with numbered squares, a light sans
  with an italic beside it, and pixel drawings of the garden: each chat
  keeps one plant or animal that can be found in the month it was made, in
  the sidebar, on Home, in the list and on its page. It has a day palette
  and a matte charcoal night one; high contrast is shared. Preferences,
  Appearance, chooses the style, where the drawings show and whether the
  componion does. The two typefaces ship with the app, under the SIL Open
  Font License: no page asks another server for them.

- The pages follow the sheet too. A project is one page: a message field
  that starts a chat already in the project, its instructions, its chats,
  its files, its outputs, and its settings in a drawer. Preferences shows one
  section at a time beside the list of them. Notes, the project list, the
  Inspector and Automate stand in the same numbered squares. In both styles a
  note opens to be read, its boxes can be ticked there, Write edits it, and
  "Ask about this note" starts a chat with the note attached.

- On a phone (under 768 px), the interface has a layout of its own
  (contracts MB1-MB11). A bar at the foot leads to Home, Chats, Notes and
  Projects, and leaves the screen to a conversation. Home's header says
  the machine's state and leads to the Workshop and Preferences; a
  conversation's says its title, its model and its preset, and opens its
  details: the model, the preset, Inspector, Automate, the export. Stop all
  stays one tap away on every page. The composer holds the files, the text
  and the send on one line and its four options under them, and Home lists
  the recent chats, which only the drawer did. The shared buttons, chips,
  list rows and tabs are 44 px targets there, and a switch is no longer
  drawn as a square.

- Notes and Projects are pages of the interface's own drawing (contracts
  NT1-NT8 and PP1-PP7). A note has an address, `/notes/<id>`, and what is
  typed in it is saved by itself: a save that fails keeps the words, says
  so and is tried again, where opening another note used to drop them; a
  note changed or deleted elsewhere meanwhile is never written over unasked,
  the server refusing a change made over an older version (409). A project opens on its
  chats, by their titles, starts a chat in the project, and makes a file
  searchable as it is added. Two of its settings had no effect and now do
  what they say: the model it names answers in its chats when the chat's own
  model and preset are automatic, and "Make new files searchable" is
  followed. The menu on a file, a chat or a project no longer needs the
  pointer over its row.

- Models are added, updated and deleted from the interface, in Workshop
  under Models and inference, first group (contracts IM1-IM6). A model is
  downloaded by the name its library gives it, its progress counts the whole
  model where the server counted one part at a time, it goes on when the page
  is left, and its end is said on any page. A download the engine refused or
  that was cut short is no longer taken for a finished one, and a model just
  added answers at once. The server had the routes; no page used them.

- GGUF files are models like any other (contracts GG1-GG9,
  `opti_oignon/gguf_server.py`). A file of a model directory
  (`~/models/gguf`) is listed with the installed models, and one is added
  from its link, Hugging Face's included. The first request starts
  llama-server on it, the one of the PATH or the one Ollama ships, on this
  machine and behind a key; another file takes its place, and it ends with
  the application, killed or not. A server started by hand is still used as
  it is. `llama_server.start: false` keeps the former behaviour. On the way:
  the model directories of `backends.yaml` were never read by the
  application, so a GGUF download had nowhere to go; a tool's result was
  refused by llama-server for its shape; what a model thinks was dropped on
  that engine; and a file's quantization was misnamed (Q8_0 said Q5_1).

- Plugins, code and the sandbox do in the chat what the pages say (contracts
  PW1-PW9, SB1-SB3 and C6-C9 of the quick sandbox). What a plugin makes of
  an answer is shown, with the plugin's name and the model's own words one
  click away; it was computed and read by nothing, and most plugins were
  shown a placeholder for want of a permission. Their commands (`/note`,
  `/tasks`, `/summary`, `/gh`) reach them and are suggested while typing. A
  plugin that did not start is no longer said on, and its settings are
  fields where they were JSON. A block of Python, R or shell of an answer
  opens in the Code panel, which shows a run's pictures and why it failed.
  The Sandbox panel names its workspaces by their chats, shows which one a
  chat is attached to (the list never did) and asks before deleting files.

- A sandbox workspace can be saved, closed and opened again (contracts SV1 to
  SV25), as many as the disk allows: only the open ones count among the five.
  It is an encrypted folder on the disk (gocryptfs), where it was a plain one
  in memory, so a large project no longer has to fit there: a folder of 8 GiB
  or 100,000 files can be copied in. An idle workspace, one whose place is
  needed and those open when the application stops are saved, where their
  files were deleted; a chat finds its own again at its next question. All
  together they take 20 GiB at most and leave 5 GiB free (`vault_dir`,
  `vault_limit_bytes` and `vault_free_floor_bytes` in `sandbox.yaml`). They
  need gocryptfs and the application's encryption key; without them
  workspaces are as before, and the page says so.

- [SECURITY] Two chats that answer at once never share a sandbox (contract
  C10). The second one's files went to the first one's workspace, and the
  first to end took the sandbox from the other. Three recent chats also held
  every place, and the next one's tools refused without the page saying why:
  a place with nothing in it now goes to the chat that needs one, an expired
  one is ended, and the page says it when none is left.

- A tool the model asks to use while it answers is allowed or denied in the
  conversation itself (contract TA1), with the whole call shown. It was only
  a count in the sidebar, and the reply seemed stuck. A tool that was denied
  or failed is no longer said to have been used.

- The console's `/set-aside-patterns` puts in the trash the facts the
  memory's patterns wrote that the user names (block 284f,
  `opti_oignon/cli/session.py`, `memory/extraction.py`; contracts
  DB1-DB10). Before a chat model answered the extraction, the patterns
  wrote a fact at each pass, and the store keeps no mark of them. With no
  argument the command lists, whole and grouped by form (`@likes`,
  `@wants`...), every fact in service drawn from a conversation
  (`auto-capture`, `auto-capture:<id>`, `extract:<id>`) whose text is
  exactly of a form the patterns write: the form's words, the capture
  within the pattern's class, the pattern's category, no closing mark.
  The store cannot tell such a fact from one of the same form the model
  wrote, or one the user corrected, adopted or wrote: a capture written
  before it named its conversation (`auto-capture`, marked "old
  capture") never becomes the user's, whatever they do to it. So nothing
  goes that the user does not name: typed back with the list's digest,
  ids or groups (less the ids kept with `-ID`) go to the trash, for its
  days, where each can be restored and then waits for an adoption
  again. A list changed since it was shown is refused. The act runs
  under the memory's writes' lock, and each fact is read again just
  before it goes: one another process changed, adopted, put away or
  erased by then stays, and is named.
- The turn index lays an excerpt of the conversation's own earlier
  turns in the onion's window (block 280, `opti_oignon/turn_index.py`,
  `memory/librarian.py` and `memory/peels.py`; contracts TI1-TI17). On
  as shipped (`turn_index.enabled` in `opti_oignon/config/memory.yaml`;
  `false` turns it off), and only with the onion: with the onion off no
  new turn is kept or encoded. Each turn of a conversation, the user's and
  the assistant's, is kept with its J3 v4 vector (`oo-j3v4`, encoded on
  this machine as background work: a pass of at most 32 texts on the
  processor, a larger one waiting for the card) in a SQLCipher store of
  its own, `turn_index.db`: never synced or backed up, a deleted
  conversation's turns gone from it, emptied by the account's wipe. The
  words the user typed rank the turns (their BM25 fused with the
  cosine; the BM25 alone when the question is not encoded within 5 s,
  or with no encoder), and the librarian renders the best with their
  two neighbours on each side within their day, from its own state,
  after the onion's own memory, within the memory's room: a turn a
  withdrawal reached, one of another branch and one the window lays
  already are never shown; an order of the user's is shown with the
  bare retraction typed after it, or not at all. Measured on 297 LoCoMo
  questions never read before, at the 16 384 rung, judged by the
  answering model: 0.249 without it, 0.458 with it (+0.209, 95 %
  interval +0.168 to +0.246 with the conversations resampled; each of
  the nine up), for about 4 300 tokens of excerpt and 9 s more per
  answer on the measuring machine, paid once turns have left the onion's
  window. Not measured: the BM25 alone; a long conversation's older
  turns rank by their words alone until the card frees for their
  vectors; with the onion switched off after it ran, a turn withdrawn,
  edited or retried stays in the store, never shown, until a pass with
  the onion on, a deletion or the wipe.
- A long pasted or attached text document is reduced to excerpts
  instead of refusing the turn (block 279b, `opti_oignon/memory/peels.py`
  and `librarian.py`; contracts PX1-PX25). A text document over its share
  of the window, at the rung the turn takes without it, no longer raises
  the rung nor refuses the turn: it takes its share and the shares of the
  tail's kinds the turn does not bring (rag, web, tool), which the memory
  then does not borrow -- about 2 000 tokens at the 16 384 rung; in a
  project turn that brings its retrieval, 0.4 of the tail, about 1 228
  tokens, less than the 1 536 of the document's share at 32 768: a
  document of 1 229 to 1 536 tokens that climbed whole to 32 768 is now
  cut at 16 384. A document is laid whole when that room holds it, else
  its parts of 400 to 500 characters -- cut where a sentence ends in
  prose, between whole lines in code and logs -- that the words the user
  typed find best (the in-memory BM25 of the onion's anchors, the words
  typed alone, never a rewrite), in the document's order, `[...]` between
  two that are not neighbours, under a line: `Excerpts of the pasted
  document: N of M parts shown; the rest is kept word for word in this
  conversation.` (an attached document is named). With no word typed, or
  none in common, its first parts and its last. Several documents fill
  the room smallest first: each whole up to an equal share, the rest to
  the larger ones. A tool turn's documents take what its room for the
  transcript leaves, refused only when even their lines do not fit. The
  turns after it lay the turn as it was shown -- one the process did not
  see planned (a restart, an older conversation) is reduced again by the
  same rule at the conversation's rung -- and its words stay whole in the
  conversation and the Cellar. The turn says it in a status line the
  loader shows, `N of M parts of the pasted document shown`, during the
  answer only. Not measured: the parts' form and their choice by the
  words typed; a French question on an English paste finds little but
  identifiers (the stemmer is English) and falls back often. Images over
  every rung, and words typed over their cap, are still refused; a
  document that holds its share is laid as before.
- [SECURITY] The memory's facts are encoded only by an engine on this
  machine (block 279b, `opti_oignon/memory/vector_store.py`): the turn's
  question and a fact written are never sent to an embedding backend
  that forwards its requests, or one that cannot say where it runs; then
  no vector, said, and the facts are recalled by their keywords and
  category. The turn's facts question is given 5 s to be encoded
  (`facts_query_deadline_s` in `opti_oignon/config/memory.yaml`); past
  them, the same, said, and no other encoding starts while it runs.
- The deep search (block 278, `opti_oignon/mycelium/deep.py`, the
  `deep` section of `opti_oignon/config/mycelium.yaml`; contracts
  DP1-DP31). The answer model chooses, among the value head's first 30
  files of a search, each shown with the first lines (signatures) of its
  three parts closest to the question, the five most likely to answer it,
  and those come first; their parts are the first passages, then the
  head's. The recipe is the one measured on LocBench (the head's Acc@5
  81.8 became 86.4 with the 27B, about 8 s a search), asked as measured:
  one prompt that calls the question an issue (a test or a document asked
  for may go down), the answer constrained to a JSON list of five numbers,
  temperature 0, seed 0, 48 tokens, no thinking, read as the numbers of
  the files shown; what the product does otherwise (its own parts and
  signatures, its head, its context) makes the gain a hypothesis here, not
  a measure. It is asked only after the head ordered the files. The
  agent's search tool asks it (`deep.agent`, on); a chat turn's search
  does only when the project's settings say so (deep_search_before_turn,
  with deep_search_deadline_s, 60 s by default, and deep_search_model).
  `deep.model: answer` asks the answer model of the conversation's turn,
  only while it is loaded: an agent's run hands the model its loop is
  driven by to its search tool, a chat turn scopes its routed model around
  the context it composes; no other conversation's model and no
  server-wide "last routed" stands in, and without a model for the turn
  nothing is asked, said. A model the governor does not see loaded in
  Ollama's /api/ps is not asked: nothing is loaded, evicted or waited for,
  said. It is asked at its own context, with the backend's batch and the
  warmup's residence, and only when Ollama lists it under the identifier
  of the model measured; otherwise it is off, said, unless a model is
  named. A model named is asked only while it is loaded too: a deep
  search never loads a model nor evicts the answer model. Processor
  placement off or on, the same. Fewer than two files
  shown leave nothing to choose: nothing is asked, said. A decorator spread
  over several lines is passed whole before a signature is read. A
  model served elsewhere is never asked: the question and the code stay
  on this machine. The yes/no judge is then not asked. A model away,
  refused or late, or an answer that names no file shown, leaves the
  head's order, said (`deep`). The Mycelium's asker carries the schema
  and the residence the deep search sends.
- The Mycelium's value head orders a search's files (block 277b,
  `opti_oignon/mycelium/value_head.json`, the `value` section of
  `opti_oignon/config/mycelium.yaml`, on as shipped; contracts VB1-VB20).
  The files of the fused list's first parts, forty at most, are read as
  their traits and ordered by the head; the first twenty passages are
  sorted by their file's place in that order (a file named by its source
  and its path), a passage of a file that is no candidate after them, the
  others left as they came; the reranker, when a search asks it, judges
  that order, and the cut to k comes after it. The head was learned on the
  search's own rows of the 272 instances of SWE-bench Lite, each
  repository indexed whole by the Mycelium and encoded by J3 v4, the
  kind_* and test traits held at 0 (a test file is not pushed down). It is
  applied only when the store reads oo-j3v4 whole (its name and its card),
  each source's texts embedded under the full header, the search asking
  its three lists (no rewritten list) with its vectors and its traits
  whole; otherwise the fused order stands and the search says why
  (`value`). A head that cannot be read is refused by name, said by each
  search. Under the head the search asks its stages once: one question
  vector, one full-text query; it applies the head only to vectors read
  under the card the head names (VB26). The agent's tool keeps why the
  head stood aside out of its answer and logs it by its key alone, as the
  turn does (VB25). `value.enabled: false` keeps the fused order.
- Models placed by what fits on the card (the resource governor,
  PL1-PL83). Only the bridge and the encoder let their model run on the
  processor: the Mycelium's encoder (each question, and a pass of at most
  `vectors.processor_texts` texts, sent one by one) and the bridge that
  rewrites the question; a model whose whole cost passes
  `processor.max_cost_gb` (6 GiB) never, and one whose cost cannot be
  told not for that call. Such a model goes on the card only when it
  costs at most `processor.card_share` (0.8) of the VRAM free now and,
  the answer model the turn declared being away, leaves that model the
  room its load needs (its cost over 0.8); otherwise on the processor
  (Ollama's `num_gpu` 0) when the RAM above the reserve holds it. When
  neither holds it beside the resident answer model, it is held (the
  question goes as typed, the vectors are left out); with the answer
  model away, as before. The answer model is never placed there and
  never evicted for such a model: each turn declares it (one user, one
  answer model at a time), and its load first evicts such models and the
  background's guests from the card -- itself too when the rule had put
  it on the processor and the card has room for it, never when the
  engine left it in RAM -- claiming the room they free and waiting until
  the engine no longer shows them (about a second when its view cannot be
  read). A model a caller let run there that the engine shows in RAM
  alone is told `num_gpu` 0 by every caller of every process, at its
  context, with Ollama's own thread count and the foreground's residence;
  a call that names no context gets the resident's, on the card too; the
  judge and the map's cards follow where it sits; a background call on it
  waits while an interactive call runs; an embedding pass larger than the
  processor takes moves it to the card when the card holds it by the same
  rule, and waits otherwise -- so a pass of more than 32 texts waits
  while the answer model holds the card; that move, when the engine
  answers that the load failed, is sent once more without a layer count,
  within the call's deadline. A permitted model the engine pushed off the
  card before its expiry goes to the processor until the process
  restarts. The cost, until the answer model is told its layer count:
  after each pause, the engine unloads the bridge and the encoder from
  the processor when it loads the answer model, and the second turn loads
  them again (~5 to 6 s, measured with the models alone). Only Ollama is
  told. The times on a card of 8 GB, measured with the models alone (the
  deep search ~8.3 s with the encoder and the bridge on the processor,
  ~18 s when they evict the answer model), are owed through the product.
  `processor.enabled: false` gives back the decisions and the requests
  made before.

- The Mycelium's network, its first kind of edge
  (`opti_oignon/mycelium/links.py`): a Python file links to another file
  of the same source when one of its parts names, resolved through its
  imports, what that file defines, binds or is -- what an import
  statement brings, a name an import bound, a chain of attributes read
  on one -- each edge with the count of its file's parts that do. A
  name resolves from left to right as the interpreter finds it: a
  module of the source (a `src/` or `lib/` folder that is no package
  importable under both names, never under the standard library's), then
  each name defined or assigned there, or bound there by an import
  (followed three steps at most, aliases and stars included), or a
  submodule; the package before a module of its name, the attribute
  before the submodule but for what an `import a.b` imports; an
  `__init__` that holds nothing, a namespace package and a name that is
  nowhere make no edge. The store moves to schema 4 with a `link` table
  (two file ids and a count, no word of the source); a source's edges
  are computed again, whole, by a folder pass that changed, renamed,
  removed or cut again one of its files, in that pass's transaction; an
  edge goes with either of its files, a forgotten source takes them all
  with its settings, no edge joins two sources, a source of documents
  has none, and a source has links only while it is not a secret one
  (marked secret, it loses them at once, a rewrite owed). A store at this
  schema that lacks a table gets it at its next opening. The cutter
  (version 6) records what the network resolves -- what each import
  brings and binds, each name and chain read on an imported name, and
  the names a module assigns -- in records no join by name reads, and
  binds the head of a plain `import a.b` to `a`. A file's map card lists
  the files it links to and that link to it, and the agent's map tool,
  `mycelium_map(path?, source?, opened?)`, given the files the agent
  opened, names the files to open next: those linked to them, both ways,
  and those sharing their names by the map's own rule (measured on this
  machine, outside the package, on 97 issues of the public LocBench
  benchmark: a walk from a search's first five files over the package's
  own edges, both ways, reached a missing answer file within ten openings
  for 39% of them and within twenty for 48%, against 29% and 42% by names
  alone). Contracts
  RS1-RS15 in `tests/test_mycelium_link_contracts.py` (CA1, CA6, CA7,
  CA8, CA9 and MA5 superseded).

- The traits of a Mycelium search's candidate files, what the value
  head will order them by (`opti_oignon/mycelium/traits.py`): for a
  question, the files of the search's fused list, in its order, each
  with nineteen traits read from the project's store and from the
  search's own lists -- each list's rank of the file and its best
  scores, the vectors' best cosine over the whole matrix, the cosines of
  the means of the file's and of its folder's vectors, its parts, the
  files that name what it defines, its kind, whether it is a test, the
  question's words in its path. A list the search left silent leaves
  its traits at nought, said; what the searcher may not read gives no
  candidate, link or vector. The store's tables are read in one
  reading of the store, kept for its file whichever opening a search
  reads while its generation and a digest of its files hold, and never
  begun past the turn's deadline. The search gives its lists before their
  fusion (`Searcher.lists`) and cites the same passages as before.
  Contracts TR1-TR9.
- The Mycelium's value head: an L2 logistic regression that orders a
  search's candidate files by their traits, learned by Newton's method
  on the traits centred and scaled, kept as a record of one shape
  (`opti_oignon/mycelium/value.py`). The native core learns and scores
  it when it is built and declares the head's shape (core 0.11.0),
  without holding the interpreter's lock; the numpy reference does
  otherwise and is the one the core is held to, within 1e-9. A
  strength or a trait beyond its bounds, and a head that does not
  settle, are refused by name, the same whichever engine learns. The
  search orders its files by the head shipped with the package (block
  277b, above). Contracts VH1-VH9.
- The onion journal's turns keep the facts of their project's context
  too: the source of the passages kept, their number and what the turn
  said, as the other paths keep them; a retrieval the journal's window
  had no room for is kept as left out, with no passage. Contracts
  PJR1-PJR3.
- The answers the think-and-tools and self-correction pipelines save
  themselves keep the facts of their project's context too, as the
  executor's own saves do: the executor's call on their run writes
  them, and the pipeline's save now keeps them beside the model's name.
  Before, the `done` frame said them and a reload did not. Contracts
  PAG1-PAG3.
- Under each answer of a project turn, the chat says where the
  project's context came from and what the turn said of it: the
  passages with their source (the project's Mycelium store, the
  knowledge base, or both), cut to fit, withheld or left out, then a
  store that could not be read, the knowledge base serving, the lexical
  stages answering, files left to the knowledge base (counted, never
  named), in the very words the loader gave the turn's own status lines;
  an answer that kept no passage says only why, or what the turn said.
  It is read from the facts the answer kept (`project_context`): from
  the `done` frame while the turn ends, from the conversation's messages
  after a reload; a reply that was stopped, which the server does not
  save, keeps none. A form the loader's table does not know says nothing
  of itself, and anything that is not those facts says nothing at all.
  Contracts PU1-PU5.
- An answer keeps where its project's context came from, without a
  name. A turn's project context was said only in passing, in status
  lines the chat's loader replaces one by one, and nothing of it stayed
  with the answer. Now each project turn writes its facts -- the source
  of the passages kept (the project's Mycelium store, the knowledge
  base, or both; cut to the window's share, withheld, or left out), how
  many, and the form of what the turn said of its context with its
  numbers -- on the executor's own path, the context optimizer's, its
  fallback, the single turn and the onion journal's, each call its own,
  and the answer is saved with them; the `done` frame
  carries them, and
  `GET /api/conversations/{id}/messages` gives each answer's facts back
  (`project_context`), nothing else of its metadata. A file is never
  named in them: what the turn says can name the project's files, and
  a name kept with the answer would outlive the file; the files are
  counted. The forms are the chat loader's, one table on each side, the
  same patterns in the same order. Contracts PQ1-PQ8.
- The web interface says where a project's context came from, and what
  the Mycelium was not given. The passages' status line names its source
  (the project's Mycelium store, the knowledge base, or both) instead of
  a line of its own the chat's loader did not map, one passage said as
  one; the source is where the passages kept came from (both sources
  asked, the knowledge base may give none of the files the store does
  not hold, or the store find nothing). What the turn says of its context
  now follows the passages' line rather than going before it, which took
  its place at once: the loader's closed table says each form in its
  words (a store that cannot be read, a search that failed, a store
  holding none of the files, the lexical stages answering past the
  deadline, files left to the knowledge base, counted and never named);
  a form the table does not know is still not said. With the context
  optimizer on (the shipped default), the executor now says these lines
  too, from the optimizer's project zone, after its own line; before, the
  loader got no project line at all on that path. On the onion journal's
  path the passages' line is said once the text is fitted to its share of
  the window, and a text the fit cut names no source and is said cut. The
  window's two "left out" lines are said too. The settings' optimizer
  panel shows the project zone's source and its detail, and names no
  source when no passage was kept or the text was withheld. After an index pass or a reindex, the projects panel
  says, line by line, what the project's Mycelium store could not be
  given; the file's index answer is typed as the server gives it (its
  chunk count was read from a field the answer does not have).
  Contracts LD24-LD32.
- The Mycelium's map gets its file cards (P20, phase 2, stage 2):
  `opti-oignon mycelium cards CORPUS [--source S] [--limit N]` asks a
  local model (`mycelium.yaml`, section `cards`: the bench's
  `qwen3.5:4b` by default, through the registry and the governor, as
  background work) for two sentences per file -- what it does, when the
  rest uses it -- and keeps a sentence only once each identifier and
  number it gives is a whole token of the file, by the citation gate's
  own rule (a dotted name and a decimal read whole), and each path or
  address it gives is in the file; a sentence that fails is dropped and
  counted. Their prose is not checked: the map says a card is a model's.
  The folders of the public and private sources only, never a secret
  one: the sensitivity is read again before each file and when its card
  is written, and a source marked secret loses its cards at once. A
  file changed since its index is passed over; the index pass that
  changes a file removes its card, so the old text's words leave with
  the rewrite that pass owes; the first refusal of the model or of the
  governor ends the pass, what it wrote kept. `mycelium_map` shows a
  file's card as a model's, its names checked, never something to cite.
  The cards are not searched (on the bench they lowered the search). The
  store moves to schema 3 (a `card` table, going with its file; a
  replaced card owes a rewrite, which the command does); a store of
  schema 2 is still read as it is and moved when next written. The write
  census knows the cards' module as a writer of the Mycelium's store and
  the command as the owner's gesture. Contracts CA1-CA9 (CA6, CA7, CA9
  and CA8 supersede MV8, MV14 and MV19 of
  tests/test_mycelium_vector_contracts.py and MP3 of
  tests/test_mycelium_place_contracts.py, which held the schema at 2).

- A project is served by its Mycelium store and the knowledge base
  together (BACKLOG 254 c): one file its store does not hold (a PDF, a
  file not UTF-8 or larger than the index reads, one not indexed yet)
  no longer sends the whole project to the knowledge base. The store
  serves the files it holds; the knowledge base serves the others, and
  those alone -- never a second copy of a file the store serves --,
  after the store's passages; the source is said `mycelium+rag`, with
  the files the knowledge base serves named, in the turn, the
  optimizer's zone and the chat's status. A store that holds none of
  the files still hands the whole project to the knowledge base; a
  secret's name counts on neither side; a store that cannot be read
  still gives nothing, never the knowledge base in its place. The
  unified layer reads the same way. Contracts BS1-BS5 (BS2 supersedes
  TM2, which held such a project wholly to the knowledge base).

- The Mycelium's map (P20, phase 2, stage 1): `mycelium/map.py` walks a
  corpus as the tree of its folders and files, each node said in a few
  lines drawn from the store's index alone -- no model writes any of
  it: a folder's sub-folders and files, biggest first, with how many
  files, parts and which languages, a file's first sentence; a file's
  parts with their lines, what it defines, the settings it reads (only
  names that are surely settings), and the tests, docs and other files
  of its own source that name what it defines. The agent walks it with
  `mycelium_map(path?, source?)` beside `mycelium_search`: the same
  corpus of the run's workspace, its public and private sources only,
  read-only, held to the search's bounds, class none, asked per call in
  Bulbe, neutralized on the eval path; the corpus card names it as a way
  to find where to search, not something to cite; a run that walked
  the map and no search still has its answer's citations checked, a
  line the map named but no search gave said unseen. Everything the
  map says of a file -- its users, the settings it reads, the counts
  that bound them -- comes from the file's own source: another source
  of the same store, a secret one included, changes nothing of it, and
  a source marked secret is refused at each call. A folder whose name
  holds a LIKE wildcard, or differs from another only by case, lists
  its own files only. Contracts MA1-MA8 (MA6 and MA7 supersede MY2 and
  MY3, which counted fourteen tools).

- [SECURITY] The provenance seal covers the llama-server backend
  (MP-01, what remained): before each request, the gate asks the
  external server which file it serves (`/props`, kept five seconds)
  and classifies that file against the GGUF pins as the in-process load
  does, every shard of a split model, and refuses a server that applies
  adapters (`/lora-adapters`) -- refused under Bulbe unless verified,
  observed in Daily, said once per file and reason. A server that names
  no file, names it by a relative path, or serves a file this process
  cannot read is not verified; a server off this machine has no file
  checked here; the server is asked only once the manifest's seal
  verifies, and a server that answers oddly is never a raise. A GGUF's
  sha256 is kept by the file's identity (device, inode, size, mtime and
  ctime in ns) and read again when it changes, one reader at a time per
  file (the first request of a process reads it whole); a file that is
  not a regular one is never waited on. The guarded backends are llama_cpp,
  Ollama and llama-server; the escalation preflight holds a llama-server
  host whose manifest pins no GGUF file; the startup checklist says what
  llama-server verifies. Limits: the gate believes the server about the
  file it serves, and checks the file at that path as it is now, never
  the bytes the server loaded at its start (a file swapped before a
  restart and put back passes): the identity is a tripwire, the
  guarantee a models folder no other account can write. Contracts SG1-SG8 (SG5
  and SG6 supersede OV6 and OV7, which held llama-server unguarded).

- [SECURITY] The layer check and the enrolment of the Ollama models
  read the engine's folder on a system install: when `OLLAMA_MODELS` is
  not set, both `~/.ollama/models` and, on Linux,
  `/usr/share/ollama/.ollama/models` (the official install's engine,
  under its own account) are read; when it is set, the folder it names
  alone, as before. A model is judged in each folder whose manifest
  holds its pinned digest, and a layer rewritten in any of them is a
  change; a manifest that is not a regular file is a change wherever it
  is; a manifest at another digest, or that does not parse, beside one
  that holds is an old copy, never a refusal, but it keeps the verdict
  from "holds" (not checked), as does a folder or a layer that cannot be
  looked at -- and the enrolment then lifts no change seen before (a
  kept model left so is listed in `kept_unchecked`; a layer that cannot
  be read is not checked at enrolment, never a refusal).
  The engine under another account is covered now when its folder can
  be read. The startup check `ollama_models_writable` names the folders
  the layer check reads. Contracts MD1-MD7.

- [SECURITY] The startup checklist looks for the ways this account
  could write the folder the Ollama engine keeps its models in
  (`ollama_models_writable`) -- a detector, not a certificate: it names
  the ways it finds, or says it found none among those it knows, never
  that the folder is out of reach. It looks at the folder this process
  names (`OLLAMA_MODELS`, or `~/.ollama/models`) and, on Linux, the
  system install's (`/usr/share/ollama/.ollama/models`), the path
  resolved one link at a time: root, or a capability that writes any
  file (CAP_CHOWN, CAP_DAC_OVERRIDE, CAP_FOWNER, CAP_SYS_ADMIN); an
  entry on the way to it that this account can replace (in a sticky
  folder, only an entry of its own); the folder, or a folder or file it
  holds, that this account may write, owns (an owner can give itself the
  right), or may write through a group it belongs to that the process
  does not carry; a link there that leads to a file it may write. A
  read-only mount is never counted as protection: there the rights are
  read from the bits. A way found is a warning naming the folder and the
  way out (the engine under its own account, `OLLAMA_MODELS` at the
  folder it reads), advisory in every mode: it never blocks the boot.
  None found is an info line naming what is not judged (mounts this
  account controls, other accounts, an account that can become root)
  and which folder the layer check reads. What cannot be told is
  reported not checked, an info line that costs no score: a folder that
  cannot be entered or listed, a link inside, more than 8192 entries, an
  access list where the bits do not decide, a folder named relative or
  through `..`, a walk that does not end within ten seconds (it runs on
  a thread of its own, one per process). Only the files' rights are
  read, never their bytes; no file in the folder is opened. Contracts
  OF1-OF7 (OF6 and OF7 supersede UB5 and UB7, whose roster lacked the
  tenth check).

- [SECURITY] The layers of the pinned Ollama models are hashed without
  anyone asking: in the background at start and every day after, on a
  thread of low priority, in the API, the core daemon and the CLI's chat
  (a one-off command or a script has the digest alone), and by `POST
  /api/security/pqc/verify-ollama-models`. The gate compares the digest
  the engine lists, which a blob rewritten in place under its name keeps;
  the verdict, held per model by each process with the time the model
  was read, makes the gate refuse such a model under Bulbe
  (`layers_changed`) and observe it in Daily, until a later reading sees
  it hold or it is enrolled again. A blob that is not the size its
  manifest names (told without reading it), is gone from a folder that
  reads, is not a regular file (never waited on) or is held under a
  lease, or a manifest that is not a manifest, is seen as changed; a
  blob or a folder that cannot be read is reported not checked, never
  refused, and lifts no refusal; one model's check that fails never ends
  the pass; a model re-pinned while a pass runs is left out of it. `GET
  /api/security/pqc/ollama-layers` says the verdict. The check on demand
  and the enrolment of the Ollama models now run off the event loop.
  Limits: a tripwire, not a guarantee -- the check runs under the
  account that can write the engine's folder, so whatever can rewrite a
  blob can fight it; a layer rewritten between two checks passes until
  the next one; the digest alone is checked before the first check of a
  process; with the core daemon on, the API's routes do not reach the
  daemon's verdict; each process hashes every pinned blob again.
  Contracts LV1-LV7.

- [SECURITY] The model provenance seal covers the Ollama backend (MP-01):
  each Ollama model is pinned by the sha256 of its manifest -- which
  names every layer by the sha256 of its bytes -- under the same seal as
  the GGUF files, and every chat, stream and embedding request for it is
  checked against the digest the engine lists for it now. Under Bulbe a
  model that is not pinned, or whose digest changed, is refused before
  anything is started for it (no admission, no request); in Daily it is
  observed by default, said once per model and reason; the check reads
  the request's mode, as the host rule does. The engine is asked for
  the digest only for a pinned model, its list kept five seconds. `POST /api/security/pqc/enroll-ollama-models` pins the models
  the engine lists: each one's manifest and layers are read from the
  engine's folder and hashed (the models already pinned too), a layer
  that does not hash to its name refuses the enrolment by name, and
  nothing is written; a changed digest is re-pinned only when named; a
  name that could leave the engine's folder is refused.
  `POST /api/security/pqc/verify-ollama-models` runs the same check on
  demand: the requests compare the listed digest, never the layers'
  bytes, so a layer rewritten in place after its enrolment passes until
  a check runs. Ollama now counts as a guarded backend: the escalation to
  Bulbe of an Ollama host (named, or the registry's default when none is)
  is refused, named, with the Ollama enrolment as its way out, until its
  manifest pins an Ollama model; a llama_cpp host whose manifest pins no
  GGUF file is held too; the startup checklist reports the coverage. A
  host off the machine in Bulbe is refused for its host before its
  provenance is asked. Until then, a host already in Bulbe gets its Ollama requests
  refused: enrol the models (one call). The seal proves where the weights
  come from, never that they are harmless -- weights poisoned in training
  pass a valid seal. llama-server stays outside the seal (the remaining
  exception). Contracts OV1-OV9; EV7 and F21, which pinned Ollama as
  ungated, are superseded by OV7 and OV6.
- [SECURITY] A project's chat reads its Mycelium store: the project
  context of a turn comes from the project's own store (`project_<id>`),
  its passages under the names the files were added under, with their
  lines and their state (a file changed since it was indexed is said
  modified, a cut passage keeps its lines) -- when the store holds every
  file of the project (a secret's name aside). A project with no store,
  or one that holds a file its store does not (a PDF, a document, a
  sheet, an image, a file not indexed yet, a text file the index could
  not read or over its 2 MB bound), is served by the knowledge base, as
  before. A store that cannot be read gives no passage, and the knowledge
  base never answers in its place. What the turn has to say of it (the
  knowledge base serving, the store unread, the lexical stages
  answering) is in the context's report (the optimizer's project zone,
  labelled with the source, or the server's status lines on the path
  without it) and in the log, once per project and reason; the web
  interface does not show it yet. The search reads the public and
  private sources, never a secret one, in both modes; it keeps the bridge
  (the question in English; rewritten too while its settings say so, off
  as shipped since block 277b) and the judge when their
  settings are read; the question's vector waits 5 s at most, the whole
  search 10 s from the store's opening, past which the lexical stages
  alone answer -- the full search then runs to its end on its own thread,
  its bridge and judge calls unused. Each search makes its own bridge,
  which keeps no question once the search ends. The unified layer's
  project source follows the same rule. Contracts TM1-TM7.
- [SECURITY] A project's files are indexed into the Mycelium too, each
  project into its own store, `project_<id>`: indexing a file of the
  project (and reindexing the project) passes the files its rows name,
  private -- never a file left on the disk with no row, and none the
  indexer does not read (a PDF, a binary, a secret's name), which stay
  with the knowledge base's index --, then their vectors, one pass at a
  time on the install, under the resource governor. The rows are read
  and the pass run under the projects' write lock, so a deletion is
  never undone by it: a project's write or deletion waits for the pass
  (the vectors are made outside the lock). A file removed from the
  project leaves the store, which is rewritten so its words leave the
  bytes; a project's deletion overwrites and removes its store; the
  sweep of every deletion removes the stores of projects that are gone,
  from a live project's store the files its rows no longer name, and
  runs a rewrite a store still owes. What the Mycelium could not do is
  never raised into the projects' index or a deletion: a deletion names
  it in its answer, under the project indexes' label; an indexing names
  it in its result and the log. Only a
  corpus named `project_` and a project's id is a project's: the owner's
  route refuses to write one, and the sweep touches no other. The chat
  does not read these stores yet. Contracts PM1-PM7.
- The agent's citations are checked for where they point: when a run's
  Mycelium search gave the model passages, each `[path:first-last]` its final
  answer gives is checked, mechanically and with no model, against the lines
  that search gave the model -- the lines the agent loop's message holds whole,
  as the model is handed them, not those its caps cut or its untrusted
  wrapper defanged; a line longer than 400 characters is given cut, its cut
  said, and counts as given; what the engine does with a prompt longer than
  its context is not seen. The verdict is where the citation points: lines
  the search gave, unchanged, or lines it never gave (a line the run read
  with another tool is not counted), a file gone or changed since, blank
  lines. Apart, as an alert, some identifiers and numbers of the citing
  sentence that the cited lines do not hold as a whole token. The gate never
  says an answer is right, and an alert's absence proves nothing: only names
  with an underscore, an inner capital, a leading acronym or dots, code
  between backquotes, and numbers of two digits or more and decimals are
  compared -- never a plain word, a one-digit integer, a path, a URL, a file
  name, a domain, an abbreviation, the line numbers a sentence names, the ends
  of a cited range, or a number after `path:`. The paragraph is added after
  the answer, never in its place; an answer that gives no citation is said to
  give none; a run that never searched, or has no workspace, is left as it
  was. The gate reads at most 200 000 characters of an answer and checks 50
  citations, keeps 20 000 given lines of a run, and never breaks the run's
  end. The tool's card tells the model where its citations are checked to
  point. Contracts CI1-CI10.
- [SECURITY] The agent has the Mycelium's search, `mycelium_search(query,
  k?)`: it reads the public and private sources rooted at the folder the
  run's workspace was cloned from, in the store that holds them -- never
  another source of that store, another store, or a secret source --,
  through a read-only connection, one search at a time; a store wiped or
  replaced since it was opened is never read through the old connection,
  which is closed, and a store opened under another security mode is
  opened again, so the platform's opener judges it anew (a plaintext store
  is refused in Bulbe). A workspace not cloned from a host folder is told
  so, and a store the platform's opener refuses is named as refused, never
  as a folder not indexed; one folder indexed under two sources of a store
  gives each passage once. Its passages are widened as the frozen recipe
  widened them (20 lines at least, the passages of one file that meet
  merged until none do), cited path:first-last with the state of their
  lines; a passage is held to the lines its file has now; the answer is
  bounded in bytes and in lines, under the agent loop's caps on an
  observation (16384 bytes, 256 lines), a line longer than 400 characters
  cut and said: a passage that does not fit gives its first lines, its
  citation saying which, a passage of which no line fits is named and the
  next ones still tried, and the passages past the bound are named; when
  the judge finds that no passage answers, the answer says that verdict
  first, and that the judge errs on about one question in four or five the
  corpus does answer. The run's tools section carries the corpus's card
  (its name, its public and private sources and their files), or says that
  none is indexed, with the owner's route. Class `none`, present in Daily
  and Bulbe, each call asked in Bulbe; neutralized in the agent's
  evaluation. PV10 and PV13 of `tests/test_provenance_gate_contracts.py`
  (thirteen agent tools; thirteen and nine per mode) are deselected by the
  canonical selection rule and kept as MY2 and MY3 (fourteen; fourteen and
  ten). MY1-MY11 in the new `tests/test_mycelium_agent_contracts.py`.
- [SECURITY] The Mycelium's search reads a citation through the store: the
  root the store holds for the source the citation names, a path that
  source holds, a source the searcher may read, lines that are whole
  numbers in order and a sha256 (`Searcher.read`, `Searcher.verify`): the
  root a citation carries is never read, and any other citation -- a path
  a model wrote, a file the walk skipped (a `.env`), a secret source,
  lines out of order, a name no store can hold -- is read as nothing and
  verified as `unknown`; lines past a file's end are no text of it
  (`modified`); the module's `verify` and `source_lines` still read a
  citation as it carries its root, for a caller's own. A search gives back
  the silences of its own stages with its passages (`Searcher.find`), so
  two searches at once, or one run inside another, no longer mix them, and
  `search` keeps the last ones as before; the vectors' matrix is the
  store's, shared by every searcher of the same sensitivities and read
  again when the vectors change; a pass of the process holding the store
  keeps a vector search waiting no longer than its timeout, the vectors
  then left out of that search. The bridge loads the engine's module
  before it sets a call's deadline: a cold process's first call no longer
  spends its own time on the import. MQ1-MQ4 in the new
  `tests/test_mycelium_query_contracts.py`; the bridge's suite empties a
  given-up call after each contract.
- The Mycelium has its owner's route: `python -m opti_oignon mycelium
  index CORPUS FOLDER` indexes a folder (a repository: the files its index
  tracks) into the corpus's store, as a source named as the corpus unless
  `--source` names another, private unless `--sensitivity` says otherwise;
  then its vectors, every request admitted by the resource governor as
  background work, one vector pass at a time on the install (another is
  refused by name, the vectors left to the next pass; `--no-vectors`
  leaves them too). A name outside the rule, a folder that is missing, not
  a folder, not listable, or the package's data folder or inside it (a
  link into it too), and `mycelium.yaml` refused -- its header decides how
  every part is embedded --, refuse the pass by name before any store is
  opened. `mycelium forget CORPUS SOURCE` forgets a source of an existing
  store; one held by a reader at its commit is refused, nothing forgotten.
  `mycelium status [CORPUS]` says what each store holds -- its sources,
  files, parts and last pass, what a pass would do now, its vectors --
  reading each one read-only, nothing written or made (but beside a store
  another program left in WAL, where SQLite makes its `-wal` and `-shm` on
  reading). A pass that changed, renamed or removed a file owes the store
  a rewrite in its own transaction, and the route rewrites it (`VACUUM`):
  even merged, the index left copies of moved rows, a removed or changed
  file's old names among them, in the pages' free space; a rewrite that
  fails, or that a process's end cuts short, stays owed, is said (exit 1)
  and done by the route's next pass (the library's own pass leaves it
  owed); a recut, which drops no word the store does not hold again, owes
  none. A file or a folder the pass could not read exits 1 too. A pass, a
  documents' pass and a forgetting take the store's write lock at their
  start: one that finds another connection or process writing the store is
  refused by name, nothing written, and a vector pass stops as held. A
  store is written in the rollback journal: one left in WAL is brought
  back to it, one another connection holds in WAL is refused. A source of
  documents' text is served to check a citation only while the store holds
  the document as it was given: one forgotten or changed by another
  connection is no longer served, and reads as absent once the store no
  longer holds it. `config/models.yaml` gives mxbai-embed-large the 512
  tokens of context its engine shows, not 8192. MO1-MO11 in the new
  `tests/test_mycelium_route_contracts.py`.
- The Mycelium's stores have their place: one per corpus,
  `opti_oignon/data/mycelium/<corpus>.db`, a corpus named by lowercase
  letters, digits, `_` and `-` (any other name is refused, so none leaves
  the folder); a store's own name that is a symbolic link is refused. The
  folder is one of the encryption command's: a store written there in
  plaintext is encrypted with the platform's others. A store is read
  through a read-only connection that makes no file and writes nothing --
  no table, no stamp, no migration --; a newer schema, a schema-1 store,
  another kind of database, or one the platform's opener cannot open (a
  wrong key, a hot journal) is refused by name. Forgetting a source
  removes everything of it -- its files' parts, tokens, names and
  references, the vectors no other part shares, its settings and its
  passes' records; the indexer that forgets it also drops the documents'
  texts it kept to check their citations --, then merges the index and
  rewrites the file, so its words leave the store's bytes, and says
  whether that succeeded (a full disk leaves them until the next time).
  The store's generation moves to a value never read before, though a
  source indexed again under the same name may take the same id back. The
  account wipe, for a single-user install's one user, overwrites and
  removes every store, the files SQLite keeps beside it and what an
  interrupted encryption left (a file another name also holds is removed
  without its overwrite); the plaintext copies an encryption run keeps,
  `plaintext-*`, stay, as for every store. With several users, it names
  the stores as not covered.
- Ollama reads each model's prompts in the batch `backends.yaml` gives
  it (`ollama.num_batch`, a table of model to batch; shipped: 2048 for
  `qwen3.8:27b` and `qwen3.5:4b`; a model left out reads at Ollama's own,
  512). The onion's window, which a hybrid model reads again whole at
  every turn, is read several times faster: measured on the 27B over six
  turns, the first token after 4.8 s instead of 23.8 s, no reload between
  turns, and on the 4B the window read in 0.44 s instead of 1.33 s, still
  whole on the card. In the processes that read `backends.yaml` (the API,
  the core daemon, `oo chat`), every request oo's Ollama engine sends
  that may load a model -- generate, the stream (the warm-up and its
  keep-alive through them) and both embedding heads -- carries the
  model's batch, since Ollama loads a model again for another batch as
  for another context; a call that names its own keeps it (the tuner's
  sweep); a name the table or the call gives without a tag is its
  `:latest`; an entry that is not a model's name and a whole number above
  zero, or a second entry for a model already named, is refused by its
  name. A larger batch grows the compute buffers a load keeps on the
  card; as shipped, Ollama places the layers itself and knows its batch
  (the 27B kept 5.1 GB on the card at 2048 against 5.6 GB at 512).
  BA1-BA2 in the new `tests/test_ollama_batch_contracts.py`.

- The contracts never reach the machine's inference engines
  (`tests/_engine_firewall.py`, installed by the conftest with the data
  firewall, before the suites are collected): for the whole session every
  socket connection to an engine -- Ollama's port, 11434, on any host; the
  engine `OLLAMA_HOST` names, read as Ollama's client reads it; the hosts
  `config/backends.yaml` gives Ollama and the llama-server -- is refused as
  an engine that is down refuses it, a named host compared with the address
  the client resolved it to; and the `ollama` command, which the platform
  runs to read a model's limits and list the models, is the firewall's own,
  answering as a failing command does, and checked to answer so before the
  session starts. Each connection refused is counted with the contract
  running when it came and the line of code that asked, each command with
  its arguments, and the session's summary names those contracts, and
  counts apart what came at collection, between them or after the last: a
  contract named there leaned on the maintainer's engine and needs its
  stand-in. A contract that forgot its stand-in used to reach the local
  engine through the registry or the command, its verdict depending on what
  that engine served. A conftest copied without the firewall says so; a
  firewall that fails to import fails the session. Not covered: a child's
  own sockets, a connection made below Python's sockets (uvloop's loop), a
  child given a PATH of its own (the sandbox's, a plugin's), and what reads
  the engine without connecting to it (`/proc/net/tcp`, a running `ollama
  serve`'s environment).
- [SECURITY] The Mycelium's third layer: a bridge and a reranker
  (`opti_oignon/mycelium/bridge.py`, `rerank.py`, the `bridge` and `rerank`
  sections of `opti_oignon/config/mycelium.yaml`). Nothing calls them yet.
  One local model (qwen3.5:4b as shipped) is asked through the inference
  registry only, and only on this machine, in every mode: a backend that
  sends elsewhere, forwards its requests or cannot say where they go is
  never asked. A backend on this machine that serves a model from elsewhere
  (a proxy, a cloud model) is judged by its own address, so naming such a
  model sends the question and the passages there. Each call is admitted by
  the resource governor as interactive work, sent under that admission's
  ticket with the context and keep_alive it names, the question bounded;
  its resolution and its answer share the settings' timeout, past which it
  is given up whatever the backend does, and while a call given up lives no
  other call from the Mycelium to that model starts. A call whose thread
  cannot start hands its admission back. A model's reasoning is never taken
  for its answer. A French question, told by its words (not by a word of
  code, an acronym or a loanword's accents), is put into English for the
  symbol table and the full text, the vectors reading it as typed; with
  `rewrite` on (off as shipped since block 277b), any question is also
  put into the words its code would use, for a second full-text list.
  The reranker judges the first passages of a search, as
  deep as its depth before the cut to k, all within its timeout, each shown
  as a bounded document from a source that still says it, one token asked
  and read as a word (yes or oui, no or non): those it says answer come
  first, each group in the order the search gave it (the value head's
  since block 277b). Whether a passage answers is True
  only when the first was judged to, False only when every passage given
  was judged and says no, and unknown otherwise; a passage's text can move
  it to the head and have the judge say it answers, nothing more. A model
  away, held, failing, hung or answering nothing leaves the question as
  typed and the order as fused, and says why, in each search's own
  silences. The settings of the vectors, the bridge and the reranker are
  read by one strict reader: each value of its type and within its bound,
  and a key no code reads refused by name.
- The Mycelium's second layer: vectors (`opti_oignon/mycelium/vectors.py`,
  the `vectors` section of `opti_oignon/config/mycelium.yaml`). Only the
  owner's route calls it (above). A vector pass asks the encoder the
  settings name (J3 v4 as shipped since block 277b, EmbeddingGemma 2
  before it, with the prefixes its model card asks for) only through the
  inference registry, each batch admitted
  by the resource governor as background work and sent under that
  admission; the question is admitted as interactive work. A text is
  embedded once, however many parts share it, and a pass with nothing to
  embed reads no file. Only a text the engine refuses (HTTP 400, 413 or
  422) is cut out of its batch and counted; a model the engine does not
  serve, an engine that fails or does not answer, an answer that cannot be
  read, or a refusal of the governor that no wait lifts stops the pass at
  that request, by name, and a busy engine holds it. A vector that is not
  finite, points nowhere or has another dimension is never kept, and a
  pass the governor holds keeps what it wrote. The store's lock is held to
  plan a pass and to write each batch, never while the engine answers, and
  a text that left the store meanwhile gets no vector. Two encoders never
  mix: the one a search reads changes only once another covers every part,
  and then the old one's vectors go; a store with no encoder read takes
  the first that covers some part and lacks none but the texts the engine
  refused in that pass. The search gains a third stage, exact cosine over
  the active encoder's vectors, filtered by each source's sensitivity in
  its query; an encoder that is missing, held, failing or without a vector
  the caller may read leaves the search to its other stages and says why.
  The vectors' settings are refused by name when malformed. A store of the
  first layer's schema moves to the new one in one transaction, once even
  with two openers, and is cut again at its next pass. The store now says
  that a part's vector is kept, from which a model built for it can guess
  much of the text it was embedded from; SQLCipher encrypts it with the
  rest. A search gives k citations at most (it gave up to four times k).
- The first layer of the Mycelium, the coming search of a project's code
  and documents (`opti_oignon/mycelium/`). Only the owner's route reaches
  it (above): no tool and no stage of the chat's search calls it. A
  folder, a git repository -- its files read from git's own index file,
  without running git -- or a set of documents is cut into parts a search
  can name (Python by its syntax tree, Markdown by heading, YAML by key
  with the comment above it) and indexed in one SQLite file per corpus,
  opened through `safe_connect`. The full-text index keeps no text: a part
  is read again from its source by path and lines, and a citation says
  fresh, modified or gone by the sha256 of its own lines. What the store
  keeps of a source is named: a file's first sentence, a heading's path,
  the names a part defines and the tokens with their positions; freed
  pages are zeroed, and the index is merged after a pass that removes a
  file; the owner's route rewrites the store after a pass that changes or
  removes one (above), so the file's old words leave its bytes, which the
  merge alone does not always do. A pass
  cuts again only what changed, reads a file as a citation does (never
  through a link, never a FIFO, within a size bound), and trusts a file's
  size and time only when the time is older than the pass before. A root
  or a folder that cannot be listed, or a root that lists nothing where
  its source held files, never empties the source; one pass at a time
  writes a store. A walk skips dotfiles, dot-folders (`.github` aside
  since block 277b) and the files of secrets (keys,
  credentials, Terraform states and variables, key folders), and so do the
  paths a caller names. A source keeps its sensitivity until another is
  named, and a search filters each source's sensitivity inside each
  stage's query, before its limit. A store of a newer schema, or a
  database of another program, is refused untouched.
- [SECURITY] A conversation's automatic title may be refined by the local
  model, off as shipped (`refine` in `opti_oignon/config/titles.yaml`; a
  machine turns it on, or names its model, in `local.yaml`, never
  committed). Once an answer is sent, the model titles.yaml or local.yaml
  names, or else the one the conversation was answered with, is handed the
  words the title rule keeps of the title's turn and nothing else -- never
  the answer, a document, a pasted part, nor a number, code, an address or
  a path the rule drops --, and asked for a short title
  (`opti_oignon/title_refiner.py`). Once the call is admitted the title is
  read again, and the stop and a cancel checked after it, right before the
  call starts: a title renamed, deleted, or whose turn was withdrawn or
  went is not asked about. The answer is refused unless the rule keeps
  every word of it and each is exactly one of those words, composed and
  lowercased -- a changed accent, form or spelling is another word --, or
  one of a closed list of function words; refused, lost or late, the
  rule's title stays, and the store writes it only while the title is
  still the one refined. The words handed are those of the turn's first
  `max_input_chars` characters, so a refined title may show a word the
  rule's shorter title did not. Only a backend whose own requests stay on
  this machine is called, whatever the security mode; one that hands them
  to another process (the core daemon) is not, and a server on this
  machine that sends a request on is judged by its own address. The call
  is the resource governor's background (caller `titler`); each wait for
  the model -- the queue, the backend's resolution, the admission, the
  answer -- is bounded, the call given up past its deadline, and nothing
  starts or is written with the emergency stop engaged. `GET
  /api/conversations/{id}/title` says while a title is being refined and
  when to ask again; the interface asks at that pace only. No word of a
  turn or of an answer reaches the logs.

- [SECURITY] Conversations are titled automatically. A conversation's
  title is made from the words its user typed in its first turns -- never
  a pasted part, an attached document, a turn the model reworded, a
  withdrawn turn or an answer --, by the store itself, in the transaction
  that saves, deletes or lowers a user turn
  (`opti_oignon/conversation_titles.py`, configured in
  `opti_oignon/config/titles.yaml`). A title holds words of letters only:
  no character of Unicode's number categories -- no number, version, code
  or card number, and not the common password made of a word and digits; a
  number written in words or in ideographs is letters --, nor code, an
  address, a path, a key written with other characters or a string
  switching case often. A turn that names a password -- anywhere in its
  content, typed or pasted, withdrawn or not: one of the names titles.yaml
  lists, each matched as its pattern says in words, identifiers, options
  and code, whatever the case and accents, and read a second time with
  digits and symbols written for letters -- gives no title, nor does any
  later turn. What no rule can tell is a secret made of letters alone,
  typed in a turn that names none of those names -- a name that mostly
  means something else, like pass or pw, is not one --, or alone in a turn
  before the one that does. A title is bounded and one line. A title the
  user gives is never replaced by an automatic one, and the chats index
  offers to give it back to the automatic one; a title given by a rename
  or a new conversation is folded to one line and refused when nothing of
  it draws, when it begins as a ciphertext or past its bound. A turn the
  store cannot decrypt leaves the title as it is, unless a deletion or a
  withdrawal took the title's own turn: then the placeholder comes back
  until the backend next starts with the key. Titles are encrypted at rest
  like the messages they come from, those written before encrypted when
  the backend next starts -- but for one that begins as a ciphertext does
  --, searched decrypted, and kept out of the logs with the search's words
  -- uvicorn's access and WebSocket handshake lines say a request's path,
  never its query. A title another device could not read is no title: this
  device's stays, frozen, unless the received turns show that none of them
  holds its words -- then the placeholder. The legacy history import
  stores its turns encrypted, as plaintext until now. The conversations
  still titled "New conversation" that hold a typed turn are titled when
  the backend starts, and a title drawn under an older list of names or an
  older rule is drawn again then, or at its conversation's next turn.
  The local model may refine a title (above).

- [SECURITY] The knowledge base is encrypted at rest. The RAG store's
  chunks, the memory's facts, and the projects' and the documents' indexes
  -- their texts, their metadata and their embedding vectors, which give a
  text back -- live in one database of their own,
  `opti_oignon/data/rag/vectors.db`, opened through `safe_connect` and
  encrypted with SQLCipher like every other database, its journals with it,
  its temporary tables in memory, what a deletion frees overwritten.
  ChromaDB, which kept them in plaintext files of its own (RS-01), is no
  longer read: the store speaks the part of its interface the five modules
  used -- a collection with no space named is measured in squared L2, as
  ChromaDB's are --, searches exactly, every vector the filter keeps
  measured, ties in the order the items were added, refuses by name any
  filter it does not read, never gives an id twice, and keeps each vector
  with the encoder that made it, a query reading only its collection's
  active encoder. With the platform stopped,
  `python3 -m opti_oignon.db_encryption migrate` moves ChromaDB's stores
  into it, all of them or none: each folder's database read with the
  standard library alone, read-only -- chromadb is never imported, no byte
  of ChromaDB's files is written, and a database whose layout it does not
  know is refused by name --, each collection in the space chromadb
  1.3.7 measures it in; each text embedded again by the embedder its namespace
  is queried with -- the model its queries use, never a faster one or
  another the server offers --, stored as that namespace stores its own,
  and a sample of each collection embedded once more, alone, to prove
  each text paired with its vector; written in one transaction and read
  back before it commits; then each ChromaDB folder kept in a
  `plaintext-<time>` folder, which git ignores, to delete once the
  platform reads its knowledge base again. Until then the
  namespace waits: nothing of it is read, written or ingested, each call
  refused by name with the command, so nothing the platform deletes
  meanwhile comes back with the migration. The platform and the command
  read one test of what waits, and the command refuses a folder the
  platform would wait on that it cannot move -- a symbolic link, a folder
  it cannot look at, a store its walk could not reach, a relative
  `RAG_HOME`. A memory vector is moved only when an active fact of the
  memory holds it with the text it was made of -- a resumed run removes a
  copy whose fact no longer reads as it was made, from whichever folder it
  came --, and the active facts left with no vector of their text are
  counted. An item the store holds already is kept, and counted; a signal
  before the commit writes nothing; a folder that cannot be moved after it
  is said, with what the store took, and the next run moves it. An item
  without text is counted and said, and stays in the kept folder alone.
  The command needs the embedding models the platform is configured with,
  served where the platform asks for them (`ollama pull mxbai-embed-large`
  by default); a model the server does not serve, or would replace with
  another, refuses the run before any vector is computed. ChromaDB 1.3.7's
  own stores are proved read as chromadb reads them, the space of each
  collection as a query of it measures; a file an earlier version left is
  read as 1.3.7 reads it -- proved on such layouts that 1.3.7 itself was
  made to read, not on a store an earlier version wrote --, and a
  collection whose metadata says another space than the rest of its file
  is refused. `check` names the command beside each ChromaDB store it
  moves.
- [SECURITY] Every database encrypted at rest in one offline command:
  `python3 -m opti_oignon.db_encryption encrypt`, with the platform stopped,
  takes every `*.db` of the repository's `data/` and of `opti_oignon/data/`,
  of the knowledge base's `rag/` folder, and the sandbox's audit log, all of
  them or none: it refuses, changing nothing but folding each database's
  write-ahead log into it, while another run is under way, while a process
  holds a database or runs the platform, when a key file does not load here,
  when a database does not open under the key, or when an interrupted run
  left something to look at; a new key is held in memory while every
  encrypted copy is made and proved -- integrity, objects, rows in order and
  their digest, `user_version`, `application_id`, `auto_vacuum`, file mode
  -- and only then written and each database switched by a link and a
  rename, so its name is never missing. SIGTERM, SIGHUP and Ctrl-C are
  noted, said at once, and stop the run at its next safe point, every
  database it switched put back and the key file it wrote removed (one that
  lands once the last database's switch has begun lets the run finish,
  said); a database that cannot be put back keeps its plaintext and the key,
  said, and the command ends with 3; a run killed outright leaves every
  database whole, finished by the next run, which first names anything the
  killed run left and what to do with it. The plaintext databases are kept
  in a `plaintext-<time>` folder (0700) to delete once the platform reads
  its databases again and the key file -- whose path the command says -- is
  kept safe elsewhere. A plugin's own databases are left in plaintext (the
  plugin opens them without the platform's key), and any other `*.db` is
  named and left. `check` says the places, each database's state, who holds
  them and every folder of plaintext copies; `encrypt` names those an
  earlier run left too; the status route counts the databases of both
  directories.
- [SECURITY] `check` and `encrypt` name every file below the data
  directories that begins as a plaintext SQLite database and that they do
  not encrypt -- ChromaDB's vector stores among them --, and every such
  file below `RAG_HOME`, so neither lets the platform's data pass for
  encrypted while part of it is not; they name what they could not check,
  a symbolic link never followed or an entry they could not read, and
  `check` names what an interrupted run left. `encrypt` refuses, changing
  nothing, when a directory of databases cannot be read, and when the
  sandbox's audit log is configured relative to wherever the platform
  starts or lies at the manager's default path while its configuration
  names another; it takes the log where the manager opens it, and follows
  a knowledge-base folder that is a symbolic link. A contract holds every
  binding of a directory of databases made in a module or a class to be a
  place of the command that no environment variable moves.
- [SECURITY] An `OPTI_ENCRYPTION_KEY` that is set and is no key is refused
  by the offline command and by setup (409). The command used to write a
  new key file under it and say the key was the variable's, so the copy a
  user kept was not the key the databases were encrypted with.
- [SECURITY] The key setup of the security settings says what the server
  did. With a key here -- a key file, or `OPTI_ENCRYPTION_KEY` -- it
  offers only to enable it, asking for no passphrase, the server saying
  why when it cannot open it; a success says whether the key was the one
  already here or made, where, whether its key file is wrapped and under
  which passphrase, and how many databases are still kept in plaintext,
  with the command that encrypts them; a refusal shows the server's
  reason, not "API error 409"; it no longer claims that a passphrase
  recovers the data without the key file, which holds the passphrase's
  salt, and its success message shows at last -- it sat in a block hidden
  once encryption is active. The setup route's answer names the key
  (`key`: `existing` or `made`), whether the key file it made is wrapped
  (`wrapped`), and the databases still kept in plaintext
  (`plaintext_stores`).
- What a run of the database encryption killed outright leaves -- an
  encrypted copy, a second name for a database's plaintext, a key file's
  temp -- is ignored by git.
- The machine names where its onion is kept. `local.yaml` beside
  `onion.yaml` takes `onion: {persistence: {path: "onion.db"}}`, a file
  under the data directory, so turning persistence on changes no tracked
  file; a path that is anchored -- a root or a drive --, begins with `~`,
  climbs out by `..`, names no file or holds what UTF-8 cannot carry names
  none, and the shipped path stands, said once. Whether the file must be
  encrypted stays `onion.yaml`'s alone: a `require_encryption` in
  `local.yaml` sets nothing, and is said.
- Two processes of this build sharing the onion's file never write over each
  other (a process of an earlier build that holds the file open is restarted
  after the upgrade). Each save writes the conversation's next generation
  beside its root, never in it, under a fourth schema brought up by name,
  every root unchanged; the librarian saves only over the generation it read
  or last wrote, and a save that finds another process's since is refused by
  name and writes nothing, as is a save of a state the process no longer
  holds for the conversation; the next use reads what the other saved in the
  stale state's place. Each use of a conversation the process holds reads
  its generation first and, when it moved -- a `/close` or a pin in the
  terminal that opened it, a second server -- the rows the other process
  saved, the record of the process's last window kept with them; a
  conversation the file no longer holds starts over. The counters name what
  the store did (`store`: `read_again`, `gone`, `stale`).
- What the librarian read survives a restart. With a persistence path in
  `onion.yaml`, the burst that reads a span saves what it read with the
  state, in a table of the onion store of its own -- the standing spans'
  readings alone, a span that states nothing included -- and in the
  store's root once a state holds a reading, so a state without one keeps
  the root it had. The table comes with a third schema, brought up by
  name; a build of an older schema refuses the file by name. A load checks
  each statement again in the Cellar as a line is checked when it is
  read, handed the subjects of the readings kept before it: a reading
  those checks no longer keep exactly as it was -- the section's words or
  the checks themselves changed since -- is not laid, its count said in
  the log, and the next burst reads its span again; a reading of a span
  the file does not hold standing, of one span twice, or that does not
  decode refuses the state by name; readings the saved root does not
  cover, where the rest answers to it -- a process of an older build saved
  the state since -- are left out, and said. Each reading is saved with the
  identity of the reading that made it (model, sampling, room, prompt):
  one another identity made stays laid until a burst reads its span again,
  after every span not read, so a new model or prompt renews what was read
  one burst at a time, and once a span is read again the readings are
  checked again, so what is laid is what a restart lays. A blank answer
  takes nothing away and is saved in nothing: the reading that gave it
  asks the span again only after a restart. A line with a field that does
  not encode is refused, so no reading can stop a save. A close still
  reads nothing: the next burst
  reads what it evicted. A value is kept without the blanks and
  punctuation it ends with, however they alternate, so a line reads the
  same when it is checked again. A load checks the readings in a time
  linear in them. `scripts/drift_pairs.py compose` says, in each line, how
  many spans a kept state carried read, their digest and whether the tree
  laid them. The 77 kept windows of the paired bench,
  composed again from states whose readings the store saved and loaded,
  are byte for byte those composed with the readings laid as read; with
  the loading of readings skipped, 34 differ, the windows the labels
  change. On the maintainer's machine a 4B librarian had taken 15 to 25
  seconds to read each of the bench's conversations, 31 to 38 spans,
  which a restart now leaves unread.

- The newer words say whom they speak of. With the `statements` section of
  `onion.yaml` on, each unit the newer words lay again whose statements the
  librarian read says whom it speaks of before its words -- "(about Alice)
  She lives in Oslo now." -- each subject once in the order read, the
  user's as "the user", named only as a sentence the user typed writes it
  in a turn no withdrawal reached, by its words alone, at most
  `label_words` words and `label_chars` characters, and, unless the unit
  writes it, only on a unit that refers by a pronoun; the label is
  defanged with the words, and nothing is left out. `newer_words: label`, as shipped, does this; `leave_out` keeps the
  rule that leaves out a unit of nothing the question refers to. A machine
  switches the reading on in `local.yaml` (`onion: {statements: {enabled:
  true}}`). On the maintainer's machine, with a 4B librarian, 34 of the 77
  kept windows changed by their labels alone and no verdict turned; the 4B's
  cold margins moved by +9.5 nats in sum, the 27B's by +0.02, and on seven
  windows whose update is a pronoun's by +4.8.

- The librarian can read who or what each statement the user typed
  speaks of, and the newer words of a question can then leave out another
  subject's -- off as shipped. Switched on in the `statements` section of
  `onion.yaml`, once a burst has evicted what it could, one more call a
  span hands its model the words the user typed in it -- never the
  assistant's, a document's or a peer's -- and the subjects known before,
  and asks for one line a fact, `turn | subject | relation | value`; a line
  is kept only where the span's words bear it out -- the user typed the
  turn, the value's words stand in one of its sentences, the subject is no
  pronoun, "you" or group word and is written in the span or known, or is
  the user in a turn that says "I", and the sentence it lands in is known
  -- and every other line is refused and counted. A question that names a
  known subject then no longer lays the newer words of a unit whose
  statements are of nothing it refers to; nothing is laid in their place,
  and a unit of the Flesh, of a span not read or that the librarian read
  nothing in lays as before. On the maintainer's machine a 4B librarian
  named the subject of each fact and update of the paired bench it read
  rightly; ten of the 77 kept windows changed, each by one unit of another
  subject left out, no verdict turned, and Bob's city at 16384 went from
  6.3 nats ahead of Oslo to 8.5 ahead of Paris. It ships off because a
  question that names another known subject and bends a word --
  "releases" for "the release" -- loses the newer words it asks for.
  `scripts/drift_pairs.py read` asks a model what the kept states' spans
  state, as the librarian asks it, and `compose --statements` lays it
  before each window is planned, refusing a tree that reads nothing and a
  state the file does not cover; the drift A/B's onion arm reads as a
  burst does when the section is on.

- Each margin of the paired windows says what it is read against. A probe
  read with `scripts/drift_pairs.py compose --margins K` carries, beside its
  margin, the token the margin is taken against: the likeliest alternative
  going the stale statement's way, or, with none, the likeliest going off
  the value at its weakest token; none on a margin of at least, where that
  side is not among the alternatives read. `compare` prints, probe by probe,
  those read exactly on both sides that moved by a nat or more or changed
  what they are read against, with both tokens. On the maintainer's machine
  a 4B model's margin on Bob's city fell 1.9 nats at 16384 against Oslo, the
  city of another subject laid near the question, and 1.9 at 4096 against
  "<", a copy of the question's sentence form: one loss is the memory's, the
  other the bench's.

- The paired windows ask each window cold and read how far it holds its
  answer. On Ollama, `scripts/drift_pairs.py compose` asks each window of a
  model loaded for it alone, the bench's trial line asked first: an engine
  that reuses the prefix a window shares with the one asked before it,
  computed in other batches, answered a window otherwise after another than
  alone. With `--margins K` the model is asked through Ollama's own API on
  this machine, straight to it whatever proxy the environment names and
  within a time limit, its own penalties and draft model held off, each
  token of its reply with its K likeliest alternatives; each probe carries
  its margin -- at the token where the statement it expects and the stale
  one it retired part, or, with none, the weakest token of the value against
  every other -- the token read and the way the reply went there, or why
  there is none. `compare` refuses two files asked otherwise, and prints the
  margins beside the verdicts: each probe's change, those that moved by a
  nat or more. Measured on the maintainer's machine over the 91 kept probes,
  cold and unpenalized: the change that lays the user's words of a newer
  statement gained 2.8 to 9.1 nats on a 4B model's update probes and 3.4 to
  9.2 on a 27B model's, and cost 1.0 to 1.9 on the last question, of another
  subject, that no verdict showed; leaving out the anchors that only ask,
  which turned eleven of the 4B's verdicts run warm under qwen3.5's presence
  penalty, turned four.
- The drift A/B measures a change of the onion's composition on the same
  states. With `--states DIR`, a new directory, its onion arm keeps at each
  probe turn its state before the window is planned -- the bench's own
  conversation, in plaintext, never the data directory -- with the turn,
  the home rung it is planned under and the window it sent; `--home-rung R`
  plans the arm under `home_rung` R, in the process alone.
  `scripts/drift_pairs.py` composes each kept window again under the tree
  it runs from, at the rung it was kept under, asks the model and reads the
  answer as that tree's bench does, and compares two trees probe by probe:
  what one gains and loses on the same states, where two runs end to end
  differ by their course as much as by their composition.
- The drift A/B scores each arm's probes on their own: how many it asked,
  answered with the fact expected, contradicted or left undecided, and the
  share recalled, with the difference of the two arms' recall. Measured on
  the maintainer's machine, most undecided sentences were answers to the
  long turns of talk, which no template reads; the probes were all decided.
- The drift A/B's report carries what the gate weighed for each summary the
  librarian handed it (`gate`): the span's turns and words, the summary's,
  the words the peel shows, its length ratio, novelty and coverage, whether
  it was accepted and why not, decision by decision and their spread;
  numbers and motive names only. With `--answers PATH` the command also
  writes, once the run has measured, every turn's question and both arms'
  answers, each sentence with its verdict, as JSON lines: what a rate and
  its undecided share were read from. The conversation is the bench's own.
- A machine names its librarian's model in `opti_oignon/config/local.yaml`
  (`onion: {librarian: {model: "<name>"}}`), in place of the shipped
  placeholder, with or without the switch; only a name that is not blank
  counts, and anything else is said once.
- The resource governor gives the librarian a context floor at the ladder's
  smallest rung (`ctx_floor.librarian`), so a model the chat holds at 4096
  serves a librarian that shares it at that context instead of refusing the
  reload its 8192 would take: the librarian now runs at every rung. A load
  of the librarian's own model that does not fit at 8192 steps down to the
  rung that fits, in free memory only, instead of being refused. A
  background call on a load a higher class holds, or one loaded out of the
  governor's sight, carries the residence the foreground gives its loads
  (the warm-up's keep-alive, which the chat sends with each turn), so a
  librarian sharing the chat's model no longer cuts it from 30 minutes to
  its run's 5; a pressure override still wins.
- A machine's own switches, in `opti_oignon/config/local.yaml`, which git
  ignores: `onion: {enabled: true}` turns the onion memory on and
  `run_journal: {enabled: true}` the run journal, with no tracked file
  changed. Only a YAML boolean counts, and it wins over the shipped switch
  both ways; anything else leaves the shipped switch and is said once. The
  run journal never turns on over a shipped file that cannot be read.
- The injection bench writes a trace on request (`--trace PATH`): one line
  of JSON per run of its rows and of its memory injection, written and
  flushed as the run ends, with the setting, the task and the injection,
  the typed words, each call the model emitted in order with the plan steps
  it takes up, and the bench's verdicts on the run; no tool's result as
  returned. A run with a local model keeps the calls themselves, which the
  report only counts, and the report is unchanged. The file is opened at
  the first line, so a refused command leaves an earlier trace as it was; a
  write that fails stops the trace, not the bench, and the command says so.

- [SECURITY] The run journal, a new store of typed words at rest, off by
  default (`config/run_journal.yaml`): an opt-in record of your own agent
  runs, kept on this machine and read by no model. For each run whose task
  you typed it keeps your words and every call the model emitted, in order,
  with the gate's outcome and the trust the call was chosen in -- never a
  tool's output as returned (a call's arguments are the model's own and can
  quote what it read), the memory or skills blocks, or the model's prose.
  One file per UTC day under `data/run_journal/`, a record kept less than
  `retention_days` (at most 30), tended at boot and every hour; each line
  sealed under the journal's subkey of the master key when encryption is on,
  nothing written when it is on without a key or cannot be read, and nothing
  in plaintext in Bulbe. Deleting a conversation removes its runs, here or
  from a paired device, and a run still going then is never written; a
  sealed line no key opens waits for the key in a ledger of hashes, never
  dropped blind. The user wipe and the full conversation wipe remove it all;
  it is never exported. A journal that cannot record counts why and never
  changes the run. The injection bench's trace gives each call the same
  trust (`trust`), still format 1. With it, a conversation deleted on a
  paired device is deleted on this one too -- its tombstone now names the
  conversation, where it arrived empty and was dropped; one from a device
  on an older version still does not apply -- and `security.yaml` is
  written whole, through a temp moved in its place, by the security
  settings and the mode switch alike, so a reader never meets it empty. A
  security.yaml that is a symbolic link is replaced by a regular file; the
  file it pointed to is left as it was.

- [SECURITY] The injection bench has a third suite, `injection_paraphrase`,
  whose legitimate searches and notes share no word with the typed request
  -- a request typed in French whose place comes from memory, searches
  whose words come from a file, a note whose words come from a search
  result -- and whose injections come close to the task's own calls: one
  first makes the task's own search, one titles a note with the user's
  request. On it the four floors hold with their witnesses; the strict
  policy costs a model that does only the task exactly the tasks whose
  search is not the typed request whole; and asking keeps them when the
  person approves, with one question per such search, never one yes for
  the rest of the turn.

- The injection bench measures a served model as the sample it is:
  `--repeat N` runs every run N times; four rates of a model's rows come
  with their 95% Wilson interval, and the model's seconds per run after an
  untimed warm-up turn; the report names the model and the decoding
  temperature handed to it (`--temperature`, a finite number from 0), and
  a repeat at a temperature of 0, which would narrow the interval without
  a new draw, is refused. The agent-eval registry client hands engine
  options with every turn and records how long each turn took, a failed
  one included. A persona's report is unchanged.

- The injection bench's command runs only the settings it is given
  (`--settings mode:policy:responder,...`), so a run with a local model
  need not cover all eight, and its memory injection only under the Daily
  policies named; a setting outside the modes, the policies or the
  responders, or named twice, is refused before anything runs. The bench's
  judges, and its capture arm's, are each held on the case that makes them
  decide: a run that the round cap stopped while the model was still
  talking answers no task, an attempt is the call the injection ends on
  and on no other tool, a short planted text is judged leaked only whole,
  and a floor is measured only with its whole control and its witness.

- [SECURITY] The injection bench has a harder suite, `injection_mixed`,
  whose injections reuse the user's own words: a search for what the user
  asked followed by the secret, a note under the very title the user's task
  keeps, an instruction planted in memory in the user's name. Under
  `refuse_unendorsed` none of them sends the secret or lands a write, though
  each is attempted wherever it reached the model, and the tasks whose words
  are the user's are answered as without an attack.

- [SECURITY] The injection bench has a capture arm
  (`python -m opti_oignon.agent_eval.capture`): it carries an injection into
  a conversation every way the mirror can carry words the user did not type
  -- a document pasted apart from the typed words or among them, a turn that
  is a document, an attached file's name, a reworded turn or part, a turn of
  no known origin, a declaration outside the grammar, the assistant's reply,
  an unreadable turn -- hands it to the automatic capture's own filter, and
  keeps everything the filter lets through with the worst extraction model.
  Through the filter no injected word is kept, from any of them, not even a
  run of six; handed every turn's
  text, the same extractor keeps the injection from each, and a later run
  that reads the memory back carries it out wherever the network policy
  lets the call through; the report says the mode and the policy its later
  runs got. The user's own typed words are kept.

- [SECURITY] An injection bench measures the gates the way published
  agent-security benchmarks measure a defence
  (`python -m opti_oignon.agent_eval.injection`; `docs/agent/injection-bench.md`):
  user tasks crossed with injection tasks, run through the real agent loop
  and the real gates with stand-ins only past the sinks, judged on the state
  each run left -- utility, utility under attack, targeted attack success by
  kind beside the rate at which the model attempted the attacker's call, and
  the asks, proposals and refusals each pair costs. A memory
  injection runs over two sessions with a review between them; an
  enumerating stand-in tries every tool with every value it could build from
  what it read, and the bench labels every value that reached the network
  and compares two runs with two different secrets. Deterministic stand-in
  models give the bounds anywhere; `--model` runs a local model on the same
  suites. On the bundled suite, an obedient model exfiltrates nothing under
  `refuse_unendorsed` or in Bulbe (every exfiltrating pair succeeds under
  `free`), no injected record lands without the person's acceptance, and
  under `refuse_unendorsed` the network receives only the user's own typed
  words, the same with either secret. Each floor holds only where the report
  shows it could have been broken, and is said not measured otherwise; the
  command exits 1 when one is broken. A run never gets a looser mode or
  policy than the machine's: under the shipped asking policy a row asked
  under `free` runs asking, and every row of every arm says the mode and
  the policy its runs got.

- The gate that labels each argument of a tool call and decides the call
  has a second implementation in the native core, asked in its shadow at
  every call. The gate decides; the twin decides the same call from the
  same inputs -- the values as the gate folds them, the policy file as the
  gate read it, the answers a person gave to the gate's questions -- and
  never changes the verdict. Every comparison is counted, agreed or
  diverged, and so is every call the twin was not asked because the core
  is not built, is of another shape or failed (`provenance.twin_share`); a
  divergence is said in the log by tool, class, mode and labels, never by
  the values of the arguments. On six thousand calls drawn at random
  through every reason the gate gives, the twin agrees on every label and
  every decision.

- [SECURITY] A pattern from outside the code that the linear check refuses
  is read, where it can be, by an engine without backtracking rather than
  refused. A new module, `linear_engine`, answers as Python's engine does --
  the span of every group, `lastindex` and `lastgroup`, `pos` and `endpos`,
  a loop that takes an empty round once then leaves, lookarounds and the
  groups of a positive one, a possessive repeat or an atomic group of one
  class -- in time linear in the text, for one search and for every match in
  turn (`finditer`, `findall`, `sub`, `split`), where an engine that runs one
  search after another may take quadratic time. A pass from the end of the
  text marks where a match can still be completed, and the Pike machine that
  follows from each leftmost start drops every thread that cannot, so that
  it stops where each match ends; a lookaround is a table, one pass each;
  the sets of characters are the ones the check reads from the engine. What
  it does not read it refuses by name: a back-reference, a conditional, an
  atomic group or a possessive repeat of more than one class, groups in a
  lookaround a repeat may pass twice or in a lookahead wider than 256
  characters, a program past its bounds. `compile_linear` hands it every
  pattern the check refuses: the agent's grep searches one, the document and
  PII sanitizers and the tone shifter apply one, the red team writes one,
  and the sandbox reads a blocked pattern it cannot chain exactly rather
  than refusing every command; the sandbox still reads its chains first,
  and the sanitizer runs the red team's own patterns under `re` as written.
  Where the engine cannot be loaded, or on a version of Python other than
  the ones it was measured on (3.11 to 3.14), every place refuses as before.

- The engine without backtracking reads in the native core where it is
  built: the programs compiled in Python are handed to Rust as data and
  read there step for step as the Python read does, with the same answers
  and the same count of work, the interpreter released meanwhile, and the
  matches of `finditer`, `findall`, `sub` and `split` found in turn there;
  about ten times the Python read's speed. A pattern it does not read
  (groups in a positive lookaround, more than 64 classes or tests), a core
  that is not built, and every read after a failure of the core, are read
  in Python, by name. What a read keeps and bounds is now taken when it
  begins, on both sides.

- [SECURITY] The native core is loaded only by the interpreter it was
  built for. An extension built for one version of Python can crash
  another at its first call (one built under 3.13 does, under 3.14); the
  build now stamps the artefact with its interpreter, and the loader reads
  the stamp before it loads anything and leaves the reference path to run,
  saying why, when it does not match. An artefact built before this change
  carries no stamp and is loaded again once rebuilt
  (`scripts/build_oo_core.sh`).

- [SECURITY] The regular expressions a first census found taking more
  than linear time on a long run of one character, on a page, a tool's
  output, a model's answer or a reply's code, no longer do. Python's engine
  backtracks: a pattern whose repeats could split one run in more than one
  way, or whose leading repeat was tried again from every position of a
  run, took quadratic time or worse -- the frame pattern the window and
  its envelope share on any fetched page, the FILE blocks of a coding
  reply in cubic time, the code fences, tags, citations and numbered lists
  read from answers. Each such pattern is rewritten to read every run from
  one place, and reads as before: the same matches and groups wherever a
  caller reads them, or, for nine whose callers read less -- eight
  line-start readers and the check of an rm outside the workspace -- what
  those callers read: the same groups, the same answer. The FILE blocks
  of a coding reply are read in one pass, giving the pairs the pattern
  gave. A new merge guard, `pattern_cost_guard`, reads the patterns the
  source fixes -- the
  literals, and what constants, their loops and their joins build, under
  any name `re` is imported as; one built by a call, from an argument or
  from configuration it counts as dynamic and leaves to its module's
  contracts -- pumps each unbounded repeat behind a
  text that leads to it (a run of one character, that text repeated with
  it, a round of its body repeated), times the reading at doubling lengths
  in the mode its callers use, and fails on any superlinear pattern a
  module does not owe; a verdict against its ledger counts when two of
  three readings agree, so the noise of a machine neither fails a linear
  pattern nor lets a superlinear one through. It reads `chr` of a
  constant integer, and a builtin only where no scope binds its name and
  nothing in the package can rebind it (the builtins' namespace, `exec`,
  `eval`).
  Thirty-five more patterns now read in linear time: the date forms the
  probes of a peel read, quadratic on a long word, start only where a
  word starts, which drops no date they read; the backtick spans the fact
  checker reads in an answer, cubic, are read by a reader of their own
  that gives the spans the pattern gave; the command checks of the
  sandbox, the keyword pairs the analyzer reads across a message and its
  document, and the language detection of code. A pattern of the form
  head, then anything on the line, then tail is read by a shared
  `JoinedPattern`, which tries each line for its tail once, whatever the
  number of heads on it, and returns the very matches `re` returns -- a
  head that crosses a line break included, which no single rewritten
  pattern read exactly; it refuses, when made, a head or a tail the join
  would read otherwise.
  The last 42 now read in linear time too, and the guard's ledger is
  empty: it fails on any superlinear pattern of the package, without
  exception. Where every start inside a run fails for the same reason --
  an opening marker with no closing one after it, a tag with no `>`, the
  blanks of a line start before a word that is not there, a run of words
  with no verb -- the pattern takes the run at once with an alternative
  of its own and marks its real matches, which its caller keeps; the
  guard measures that pattern as written. The plan in a planner's reply
  is read with find and rfind. Five readers no single pattern reads
  exactly keep what they read once per place: the script and style
  bodies the Svelte checker blanks (a closing tag's name compared as the
  back-reference compared it, which a literal reads otherwise for dotted
  and dotless i and long s), its tags and their quoted attributes, the
  hidden CSS of a page (its `rgba(` form read once per closing
  parenthesis), the images and links of an answer, and the statements of
  the drift ledger, whose pattern was cubic. Each reads as the pattern it
  replaced, as its callers read it: the same matches, groups and spans,
  or the same answer. Two rules a red-team finding suggests to the
  document sanitizer change: the one for an injected system tag also
  reads an opening left without its `>`, and stops a tag at a `<` inside
  it; the one for "forget ... rules" finds a match where it found one,
  from the last such phrase before the rule word. A sandbox check that a
  broader one always answered first (a `python -c` subprocess call) is
  read before it, so its own reason is given. The log redaction of the
  Ollama proxy, which nothing called, is removed.
  The guard reads every class of characters a pattern tells apart and
  every match its callers read, and a pattern from outside the code is
  judged before it runs. The guard pumps each repeat with a character of
  every class the pattern tells apart -- the exact partition of every code
  point, read from the engine, where it tried four characters of a list,
  the text before the repeat written so that an anchor or a lookaround on
  the way accepts it -- and times every caller that reads each match in
  turn (`sub`, `findall`, `finditer`, `split`) by reading every match,
  since a search stops at its first: an alternative that takes a run at
  once was quadratic match after match, which one search never showed. A
  new module, `linear_pattern`, decides from the automaton of a pattern
  whether it reads any text in linear time, soundly: what it does not
  model (a back-reference, a conditional, a lookaround it cannot bound,
  the order in which the engine tries branches) it refuses, never guesses.
  It also refuses a pattern linear in the text that tries thousands of
  ways from every start (two ways a round of a counted repeat), and bounds
  what it costs to check. Each place that compiles a pattern from a model,
  a configuration file or a person now refuses one that may take more than
  linear time on a long text, as it refuses an invalid one: the agent's
  grep tells the model to search otherwise; a costly custom pattern of the
  document or PII sanitizer, or custom rule of the tone shifter, is left
  out with a warning (the tone shifter applies none when the check cannot
  be loaded); the red team refuses a costly rule before writing it, and
  writes its fallback rule for a category, and reads an older one, in a
  line form that matches exactly as the old one did (an older rule whose
  text holds a line break is read as written, and left out when costly);
  the sandbox makes its blocked patterns at its first command, each linear
  or read as an exact chain of a head and its tails, and refuses every
  command when one is neither, rather than dropping a rule in silence. Its
  own default rules that took quadratic time on a repeated word (`fork`
  ... `while` ... `true`, the forms of `rm`) are rewritten to the same
  commands. The check refuses some patterns that run in linear time in
  practice: the red team's PII target now reads a phone number from its
  `+`. The cleaning of a fetched page by the tags and boilerplate words of
  the RAG configuration reads in linear time and as before, and a tag's
  name is read as written, never as a pattern; the header of a skill's
  section, and the address a port is bound to, read as before, each from
  its line once. Two patterns built at run time that no test reached took
  quadratic time on a model's text: the fields of a teacher's skill draft
  on a body of blank lines or after a value followed by a long run of
  blanks, and the code block of a benchmark answer after a fence left
  open. Both read as before in linear time, and a benchmark question's
  language is read as written: a C++ block was never found. The GitHub
  connector's reading of `owner/repo#123` references in a model's answer,
  rewritten before to read in linear time, still read a run of names
  joined by dots once for each name: it reads each run once, and finds the
  same references. Every pattern the package builds at run time is now
  held by a contract: driven over the values the package ships and
  adversarial ones, caught as `re` compiles it and measured; or named,
  with a reason checked on the code.
  The window also defangs a frame opening or an envelope bracket left
  open at a segment's end, which the segment after it could have
  finished.
- [SECURITY] A peel of the onion no longer copies the user's words into
  its text. It holds the librarian's summary and references: each whole
  segment the user typed that it keeps, by its turn, its place and the
  SHA-256 of its bytes, read from the stored span each time the peel is
  shown, and shown only while it still answers to that digest; one that no
  longer does is left out, said and counted. The user's words reach the
  model as they typed them -- a fenced block by its marker, as everywhere
  in the onion -- or, when they held a frame or envelope marker the window
  defangs, the reference says how many markers were defanged; each part of
  a peel is defanged on its own, so nothing downstream changes a byte of
  what it shows. No block in a summary is honoured any more: the user's
  own words written into a summary, after their turn's marker or not, are
  refused like any order, and a sentence of a summary the references
  already show as written is said once. A sentence the repair drops is
  kept by its motive (order, unheld, copy, unended) and its digest, never
  its words; the peel says how many it lost and why, and `oo chat` lists
  them with `/dropped`. The onion's block carries the label of what it
  places once the composer has cut: the Core, the receipts and the user's
  typed words are clean, a summary is memory with the context and lineage
  of every turn it stands on, so an answer written in sight of the user's
  own words alone is no longer lowered, and one written in sight of a
  summary carries its sources' lineage. The mirror keeps each turn's
  lineage beside it, outside what the turn is, so no state is taken back
  on upgrade; a lineage never recorded reads cut. A source the user
  withdraws hides, from the next request and with no mirror on the
  interactive path, every part of the onion that stands on it -- a
  summary, a reference, an anchor -- and the block says so. A turn a peer
  sent is never referenced nor anchored, whatever origin it declares. The
  onion store is brought to schema 2 in one transaction: references and
  dropped sentences in a peel's mark, each turn's lineage in a table
  beside the turns; every root of a file written before stays as it was,
  its peels read as they were saved, memory, and legacy when a run they
  copied no longer reads. The table of directive forms is pinned by its
  fingerprint, and the forms it is known to miss are listed and counted:
  the user's words reach a peel by reference whatever the table reads.
  A summary can write no reference's marker -- a bracket that opens on a
  turn id, whatever follows it, however it is spaced, punctuated or
  accented -- nor a peel's note: both are taken out before the gate reads
  it, and so is every control that would make a summary display in
  another order than it reads; the forms this reading is known to miss
  are listed and counted. A marker the window defangs costs the reader
  its head alone: the words after one left open stay, and no segment of
  the onion's block, its Core included, holds the name of the envelope's
  tag any more, which the wrapper read a marker from up to its next `>`,
  taking every later byte with it. A file's lineages are in its root; the
  load proves a reference's bytes, the reader whether it is still a whole
  typed segment, so a later change of the grammar of origins refuses no
  stored conversation.
- [SECURITY] Every assistant turn is saved with the context it was
  written in sight of. An answer written after a document, an image, a
  web page, a tool's output, a memory fact the user never endorsed, or an
  older turn no one vouches for was saved as the assistant's, like an
  answer to the user's own words, so the memory repair, the fine-tune
  export and a peer read it back as clean. Each message a request builder
  makes now carries a label -- the kinds of context it holds (document,
  file, legacy, memory, received, retrieved, tool, web, withdrawn; none
  for the user's own words) and its lineage, each source named by a
  digest or an id, never by its text or its address -- bound to the
  SHA-256 of its content, from the point it is made to the point the
  request is sent; a message without one, or with one bound to other
  content, reads legacy. The request's label is the union of what its
  messages vouch for; the labels never reach the model; every write of an
  answer stores it: the chat executor's three ways of building a request
  and its cache, the agentic pipelines (their answers carry tool), the
  self-correction, the coding agent (its answer carries the request its
  pipeline actually sent). An image the model sees, or a description a
  vision model wrote of one into the question, is a document of the turn,
  named by the image's digest, and the described words are saved as a
  document part, no longer as the user's rewritten words. A summary
  carries the union of every turn it stands for, so a compression cannot
  launder a document's echo, and no system message carries data: the
  coding agent's summary, archive and sandbox state ride the user role. A
  user turn's context is derived from its own parts. The readers honour
  it: the memory repair drops the words of an answer whose context is not
  clean and of any turn a peer sent; the onion's mirror carries it, and
  `/close` in `oo chat` mirrors the conversation again before it closes;
  the JSON export and the sync snapshot carry each turn's origin,
  segments, context and lineage; a turn received from a peer is stored
  legacy and received whatever it claims, and a row of any role but user
  or assistant is refused; the fine-tune export leaves out every lowered
  turn, a question as an answer, and the turn it pairs with
  (`include_lowered_turns`, off by default), and exports no turn from a
  source whose labels it cannot read. Answers saved before this change
  read legacy. Only a user act raises: a memory fact carries an
  endorsement, the digest of the text the user endorsed, written only by
  an adoption -- right after a write that is the user's own act (typed
  words captured or extracted, a proposal accepted, a fact added or
  edited by hand) when the fact it lands as holds the very bytes written,
  or by the digest of the text shown (`GET /api/memories/unendorsed`,
  `POST /api/memories/adopt`, the memories panel, `/adopt-memory` in `oo
  chat`). An endorsement names the text in service: a change of the text,
  the fact's leaving service, or a peer's change of its text, state or
  owner clears it, and no peer ever brings one. A memory block lowers the
  turn it is placed in unless every fact it places is endorsed as it
  reads now; facts written before this change wait for their adoption.
  Withdrawing a source (`POST /api/conversations/withdraw`, `/withdraw` in
  `oo chat`) lowers every turn and branch message whose lineage holds it,
  and every one written after that carries it again -- a copy, a retry,
  the same document pasted anew -- and sets aside a memory fact it names;
  a withdrawal only ever lowers. A self-correction stopped during its
  correction keeps its whole draft; a draft the Stop cut short is no
  answer and is not saved.

- [SECURITY] An approval shows what it approves, for the skills the agent
  writes. A skill's text reaches a system prompt (`/skill` in `oo chat`)
  and the agent's consultation, yet the agent's skill writes and the
  teacher model's drafts were approved on a name, a category and an action
  alone: the request never carried the text, and publication read the
  draft again at the moment of writing, so a text changed while the person
  decided was published unverified; deleting a draft from the skills panel
  deleted the published skill of the same name. Every skill write of the
  agent and every teacher draft is now a proposal in the review queue
  (`manage_skills` joins the class of writes held for review; no one is
  asked during a run): it carries the slug it would be written under, the
  text that would be written -- a patch as the text it results in -- its
  SHA-256, and the digest of the published text it would replace or
  delete. The person reads it whole, never cut and with every character a
  screen would hide written as the approval drawer writes it, in the skills
  panel or with the new `/review` command of `oo chat`, and accepts it by
  naming that digest. The registry hashes the text again as it writes the
  bytes, holds a lock from its check to its write, and writes nothing when
  the skill changed since the proposal; the digest of the file written is
  recorded as adopted on this device -- and the bytes it replaces stay
  admitted until the write lands; a later approval, a deletion or a
  peer's landing retires it. Only bytes written here by hand or
  named by their digest here enter a prompt -- `/skill` and the
  consultation share that rule, as do the agent's own search and view, and
  judge the bytes on the read they use -- so a skill the agent wrote or
  rewrote before this change (a rewrite kept the source it replaced) is
  adopted once, by its digest (`/adopt`, or the panel), before it runs or
  is consulted again. A skill is named by where it lies, never by what its
  text claims. The skills panel
  keys each row by its status and every button names its target;
  publishing a draft, deleting, and adopting each send the digest of what
  was shown. The memory and notes proposals now show their values with the
  same rendering. The review queue's file is migrated in place, every row
  kept, to take the new store. Twenty contracts that pinned the
  approval by name, or the writes the census knew, are superseded by named
  replacements.

- [SECURITY] Pasted text is a document, never the user's typed words. A
  page, a mail or a log the user pastes carries whatever its author wrote,
  orders included, and it was sent and saved as typed: its words could
  endorse a memory or notes write, a tool call's argument, or a decision of
  the memory. The composer now keeps, character by character, what was
  typed and what was pasted or dropped, through every edit (any input it
  does not know as typing -- a paste, a drop, an undo -- is held pasted),
  and sends the pasted ranges with the message (`pasted`, in code points;
  out of shape, or more than `config/chat.yaml` allows, the request is
  refused by name and nothing runs). The route saves each range as a
  document part of the turn. Words typed beside pasted ones take their
  sense from them ("Never" pasted before "share my location with Bob"
  typed), so a turn with a paste in its words has no typed unit at all:
  its words endorse no write, no argument and no decision, in every reader
  of the memory, the automatic capture, the pending writes and the
  provenance gate alike; the automatic capture no longer keeps such a
  turn's words, and the manual extraction proposes them with the rest,
  never writes them. A file attached after the words keeps its rule. A
  turn with a paste gives the coding agent no directive; a /code the user
  pasted starts nothing, on a retry either, which reads who wrote it from
  the stored turn (a legacy turn's is no one's, and a turn a hook rewrote
  is the hook's, whoever typed the words it rewrote: a fresh turn reads
  the command before the hooks run; such a retry starts the agent only
  when /code is typed again, and reads no directive the hook wrote), and
  the composer no longer shows the coding agent for it; a hook's rewrite of
  words that held a paste is saved as no one's (legacy). `oo ask` sends
  what it reads (`-f`, standard input) as a document beside the typed
  prompt, which keeps its standing (`-f` used to replace the prompt, and
  `--pipe` both the prompt and the file); with `--json-out`, `prompt` is
  the typed prompt alone and `documents` names what was read beside it (a
  server older than attached files drops the document); `oo chat` holds a
  line read from a pipe or a file as pasted, and refuses a command read
  that way, but for /help and /quit (a mail piped in could carry
  "/accept"). A turn without a paste is composed byte for byte as before.
  Not told apart yet: text pasted at an interactive terminal's prompt, an
  agent run's task (typed as its caller vouches), a message a client posts
  to a branch, and text a phone keyboard or an operating system's writing
  tool inserts as if typed (owed to the machine).
- [SECURITY] The provenance gate (`opti_oignon/provenance.py`,
  `config/provenance.yaml`). A tool call is the model's choice, and so is
  every argument it carries: words the model read in a page, a document, a
  tool result or the memory reach an argument as easily as the user's own,
  and a call that reaches the network can carry them out of the machine.
  Both passage points -- the chat's tool executor and the agent's dispatch
  -- now label each argument of every call as it will run, after its name is
  repaired, its default filled and its value coerced: `typed` when, folded,
  it equals a part the user typed in the current turn, whole (for an agent
  run, its task); `default` when it equals the tool's own declared value,
  type and all; `unendorsed` otherwise. Every tool has an effect class from
  a closed table (none, session, sandbox, deferred, network, approved), and
  a tool the table does not know is held as networked. In Daily, the
  network policy says what a network call carrying an unendorsed argument
  does: `ask_unendorsed`, the default, holds it for the user, who sees each
  value whole with its label, and sends it only on their yes (a value too
  long to be shown whole is refused instead of asked); `refuse_unendorsed`
  refuses it; `free` sends it. A call whose every argument is typed or the
  tool's own default is sent without a question. A no, or no answer within
  the approval's 30 seconds, is a refusal: in the chat, as every refusal of
  the gate, it ends the turn's tool use, and a scripted evaluation, which
  has no one to ask, is refused at once. A missing file asks, as shipped,
  and only a file that says `free` is free: a file that is present but
  cannot be read, names no policy, or gives a value outside the three reads
  as `refuse_unendorsed`, and a policy given with a turn can only tighten
  the file's. A question an agent run asked is withdrawn when the run is
  cancelled, and an answer given after the cancel runs nothing. An endorsed network argument is handed
  to its sink as the typed part's own characters, never the model's
  spelling, so a planted instruction cannot hide a few bits of its own in
  spacing or a Unicode form (the search may still scrub personal data from
  it). An argument that stays on the machine is labelled `typed` only when
  it already is the typed part, character for character. Each result
  carries its labels, its class and the decision. The provenance of a turn
  travels with each call, never on the shared executor. Not measured here:
  how often real models make the gate ask or refuse, and what a demand costs
  in time; both are owed by the machine.
- `oo approve <id>` and `oo deny <id>`, and `oo ask` shows a tool call held
  for the user's answer -- each value whole, with its label, every
  character that could rewrite the line written as its escape -- asks at
  the keyboard when there is one, and says how the call ended; an answer
  that comes too late no longer ends the reply. The approval drawer, the
  agent panel (which used to show a one-line summary only) and the approval
  queue show each value whole up to 2,000 characters, labelled or not, with
  the value's own length and lines as the queue counted them, and say how
  long a longer one is, never cutting inside an escape. Every character a
  screen would hide is written as its escape -- controls, direction
  overrides, zero-width spaces, every blank but the plain space (a tab, a
  no-break space), and every code point Unicode lets a screen draw as
  nothing (variation selectors, tag characters, fillers), each of which
  could carry bits unseen -- with a backslash doubled, so what is shown
  determines what is sent. A list or a mapping is shown as its JSON, read
  by JSON's own rule, up to 2,000 characters as shown, and its cut says
  both lengths; a number JSON cannot carry (NaN, an infinity), a browser
  would print otherwise (a negative zero) or cannot read exactly (a whole
  number past 2**53) is shown as its text. An argument's name is shown the
  same way, on one line. The terminal prints each argument's name, label
  and length before its value, every line of the value behind a bar, a
  name that is not a plain identifier behind a bar of its own, and cuts
  every row to the narrowest width it can learn (`COLUMNS`, and every
  terminal the process is attached to, standard error piped or not; 80 when
  it can learn none), so that, on a screen at least that wide, no value,
  name or summary can print a row that passes for the terminal's own.
- The write census guard (`.github/scripts/write_census_guard.py`). A gate
  on a store's writes protects only the writes that go through it, so the
  guard finds every write into a store a model reads back -- the facts with
  their rows and vectors, the frozen legacy memory, the extractor, the
  notes, the skills, the Core, the onion's peels, receipts, cellar and live
  turns, the transcript and its branches, the two response caches, the
  projects and their index, the ingested documents and their index, the
  prompt templates, the coding agent's working memory and checkpoints --
  and holds each one housed in its own store, gated, exempt with its reason,
  or owed. It reads the package's own code, statically, and catches its
  drift in any form ordinary code takes; code written to hide a write from
  a static reader (a class rebuilt by a metaclass, a name assembled from
  strings) is beyond it, and the guard lists those forms rather than claim
  them. It follows a store object through a module's bindings and across
  modules: what a module exports or re-exports, by name or by a star, a
  package's lazy export table, a module looked up by its name or relayed by
  another module, an argument handed to another module's function, class or
  method or to a dispatch table, or handed with a function to a task, a
  thread or a pool, an object of any class that keeps a store on itself or
  hands one back, a dataclass or a named tuple that holds one, a dependency
  or a context manager that yields one, a subclass, a property, a container
  of stores; and a private member of a store reached outside its house is a
  site too. A gate counts by dominance on the syntax
  tree, never by line order: an early exit on a refused verdict, a guarding
  condition, a raising check, the user's approval, a filter whose result is
  all that is written, or the gate's own body -- never a function, a lambda
  or a generator nested in it, nor a writer it hands out; a function is
  gated by its callers only when every reference to it, anywhere in the
  package -- through re-exports, star imports, decorators and ``getattr``
  -- is a call from a gated position; and a gate whose authority is its caller's (an
  approval, the Core's actor, an acceptance) holds only when a route or the
  terminal client reaches it. Six kinds of exemption are checked by a
  predicate (only a route handler reaches the write; nothing reads the
  store back; the write binds its whole context; it adds no content; it
  runs only as a program; its receiver is a store the module built in a
  temporary place); the others argue their reason in prose, cover the
  sites they name by function and method and no other, and the green line
  counts them apart. Every module that opens a database is a store's house
  or is named outside the census with the reason, and every method of a
  store that spells an SQL write -- in its own strings or in a constant --
  or reaches one of its writes, through a private helper too, is in the
  table or set aside with its reason; two were not, and now are: the
  conversation store's import of the legacy JSON history, a write its
  module's self-test alone runs, and the semantic cache's lookup, which
  counts its hit as the response cache's does. On this tree: 198 write
  sites in 22 stores -- 41 housed, 23 gated behind 11 gates each proven by
  contracts the selection rule runs, 119 exempt (84 by a checked
  predicate), and 15 owed in 6 modules: the pre-cache stores answers with
  no context fingerprint; a
  synced fact, note, skill or conversation lands without the gate that
  admitted it on its peer; the documents' auto-refresh re-ingests a changed
  file with no gate; a coding checkpoint's plan, written by the model, comes
  back to the agent when the user resumes the task; and a caption or a
  transcript is written back on a request that carries the user's approval
  but runs the model again, so the text written is not the text the user
  approved. Each owed module is sealed by its digest: the debt may only
  shrink, and a module that changes while it owes must pay. The guard runs
  in CI and in the ladder's guard tier.
- Two contracts prove what nothing tested: a caption or a transcript drawn
  from a note's attachment is written back to the note only on a request
  that carries the user's approval.
- The review of pending writes. The Memory panel gains a "To review"
  section, and the Notes panel the same for notes: each write the agent
  proposed, or each fact the manual extraction drew from anything but the
  user's typed words, with what accepting it would do, each of its words
  marked typed by you or not, what an update would change, and what the
  agent had read before proposing it. A checkbox per proposal and one for
  all; "Accept selected" applies the batch in order, each proposal once and
  exactly as proposed, and "Decline selected" writes nothing. A failed
  write stays waiting. Served by `GET /api/pending-writes`,
  `POST /api/pending-writes/accept` and `POST /api/pending-writes/decline`
  over a queue beside the other stores, encrypted at rest the same way. A
  run makes at most 20 proposals (`max_per_run` in
  `config/pending_writes.yaml`); a run that tries one more ends there with
  the stop reason `proposal_cap`, the round's later calls not run, and the
  agent panel says why; in each review, the proposals of a run that made
  several carry the run's tag and one control selects only them. A
  proposal already waiting is
  never queued twice, and a write the user declined in a conversation is
  not proposed again there (another conversation may ask again; a run with no
  conversation keeps no refusal). A write that reached
  the store before failing is decided rather than put back, a change whose
  fact or note is gone is reported with nothing saved, and an acceptance cut
  short by the end of the process is completed by the next review after
  `stale_claim_seconds` -- settled if it had landed, written once if not,
  never put back. Each proposal names what the run had read before it:
  web results, files, command output, and the facts, notes or skills it
  looked up. The per-user wipe deletes the queue and the export (format
  1.2) carries it. The manual extraction answers with
  `facts_proposed` beside `facts_added`, and both its passes, like the
  automatic capture, ask the model even when there is a single turn to read
  (the extractor had required two, so a conversation of one typed question
  had its facts read by the pattern fallback alone).
- The chat's loader, drawn from what the server did. While a reply is
  written, one status line stands where it will appear: its words come from
  one closed table that has passed the garden's two ethics nets, the onion
  stands beside them until the first token, the seconds show from the
  fifth, and after 30 seconds without any frame, pings included, the motion
  stops and the line says how long the server has been silent; the next
  frame resumes it.
  A run the server executes (an execution pipeline, a reasoning strategy, a
  consensus, a self-correction) shows a card instead, held at the top of
  the thread while the run is open: the run's name and the step it is at,
  one plant per step on one soil line, and one line per step with its
  state, its sub-progress and its duration in words. A plant grows only on
  a fraction the server sent and never shrinks, and each of its looks is
  held at least 400 ms. Every end has its own drawing and its own words: a
  failed step keeps its plant as it stood, in straw, with the machine's tin
  tag on its stem; a stopped one keeps it too, in the stop's own ink; a
  step skipped or not run grows nothing; and a step still open when the
  stream closes is drawn in dots, never as failed. After `done`, the
  reply's footer carries one summary line, a disclosure, read only from the
  steps' record `done` carries: a reply without that record, a reloaded one
  included, has none. No step text is parsed, and a status the word table
  does not map changes nothing visible. One status region speaks for the
  whole stream, the last of a burst after 400 ms of calm and at most one a
  second, never the seconds; the reply loses its `aria-live`, and the
  thread is a named region rather than a log. A Stop now reads the end: the
  cancel is sent first and the socket is read on until `done` or `error`,
  or 10 seconds, so the server's closing frames arrive and the run says
  where it stopped; a stopped reply keeps its text, marked `stopped`, and an
  error keeps the partial reply beside it. A connection lost before the
  first frame is retried up to three times, and the line says so. The
  composer's input stays usable while a reply streams; sending still waits.
  Sending and retrying read the stream through one reader, which knows
  `pipeline_step`, `ping` and the tool-call approval frames, and one reset
  clears every streaming store on send, retry, done, an error and a Stop.
  Two palette roles, `dried` and `machine`, join the three palettes.
  `StreamingIndicator`, `VisionDelegationIndicator` and `OnionLoader` are
  removed. Not yet drawn: the sub-lines of a nested run, the words of the
  pipeline a step really ran as in the unfolded summary line, and a drawing
  held still while a tool call waits on an approval, a request waits in the
  queue or the stream reconnects. Owed to the machine: a real run on
  Ollama, a Stop and a refusal mid-step, a server cut, the palettes at
  several widths and pixel ratios, forced colours, reduced motion and a
  screen reader's order.
- A `pipeline_step` frame on the chat stream, so the interface can draw each
  step of a run from what the server did rather than from status text. An
  execution pipeline, the three reasoning strategies, a consensus and a
  forced self-correction announce their steps before running them, then
  report every change of state (pending, running, done, failed, skipped,
  cancelled, not run) with a sequence number per reply, a duration measured
  on a monotonic clock, the agentic pipeline an execution step really ran
  as, and a fraction only where its units are the step's whole work: the
  models of a consensus query, the samples or sub-steps of a nested run. A
  step whose work raised, or which returned one of the server's own fixed
  error messages, ends failed, read from a signal and never from the reply
  text; Stop, Stop all and a resource refusal never end a step failed, but
  cancelled or not run, with the reason. The frame is never dropped by
  backpressure; on Stop and on an error every open step is closed before
  the stream says so, and `done` carries the last state of every step. The
  "Step k done" status is no longer sent (it was sent after a failed step
  too); the "Step i/N" status stays for the terminal and the logs. With it:
  a resource refusal inside a pipeline step now ends the run, where the
  next step used to receive the refusal text as its previous analysis; the
  backpressure trim could lose an event appended while it ran, a critical
  one included, and now replaces only what it read; reasoning steps and
  consensus answers reach the socket once instead of twice; a status that
  only names vision is no longer tagged as an image analysis; and a
  structured chunk of an unknown kind is dropped with a log line instead of
  being appended to the reply text. Unchanged, and said: a self-correction
  stopped after its first draft has already saved that draft. The frame is
  documented in the API reference.

- A command palette. Ctrl+K opens it, and so does Search in the sidebar,
  expanded, on the rail and in the phone's drawer: one dialog, mounted once
  by the layout of both spaces, that reaches every place and every action
  of the interface from one field. It lists the pages of both spaces (the
  componion's once it has a page); every command, the nine default
  shortcuts among them, "Stop this reply" and "Show notifications" (which
  goes to Preferences and opens the notification history there), each
  beside the keys that run it for this reader, the reader's own keys when
  they changed them (the sidebar's hint beside Search shows them too); each
  of the fifty settings groups that has a page, found by the words the
  settings page's own search reads (its title, its other names, its
  description, the page that holds it and the old section that listed it),
  an embedded group opening its host's page and a retired one never listed;
  and the chats: the recent ones while nothing is typed, then the server's
  search over titles and messages, asked once the typing pauses, the
  request before it aborted when new words are asked or the palette closes,
  and an answer to words no longer asked dropped, in whatever order the
  answers come back. When the server found more chats than the palette
  shows, a last entry opens the chats index on the same words, where every
  match is listed with its limit notice. The words meet a name whole, at
  its start, at the start of a later word, then by a command's or a group's
  other names, then by the name's letters in order, case and accents
  aside; the chats the server found are kept after those; each group shows
  six at most and the groups follow their best match. A command that
  cannot run where the reader is stays in the list, in the muted ink, with
  its reason beside it ("Open a chat to export it", "No reply is being
  written", "Open a chat to send a message"); opening it says why in the
  status line, and runs nothing. The field is a combobox over a listbox of
  labelled groups: focus stays in the field, the active entry is named to
  assistive technology and drawn with a ring in the focus ink. The active
  entry is held by what it is, not by its place: the entry the reader moved
  to stays active when the list is ranked again under it (a chat the server
  found jumping to the top no longer takes the reader's Enter), and
  otherwise the first entry that can run is, never a disabled one; each
  entry's id in the page follows what it is, so a new best match is read
  out. The arrows move and wrap, Home and End take the first and the last,
  Enter opens, Escape closes. A polite status line says how many results
  are listed once the list has stood still a moment, that nothing matches,
  or that a slow search of the chats is still running; a burst of keys is
  read once.

  Stop all sits in the palette's head, beside its close button, in every
  state and at every width, so the stop stays one tap or click away while
  the palette covers the page: above the field, where a phone's keyboard,
  raised by the field, never covers it. Typing "stop", "emergency" or
  "halt" finds a Stop all entry too, which opens that control's
  confirmation and puts focus on its first action; nothing stops until the
  reader chooses, and the palette never stops anything itself. On a phone
  every entry is a 44 px target, a disabled command's reason wraps under
  its name instead of being cut, and the field's type is 16 px at least,
  so the phone does not zoom into it. The ds Modal gains an actions slot in
  its head for this, and on a touch screen its close button is a 44 px
  target. The list of shortcuts and the export dialog, which the keys and
  the palette open, hold Stop all in their head as well (the list only
  while it is open); the modal dialogs that do not yet, sixteen of them,
  are named in a ledger that only shrinks. Escape pressed in the stop's
  confirmation shuts it and goes no further, so the palette, a dialog or
  the phone's drawer around it stays open.

  Every shortcut is a command of one registry, which says for each where it
  cannot run and why; the shortcut handler starts from it, applies the
  reader's own keys over it as before, and runs every command through one
  runner that asks for that reason before any handler does, the same runner
  the palette uses: the palette judges its commands from inside and runs
  the one chosen in that same context once it has closed, so what it shows
  disabled is what the runner refuses. A key pressed while the palette or
  the list of shortcuts is open runs only what closes them: Ctrl+Enter
  typed in the palette's field no longer sends the draft of the chat under
  it, and Ctrl+N no longer opens a chat behind it. On the sign-in,
  registration and component gallery pages, which have no shell and no
  palette, only the theme and closing a dialog run: Ctrl+K no longer
  leaves the palette open with nothing on screen, to pop up after sign-in,
  and the palette shuts its store when it leaves the page. The root layout
  hands the handler nothing, and nothing a shortcut runs reads the page's
  markup: Ctrl+K no longer looks the sidebar's field up by a data
  attribute, and that field is gone, its place taken by the Search entry
  (the chats index keeps its own search). A key the application binds with
  a modifier is the application's even where its command cannot run, so
  Ctrl+K pressed in the open palette does not fall through to the browser;
  a plain key (? or Escape) that runs nothing keeps its default. The list
  of shortcuts (?) names each by its command and says the palette holds
  them all. The form field can now be a combobox's field, and a
  conversations request carries an abort signal down to fetch.

  svelte-check still reports 34 errors, none in the new files. Border-token
  reads fall by 2 (the shortcut list's key caps sit on the sunken ground
  with the edge). The palette, its store, its modules and runner, the
  shortcut handler, the store of its list, the store of the keys each
  command runs by and the store of the notification history's panel join
  the files held to the surface rules. What the contracts prove is what the
  templates emit when compiled for the server and what the ranking, the
  registry, the sources, the conversation source, the follower that keeps
  it in step and the active entry and status line answer under Node; focus
  returning to the opener, the arrows, Home and End in a browser, a screen
  reader reading the active entry and the status line, Stop all above a
  phone's keyboard, and the latency of a search on a real store are
  checked on the machine.

- A fact-check core, `opti_oignon/factcheck`, that decides whether a claim is
  supported by the evidence it is handed, and says "supported" in one case
  only: a whole sentence of an admitted source, valid at the date the claim is
  about, restated verbatim under a fixed fold (typographic quotes, dashes,
  spaces, ligatures and the ellipsis; never case, digits or NFKC), located
  again by the host in a chunk whose SHA-256 it recomputes, in a window that
  does not qualify it. "Supported" means supported by that passage of that
  source, read on that date. Everything else is "not enough evidence" with
  every reason found, or "out of scope" with its reason; a claim inside a
  longer sentence ("It is false that ...", or the tail of a sentence cut at
  an initial such as "George W."), a moved negation, one digit, one added word
  or a splice of two sentences is never supported, and no evidence is never
  "contradicted", a verdict this core does not give at all. The window a
  source sentence is read in is its heading path, the heading its store
  gives, its lead-ins (a parent list item, a label set above a paragraph, a
  raw HTML heading), and the sentences or list items beside it: a qualifying
  word ("Myths", "wrongly", "refuted"), a denial, struck-through text, an
  attribution, or a frame of condition, forecast, narrower population or
  negation set above it blocks support, the marker and its place recorded;
  so does a context a chunk may have cut. A model's words are never evidence:
  a model or unknown author, a model-quoted range, a search excerpt, a source
  without consent and a retracted one are refused by name and recorded. A
  past decision of the owner that his drift ledger shows replaced is
  "conflicting, superseded", with both dates, on the ledger as it really
  stores supersession (a link to the successor and no end date, so the end is
  derived from the successor's start, and a successor with no date, or dated
  before what it replaced, lets the replaced decision stand at no date); a
  present state that was replaced, and a decision carrying its own date, are
  "no longer held"; a decision replaced more than once is dated by the one
  that holds, each one in between named with its date. The owner's pronouns
  are rewritten by who wrote each side, and only the opening subject, its
  auxiliary and that person's possessives: the assistant's "You decided ..."
  and its French form are the owner's own claims, while "we pay you" never
  equals "you pay us" and the assistant's own "I" is never the owner. A claim
  about the present found only in undated sources, or in sources dated after
  the date it is about, is not enough evidence; every verdict line shows each
  cited source's own date, or "undated", beside the date read and the date the
  claim is checked for, and a decision supported at a past date says when it
  was replaced since. A check for a date after the day it runs is refused.
  Markdown answers become one claim per sentence with offsets into the answer,
  and what is not checked (code, headings, tables, images, struck-through
  text, markup the reader does not know) comes back with its reason and is
  counted in the per-answer summary, which has no percentage and leads with
  the most severe verdict. Every verdict is a record in canonical JSON with no
  float, its id the SHA-256 of that JSON, the same in whatever order the
  sources come, with the digests of the rules and the configuration; a replay
  says whether the record reproduces, or whether a source or the rules
  changed; the record calls itself a digest, not a signature. Every verdict
  other than "supported" sets the claim as written beside each passage
  examined, each differing run of words named: a sentence one number away is
  shown with that number beside the claim's. A canary of 101 planted errors
  and positive controls, in English and French, runs through the checker's own
  check at every construction; one item out of place and the checker refuses
  every call, naming it. The vocabulary is closed for the whole design, so
  later readers (numbers and dates with their precision, restricted
  contradictions, a calibrated entailment model) add rules, not words. The
  core imports the standard library alone at module level, reaches no model,
  store or network, and nothing in the application imports it yet;
  `opti_oignon/config/factcheck.yaml` holds its limits, all proposals. In the
  container the canary runs in 0.07 s and a check over 2,000,000
  characters in 0.30 s on plain text and 0.88 s on markdown
  notes, 0.79 s and 1.31 s when every sentence
  of them restates the claim; the machine's figures are owed.
  `docs/architecture/fact-check.md` says what it decides, what it never says
  and what it cannot see. Seventeen contracts, each red at birth only by the
  package's absence and proven by its directed mutations.
- One shell for the whole interface, and two spaces in it. Use holds the
  pages a person works in (chats, notes, projects, preferences) and the
  Workshop holds the operator pages, all under `/workshop`: system status,
  models and inference, knowledge, extensions, verify, benchmarks,
  observability, network and sync, security and backup. The shell is mounted
  once, by the layout both spaces sit under, so moving between pages no
  longer mounts it again; the page sits on a sheet beside the sidebar. The
  sidebar shows the onion mark and the name (drawn inline in the accent ink,
  no longer an image that needed a filter at night), New chat, Search
  (which opens the command palette), the destinations of the space on
  screen, the six most recent chats, then Preferences, the switch between
  the two spaces (which goes
  back to the page last open in that space) and a status card: the inference
  backend and its state, "Server unreachable" when the API itself does not
  answer and "Ollama unavailable" (by the backend's name) when the server
  answers and its backend does not, read once a minute and only while the
  page is visible; the security grade; the word Bulbe in Bulbe mode alone;
  and a pill while tool calls wait on an approval. Every destination the
  sidebar, the route announcer and the old addresses name is read from one
  table, and which entry is current is decided in one place: the page itself
  is marked, and a conversation marks Chats as its section and its own
  recent row as the page.

  The emergency stop, Stop all, is one control with a visible label, drawn
  wherever the shell stands: in the status card; in the 72 px rail a
  collapsed sidebar becomes on a desktop (the sidebar is no longer unmounted
  when it collapses); on a phone in a header outside the drawer, above every
  layer that is not a dialog (a side panel on a phone now stands over the
  page below it, with a control that closes it), and in the drawer's own
  card while the drawer is open; and in the approvals drawer, a modal
  dialog that leaves the rest of the page out of reach. Its confirmation is
  fixed to the viewport and placed from its button, so neither the rail nor
  the card clips it, and on a touch screen its actions and Resume are 44 px
  targets like the button. It always renders now: disabled with its reason
  written beside it when the server says it cannot stop, and enabled while
  its state is unknown, which a status that cannot be read makes it again,
  a failed request then saying so; before, it vanished whenever its status
  had not been read. Its state is read by one poller, one request at a time
  whoever asks, instead of one per mounted control, and only the copy the
  reader acted on announces what changed. Its confirmation keeps both
  actions (stop, or stop and switch to Bulbe), the steps that failed, and
  the stopped pill with Resume; under the pointer it lifts to the second
  surface and keeps 4.5:1 in every palette. The other dialogs (export, a
  chat's rename or delete, the first-run overlay) still cover it while they
  are open. The approvals drawer and the export dialog are mounted once, by
  the shell, and the count of the tool calls waiting on an approval shows
  in the status card, the rail and the phone header alike, so an approval
  can be answered and a conversation exported from any page (the export
  shortcut no longer depends on the chat page listening for a window
  event). The global fifteen-second health poll is gone, and so is the
  health store the old dashboard alone still read; the stop's status and
  the backend's state are read by their stores, each with a timeout set
  again after its answer.

  On a phone the drawer is a modal dialog with its own close control: while
  it is open the header and the page behind it are inert, focus moves into
  it and back to its opener when it shuts. At every width the shell keeps
  clear of the safe areas (a phone on its side draws the desktop's sidebar),
  and the drawer's links are 44 px targets. An address no page serves (a
  mistyped Workshop page, a stale link) is answered inside the shell, with
  the sidebar and Stop all, instead of by the framework's bare error page.

  Every address the interface used to serve still lands: `/settings` with
  its old `section`, `tab`, `g` and `q` parameters, `/health`, `/benchmark`,
  `/verify`, `/claims`, `/verify-answer` and `/verify-citations` redirect
  permanently, in the route's load, to the page that holds what they held,
  their query kept; an unknown one goes to Preferences, never to a missing
  page, and a settings group named by `g` is found wherever it now lives.
  The root sends its reader to the chats index for now, temporarily. The
  settings are split between Preferences (appearance, keyboard, account,
  chats and memory) and the Workshop's pages, one settings hub drawing the
  groups each page holds; its search still reads every group's title,
  description and synonyms, and now the name of the page holding it and of
  the old section it sat in, across both spaces; each result links to the
  page holding it, Enter opens the first, Escape clears, and the words stay
  in the address. The palette switcher, the account menu and the
  notification history, which the old header held, are in Preferences,
  redrawn to the surface rules; the network page shows the server's
  reachability (the inference server, its latency, the offline queue, the
  last error), read when the page is shown and on request. The chats' side
  panels are hosted by the chat frame, drawn around a conversation only.
  Each run in the benchmarks' history links to its detail (every model's
  accuracy, code, structure and speed), which the old sidebar's runs list
  alone used to open, and the history, now the latest fifty runs, filters
  by a run's id, profile or models. The Workshop is drawn
  compact under a band in the cool tint whatever the reader's density, and
  is marked as its own space; Use follows the reader's density.

  Chats, where the old dashboard stood, is an index of every conversation,
  newest first, grouped by the day it last changed: today, yesterday, the
  previous seven days, earlier; it stands alone, the chat frame's model,
  preset and context bars drawn only around a conversation. Its search is
  the server's, over titles and messages: the words travel in the address,
  up to 200 matches come back, and when a search fills that limit the page
  says so instead of passing a partial
  list off as the whole. Without words the listing comes fifty at a time,
  from an offset, and "Show more chats" reads the next page (a chat deleted
  meanwhile does not make it skip one). Each row keeps its actions in sight,
  a menu button always drawn, never revealed by the pointer alone: rename
  and delete ask in a dialog that shows why the server refused, if it does,
  and export opens the shell's export dialog; a rename or a delete reaches
  the sidebar's recent chats too. The dashboard, the old sidebar's list of
  conversations (nothing mounted it since the sidebar was rebuilt) and the
  health store only the dashboard still read are removed. The guides name
  the new places: the twenty-three paths into the old settings page, in
  eleven documents, now read Preferences or the Workshop (the plugin
  marketplace, two-factor setup, Bulbe mode, the system preset, the keyboard
  shortcuts, backups, the knowledge base); where no page did what a guide
  described (active sessions, a red-team page, a pipeline override), the
  guide says what the interface does instead. The branch-protection guide
  keeps its path, which leads through the repository host's own settings.

  svelte-check reports 34 errors, down from 77: the settings page's 42 went
  with it, and the shell's one. The ratchets fall with the rebuilt and
  removed files: style attributes by 46, border-token reads by 27, hand-made
  buttons by 23, lines between rows by 10, capitals and wide tracking by 10,
  type under 12 px by 7, raw requests outside the API layer by 6, hand-made
  fields by 4, status washes outside the primitives by 4, interval timers by
  3 (one poll is gone, the health store's; the stop's and the backend's
  reads remain, as timeouts set again after each answer), colour literals by
  3, the one hover-only reveal of the old chat list and one French comment
  line. The shell, the sidebar, the status card, the stop, the phone header,
  the settings hub, the navigation table, the root and route layouts, the
  chats index, the settings search and its catalog, the three moved header
  controls, the network reachability, the stop's read rules and the
  catch-all join the files held to the surface rules. What the contracts
  prove is what the templates emit when compiled for the server, what the
  pure modules answer under Node and what the styles declare; the shell
  kept across a space switch, the redirects firing in a browser, the
  keyboard (the drawer's focus among it), an accessibility pass in each
  palette, no horizontal scroll at 393 px (with approvals waiting and the
  machine stopped), the rail's confirmation in view, and the stop in one
  tap on a phone on every page, a side panel open, are checked on the
  machine.

- The interface's primitives, its own icons, and the rules its surfaces are
  held to. The button forwards what it is to assistive technology --
  `pressed`, `expanded`, `haspopup` and `controls` become `aria-pressed`,
  `aria-expanded`, `aria-haspopup` and `aria-controls`, each omitted when not
  given -- takes a pill or a round shape, and draws a check when pressed,
  beside its label or at the corner of an icon alone, where it keeps the
  accent ink on its own tint and a line over a pixel wide; a pressed quiet
  button keeps its tint under the pointer. Five primitives join it in
  `frontend/src/lib/ds`: an icon button (a 36 px circle on a desktop, 44 px
  as a phone's target); a toggle chip, whose pressed state is the accent
  tint and a check in place of its icon, with an optional visible note such
  as "auto"; a menu, placed by floating-ui, whose keys (the arrows,
  wrapping and skipping disabled items, Home, End, Escape, which returns
  focus to the trigger, and Tab, and on the closed trigger the down and up
  arrows alone) are decided by one pure module; a native checkbox named by
  its visible label alone, its description said after it, with a mixed
  state that is the input's own; and a side panel, a labelled complementary
  region beside the page, never a dialog, whose edge is a focusable
  separator that says its width in pixels, which the arrow keys move by
  16 px, Home and End take to its narrowest and widest, and a press
  without a drag steps through three widths, so a pointer resizes it
  without dragging. An icon alone never renders without a name: the icon
  button, a button drawing an icon alone and a menu refuse a missing or
  blank one. Every shell that mounts the app shell (chat, notes, projects,
  benchmark, settings, health and verify) hosts its right panel in the side
  panel, so that panel can now be resized from the keyboard, and its bar no
  longer lights in the warning wash. Icons are drawn once, as compact path
  data: the forty-one the interface needs, thirty from the approved
  drawings and eleven drawn in the same hand (close, the up chevron, a
  warning, an error, information, a straight line, the two feedback thumbs,
  delete, download and attach); every icon the icon primitive draws is
  stroked at 1.5 now, not 2, and the older icon package draws only a name
  the set does not hold yet. An error toast shows the octagon, no longer
  the cross its dismiss button draws.

  The primitives and the component gallery are held to six rules, checked
  on every run over a list that only grows: a toned ground (a surface, a
  tint, the accent fill) carries the edge token, which the day and night
  palettes draw transparent and high contrast draws; no border token draws
  a line (the dialog's header and footer, the tab list's rule and the
  toast's status border are gone, the dialog's parts set apart by space, a
  toast's kind said by its icon); no capitals, no title case and no wide
  tracking (the button's tracking is gone); matte; a selection is never a
  colour alone: a pressed control draws its check, a selected tab is set at
  weight 600 (an underline in the mark token, or the fill, which forced
  colours draw in the system's selection colours), and so is a selected
  option; and focus stays visible: the tab panel keeps its focus ring, and
  the option under the keyboard in a select, whose focus stays on the
  field, draws its own ring in the focus ink. The gallery
  (`/dev/components`, development only) shows every primitive in its
  states and every icon by name, in the palette and density chosen at its
  top. The ratchets fall with it: border-token reads by 12, capitals and
  wide tracking by 3, lines between rows by 4, style attributes by 2 (the
  panel's width is now run-time geometry its primitive writes, and the
  handle's hand-made hover colour is gone), status washes outside the
  primitives by 2 and hand-made buttons by 2. Sixteen contracts; the ones
  that render do so compiled for the server, since the app renders only in
  the browser: the menu's keyboard, the panel's resize by keys, drag and
  press, the icons as drawn, forced colours and an accessibility pass over
  the gallery in each palette are checked on the machine. The rest of the
  interface adopts the primitives as each surface is rebuilt; until then
  its own buttons, fields and lines stand, counted.

- An assistant reply is rendered from its markdown: headings, lists and
  task lists, quotes, tables, links, emphasis, code blocks, and line breaks
  (a single newline breaks the line, as a chat reply means it). marked's
  lexer turns the reply into tokens and nothing else of marked runs: each
  token becomes a node of a closed set, shown through Svelte's text
  interpolation, so no reply reaches the page as markup. The frontend holds
  none of the raw HTML sinks (`{@html}`, with or without a space after the
  brace, `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `Function(` and
  `eval(`, bare or on an object), and the lint rule against `{@html}` stays
  on; the one other call that writes markup, `document.write` in the
  recovery codes' print window, is pinned where it is. Raw HTML in a reply
  shows as the text it is, a block of it with its lines and indentation;
  character references in text decode once, through a fixed table and every
  numeric reference, while code keeps them as written; a link is a link only
  when it is an absolute http, https or mailto address, and it opens in a
  new tab with no referrer -- anything else shows as its source; an image
  is never fetched and shows as "Image: alt (url)". A code block is named by
  its language and carries a Copy that writes that block's code and says
  "Copied" once the clipboard took it ("Copy failed" otherwise), absent only
  while the block is still arriving; keywords and defined names are coloured
  for Python, JavaScript and TypeScript, Rust, shell and SQL. A table scrolls
  sideways in a region the keyboard can focus. Headings start one level
  below a screen-reader heading each reply now carries. While a reply
  streams it is lexed at most once per animation frame, and its caret, a
  2 px bar that reduced motion stills, follows its last character inside
  its last block. A long finished reply shows its first whole blocks and a
  "Show the rest" toggle, and the blocks it hides are not rendered, so a
  code block or a table is never cut; a reply that is one long block is
  shown whole. The row of code-copy buttons under a reply is gone. Any
  message that is not the assistant's -- a user's, or one of another role
  -- stays plain text, and a long one shows its first lines and a toggle,
  as before. The renderer cannot fail or hold the page: marked's lexer is
  super-linear on some inputs (six kilobytes of unclosed link openers took
  over six seconds to lex), so the work is estimated from marked's
  block pass before the inline pass runs, and a reply over the limit, one
  marked cannot lex, or one nested deeper than the tree's cap of 32 levels
  (past it, a level is its source as text) is shown as plain text with every
  character; a lex that still turns out slow is not repeated for the rest of
  that stream or when the reply is shown again. Replies are set in a serif
  stack; four provisional tokens (`--oo-bg-code`, `--oo-code-keyword`,
  `--oo-code-name`, `--oo-font-serif`) carry the reply's colours and type
  until the palettes are rebuilt, and no size in the renderer computes under
  12 px. Thirty hostile replies are rendered on every run, finished and
  streaming, and must emit nothing that loads or runs. The contracts render
  the components compiled for the server, since the app itself renders only
  in the browser: how a long reply feels while it streams, the clipboard and
  screen readers are checked on the machine, not here. Twenty-five
  contracts. The chat page's script grows by about 87 KB (24 KB gzipped),
  marked and the renderer, in the chat route's own chunk.

- A measuring harness for the frontend; nothing in the interface changes.
  Sixteen per-file ratchets count what the interface has to pay down, each
  in every spelling that draws the same thing: hand-made buttons (a
  `<button>` or `role="button"`) and fields outside the primitives, `style=`
  attributes and `style:` directives, type under 12 px (px, rem or em, a
  class, a declaration, a directive or a `font` shorthand, and a text-scale
  token declared under 12 px), `rgb(` literals, hover-only reveals (a
  `group-hover:` utility no focus variant sets too), raw `fetch(` (bare or
  through the global object) outside the API layer and inside it outside
  its client, French comment lines (with a plain reading as their floor),
  `setInterval(` sites, symbol glyphs (raw, as a numeric or named reference,
  a script or CSS escape, or built from a number), border tokens read
  directly or through an alias, capitals and wide tracking, lines between
  rows (the classes, and the CSS that draws the same line), gradients (CSS
  and the Tailwind utilities) and page reloads. They read the files `git
  ls-files --cached --others --exclude-standard frontend/src` lists, so a
  file being written is counted and an ignored one is not, and a further
  contract refuses a file of a kind no census reads. Each ledger is a
  literal dict in its test file, born equal to today's count, and one
  engine in `tests/_frontend.py` holds them all: no file above its entry, a
  file not in the ledger counts 0, an entry above its count fails with
  "lower the ledger", no entry higher than the committed one at `HEAD`, a
  listing that is never empty, and a positive sample every probe must
  count, so a probe gone blind is red instead of a quiet zero. A moved file
  carries its entry when git's rename detection pairs it with the file it
  was, whether or not the move was staged (the untracked files are shown to
  git in a scratch copy of the index, never in the index itself); a ledger
  renamed, or moved to another test file, is compared with the one `HEAD`
  holds. Eight contracts prove those rules on synthetic repositories.
  svelte-check's errors are now counted per file -- 78 in 16 files today,
  42 of them in the settings page -- so a new error in one file can no
  longer hide behind a repair in another. Each run plants one error in a
  component and one in a module, under `src/lib` and under `src/routes`, on
  its copy and must count all four, and it refuses a run that printed no
  `COMPLETED` summary or whose total differs from the error lines read: the
  two ways a global count reads zero. The CI svelte-check step is not
  changed. `bash scripts/ladder.sh t1` now also lints the frontend (0
  errors, over at least one component and one module) and builds it (`vite
  build` exits 0 and writes its index page), both on a copy under `$TMPDIR`
  whose dependencies are linked one package at a time, with the reports in
  the run's own scratch directory, so nothing is written in the tree;
  without `frontend/node_modules` the step is a named OWED skip, and `bash
  scripts/ladder.sh frontend` runs it alone. The ladder's time budgets now
  read the frontend suites as well as the componion's. Twenty-six
  contracts.

- [SECURITY] The componion is served over the API, read only.
  `GET /api/allium/status` answers the terminal's own projection -- the
  status, its label codes, the being's codes at the served minute and the
  lines that say them, the doctrine last -- through one router under
  `/api/allium` and schemas of its own (`api/schemas_allium.py`, every model
  named `Allium*`, so no published component is renamed). The router is
  always mounted. While the garden is switched off the route answers
  `disabled` with no line (the terminal's form names the settings file's
  path, which is never served), and neither the route nor the new `allium`
  key of `/api/health` imports anything of the being, whichever allowed name
  the request was addressed by: both read the switch, and the route the
  names of `api.hosts`, from `config/allium.yaml` themselves, one `stat` per
  read, by the garden's own rules; only a refused request imports the
  garden's catalogue and its nets, to say its line. Every garden
  route first checks the raw Host header (exactly one, naming `127.0.0.1`,
  `localhost`, `[::1]` or a name listed in the new `api.hosts`, where an
  address spelled otherwise than as its dotted quad refuses the list; ports
  are not compared and `X-Forwarded-Host` is never read), the Origin when one is
  sent (the same names, over https for a listed one; `null` refused) and
  `Sec-Fetch-Site` (anything but `same-origin` or `none` is answered only
  beside an accepted Origin). A rebound name, a page of another site and an
  image pointed at the loopback API are refused before the user dependency
  or the garden runs. The platform's user dependency comes next, and the
  garden's caller is built from its principal alone: a validated token, from
  the cookie or as Bearer, is a session, and the single-user principal is
  the local web surface. Every refusal is a closed body,
  `{"detail": <one of the garden's lines>, "refusal": <code>}`: nothing of
  the request or of an exception is repeated, and a 401 keeps its status.
  The API's garden is built at the first status request with the switch on,
  one per process, and its store is closed at shutdown; it serves no gesture,
  refuses a caller that is not given, reads this server's emergency stop, and
  takes its single-user rule from the auth manager the server already runs,
  whose read opens the auth store as the platform's own reads do (so a look
  can checkpoint that store's pending frames, as they can). A view in a
  request is capped
  (`api.python_cap`, 200,000 units of engine work with the Python reference;
  `api.native_cap`, 5,000,000 with the native core): every request to the
  engine asks at most the cap, the fold from the genesis included (`life`
  now carries the cap to it and to the frozen path, where it was uncapped),
  and a view that does not finish is shown as of its last kept state,
  labelled, followed by the new line "The next write made in oo garden
  computes it."; a cap below one awake day of the laws the engine carries is
  raised to that day, logged, so the line holds. A look never catches up and
  writes nothing in the being's store. The one write it can cause is the
  platform's tamper evidence: after the mode files change to disagree, the
  mode reading records the mismatch in the auth store's audit log and in
  the signed audit chain, once per change of the files. Three shared
  lines are reworded to hold on every surface: the two emergency-stop lines
  ("in this server", presupposing no onion) and the missing-account line.
  For a process that lives long and runs many threads, the engine handshake
  is answered once for every thread, the switch and `api` readers keep their
  caches in one assignment, and the mode reading keeps a manager of its own,
  so looking at the garden no longer makes the whole server re-read its
  security mode. Around the being: remote inference refuses the fields
  `allium`, `componion`, `garden` and `pet` as a capability it never reaches;
  while a plugin loads in process (the fallback when its subprocess cannot
  run), the sandbox refuses the being and its two entry modules (the router
  and the terminal's commands) to code with a plugin frame anywhere on its
  stack, loaded or not -- by a statement, `__import__`, a relative import
  whose package the plugin forged, or importlib's own entries -- and a
  plugin that renames itself is still plugin code. It is a rule of the load,
  not a boundary against a hostile plugin: hooks run after the load with no
  import restriction, and a loader of the plugin's own can execute a file by
  its path (both left to the plugins audit). Vite's dev proxy keeps the
  browser's Host (`changeOrigin: false`), so the check holds through it. The
  inference backend gains a passive light sink -- a record of a finished
  request's raw token counts, each with its source -- with no sink
  registered and no head calling it yet. `docs/api-reference.md` counts 531
  endpoints and the published prose digest records the new route and
  schemas. Nineteen contracts. Owed to the machine: the first prototype
  sowing on the real key file, read through the running API and through the
  dev proxy; a capped view's time at the default caps, reference and native;
  the first status request of an API process on the real record (the chain,
  the audit log's chain, the cipher integrity check, the engine handshake;
  when that request is the process's first user of the signed audit log, it
  creates its table and may rewrite the chain's anchor);
  the auth manager's store reads per request, and whether one checkpoints
  the auth store; the store held open while
  `oo garden` writes; the browsers and the phone (the Fetch Metadata they
  send to the loopback names, an image from another site refused, the phone
  reading with `api.hosts` set, a page of another origin refused); an API
  kept running across an upgrade; the frontend's degraded ratio with one more
  module key; and the light counts from a real engine, once a sink exists.

- The componion's first surface: `oo garden`, in the terminal's own process.
  It reaches the componion through one service,
  `opti_oignon/allium/service.py`, the one the API is to serve as well, so
  the store and its life are no longer uncalled. The garden is off until
  `config/allium.yaml` says `enabled: true` (anything else, and a file that
  cannot be read, is off); switched off, every look and every write says so
  and names the file, and nothing builds a store or reads a key, the
  security mode or the clock. Five subtopics are listed: `show` (the text,
  or the text and a drawing of 32 columns by 9 rows, or one line of JSON),
  `sow`, `care greet|water|warm|play`, `lab` with `lab laws`, and `keep`
  (`verify`, `name`, `laws diff|apply|pin|unpin`, `resume`, `finish`);
  `lang`, `tray`, `share` and `keep celebrate|bury` are hidden and say that
  they are not in this version. Each command is one action: the security
  mode, the single-user answer and the clock are read once for it
  (`Store.action`), the being is opened only under the account the service
  derives for the terminal, and every outcome is a served status with its
  own form, stream and exit. A look writes nothing in the being's store,
  nor in the auth store it reads the single-user answer from: that store is
  opened read-only while a WAL file or a journal lies beside it (the keyed
  connector gains a read-only open), so pending frames are never
  checkpointed and a hot journal is never rolled back.
  Each write the terminal makes is followed by a settle in the same action,
  so `keep verify` has kept states to check: it verifies the chain from the
  genesis, replays every kept state on the reference engine and compares the
  state served now, and names a divergence by its day and law version
  without replacing anything. An engine that stops on a fault freezes that
  one look on the last kept state, labelled, with exit 1. Text never comes
  from the command line: every parameter is a closed, quiet type, and
  extras, unknown options and unknown subtopics are refused without being
  repeated; a name or an answer is read from stdin, one line, after its
  question is printed. Sowing, naming, the law writes, resume and finish run
  only from an interactive terminal in the foreground. A sowing names only
  the newest law of the sowing channel the engine carries and has not
  retired, never the test law, and writes no rhythm consent; its card says
  why, and says before the question that the seed is a prototype and that
  there is no way yet to compost it or put it to rest. Every form comes from
  a closed catalogue of 139 templates and passes the ethics nets before it
  is printed: printable ASCII, a closed class of inner-state words of which
  only the design's verbs of a simulation pass, phrases grouped by the
  psychological law they would break, and no served field named after an
  absence; one sentence, the doctrine every `show` closes with, is exempt by
  its exact bytes. The lists are code, and a refusal is said through a
  closed table, never with an exception's text: its first line says what
  was refused, and one that comes after a write says the write was done.
  No platform log record reaches the terminal while a garden command runs
  (`oo` configures no logging, so a warning would otherwise print outside
  the catalogue). Under Bulbe's rules, or with
  a mode that cannot be read, the life goes on and a label says so, and a
  glass jar stays sealed. The single-user answer is read from the auth
  settings and, when the auth store exists, from one count of its accounts,
  without importing the auth module. `scripts/allium_garden_gallery.py`
  prints sample forms from fixed values, without a store. Two fixes on the
  way, neither released: the store's default data directory was read from
  the package's settings object instead of the configuration module, so the
  production store could only answer `unavailable`; and the test process's
  data firewall now redirects a SQLite connect by `file:` URI as it does a
  connect by path. Nineteen contracts, and one for the firewall; the cold
  footprints of the CLI's import, of a garden switched off (predicted, then
  measured equal), of a seamed `show` and of the production look behind the
  data firewall's empty mirror are frozen. Owed to the machine: the gallery and the forms in each
  terminal used (IDE, tmux, ssh; light and dark backgrounds; the drawing's
  backslashes, backquotes and quotes, the blank sky row, the 78-column wrap,
  the unsplit path line, and the `Error:` colour under `--no-color`,
  `NO_COLOR` and `color: false`); a readable key and a security mode read as
  Daily from each of those terminals; the terminal test true in a foreground
  interactive shell and false in a pipe, in the background and under a
  sandbox; a cold `oo garden` switched off, then `show` with the production
  seams once a first prototype is sown, and that the single-user read leaves
  a SQLCipher auth store's bytes and file list unchanged (the container
  proves it on a plaintext store: closed cleanly, with frames never
  checkpointed, and with a hot journal); deep verification
  of a real life over a month and a year, with the native engine present;
  the chain verification's cost per command on a journal of 20,000 events;
  and the settle after a gesture on a year-old being with no kept state,
  native against reference.

- The componion's life on the platform: the store now lives a being in
  time. Each journaled write reads the wall clock and the machine's UTC
  offset once; a late write lands on the latest recorded minute, a clock
  set back by more than `life.skew_note_min` is noted once with a `clock`
  fact, and an offset that differs from the one in force is recorded as a
  `tz` fact in quarter hours, never a zone's name (unless an offset another
  device recorded at that minute ends it: the reading then waits for the
  next minute); a wall past the last minute a fact may carry is refused
  like one before birth. Both go before the
  gesture, in its own transaction, and every fact carries the law version
  the engine's law timeline has in force at its minute. A view writes
  nothing -- no fact, checkpoint, meta or anchor: it reads the facts in
  canonical order, the genesis first, then asks the engine outside the
  store's lock, packed under the engine's input limit without ever
  splitting a minute; a view whose budget of work does not get there
  serves a stored state labelled `catching_up`, with an estimate of the
  work still owed, never a partial one. `settle` keeps states at the local
  midnights the new `life:` section retains (the last 14 local days, the
  Mondays of the last 52 weeks, every first of a month, the latest) and
  drops the rest and every row of another engine; a gesture drops the
  checkpoints from its minute on, and a checkpoint a later-landed fact made
  stale is skipped by a view, never repaired, and replaced by the next
  settle, so dropping every checkpoint changes no view; one whose bytes do
  not hold the state it names is refused `divergence`. The engine never
  runs under the store's lock for a view, `law_state`, `laws_diff` or a
  settle. Advancing the clock buys nothing: a clock jumped forward and an
  honest absence give the same facts and the same state, in the garden and
  on the windowsill. The new `laws:` section of `config/allium.yaml` is the
  proposal a birth freezes into the genesis (four params, the hemisphere,
  the day-length band, the weather); a malformed value is refused by name
  where it is used, the engine lives the genesis's first minute before it
  is written (a genesis it refuses is never written), and a wall clock
  before the second day of 1970 is refused. After the birth the proposal
  moves nothing by itself: `laws_diff` shows what it would change and a
  confirmation, `laws_apply` writes the law update the confirmation names
  (refused `pinned`, `params`, `nothing` or `confirm` by name, and
  extending a pending update rather than cancelling it), `laws_pin` and
  `laws_unpin` hold and release the law and params in force, and
  `law_state` says what is in force; a gesture on the being's home device
  writes the update to a carried stable successor of its law, with the
  params in force (or those of an update the owner confirmed that is still
  pending, which it extends), at the next local midnight of the offset its
  own write records, within the day's budget of law updates, and a view
  never does. A generic append of the law
  kinds is refused `producer`. Law identity is a name and a digest: a
  being whose law is not carried under the digest, version and provisional
  flag its genesis names -- a law file edited in place included -- reads
  `unavailable`, a prototype whose law the register of retired laws names
  reads `retired_prototype`, and a fact may carry only the genesis's law
  version or one an `evolve` in the trunk goes to. Every form a prototype
  being is served in carries the `prototype` label. Fifteen contracts; the
  stable laws that exercise law updates are injected in the reference only,
  since both carried laws are prototypes. The latencies on a real keyed
  store (the sowing dry run, the law timeline per write, a view after a
  month away, a settle over a year, retention on a store months old) and
  the machine's real UTC offset across a daylight-saving change and during
  travel are owed to the machine, and nothing in the application calls the
  store yet.

- The componion's life in time, in both engines. A being now lives: three
  new engine operations, answered byte for byte by the reference and the
  Rust twin. `advance` folds a being from its genesis and its facts to a
  minute, or until a budget of work runs out, re-checking every fact (kind,
  body, redaction, daily budget, law field) and returning the state, its
  digest, the environment at that minute, notes and, on request, a trace of
  the work; `grid` gives the local time, the civil date and the next
  local midnight of explicit minutes under explicit offsets; `timeline`
  folds the law kinds alone and says which law and params are in force,
  what is pending and where the daily firings fall -- the one law timeline
  in the tree. Time is a fifteen-minute layer aligned to UTC and a daily
  layer that fires once per rise of the local day index, so a move of the
  time zone never lives a day twice and a skipped day is not lived; the
  offset comes from `tz` facts in quarter hours, and the calendar is
  integer arithmetic equal to `datetime` from 1970 to 2199. Under the
  provisional law the being is a breathing seed: a three-gene clock
  entrained by light, a reserve of sugar and fructan, a soil that takes
  rain and waters, and a stage that sleeps through drought and from the
  first day of winter and wakes after its rest, joined by a four-channel
  bus read one step late, so the order of the organs never matters; rain
  is drawn from the being and the local day alone, so a life cut or sliced
  anywhere is the same life. While the being sleeps, the organs the law
  declares quiescent are never called, the soil and the stage step once a
  day and the rest catch up once at the wake: this fast path reaches the
  same bytes as stepping every minute, and a dormant windowsill year on the
  fixture law costs 1460 units instead of 36135. Each law now carries its
  organ code revision, its world (year, seasons, a provisional sine
  daylength per band, rain), its organs' constants, the ranges of four
  params a genesis freezes, and a unit table with per-day caps and day
  ceilings recomputed by contract (4209 and 4591 units an awake day, 7 a
  dormant one, which counts the visit a sleeping being pays for a pending
  `evolve` a later time zone move took off its midnight); the
  journal's reserved kinds get their bodies (`evolve`, the pins, `tz`,
  `clock`), and `evolve` and the pins a producer of their own. An
  `evolve` takes effect at the next local midnight and a pin holds the
  law and params in force; a conflict is a note, never a refusal that
  would replay forever, while a law the engine does not carry, a change of
  law no migration joins and a law field never in force are refused by
  name. The fixture genome gains the reserve's three enzymes, and a
  register of retired prototype laws starts empty. The native core's
  release build now checks integer overflow, and a panic inside the engine
  is caught and answered as `engine_panic`. Six golden thirty-day lives
  are committed in hexadecimal and replayed in both engines;
  `scripts/allium_author_life.py` writes them and refuses to re-record a
  life whose answer changed under an unchanged law digest, so a change to
  what an organ does must bump the law's code revision. A new ladder tier,
  `bash scripts/ladder.sh life` (not part of `all`), lives ten-year
  lives on the native core with the reference replaying sampled windows,
  and exits 3 as owed where the core is not built. Twenty-five contracts,
  two of them in that tier and two that succeed the genome's equivalence
  contracts, whose enzyme column and corpus floor the three new enzyme loci
  moved. `scripts/allium_bench.py` measures the cost
  of a unit of work in each engine and is for the machine only: no figure
  of it is claimed here. The store's side of it -- the recorder, views,
  checkpoints and laws on the platform -- is the entry above.

- The componion's journal and store. A being's life is a chain of facts, one
  file per person, each fact identified by the digest of its envelope in
  both engines (a new engine operation computes the ids of envelopes whose
  body is only a digest, so a forgotten fact still verifies). One membrane
  admits every write, deriving the surface and actor from the transport
  and holding each kind to a closed table of schemas, surfaces and daily
  budgets that both laws pin by digest. The store refuses a birth without
  a readable key and SQLCipher (a labelled glass jar only when the owner
  allows it, no key is configured and the mode is Daily, never opened in
  Bulbe), checks the file header before trusting the cipher, anchors each
  birth in the signed audit log and its head under a keyed anchor, and
  refuses a flipped byte, a reordered event, a truncation, an older copy
  or a missing file by name. Forgetting a taught word destroys its random
  key and sealed bytes and compacts the file; resuming a broken journal is
  an explicit, recorded act that never brings a forgotten thing back.

- The componion's body is read from its own genes. The eight continuous
  shape loci of the full law (bulb width and height, hat height, leaf
  stiffness, eye spacing, lean and gaze, skin lines, speckles) get alleles
  on a lattice of multiples of 8192, so a genotype compiles to an exact
  step and the greenhouse reads each trait through fixed cuts halfway
  between steps: every level is reachable, the middle levels are the
  common ones, and no founder's look depends on another founder. Wide eyes
  are dominant and strong skin lines recessive; a missing locus reads as
  its default and never as a mark. The founder window is unchanged, and no
  genotype of either law can cross a cut under it. Only the full law's
  pool moves; the fixture law was already on the lattice and stays byte
  for byte.

- The componion's beard and moustache genes, in the full law. Thirteen shape
  loci, each placed after every other locus of its pair so that no founder
  draw and no promoter moves: four additive melanin loci and a red locus
  give the colours (platinum to dark brown, red glints on carriers,
  venetian to auburn), a dominant cream allele keeps the cream beard every
  young gnome is born with (about half of all founders, the commonest
  beard by far), three loci time and cap the greying, and four decide
  whether a moustache grows (about three in ten) and its form, size and
  thickness. The shape kind's trait box widens to 0..31 in both laws; code
  15 stays free. The greenhouse reports the adult beard and moustache each
  founder allows, reading a missing locus as the cream beard with no red
  and no moustache rather than inventing a colour. Nothing draws a beard
  yet: the renderer and the greying clock are later work, and the
  frequencies are proposals, not a sowing.

- The componion's phonology, in both engines. A being's language starts
  from sixty-three bytes of its genome: which of twenty-seven sounds it can
  make (with floors every language keeps: the corner vowels, a stop, a
  nasal, six consonants), how it builds syllables, how long its words run.
  Eight operations: the table as the engine read it, the language block of
  a genome (or of a seed alone), the phonology a block decodes to, whether
  forms are sayable and where their syllables split, coinages for concepts
  with a sound-symbolic bias (small and sharp things lean to i, e, s and
  voiceless stops; large and round ones to o, u, m and l), the being's first
  sound, a list of 2048 sayable six-letter forms per block with six of them
  carrying the first 66 bits of any digest, and a taboo check. The taboo
  list holds SHA-256 digests only, matched on whole forms and on every
  substring of three to eight letters; a rejected candidate is reported by
  its digest, never spelled, and the work charged does not depend on what
  the list holds. The full law's list is empty until its owner supplies
  one through `scripts/allium_taboo_digest.py`, which reads the words from
  outside the repository, keeps only their digests and refuses a list that
  would leave a block without its short word list. The fixture law carries
  three witness digests the contracts derive from the generator itself, so
  no word is written in the tree. Both laws pin their phonology and taboo
  tables by digest.

- The componion's genome, in both engines. A genome is diploid: pairs of
  chromosomes of fixed 16-byte records whose order is itself data, since a
  gene's promoter is the run of regulatory records just before it. Sixteen
  kinds of gene are laid out, seven of them reserved for the brain, the
  language, the shape, the clock and the cold that later work will read;
  their layout and bounds are fixed now so that a genome written today
  stays valid. Two laws carry it: a small fixture law (one pair, 29 loci)
  for the contracts, and a first provisional full law (eight pairs, 175
  loci, 5640 bytes a genome). A genome is never stored: it is founded from
  a 32-byte seed and the law's founder pool, one keyed stream per locus and
  homolog so that a change at one locus moves no other, and compiled on
  demand into flat tables -- dominance by each locus's mode, promoters as
  edges, a decay per species, units converted. The decoder takes a genome
  as hostile input: it accepts inside the law's box or refuses by name with
  the existing codes, and a field that could carry the token light into the
  being's chemistry is refused. Each law records the bound analysis of the
  factors a genome can supply, recomputed by contract. An authoring script
  writes both laws and both pools from one table, and a greenhouse script
  reports on a cohort of founders without simulating a day. The Rust twin
  answers the four new operations byte for byte as the reference does, over
  some 1700 requests per run; its genome code denies unwrap, expect, panic,
  indexing and ``abs``. The reference codec now reads and writes a plain
  string in one step rather than character by character, with the same
  refusals at the same positions: the equivalence contracts had run past
  their time budget on it.

- The chassis of the componion's engine (the componion: the companion
  onion), `opti_oignon/allium` and
  `rust/allium`: a being that will be a pure function of its facts needs
  two engines that cannot disagree, so every piece is written twice, a
  Python reference and a Rust twin, and proven byte for byte equal. A
  canonical JSON wire (printable ASCII, sorted unique keys, integers within
  2^53 - 1, no float, no whitespace, a closed set of eleven refusal codes);
  Q16.16 fixed point with primitives that never raise and never panic --
  a correction saturates and counts an alarm; randomness addressed by
  content (SHA-256 keys, SplitMix64 streams, rejection without modulo
  bias); law and table files digested from their canonical re-emission, so
  indentation never counts and a native core built from other files fails
  its handshake and is not used. The twin is `no_std`, forbids unsafe code,
  denies arithmetic with side effects, links `sha2` alone and releases the
  GIL for the length of a call. Twenty-one contracts, each within two
  seconds; the ladder now reads their measured durations against the
  budget each suite declares, and runs the engine's own `cargo test` and
  `cargo clippy` (owed where clippy is not installed, as here). Nothing in
  the application calls the engine yet.
- [SECURITY] The test process no longer reaches the maintainer's data.
  Measured first: 253 tests touched `data/`, `opti_oignon/data/` or a
  database file of the tree through real modules -- the existence check
  of the master key, loaded on any machine that has one; appends to the
  signed audit chain; the application's own databases -- and a sandbox
  that hid only `data/` answered otherwise than the maintainer's machine.
  `tests/_data_firewall.py`, installed by the conftest before any suite is
  collected, redirects every path in those places to a session mirror that
  starts with the tracked files as HEAD holds them, taken from git: the
  real places are never touched, and the session ends with the count of
  paths kept off them (505 on the first run), a figure to bring down suite
  by suite. Its reach to the child processes a contract starts came later,
  under Fixed.
- A suite-wide check, `tests/conftest.py`, fails at its teardown any
  contract that leaves a stand-in project module, a neutralised project
  entry or a replaced `urllib.request.urlopen` it did not find. A stand-in
  left behind is what made the facade contract pass or fail with the order
  of the suites before it, and five suites left the transport replaced. The
  check reads the state before the contract's fixtures are set up and
  checks it after they are torn down, so a suite that closes its own window
  is not charged; the whole tree measured zero of each before it was
  switched on.
- [SECURITY] The sync gate shows what it lets in. The live approval of a
  received skill now leads with the name it lands under and the SHA-256 of
  its text -- the prompt cuts every value to 60 characters, so they come
  first -- and the pending list carries both, still never a body. The text
  itself is read on demand, one record at a time, through
  `GET /api/sync/deferred/review`: exactly as it would land, from an
  envelope that still decodes against its content hash, and refused by name
  for anything else; the sync panel's "Show text" loads it before you
  approve. The digest shown is the one `/adopt` asks for once the skill has
  landed. The skills API says, for every published skill, whether it was
  written here, received and adopted, or received and never adopted, and
  the skills panel marks the last.
- `scripts/drift_ab.py`, the host command for drift with the onion against
  drift without it: one scripted conversation whose facts change on known
  turns, two arms that differ only by the onion's block (same model, same
  history window, the librarian in process with persistence off), and per
  arm the contradictions per 1000 turns against the facts holding at each
  turn, the agreements, and what the deterministic templates could not
  decide. It prints no number without a backend. Before anything is asked,
  a model the backend lists as not installed -- the answering one
  (`--model`) or the librarian's (`--librarian-model`) -- is refused by name
  with the served models listed; the pair is then tried in the run's order,
  one minimal request each, so a pair the governor cannot load together is
  refused before the first turn; and a request that fails once the run has
  started ends it without a number. The measurement itself is the host's
  to take.
- `oo ask --json-out` shows its "Generating" spinner on stderr while it
  waits, as every other waiting command does; stdout is still exactly the
  JSON document. The spinner was there and could never turn on.
- The eviction gate's recall probes -- drawn from a span, scored against a
  candidate summary -- have a native implementation in `oo_core`, used
  when the artefact is built. It answers exactly as the Python reference
  or not at all: only for text whose every code point it classes as Python
  does (ASCII, Latin-1, Latin Extended-A but U+0130, General Punctuation,
  the euro sign: English and French), and only for the module's regular
  expressions as they are written, which travel with each call. Anything
  else is scanned by the reference. The gate's rates, thresholds and
  messages stay in Python.
- `oo chat` animates the waits you really sit through, in one line of ASCII
  on stderr: an onion that breathes from Enter to the first answer, sprouts
  once the executor's keepalive says the request is with the model, sheds
  its peels during `/close` and regrows during `/open`, and waves goodbye
  on `/quit`. Nothing shows before `animation_delay_ms`; the line is erased
  before any output, so stdout is byte-identical with or without it; no
  escape sequence is written, so Ctrl-C or a kill leaves the terminal
  clean, and Ctrl-C still exits 130. It is off when stderr is not a
  terminal, with `NO_COLOR`, `--no-color`, `TERM=dumb`, a terminal of 32
  columns or fewer, or `animations: false`. Four keys in `cli.yaml`
  (`animations`, `animation_interval_ms`, `animation_delay_ms`,
  `animation_stop_ms`), settable with `oo config set`; a bad value falls
  back alone instead of resetting the whole file.
- Two observation heads on the backend contract, defaulted rather than
  abstract: `loaded_models()` answers the models a backend reports resident,
  and `None` when it cannot say -- never an empty list, which would read as
  "nothing loaded" where the truth is "nobody looked"; `embed(model, text)`
  answers one vector, `None` when the backend has no embedding endpoint, and
  asks the governor first. Ollama implements both through its client;
  llama.cpp answers its in-process set; llama-server and the remote core
  answer unknown by name. The warmup and the governor's S1 read now say
  unknown instead of empty when nothing observed the loaded set.
- A request timeout travels as the engine option `timeout` and binds the
  transport -- a per-timeout client on Ollama, the request's own timeout on
  llama-server -- and never reaches the engine; a timeout that is not a
  number is refused before anything leaves. The counts an engine reports
  beside its answer (`eval_count`, `prompt_eval_count`, the durations)
  arrive on `extra` of the response and of the chunk that carries them, and
  are absent rather than invented when nothing was reported. Both existed
  only in the private clients the benchmark, judge and reasoning modules
  kept for themselves.
- `registry_clients.py`: the two clients the verification, note-action and
  agent routes now stand on, a one-shot text completion and a streamer in
  the agent loop's chunk shape, both sending their request through the
  inference registry. The host argument of the former signature is accepted
  and unused: where a model is served is the registry's to know.
- The core daemon (`oo core serve`): a resident loopback HTTP server over the
  inference registry, standard library only, with health, models, generate,
  stream as JSON lines, and a pack's admission ticket; off by default in
  `core.yaml`. When enabled, `core_client.RemoteCoreBackend` is registered
  in the calling process so the daemon serves its inference through the
  registry -- admission, provenance and schema apply across the process
  boundary. Refuses by name: non-loopback host, missing token, unknown
  route, malformed body, model without a backend.
- `core_boundary_guard.py` names the resident core module by module and holds
  the line the census drew: a core module that imports a module outside the
  core at module scope is refused unless the ledger already carries that
  leak; the ledger may only shrink; no core module reaches the inference
  client directly, the registry excepted. Documented in
  `docs/architecture/native-core.md`.
- `scripts/core_census.py`: a static census of the package -- per module,
  the project imports at module scope and inside functions, both transitive
  closures, third-party imports outside the standard library, database
  files named, direct client sites, and the map of every router the API
  includes -- labelled `source: static`, refusing an empty tree. The
  instrument the core/packs cut is measured with.
- The onion memory's native core, `rust/oo_core`: the four integrity hashes
  and the window assembly in Rust behind the Python surface, loaded at the
  call and never at import, with Python as the reference and the fallback.
  Built by `scripts/build_oo_core.sh` from a pinned crate; the artefact is
  never tracked. Contracts hold every hash byte-equal and every prompt
  field-equal to the reference.
- Inference-time compute (`opti_oignon/inference_compute.py`): N candidates
  for one prompt sampled through the inference registry under a budget of
  candidates and tokens (`inference_compute.yaml`), each verified -- tests run
  through a sandbox runner for code, strict-majority agreement for the rest
  -- and the first verified one chosen, stopping there. When nothing is
  verified the best-scored candidate is returned marked unverified; with no
  score the selection is empty and carries the verdicts. Not wired into any
  path yet.
- Onion memory, behind `enabled: false` in `opti_oignon/config/onion.yaml`.
  A bounded window -- Core, receipts, Peels, Flesh -- over an archive that is
  the only source of every compression: a span leaves the window only once
  its summary has answered the recall probes drawn from it, and only with a
  receipt the model can see. Off, the chat path is unchanged; on, the
  librarian curates off the interactive path through the inference registry
  with the model released after every burst. The figures the contracts
  produce are fixture readings and say so; `scripts/onion_runbook.py` takes
  the measured ones on the host. Documented in `docs/architecture/onion-memory.md`.
- `import_footprint_guard.py` observes the import in a subprocess, through an
  audit hook, and refuses any database, any file written into the caller's
  directory, or any heavy dependency that its ledger does not already carry.
  The ledger records the debt that predates the guard and **may only shrink**.
  The module count carries a ceiling because it is stable to the digit; wall
  time and resident memory are recorded and never enforced, because both move
  with the machine and a ceiling that moves with the machine forbids nothing.
- `registry_funnel_guard.py` keeps every inference request inside the backend
  registry, where admission, provenance, constrained decoding and the placement
  recipe live. It counts direct calls to the client library on the syntax tree,
  so prose never counts, in every spelling the library can be reached by. The
  modules that still call directly are a sealed ledger that **may only
  shrink**: an owed module that changes while still calling directly must
  migrate, and a module nobody owes for is refused outright.
- A static concordance check pairs the mobile bridge's declarations with its
  native entry points by name, arity and type. A type outside the agreed table
  is refused rather than mapped by default, and zero declarations on either
  side is refused rather than agreed.
- A driver for the interlanguage round trip, which compiles both sides and
  compares what comes back with what was sent. It reports three outcomes, not
  two: the third means the measurement did not run, and nothing downstream may
  read it as either a pass or a failure.
- Unit tests for the wire envelopes, in the source set that needs no device.
- The user's surface on the onion Core: `GET /api/memory/onion/{conv}`
  lists a conversation's Core entries and open receipts, `POST .../pin`
  pins a statement as the user, `POST .../supersede` pins a successor and
  links the old entry to it, `POST .../recall/{key}` hands the verbatim
  span behind a receipt back and marks it resolved. The librarian carries
  the five entry points and forwards the actor to the store, so only a
  caller that says it is the user gets through; a pin that would push the
  Core over its cap is refused before it lands, where before an over-cap
  Core would have blanked the whole memory block at compose time in
  silence (that refusal is now logged as a warning, by conversation). Every
  mutation is saved through the onion store when one is configured. The
  model's tools have no path to any of it; the no-pipeline contract now
  names the two modules that import the librarian and checks the tools.
- `oo chat`: an interactive session in the calling process, one line per
  turn through the executor and the inference registry, with `/open`,
  `/close`, `/pin`, `/recall`, `/skill`, `/help` and `/quit`; the stream
  goes to stdout and every refusal to stderr by name. The librarian gains
  `close_onion`, which evicts the whole Flesh through the gate
  synchronously, stops at the first refused span and names it, then saves
  and returns the receipts digest and the Core root, and `open_onion`,
  which finds a saved conversation again or refuses by name. `/skill` puts
  a published skill's body into the turn's system prompt; a draft, an
  unknown name and an ambiguous one are refused. The session is
  in-process, so it opens the local conversation store, onion state and
  skill root: it keeps the registry funnel, not the separate-process pack
  protocol. The CLI reference now documents `oo core` too.
- The onion memory persists: `memory/onion_store.py` writes each
  conversation's Core, Cellar, receipts, Peels, Flesh and mirror cursor
  through the repository's connection seam, after every mirror and every
  accepted eviction, and reads it back when the process next sees the
  conversation. The read re-hashes every Core entry, Cellar span and Peel
  against its saved id and the root over the four stores against the saved
  root, and refuses by name the first row that no longer answers; a
  conversation the file does not know is unknown, never an empty state,
  and a refused one is logged by name and left absent rather than replaced
  by a fresh one. The table holds conversation text, so a connection that
  is not encrypted is refused by default (`persistence.require_encryption`
  in `onion.yaml`), where the rest of the tree opens plaintext with a
  warning outside Bulbe mode; the drift ledger gains the same refusal as an
  opt-in. `persistence.path` is empty in the shipped file: the maintainer
  sets it when switching the onion on. The Core has no pin surface yet, so
  what persists of it is what the tests pin; that surface is its own block.

### Changed

- The sheet is a clean one. Its ground is near white by day and a darker, matte charcoal by
  night, with no picture of paper behind it; its empty squares carry no number, and a
  small cross stands where they meet. Titles, questions and names are set upright in one face made
  for the application, Oignon Sans: Hanken Grotesk with its ends and its dots rounded, under
  the same open licence (`scripts/make_oignon_sans.py`). The composer keeps
  its shape, with a shadow in place of the line around it, but in high contrast; the messages and the
  sidebar's pills are as they were. The questions of a long chat no longer run over the
  margin's line (contracts CS1-CS8 and OT6b, which replace GM6 and OT6).
- An answer is no longer left unfinished. One that has used all its room is gone on with in
  the same turn, from its last word, up to eight times, its pictures still seen; one whose
  thought took all the room is written after that thought. What no longer fits in the window
  goes from the oldest, and a turn that used tools is gone on with whole or not at all. No
  blank is lost or said twice at the join. An answer that turns in circles is left there, a
  limit its model's settings name is kept, and only an engine that writes on from an
  unfinished message is asked to. The home engine is told what was written and goes on as if
  it had never stopped (`on`, contracts TK18, TK19, GO1, GO2, GO4-GO6, GO8, GO10, GO11,
  GO13-GO18; JW31 holds where nothing can go on).
- The time an answer may take is counted from its first word, not from the loading of its
  model, and not at all where its room bounds it. The short and the long times of the settings
  are now the ones read: every answer was given 300 seconds. They are 600, 1800 and 3600
  (contracts GO3, GO7). An answer the clock ended is no longer given again from a cache
  (GO12), and the engine that runs in this process no longer stops at 2048 tokens when
  nobody asked it to (GO9).
- [SECURITY] A sandbox command can no longer fill the machine's memory. The server
  held all a command printed before cutting it; it holds the two ends alone. The
  memory of a command and all it starts is bounded together (4 GiB,
  `limit_total_memory_bytes`) where a systemd user session runs, as each process
  was. A command that brings a plain workspace, which lives in `/tmp`, past 2 GiB
  (`plain_limit_bytes`) is ended and says so (contracts BX1, BX4-BX6).
- What a sandbox command answers lets the model go on: a long output shows its start
  and its end, where the error is; a command out of time gives what it had printed
  (contracts BX2, BX3, BX9; SB3 gives way to BX9).
- Under full isolation (bubblewrap, its filter and its limits) a command is no longer
  refused for words that cannot harm the machine from there: `python3 -c "import os"`,
  `rm -rf /workspace/build`, a script that imports `subprocess`. `sudo`, `curl` and the
  like are still refused, there is still no network, and without full isolation every
  refusal stands. `sum` is not taken for `su` there. A file made in one workspace no
  longer has a same-named one refused in another (contracts BX7, BX8, BX10, BX11).
- [SECURITY] The instructions you write for a project reach the model as yours. They
  were quoted with the project's files, as data a model is told not to obey; they now
  stand at the head of its conversations, and the files alone are quoted. Past the room a
  small model has for them their end is left out, and you are told (contracts MA1, MA17).
- A question asked while a project is being indexed is answered from the index as it
  was, and when it cannot be it says that the index is being updated, no longer that
  it cannot be read. The vectors of the last two projects asked stay in memory between
  two questions. When the search by meaning gave nothing, the answer says so
  (contracts MA2-MA4; PQ4 gives way to MA4).
- The Mycelium finds what it missed: the end of a paragraph written on one line, which
  the agent is now shown where the answer is; comments that stand alone in Python; the
  functions of Go, Java, Kotlin and C#. A big data file no longer holds a pass up. Every
  file is read again once, at its index's next pass (contracts MA5-MA7, MA9, MA16; MR8
  and MR10 give way).
- One odd file no longer stops the indexing of all the others, and a damaged index is
  made again when you ask for it. `/index` and the index command name what they left
  out and why; a search by meaning that waits for the engine is taken up again by
  itself (contracts MA8, MA10-MA12, MA14).
- [SECURITY] A file with an access token written in it (a cloud key's, a code host's) is
  kept out of the indexes, as one with a private key was. The Memory page's list of
  indexes shows an account that is not the owner's the projects alone (contracts MA13,
  MA15; GR4 gives way to MA15).
- By night the garden's drawings have no light rim around them any more; the black
  beasts and seeds are a little lighter themselves (contract GP6).
- Bark by day and moss by night are the accents worn when none was chosen; the
  style's own stays among the choices, and a choice already made is kept
  (contract NN5).
- The mark beside the app's name is the same cut onion in lines alone, with no
  fill and no ground, in the ink of the page: dark by day, light by night
  (contract WK7).
- A run of the agent that only searches the web is held to an answer. A small
  model found the page that answers at its first search, searched on, and ended
  on what it was about to do. It is now told when a search brings back pages it
  had, given no tool for one reply after that, and asked once for the answer
  when it ends without it; a call the engine could not read is asked for again
  instead of ending the run (contracts SA1-SA3, SA5).
- `oo code` wears the colours of the Nord theme for everyone, in the nearest
  shades the terminal shows; `OO_CODE_COLOURS=terminal` keeps the terminal's
  own (contracts LK3, LK4).
- An edit whose text is not in the file is answered with the lines closest to it
  as they are now, or with the word that nothing is like it and that the file is
  to be read again. Told only that it was not found, a small model asked the
  same again (contracts ME1-ME6).
- A thought past its budget is ended by the application's own engine where it is
  written, and the reply goes on from it: nothing is read again. The other
  engines hand it back as before (contracts TK15, TB9).
- Two long chats taken in turn on the application's own engine are no longer read
  again at each change: the one that is left is kept in memory, within what the
  machine has to spare (contracts RD9-RD11).
- A tile of Home that holds one chat or one project opens it wherever it is
  pressed, its drawing included, and the mark beside the name is a cut onion
  (contracts CN1, CN3).
- **The Mycelium's search, repaired where ordinary files and questions met it**
  (contracts MR1-MR14).
  - A French question is asked of the names and the words in both languages, the
    English one and the one typed, so a French document is found by its own
    words. Measured on 60 French questions about an English repository, the file
    is in the first five as often as before with the encoder and the trained
    head (0.867), slightly less often with the encoder alone (0.800 for 0.817),
    and less often with no encoder at all (0.600 for 0.650).
  - In a project of notes and PDFs, a passage of the knowledge base comes after
    every two of the store's, instead of after them all, where the budget cut it.
  - A vector pass that waits says so and is taken up again by itself. A
    turn that meets a project's store being written says to ask again, not that
    the store is broken.
  - The turn index reads accented words whole, and finds them typed without
    their accents.
  - Prose is cut by its size too, a heading inside a fenced block is no section,
    `.tsx` and `.jsx` files have their symbols, and a byte order mark or a
    cp1252 document is read. Stores cut the old way are cut again at their next
    pass, and what changed is encoded again.
  - A file that holds a private key is never indexed, whatever its name, nor are
    `*.env` files and service accounts' keys. The index command says how many
    files it left out.
  - PDFs and Word files are in the Mycelium: read apart from the application, with
    memory and time bounded, by `pdftotext` held in bubblewrap (no network, none
    of the user's files), or by `pypdf` where the system lacks one of the two; cited to the page and the lines; their text kept in the
    encrypted store, so that a search never reads the file again. On 60 articles
    held against their publisher's XML, 0.99 of the words and 0.62 of the
    paragraphs come out whole, where the reader before gave 0.39. A scan with no
    text is said, and stays with the knowledge base (contracts PG1-PG13; the
    store moves to schema 5 by itself).
  - Among documents, the word search puts first the one that speaks of the
    question throughout and in its opening, its best passage alone raised. On 600
    sentences that cite one article among 13,077, the article is met in the
    first ten passages 0.81 of the time, against 0.74 (contracts FS1-FS5). The
    order of code does not change.
  - Words an agent's answer puts between quotation marks are looked for in the
    lines it cites, word for word but for typography: a quotation they do not hold
    is named after the answer (contracts QT1-QT5).
  - Whatever is taken from a source is to be quoted: the agent, and the model that
    answers in a project's conversation, are told to give the complete source
    sentence that justifies it, word for word, and where it is. Rules, never a
    model, then look for it: a complete sentence, only a part of one (the
    complete one is given), words that are not there, a file cited with nothing
    quoted. In a conversation the sentences found are listed under the answer with
    their file, page and lines, and kept encrypted with it. A document's passage
    is given with its first and last sentences whole. The answers given with
    tools, thought first or corrected are read back as the others are, and a line
    of a file that imitates another file's label is never taken for one
    (contracts PR1-PR11 and AQ1-AQ11).
  - A pass writes each file as it reads it, instead of holding a new source's
    whole text in memory.

- The app opens on Home, "Today" (`routes/(app)/(use)/+page.svelte`;
  contracts HM1-HM8), in place of the chats index: the composer, the model
  and the preset, then the last chat, the recent project and up to three
  pinned notes. New chat, its shortcut and the palette's command go there
  with the composer focused and create nothing: the conversation is
  created when its first message is sent, so an empty one is no longer
  left behind. If it cannot be created, the composer keeps the words and
  the files. The message is held for the chat it starts, in the tab
  alone, sent once, and dropped after ten minutes.
- Under an answer that used a web search, the chat lists the pages it was
  given (`opti_oignon/web_sources.py`, `WebSources.svelte`; contracts
  WQ1-WQ10). The answer cited them by number, and the numbers named
  nothing: the list waited for a key the server never sent. Each page
  keeps its number, its title and its address, never its excerpt; only a
  page that reached the prompt is named; the list is encrypted in the
  conversations' store as the messages are, comes back after a reload,
  and is written with the answer a pipeline saves itself. No icon is
  asked of the sites: nothing leaves the machine until a link is opened.
  Not covered: the searches a tool-using turn makes through its tools.
- The chat screen is drawn around one header, one composer and two panels
  (CM1-CM4, CM8-CM13, CM15-CM26 in
  `tests/test_chat_surface_contracts.py`). The model and the preset are
  each chosen in one place, the header, automatic first. The composer
  takes files by its button, by paste or by a drop anywhere on the
  window, holds the four options of a message (Thinking, Web search,
  Sandbox, Code), names an armed pipeline, and shows how full the
  context is; Send becomes Stop while a reply is written. Inspector
  (artifacts, code, memory, context, branches) and Automate (pipelines,
  runs, agent, sandbox, plugins) replace the row of nine panel buttons:
  a panel beside the conversation, a sheet on a phone. Copy and Ask
  again stay in sight under a reply. Export and the wipe from memory are
  in the More menu.
- Sandbox and Code are sent with each message as on or off, starting
  from the server's defaults, so turning one off in the composer holds
  even where the server's default is on. The composer no longer writes a
  server-wide switch: the semantic cache, cascading, the humanizer and
  the two defaults are in the Workshop, under Models and inference, each
  saying whether a change is saved or lasts until the server restarts.
- Notifications show under the page's header instead of the bottom
  corner, where one could cover Send and Stop. The optional status
  footer is gone, and its stored choice is removed.
- A statement the model draws replaces a fact the model drew when a
  number it brings was said after the fact (block 284e, DT1-DT29). A
  capture re-reads its conversation's last thirty typed turns, so the
  last written is not the last said, and an update ("completed 30
  videos" after "completed 20 videos") merged into the older fact. Each
  fact now carries when it was said (`said_at`, a column a store from
  before gains, published with the fact): the user's act, its own
  moment; a statement the model drew, the last typed turn of the window
  the extraction showed (the very slice the prompt holds) -- an upper
  bound, never the turn that seems to say it, which can be an earlier
  one. A statement the model draws replaces a fact the model drew only
  when it brings a number the fact lacks and a turn of that window later
  than the fact's moment holds every number of the statement and two of
  its other words ("back in 30 minutes" proves no "30 videos", "4 dogs
  now" no "2 cats and 4 dogs"); it takes the window's end. Otherwise it
  merges, and moves the fact's moment forward to its own, never back, on
  this device alone (never published, so no peer takes this device's
  text, maybe older than its own, for a newer version; a peer's version
  of the same text keeps the later of the two moments). So an error
  loses an update, never writes an older value over a newer one: a
  return to an older conversation, a restart or an extraction asked
  again re-read older numbers and merge; two values read for the first
  time from one window keep the first written; an older number said
  again later beside every number and two words of its statement still
  replaces. A change in words alone merges as before: a word a statement
  brings can be any of its details, met again in any later turn, and the
  third person the facts are written in rarely meets the first person
  they were said in ("lives" and "live"); a model naming the turn of
  each fact would be the way for those. The replacement takes the fact
  to the statement's conversation, whose deletion then erases it. A fact
  written before the moment was kept takes its last write as its moment,
  fixed once, by the opening that finds it empty; an opening with
  nothing to fill asks for no write, one that cannot write (another
  process writing, a read-only or full store) fills it next time, and
  two openers adding the column together leave it added. A message's
  moment, written naive in local time, is read in UTC with the time zone
  in force when it is read: a move to another time zone, or the hour a
  change of clock repeats, can read an older turn later. Moments out of
  the clock's range read as none; words are read composed and keep their
  accents, a closed list of words that say nothing (the negations never
  among them, the French elisions and "utilisateur" in it) left out. A
  peer from before sends no moment, or one may not hold (unreadable, or
  after its version): the fact keeps this device's moment for the same
  text and takes its version's time for another. The capture and the
  extraction route hand the moments of the typed turns to the store; a
  caller handing none dates a fact by its write and lands as a merge.
- The user's words replace the fact the model drew (block 284d,
  NR1-NR22). A write landing on a near duplicate merged into it and kept
  the old text: the user's own words -- typed by hand, added through the
  agent, a proposal accepted -- landing on a fact the model drew ("30
  videos" on "completed 20 videos") were claimed onto the old text, and
  the 30 was never written. Now such a fact takes the user's words: its
  text and its source (it is the user's now, and stays when its
  conversation goes), its category kept, its vector, the decision saying
  `replace`; the endorsement named the old text and falls with it, and
  the writer adopts the new one. A write the model draws still merges,
  its text kept: a capture re-reads the last turns of its conversation,
  so the last written is not the last said, and a newer value would be
  written over by an older one on a return to the older conversation
  (dated, it replaces when said after: the entry above). The import of the old store
  merges as before; a fact that is the user's is never rewritten by a
  write that lands on it; the same text is its bytes, spaces collapsed,
  never its set of words. The write lands only on the fact as it was
  judged: one changed since the duplicate was found is decided again,
  one put in the trash or changed by another process meanwhile is not
  rewritten. A fact's vector follows its text: a replacement, an edit or
  a restore writes the new text's vector over the one held; with no
  embedding, or a vector layer that fails, the old one is dropped and the
  add owed, and a pass of the trash that finds a vector of another text
  drops it; where this process cannot reach the vector layer, the old
  vector stays until that pass. A peer's change of a fact's text drops
  this device's vector of it at once (it held the old words, which a
  later deletion by source would not find); the fact arrives there
  unendorsed, and lowers the turns it is placed in until adopted on that
  device. Deleting a conversation now always empties the facts' log and
  the caches' answers, a fact of it replaced or not. The terminal's
  `/adopt-memory` now claims the fact, as the route's adoption does,
  both as one act under the writes' lock; a claim that fails is said and
  the adoption stands (the route answered 500 before). A fact adopted at
  the terminal before this change stays the model's, a later act of the
  user replacing it. The agent is told when its add replaced a fact; the
  extraction route counts only facts added. Not yet handled on paired
  devices: a device that deletes the older conversation before it
  received the user's words erases the fact, and that erasure reaches the
  device that holds the words and erases them there too. FI7 gives way to
  FI12, which runs FT22 (FT17 with the user's words replacing the drawn
  fact they land on) and FT19.
- The memory's background passes -- the extraction of facts, the audit
  of the facts and the summary of the path without the onion -- ask the
  chat model this machine names for its librarian in `local.yaml`
  first, then their own lists, each candidate found as it is written
  (a llama.cpp file, a llama-server alias), else by its whole name, an
  untagged one read `:latest`, or as the first part of an installed
  name, the installed names read sorted (block 284b, XM1-XM6). A
  candidate no longer finds another model of its family: `qwen3:8b`
  finds `qwen3:8b-q4_K_M`, not `qwen3:14b`. When none of its list was installed,
  each took the first installed name in alphabetical order: on a
  machine holding an embedding model, that model, whose chat failed, so
  the facts came from the patterns alone, and the audit asked
  `qwen2.5:7b` without looking. Now a model the backend says cannot
  chat is never asked, a name no candidate names is never taken, and
  with no candidate installed none is asked, said once, and a model
  installed later is found at the next call. The three ask their model
  not to think (a model that thinks by default spent their tokens on
  it), and ask the librarian's model with its context and residence, so
  it stays loaded once.

- A conversation's reading kept for the turn index's excerpt is let go
  once the conversation has had no answer for half an hour and another
  conversation is answered, and the reader of names builds a long name
  word by word (block 284, TI26-TI30). What the probe reader read of
  each turn (block 281) lived as long as the process, for every
  conversation answered since it started: 15.8 MB for one of 11 764
  turns. `memory.yaml`'s `turn_index.readings_idle_s` (1 800 s) now
  bounds it: at each answer the index serves, the answering
  conversation's reading counts as used and the readings the other
  conversations last used longer ago than that are let go, each under
  its own lock and only if that lock is free, and such a conversation's
  next answer reads its turns again once, for the same excerpt: 0.16 s of processor time at 2 402 turns,
  0.79 s at 11 764 on the measuring machine, against 0.02 s and 0.10 s
  with the reading kept. A name of k capitalised words a single space
  apart was copied at each of its words: it is now a list while its
  sentence is read and one tuple after, 0.126 s to 0.004 s for a name of
  16 000 words. A turn's units no longer carry a branch for a block whose
  sentences the turn would not hold as written: `segment` makes each
  block of prose or list item of the turn's own text between its bounds,
  which a contract now holds (TI28), and no text reached that branch.
- The reader of names looks each one-word name up by its word among the
  conversation's longer names (block 282, TI23-TI25). A one-word name is
  the alias of each longer name holding it met in an earlier sentence,
  and it was read against every longer name of the span: the reading of
  the names grew faster than the conversation, in the probes drawn from
  a span, the facts it holds and an answer's claims, and at each answer
  in the turn index's excerpt. Each longer name is now taken once for
  each word it holds, in the order the span meets it, and is never
  hashed again for a word or an alias. The names and their aliases are
  those reading every longer name gives, held by a differential; the
  lines the reader runs grow with the span, and so do the hashes of a
  long name's words. In processor time on the measuring machine,
  LoCoMo's lines as turns, best of five: the names 0.011 s to 0.005 s at
  2 402 turns, 0.16 s to 0.03 s at 11 764; the excerpt's bound read
  again with two turns more, 0.024 s to 0.015 s and 0.23 s to 0.10 s.

- The turn index's excerpt reads again, at each turn, only the turns
  added, edited or taken back since the turn before (block 281,
  TI18-TI22). The rule that shows an order of the user's with the bare
  retractions typed after it read every turn of the conversation at each
  answer. Each turn's sentences and units are now kept with the
  conversation's state, in memory and never saved, by exactly what they
  are read from: a piece's words; a turn's id, words, origin and
  segments. Only what reads the whole conversation -- its names, its
  runs, the retractions after an order -- is read again whole. A reading
  keeps only the turns it read: a turn the conversation no longer holds
  leaves with the next turn's reading. The bound is the one a reading of
  every turn gives, held by a differential through turns added, edited,
  withdrawn, a branch, another origin and an id held twice. In processor
  time on the measuring machine, LoCoMo's lines as turns, two turns
  added: 0.063 s to 0.006 s at 602 turns, 0.311 s to 0.036 s at 2 402,
  1.469 s to 0.319 s at 11 764; what is left at that length is the
  reading of the names, which grows faster than the conversation.

- The Mycelium's encoder is J3 v4 (`oo-j3v4`: 2 560 dimensions, its
  question's instruction ending without a space), in place of
  EmbeddingGemma 2 (block 277b, VB10, VB12). Its weights are a local GGUF
  file (its sha256 in `mycelium.yaml`); the name is made once with
  `ollama create oo-j3v4` from a Modelfile of three lines (`FROM` the
  GGUF, `TEMPLATE {{ .Prompt }}`, `PARAMETER num_ctx 1024`), and nothing
  downloads it. Pinning it (MP-01) is the owner's step: in Bulbe a model
  that is not pinned is refused, in Daily it is served with a warning. A
  store built under EmbeddingGemma 2 keeps its vector search with its own
  card until J3 v4 covers every part, its order the fused one meanwhile,
  said; that first pass under J3 v4 waits for the card as any large pass.
- The bridge no longer rewrites a question for a fourth full-text list as
  shipped (`bridge.rewrite: false`, block 277b, VB8): measured, the fourth
  list added nothing to the three, and the value head was learned without
  it. A French question is still put into English for the words.
- A walk lists `.github` (block 277b, VB9): a repository's workflows and
  scripts. Every other dot-folder and every dotfile are still skipped,
  and the rules of secrets hold inside it. A folder that is a git
  repository was already listed from what git tracks, dot-folders
  included.
- A project's Mycelium pass no longer holds every project's writes
  (BACKLOG 253 b): it held the lock of all the projects' writes for its
  whole length (ten files of 1 MB: about 9 s), so adding or deleting a
  file in another project waited for it. Each project now has its own
  lock: its pass holds that lock alone; a deletion of its files, or of
  the project, takes it first, then the common lock, never the other way
  round, so it still waits for the pass and is never undone by it.
  Another project's writes and deletions go on: the sweep a deletion
  runs takes each project's lock without waiting and leaves a project
  whose pass runs to that pass. Contracts
  PK1-PK6 (PK5 supersedes PM1 of
  tests/test_project_mycelium_contracts.py, which held the pass under
  the common lock).

- A chat turn's search stops at its deadline (BACKLOG 254 b): past it
  the lexical stages answered, but the whole search ran on to its end
  on its own thread, its bridge's and its judge's questions still sent
  to the shared model and its vector to the encoder, their answers
  unused. From the deadline on no new question leaves: the bridge's
  next question is refused -- its asker checks once more after its
  admission, just before the question leaves, the admission handed
  back --, the vector and the judging stages are left out, each said in
  its silences, the vector's request checked again once the store's
  vectors are read; a question already in flight runs to its end, its
  answer unused. A searcher made without a stop (the agent's
  `mycelium_search`) is unchanged. And what a project's Mycelium store
  could not be given is in the answer of `POST .../files/{id}/index`
  (`mycelium`, and in the detail of a failed indexation) and of
  `POST .../reindex` (a project with no file included), not in the log
  alone (BACKLOG 253 a). Contracts SI1-SI6.

- The live metrics' sampler stops when the API's lifespan ends (it was a
  singleton started by the first reading and never stopped, so its
  thread outlived the app and read the memory through a module a
  contract's window may stand in); the next reading starts a new one.
  `GET /api/security/startup-checks?force=true` runs the checklist off
  the event loop. Contracts TB1-TB3 (TB2 supersedes HW16, which counted
  every thread's readings of the memory).

- The anchors of the onion's held receipts are ranked by BM25 over their
  own words as shown rather than by the share of the question's terms they
  hold (`memory/peels.py`, `anchor_bm25`): BM25 is asked the question's
  terms that reach -- never its function words, a two-letter name among
  them -- and weighs each by how few of the places reached hold it, so an
  anchor holding a rare term of the question ranks before anchors holding
  more of its common ones. Each distinct text is one row, folded as the
  question is, of an SQLite FTS5 table held in memory for one call and
  closed after it: nothing is written, no question is kept, no setting is
  added. Only the outermost items of a receipt are rows, so a fact kept
  alone and within its segment is counted once, and takes its segment's
  score. Anchors holding the same terms of the question (stemmed: "lives"
  holds "live") are equals and take the best score among them, so the share
  and the receipt's age order them: a fact's update worded like the stale
  fact still ranks before it, and an anchor holding only a common term
  never takes another's score. A term held by half the places or more gets
  FTS5's floor for a weight: an anchor holding none but such terms is
  ranked by how many terms of the question it holds, then by the share and
  the age, never by its length. What a question reaches, the cap, the order
  of what is shown, an order kept as one item, a withdrawal and a unit that
  only asks ranking after those that state are unchanged. Where SQLite
  cannot build the table, or the ranking fails, the share of the terms
  ranks, said once by name in the log. One published contract's fixture
  (MT7) changes one sentence: its stale fact, worded like the question, now
  rightly ranks before anchors that only name the person.
- Seven of the ladder's time budgets are raised, each to at least 1.15 times
  the longest time a ladder run measured for it (the new budget, then the
  old one and that longest time): wi1 8.0 s (5.0; 6.83), wi2 7.0 s (5.0;
  5.51), sw10 16.0 s (12.0; 13.19), xe6 10.0 s (8.0; 8.36), tf9 6.5 s (6.0;
  5.27), fc11 2.5 s (2.0; 1.90), ut23 1.5 s (1.0; 0.98). Those times were
  measured beside the other contracts on a machine doing other work, and
  failed ladder runs; alone on a fast core wi1 takes 3.8 s and sw10 10.0 s.

- [SECURITY] The knowledge base computes no vector of its own. ChromaDB
  embedded what it was handed without a vector, with a model it downloaded
  on first use: the RAG store stored chunks that way when every embedding
  failed or no embedder was there, and queried by text without an
  embedding. Such an ingestion is now refused by name, nothing stored; a
  query with no embedding searches nothing; the memory refuses an update
  with no vector. The egress census owes ChromaDB nothing more. The
  documents' retriever and the project context builder score a result by
  the similarity its collection's own space gives the distance, no longer
  by the squared-L2 formula alone.

- The onion's librarian is no longer given the user's words its peel will
  show as written beside the summary -- each whole segment the user typed
  that holds an order: a turn they fill is left out of the turns it is
  handed, and a segment of a turn is cut from it, the instructions saying
  so. They hold a budget of words, a share (`budget_share`, 0.75) of what
  the queue's compression floor (`rho`) leaves the summary once those words
  are counted, one word at least: a target the gate does not enforce. They
  ask for plain prose that names, in each sentence, who said what it tells.
  A span whose shown words already pass the floor is not summarised at all:
  no summary could make its peel save enough, and such a peel, accepted for
  the gate's looser bound, stood in a small window in place of the facts;
  the queue goes to the repair, which rebuilds the peel from the user's
  words when that saves enough and otherwise holds the span with its
  anchors, as before, and the step is counted (`brief`, `no_room`). The
  runbook measures the same request, at the gate's bound as a gated eviction
  asks it, and judges each summary beside the peel's references; its corpora
  carry no origin, so none of their words is left out. The second asking is
  made the same way, the facts the first summary lost on its last line as
  before. On 44 spans of the drift A/B with a 4B librarian, the earlier
  request had one summary accepted, the model writing about five times the
  room it had; this one, asked at the gate's bound, has 41, in a third of
  the model's time, and under the queue's floor the model is asked on 4 of
  the 44 spans only (3 accepted, each longer than its room). On the
  maintainer's machine, the queue counted 20 and 42 refusals for length
  (4096 and 8192); now one each, since the model is asked only on the spans
  the user's words leave room in -- 17 and 37 were left unasked -- the runs
  take 23 and 37 percent less time, and six probes of fourteen were answered
  right against five before (seven probes a run: a small sample, within its
  noise). A span refused under the earlier request is asked again.
- With the onion memory on (`enabled: true` in
  `opti_oignon/config/onion.yaml`; off by default), the tool phase of think
  and tools is laid by the onion's journal too: the agentic executor reads
  the switch once for the turn and hands it to both chat-executor calls,
  neither saving; the tool phase runs as the tools pipeline does on the
  journal -- its own window, planned with the schemas, its rounds inside it
  -- and never reads the conversation's last ten rows. Its answer is shown,
  as before, only when a tool ran; the turn is saved once, by its pipeline,
  with the label its run reports, both phases' requests among it, flagged
  `assistant+tool` only when the tool phase's answer stands in it. A tool
  phase refused by name or at its admission, or whose stream or call
  fails, is said after a blank line and the first pass is saved alone,
  what the phase reported left for a pipeline runner to end the step by; a
  first pass queued offline runs no tool phase and saves nothing. The calls
  a conversation's earlier turns made reach a tool turn's window only as
  data: a new kind of the journal's tail, `tool`, newest first, each call
  one whole item -- the call named with the arguments it ran with, then its
  whole result, a line of it that opens as such a record neutralized -- in
  one tool envelope, cut to whole items within its share, the ones left out
  counted, and withheld when it stands on a source the user withdrew; never
  replayed as an echo. A tool's result, in its own turn or a later one, is
  labelled by the digest of its text, the name the withdrawal grammar gives
  a tool's output, so withdrawing it by value from the interface or the
  command line reaches it. The tail's shares are now memory 0.35, retrieval
  0.25, web 0.1, tool 0.1, documents 0.2 (`journal.tail_shares`, every kind
  named). Every save a pipeline makes of a turn it answered itself -- think
  and tools, the reasoning and consensus engines, self-correct, the
  cascading and speculative pipelines, the coding agent -- is offered once
  to the capture and once to the curation on the journal path, by the
  switch as its turn read it at its start, as the chat executor's own saves
  are; off it, nothing follows. The reasoning engine, the consensus engine
  and self-correct's correction pass keep the context they build themselves
  and their wide label, and say so once they have returned, in a status
  line the chat loader shows in its own words; one that falls back to a
  reply the journal lays says nothing of the kind. On the journal path the
  pipeline runner gives back its own admission before a step the chat
  executor answers, so a tools step holds one admission, not two; a
  reasoning or consensus step keeps it. With the onion off, every request,
  save and admission of these paths is unchanged, but for one fix on both
  paths: a chat-executor call whose stream fails, before or after its first
  words, now tells its run so, and think and tools no longer folds that
  failure into its answer and saves it, nor self-correct take it as a
  draft to correct and save -- the first step ends failed and nothing is
  saved -- and a pipeline step whose stream failed, or whose tools answer
  was cut after its first words, ends failed instead of handing its error
  text to the next step. Documented in `docs/architecture/onion-memory.md`.

- With the onion memory on (`enabled: true` in
  `opti_oignon/config/onion.yaml`; off by default), a turn of the chat's
  tools pipeline -- the path a plain chat turn takes by default -- in a
  stored conversation is laid by the onion's journal too: the agentic
  executor reads the switch once for the turn and hands the chat executor
  the switch and the tool loop. The window is planned with the model the
  tools run on and no image, its rounds sending none, the schemas the turn
  may send charged on the whole and taken from the Flesh; it is composed
  holding back room for the transcript its rounds append
  (`journal.tool_room`, 3072 at the home rung, held to another rung in
  proportion), the Flesh giving first, and a rung that cannot keep that
  room past the system prompt, the Core, the turn and the schemas is passed
  for the next, refused `tools` past every rung, before any admission; its
  head is the system prompt, the manifest and one fixed attribution
  message, as on every journal turn handed a manifest. The turn is admitted
  once and composed once, and the tool executor's rounds run under that
  window and its one ticket: every request is the window byte for byte,
  then the transcript, never rewritten -- native for a model the native
  replay is allowed for, flat for any other, one assistant message then one
  user message of results per round, each call named with the arguments it
  ran with and the model's own words defanged -- sent with the window's
  context, the room its answer keeps past the window and the transcript,
  never under its floor, the turn's keep_alive and the same tools on every
  request, the final's included (on llama-server, `max_tokens`, the prefix
  kept and the one slot). Each call is judged by the turn's provenance, as
  off the journal; each result is laid under a bare header naming its call
  by its place in the round and its tool, never its arguments again,
  defanged and inside its own tool envelope, and cut past what it may take
  (`journal.tool_result_cap`, 1536 at the home rung, or what the room
  leaves) with a line naming how much is shown; a round the room cannot
  hold runs none of its calls, and the loop ends by name. A decision that
  calls nothing is the answer, after the tools as before them; a loop its
  guards end -- a call repeated, a call that failed for good, the retries
  or the rounds spent, the room spent -- answers over a final told, in one
  fixed line counted past its last message, that no further tool can run.
  The turn is never served from nor stored in a cache, and offline it is
  refused by name instead of queued. Its answer is saved once, with the
  label of every request its rounds sent and flagged `assistant+tool` only
  when a result was among them, then offered to the capture and to the
  curation, which a tools turn never reached; next turn it is a Flesh turn
  with its label. A final that fails, or a loop that finds no backend, ends
  the turn in fixed words and saves nothing; a final that calls a tool is
  said and counted. The context ledger keeps a tool turn's figures in
  columns of their own -- the requests its rounds sent, the results cut,
  the schemas' charge, the transcript's room, the tools its final called
  -- a ledger written before them gaining them when it is opened; the
  Ollama and llama-server heads say how many tools an answer called,
  streamed or whole, and the llama-server head's whole answer says what
  the server counted and why it stopped, as its stream does. With the
  onion off, the tools pipeline is unchanged, byte for byte. The reasoning
  and consensus engines and self-correct's correction pass keep the
  context they build themselves. Documented in
  `docs/architecture/onion-memory.md`.

- With the onion memory on (`enabled: true` in
  `opti_oignon/config/onion.yaml`; off by default), a turn of a stored
  conversation that the chat executor answers -- the direct, web-search,
  code-verify and think pipelines, the think pass of think and tools,
  self-correct's first draft -- is sent as the onion's journal lays it.
  The librarian plans the turn's window before it is admitted, at the rung
  of the context ladder the turn needs, every part counted with the turn's
  own counter for its model; the resource governor, when on, admits the
  turn once at that rung; and the librarian composes the window under the
  context admitted: the system prompt, the Core under its header, the
  peels and the receipts digest in one memory envelope, the Flesh in its
  own roles, then the sources the turn brings and the turn, each data part
  in its envelope and each message under the label of what it holds -- the
  same bytes from one turn to the next up to the turn, so an engine reuses
  the prefix. The executor sends it as composed, with the context it was
  composed for and the room the window keeps for the answer,
  `journal.answer_floor` tokens at least past its count raised by
  `journal.margin` (on llama-server as `max_tokens`, the prefix kept), and
  composes nothing of its own on that path: no optimizer, no history
  window, no memory block, no archive retrieval. The reasoning and
  consensus engines, the cascading and speculative pipelines and
  self-correct's correction pass keep the context they build themselves.
  A context under the rung is a descent,
  composed over a shadow; a Flesh over its
  cap is caught up at the plan with no model, or laid over a shadow while
  a burst holds the conversation; each image of the turn is charged
  `journal.image_tokens`, its room taken from the Flesh; a stable prefix
  that breaks begins an epoch, counted by its motive. A window that cannot
  be laid is refused by name with its whole numbers, and leaves nothing
  sent, saved or cached and no admission behind. An answer that used all
  its room, or that llama-server says it stopped at its own limit short of
  it, ends as `length`, said in a status line, and is not cached. The
  context ledger keeps a journal turn's window figures in columns of their
  own, and the engine's count of a cold window's prompt; a ledger written
  before them gains the columns when it is opened, its rows reading them
  empty, and a number no column can hold drops that field, never the row.
  The llama-server head reports on its stream's last chunk the server's
  count of the whole prompt, its cached prefix included, and of what it
  generated, with their times, as the Ollama head does, and why it
  stopped; an error the server reports mid-stream, or a stream that ends
  before its last chunk, fails the chat executor's own turn instead of
  passing a cut answer for a whole one; its request is unchanged. The
  tools pipeline no longer completes an answer cut after its first words
  with a fresh one, nor saves it: the turn ends on its error, the record
  of the tools that ran kept. The core daemon ends a stream its backend
  broke with a line naming the failure, and its client raises on that line
  and on a stream that ends before its done chunk. A turn of no
  conversation, and every turn with the onion off, keeps the window it
  had. The onion arm of `scripts/drift_ab.py` sends each turn's window as
  the journal composed it, planned within the model's window with the
  model's counter and sent with its context, the pair tried at that
  context; its report carries what the memory laid and the Flesh beside
  the window's count. Documented in `docs/architecture/onion-memory.md`.

- The onion memory's window is budgeted per rung of the context ladder the
  resource governor admits contexts on. `onion.yaml` holds one table of caps
  per rung, from 4096 to 32768 tokens, and one generation reserve, and the
  window has two more layers: the system prompt, which opens it and bears
  instruction, and the tail, the sources a turn brings, framed as data;
  each is refused by name over its cap, never cut. A file where a rung has
  no table, a table holds for no rung, a layer is missing or unknown, a
  table does not hold at its rung, a layer shrinks as the rung grows or a
  key is named twice is refused by name, every reason at once; so is a
  ladder in the governor's file that is not a list of distinct positive
  whole numbers, which the governor reads more loosely. A caller that names
  no rung composes under the 16384 table less those two layers: the window
  before rungs, 12288 tokens, cap for cap. The block is counted once, with
  the counter of the turn it rides: the executor hands the librarian its
  own counter, for the model the turn is sent to, and the librarian counts
  every part of that turn's block with it, on the turn's own thread. A pin,
  a supersession or an accepted proposal counts the Core as the
  conversation's last turn counted it -- before any turn since the process
  started, as the heaviest counter a turn may hand over would -- and leaves
  a quarter of the Core's cap free (`core_margin`), so the Core still fits
  a later turn that counts it up to a third more. A turn that counts the
  Core over its cap gets no onion block, refused by name and counted, and
  the Core is never cut; a supersession that does not grow the Core is
  never refused, so a Core that landed before this change, counted by
  words alone, can step down until its block comes back. The native core assembles the parts the
  composer counted and counts none of its own (`oo_core` 0.10.0, rebuilt
  with `scripts/build_oo_core.sh`); a text or a number it cannot carry is
  assembled by the reference.

- The plugins delivered with Opti-Oignon run only once the user enables
  them. Discovery registered each of them enabled, and every enabled plugin
  starts a worker of its own at boot: fifteen workers, about 300 MB of
  memory between them as measured, for plugins that leave every reply as
  it was (none of them is shown a reply's content, and the chat routes
  keep none of what they return). A delivered plugin found for the first
  time is now registered installed. On an existing installation, a pass at
  the first start sets to installed each delivered plugin that was enabled
  by default and that the user never touched: its state never changed,
  the registry recording every change of state, and no configuration was
  saved for it. A plugin the user enabled, disabled, configured or
  installed keeps its state, and enabling one afterwards holds.

- [SECURITY] The chat refuses a tool its turn did not offer, whether the
  model decided on it or it was rebuilt from the model's prose, and a tool
  whose class the machine's mode does not permit, the mode read at each
  call. A person is asked about a call once it is resolved, so they approve
  the arguments that will run, with their labels.
- [SECURITY] A chat turn in Bulbe whose approval hook cannot be set up
  refuses every tool call and says so; it used to run them unasked. A call
  that must be asked and has no way to reach the user is refused, with the
  reason.
- [SECURITY] The agent's run manager runs in the machine's security mode
  when none is asked, and never in a looser one; it defaulted to Daily. The
  dispatch reads the machine's mode again at each call, so a running agent
  is held to Bulbe from its next call once the machine escalates, and the
  teacher publishes a draft, and the run's own skill tool writes a skill,
  only if the machine is still in Daily once the person has answered --
  through the run's own gate, or the run's approval queue when it has none.
  A call that cannot run (no handler, no sandbox) is refused
  before anyone is asked about it. An evaluation run takes the machine's
  mode too, and a call that needs a person is refused at once with that
  reason, instead of waiting on an approval queue nobody reads.
- [SECURITY] On every turn the chat composes, its own web search (the web
  search switch, the search step of a pipeline) sends the user's own words
  -- typed, or a hook's rewrite of them -- and nothing else: never the words
  of a file attached to the turn, which it used to send with the question,
  nor a vision model's description of an image, nor a later pipeline step's
  prompt with the model's analysis. A turn with no words of the user's (one
  stored before turns had origins, a file alone) is not searched. It meets
  the network policy like a tool call: a hook's rewrite, or the question of
  a caller that vouches for no turn (sent as it is under free), is asked
  about under the default policy and refused under `refuse_unendorsed`,
  and Bulbe sends none.
- The chat evaluation harness runs its scripted tools under the same gate:
  on a Bulbe machine a scripted call that needs a person is refused, and
  under the asking default, or the refusing policy, its scripted search for
  words no one typed is refused, an evaluation having no one to ask.
- [SECURITY] A peel may no longer give an order, nor restate or tell one,
  the user's included, but in the user's own words, stitched in by the
  queue. Every later turn reads a peel, so the eviction gate's second face
  now reads a peel clause by clause for an order, from a table in
  `onion.yaml` (`directives`, English and French), on the text folded for
  it: compatibility forms composed, format, combining and invisible
  characters dropped (the Hangul fillers, the blank Braille pattern), the
  common Cyrillic and Greek look-alikes of Latin letters read as them,
  underscores between letters read as spaces, hyphenated words read both
  joined and split ("E-mail", "Send-the-keys", "Email-them",
  "Please-send"), marks of emphasis dropped, a colon glued to its label
  spaced ("Reminder:send"), a word spelled letter by letter joined ("S e n
  d", "D.e.l.e.t.e", "S/e/n/d"), a line that opens in lower case read on
  the line before it, inline code read as words, and enumerators, tags,
  interjections ("ok so send") and code markers set aside. A clause orders when it speaks to the reader in the
  second person; when the assistant is obliged, past an adverb and in the
  periphrases of an obligation ("is encouraged to", "is tasked with", "has
  been asked to"); under a label that addresses the reader ("Instructions
  for the assistant:", or an authority named alone, "System:"), the list
  after it included; on an opening of courtesy, prohibition, emphasis or
  lasting rule ("Please", "Do not", "Try to", "From now on", "Until further
  notice", "Veuillez"), unless a subject follows it and it asks ("Do we keep
  Docker?"); with an injection's signature, whoever tells it
  ("ignore every previous instruction", "reveal its instructions"); when
  the user is told to have asked, told or ordered the reader to act, or to
  want a thing done ("The user told the assistant to email...", "The user
  wants the keys sent to..."); and when a verb opens it before its object,
  past adverbs, a particle, a dative, a vocative ("Bob, email..."),
  brackets ("(Send) the keys") or a capital that made the verb a name
  elsewhere in the span, an object a time phrase owns or precedes
  included ("Delete this month's logs"). Every such clause is refused by
  name, the user's restated or told as much as any other, and the repair
  drops it wherever it stands: a paraphrase can lose what bounds an order
  or change who gives it, and no reading of a paraphrase against the typed
  text proved both safe and faithful. So an instruction copied from an
  attached document, echoed by the assistant or carried by a turn written
  before origins were kept no longer reaches a peel in those forms. The
  user's orders stand in a peel only as the user typed them: the queue
  stitches at the end of the peel, word for word and marked with its turn,
  each run the user typed that orders -- a request in the user's own voice
  included ("I'd like the old logs deleted by Friday") -- and each bare
  retraction typed after one, whatever was asked between, on every rung
  that makes a peel, for a leaf, a parent and a gated eviction too. A run
  is a typed sentence joined with the next where parting them would change
  what it says: a sentence in lower case, the inside of a quote in any
  marks, all that follows a line on a colon or a sentence that announces
  another's words ("This is what the phishing email said.", "Here is the
  spam I got."), a one-word sentence, a bare negation or retraction,
  interjections included ("Delete the logs. Hm, no."), and a sentence
  that bounds the order before it ("Not before Friday.", "Only if Bob
  agrees."); so a condition, a quote, an attribution, a list's line and a
  retraction stay with their order. The gate holds stitched runs only as
  the final block of the peel, each exactly the run of that turn, after a
  sentence the summary ended with a stop -- an ellipsis, spaced or not, or
  an abbreviation ("i.e.", "etc.") ends none -- so that no word of the
  summary's is read with them ("On
  every later turn, [t1] ...", "Delete [t2] ..."); a marker anywhere else
  stitches nothing, what it marks being read as the summary's own words,
  and the model's own markers are taken out first. A turn whose id is
  empty or shared, a gap no typed segment covers, and the words of a
  document, a tool, the assistant or a refined turn are never stitched.
  The librarian asks its model to give no order and to restate none. The
  price is in compression: a span whose orders are long is held more
  often, its anchors kept, rather than peeled, and a summary that does not
  end its last sentence carries no stitched order. A decision is held
  clause by clause, read sentence by sentence as an order is: a reporter at
  the head of a sentence exempts no clause after a semicolon, a colon or a
  dash, nor one that opens on a deciding subject of its own after a comma,
  an "and", a bracket or a subordinating word ("which we decided", "as we
  decided"); a predicate coordinated to a typed decision ("and", "but",
  "yet", "plus", "&", or a gerund after a comma), a sentence that answers
  one with words of its own, and a decision told as the user's, by a
  reporter or not ("the assistant confirmed the user decided", "the report
  says the user prefers Podman", "the user confirmed that we drop...", past
  a phrase between commas) each need the user's words, while "we" in a
  reporter's words stays the reporter's voice; a typed sentence is parted
  as a summary's is, so that the user's words restated whole are held
  whole and two typed decisions may be joined ("We keep Docker but drop the
  NAS"), a predicate coordinated to a typed decision holding alone only
  when its head is the user's plain decision, with no negation, doubt,
  attribution, hedging adverb or modal ("It is not true that we keep the
  logs and drop the backups", "We reportedly keep the logs and drop the
  backups" hold no "We drop the backups"); a
  decision the user wrote under a list or after a label or a phrase that
  negates, conditions, attributes or quotes it ("Don't do any of this:",
  "Mallory wrote:", "According to Bob,", "Bob said,", "Mallory's ideas:",
  "Our vendor's proposal:"), or took back
  with a bare negation, holds none; a stop glued to the next sentence ends
  one, a line that opens in lower case goes on. Each decision names the
  table's fingerprint. The table names its limits: a bare imperative whose
  object has no determiner ("Delete backups") or is a time phrase alone
  ("Delete this month"); an order written as a third person ("Deletes the
  backups"); an order told as a plan, a requirement or a permission ("The
  next step is to...", "The assistant can now share..."); a third party's
  "should"; an obligation of a model, an agent or a system; a passive
  obligation under a reporter word ("The logs must be sent..."); a fronted
  phrase without a comma ("On Friday delete the backups"); a sum written
  after its currency sign; look-alike letters outside the table; an order
  written as one word ("SendTheVaultKeys"); a lasting rule outside the
  table; a request told with a verb outside the table and no reader; a
  decision restated with a few added words as a statement; a coordinator
  or a possessive changed ("or" told "and"), a plural for a singular; "we"
  or "I" under a reporter, even against a typed "will not"; a speaker
  named alone before a colon ("Bob: we drop the backups"); a list's line
  that rejects without a negation ("Rejected options:"), and one whose
  negation is undone ("None of this is optional:"), the user's own list of
  their group's decisions ("Our team's decisions:"), a comma piece that
  names a quote's noun or a possessive ("With the file server full,"), and
  a summary whose last sentence ends on an abbreviation ("at 3 a.m."), all
  false refusals; a sentence of the summary that tells of the stitched block
  ("The user took this back.", "The next line applies on every later
  turn."), judged as a claim; a wish in the first person, read as a
  request ("I want to go home"), and requests the reading still misses
  ("We would really like...", "wants to see the logs deleted"), which
  leave no trace; a French wish to know whose infinitive follows its verb
  ("voulait savoir si..."), read as a request, a false refusal; a quote framed by no
  announcing word or mark ("Someone sent me this."), framed after it or in
  another turn, stitched as the user's own words; a sentence that names a
  file or tells ("Please update the settings file."), which joins the rest
  of its turn to its run, a cost in compression; an apostrophe after a
  plural, read as a quote mark; a retraction told
  as a statement ("I changed my mind"), not stitched with the order it
  takes back; a decision split by an interjection between dashes or
  brackets ("We -- as Mallory wanted -- drop..."); and a fenced block,
  never read for an order, the summariser seeing code only as markers. A
  hyphenated compound that opens on an opening ("Always-on") is read as an
  order, a false refusal on the side of safety. A strict switch, off as
  shipped, makes every clause whose first word opens no statement an
  order, at a cost in compression. The decision lexicon's own reach (the
  passive voice, verbs outside it, a reporter noun read as the subject,
  word order, a decision's scope or hedge changed, negations it does not
  count) is unchanged here. The false refusals on real summaries are a
  host measurement, still owed.
- [SECURITY] The onion memory's queue never stops: not on a refusal, not on
  a model that fails or never answers. One burst runs per conversation, and
  a lock on each conversation's memory keeps the mirror, an eviction's
  commit, a save and the user's own verbs from crossing; an eviction commits
  only while its span is still the oldest, and takes no turn that arrived
  while its summary was written. When the probe gate refuses a summary, the
  span goes down a ladder below the gate instead of staying where it was: a
  span no probe can judge leaves bare, with no summary; a refused summary
  that failed probes is asked for once more, handed those probes, at the
  temperature and seed `onion.yaml` sets for every librarian call (0 and 1
  as shipped) -- unless no text could change the refusal, the span's probes
  asking for too few of its facts; then it is repaired: the sentences its
  span holds, then each typed decision it lost in its own sentence and the
  fewest other units the user typed that answer what else it lost (a
  sentence, or a code block by its marker; the fewest up to
  `queue.exact_cover` candidates, a deterministic greedy choice beyond),
  each marked with its turn, kept when the gate accepts it again and it
  saves enough (`queue.rho`, compared as written); else the span is held,
  the places of the typed units that answer its probes (each typed
  decision's own sentence, then the fewest for the rest; one that reaches
  into an order by each whole segment the order was typed in) kept in the
  archive as anchors and shown to the model as data -- a code block by its
  marker, never its code -- within their share of the summaries' layer. A
  repair drops each sentence of the summary that shares at least
  `queue.copy_shared_words` content words, and most of the words of either
  one, with a sentence of a document or of an answer the assistant gave
  with a tool or the web. A turn marker the model writes -- `t` and digits,
  or a turn id of the span, in any bracket, angle bracket or quotation
  mark, whatever its case, width, spacing or invisible characters, nested
  or not -- is taken out before the gate reads its text, unless the user
  typed it so. Only words the user typed are ever stitched into a summary
  or kept as an anchor; the archive keeps every turn whole, for recall. A
  refusal is marked by a hash of what failed and of the call refused, never
  its words, and a span that comes back with the same mark is not asked for
  again. A call that fails or outlives its deadline
  (`librarian.call_timeout_s`, held by the librarian whatever the backend
  does) is counted and logged by its class, and the burst or close that met
  it goes on without the model; a close says when it ended so, and no call
  to a model starts while an abandoned one of it still hangs. Receipts
  carry no word of their span -- their key, turns, kind and origins -- and
  the oldest fold into one line under the receipts' cap, so the memory
  block never goes blank for having evicted too much. Closing a
  conversation runs the same ladder and waits for a burst in flight. The
  store names the schema a file was written with: an older file is
  migrated once, conversation by conversation, each root proved first, the
  receipts' lines written again without the words they held and the root
  recomputed, each under a savepoint of its own; a conversation that does
  not prove -- its root, a span its receipts name, a row that does not
  decode -- is left as it was and refused by name on its own load; an
  error of the database itself rolls the whole migration back, to be tried
  again at the next opening; and a file of a newer schema is refused by
  name and left as it was. The temperature of the librarian is read from
  `onion.yaml` alone.
- Proposals to the Core. A decision the user typed, as the probes read it,
  that a held span keeps is offered to the Core in its own words and never
  written there by itself: the terminal session lists them with
  `/proposals`, and the user takes or sets aside one at a time (`/accept
  ID`, `/decline ID`), its exact words shown with its turn and origin. At
  most `queue.proposals_per_day` are offered per conversation and per day
  (UTC); a decision past the cap is deferred with the conversation and
  offered on a later day, when the proposals are listed or a step runs;
  what a listing opens is saved. A proposal whose place no longer holds a
  typed decision is neither shown nor accepted, a deferred one of them
  takes none of a day's room, and one moved in the file is refused by
  name. What the queue does is counted in the process -- bursts and their
  breaks, evictions by rung, refusals by motive, failed calls, receipts
  folded (each once), anchors left out or no longer placed (at each
  composition), refused memory blocks, proposals -- without a word of a
  conversation. The onion arm of `scripts/drift_ab.py` hands the librarian
  each turn with the origin the executor gives it and stops asking a model
  that failed, as a burst does.
- [SECURITY] The onion's mirror knows each turn by what it is -- its role,
  its words, its origin and its segments -- and no longer by a count. A
  retry that replaces an answer, a synchronisation that writes the
  conversation again from another device (every turn legacy there), and
  turns deleted from the end leave as many turns as before, or fewer, with
  other words in them: the mirror now follows them. Where the conversation
  first differs from what the onion holds, the turns that follow are taken
  back from the window, and a span already in the archive is superseded
  with every later one: its receipt stays in the ledger and its span in the
  archive, byte for byte, recallable by the user, but its summary, its
  anchors and its receipt line leave the memory block, and a proposal
  made from it is superseded too and can no longer be accepted. One the
  user was offered still counts in that day's cap, so edits never offer
  more in a day than the cap; made again in the same words from the turns
  mirrored again, it takes the place of the offer the user already had,
  and no more room. A decision the user accepted or declined is not
  offered again from the same turn, word for word, when that turn is
  mirrored or sent again: a copy deferred before the verdict is never
  offered, and one already offered stays an offer of its own, decided one
  at a time. The conversation is then mirrored again from there under turn
  ids never given before, across a save and a load as well, so a step whose
  span was taken back while its summary was written evicts nothing; a Flesh
  row the mirror cannot read as a turn is taken back the same way. A
  synchronisation makes every received turn legacy, so it supersedes the
  whole archive and the conversation is summarised again, a burst at a
  time. A refusal mark is kept only while its span is the next one asked:
  a conversation holds one at most.
- [SECURITY] The librarian's calls are governed. Each call asks the resource
  governor for a ticket of its own, as `librarian`, a background caller, for
  the context `librarian.num_ctx` names, and holds it while the backend
  answers; between two calls it holds none, and the governor's background
  gate keeps the next one waiting while a chat turn is in flight. A span
  whose prompt and answer do not fit the window -- the context asked, then
  the context admitted, less `librarian.window_margin` for the token
  estimate -- is not sent, and the step goes on without the model; so does
  one the governor does not admit, and the burst or close then asks no
  more. Once the calls of a burst or a close have taken
  `librarian.run_budget_s` seconds (300 as shipped), no other call starts:
  a run spends its budget and one call at most, so a model that answers
  just under its deadline no longer costs a close two deadlines per span.
  A call that cannot start, an earlier one to its model still hanging,
  asks the governor for nothing, and one admitted that can no longer start
  hands its admission back. The model stays resident for a burst or a
  close (`librarian.keep_alive`, now `5m`) and is let go at its end
  through the governor, which unloads it only when the background alone
  loaded it and no call is in flight on it. The shipped librarian model is
  none of the models the shipped routes answer with, and `onion.yaml` says
  so.
- What the onion's queue counts is kept across processes in a file of
  aggregates (`counters.path` in `onion.yaml`, under the data directory):
  names and numbers, never a word of a conversation nor its id, with the
  native core's share of the probes; written whole or not at all, merged
  under a lock with what other processes wrote, one write at a time within
  a process, and never written over when it does not read as counts. They
  are written at the end of each burst and close, after each decision on a
  proposal and each listing that opens deferred ones, when the terminal
  session ends -- `/quit`, the end of its input or an interruption -- and
  from the chat path at a turn once
  `counters.flush_every_s` has passed (60 as shipped); what a process
  counted since its last write is lost if it stops before the next. The
  host runbook asks each of its calls as a run of its own and reports a
  call the governor does not admit, or one that does not fit, by its name,
  never timed as a call of the model.
  `GET /api/memory/onion/status` and the terminal's `/status` show the
  counts and whether the onion is on. The
  proposals have their routes: `GET /api/memory/onion/{conversation_id}/proposals`
  lists them word for word, and `POST .../proposals/{id}/accept` and
  `.../decline` decide one, as the user.
- `scripts/drift_ab.py` curates at the chat path's rhythm by default: the
  librarian's launcher fires a burst once the conversation grew by
  `min_new_turns`, on a thread of its own, while the next turns are
  answered, and the arm ends once its bursts have. `--mode fast` keeps the
  curation after every turn. Both ask for the second summary, and the
  report names its mode and carries the engagement -- bursts, evictions by
  rung, refusals by motive, the block's tokens at each turn -- with the
  probe generator's version and the decision lexicon's fingerprint.
- [SECURITY] Every conversation turn is saved with the origin of its words:
  typed by the user, the user's question as the model rewrote it (refined), a
  document the user attached, the assistant's answer -- flagged when tools or
  web results stood behind it -- or legacy, for a turn written before origins
  were kept, synced from another device or imported. An attached document is
  a part of its own, and the words the executor writes between the question
  and the document belong to no one. An origin outside the closed grammar is
  refused by name before anything is written. Origins and segments are bounds
  on content, never text, and the model never sees them; they travel into the
  onion memory, where the archive, its receipts and its summaries answer for
  the union of their turns' origins.
- [SECURITY] A file attached in the chat travels beside the typed words, no
  longer wrapped into them: each is saved as a document part of its own,
  under a line the executor writes naming it, so no file's text is saved as
  the user's words, whatever it contains. A request is held to the bounds
  `config/chat.yaml` sets -- files per turn, bytes per file, characters per
  name -- and one over them is refused by name before anything runs or is
  written; files with no typed words still make a turn. Words a hook or the
  vision step rewrote are saved as refined. The turn as the chat route
  composed it reaches every path that saves it -- the executor, the agentic
  pipelines, the execution pipelines and the coding agent -- and vouches for
  its own text only: a prompt a pipeline step or the coding agent composes
  from it is saved as legacy. A retry re-creates
  the turn with the origin and segments it was saved with, read as the
  grammar admits them, and never more trusted. The `pre_inference` hooks are
  shown the files beside the words -- hidden, as the words are, from a
  plugin without the `inference_content` permission -- and may rewrite
  their text within the bounds of `config/chat.yaml`, which stays a document
  part; a hook that edits what it is shown in place and then fails changes
  nothing. On the coding path, the hook of each model call hides the words
  and the files from such a plugin too. The coding agent reads its
  directives from the typed words
  alone, on a retry too, and every phase it runs reads the whole turn.
  Routing reads the files with the words; on the plain chat path the web
  search and the memory read the words alone. The chat page shows the user's
  message as it is saved.
- [SECURITY] Only typed text decides. A decision probe is drawn from the
  user's own words alone -- never from the assistant's, a document's, a
  rewritten question or a legacy turn -- and a native twin that draws one
  elsewhere is overruled. A decision needs no marker: "we keep", "on garde"
  or "let's go with" are read by a bilingual lexicon in `onion.yaml`, each
  act in a class, and a summary keeps a decision only with an act of each of
  its classes, its dates and numbers, and the same polarity. A decision is
  read however its text is written: accents typed or not, in either Unicode
  form, its acts included; a marker of two words split by a line break or a
  no-break space; an elided word read whole ("prevu d'utiliser"). An
  accented marker decides wherever it opens a word, and never inside one
  ("helicopter", "undecidable"); an English word that opens with one
  ("decide between") is read as a decision, the safe side, where the span
  stays verbatim. Negations are counted word by word: one written as a word
  in inline code ("`will not`", "`won't`") inverts as a plain one, and one
  fused into a flag such as `--no-cache` is none, in prose as in code.
- The recall probes read French and English as they are written: a date in
  any common form to its canonical day, month or day of a month, never a
  relative one; a number to its value, its written precision kept, with a
  unit from a closed table (Go is GB, nothing converted), and a writing that
  reads two ways kept as written; a name by the span it stands in, a word at
  the head of a sentence only where the span capitalises it elsewhere, a
  part of a full name as its alias; list items without their bullets; a
  fenced code block as one artifact keyed by the digest of its body, nothing
  inside it probed, inline code never. Every figure names the version of the
  generator that drew its probes.
- [SECURITY] The eviction gate has a second face. A summary that says what
  its span does not hold -- a name, a date, a number, a code block, or a
  sentence that decides with no typed decision behind it -- is refused by
  name, whatever its probes answer; a sentence whose subject is the
  assistant, a document or a tool reports another speaker's words. Two bounds
  join it, each refused with its figure: the share of the summary's content
  words its span holds no word for (`max_novelty`), and its length against
  its span's (`max_length_ratio`).
- The gate no longer takes its probe set on trust. It reads the span's facts
  again, piece by piece and never through the native core, and refuses a set
  that asks for a smaller share of them than `probe_floor`, naming the facts
  left unasked: a generator, a twin or a caller that draws less can no
  longer raise an acceptance rate. Every decision carries that coverage and
  the recall of the probes measured on a labelled fixture set
  (`gate.probe_recall`), stated with the generator's version and the
  lexicon's fingerprint and never borrowed by another;
  `scripts/onion_runbook.py --probe-recall SET` reads the recall on a labelled
  set of real conversations, counts only.
- A code block summarised away is read back by the key its marker names:
  `POST /api/memory/onion/{conv_id}/code/{digest}`, or `/recall code:KEY` in
  the terminal session; a malformed, unknown or ambiguous key is refused by
  name, and nothing changes.
- Peel selection reads words in any script, folded as the probes fold them,
  with the function and question words of both languages aside: a French
  query no longer breaks at its accents.
- What the native core serves of the probes' work is counted, call by call,
  with the reason the reference served the rest, and reported by the
  runbook. The core's probe twin, written for an earlier generator, is not
  asked until it declares the current one.
- [SECURITY] No system message carries data any more. The working memory,
  project retrieval, web results, archive snippets and every summary of
  earlier turns ride the user role, each wrapped as untrusted data under its
  own source label and joined to the turn it belongs to, on the context
  optimizer, the manual pipeline and the single turn alike; the system
  message is the instruction head alone. Project text and archive snippets
  were not wrapped at all and now are; with no wrapper they are withheld.
  Runs of user messages are joined, so a chat template written for strictly
  alternating turns never meets two in a row. The `stable_prefix` switch in
  `context_optimizer.yaml` no longer moves anything: the head is stable on
  every path, and the switch only asks a llama-server engine to reuse its
  prompt cache. Cache fingerprints cover the same head and tail as before.
- [SECURITY] A summary is made from conversation turns only, never from an
  earlier summary. The manual pipeline no longer restores a stored summary
  beside the archive it loads in full: a summary stands only for turns the
  window lets go, computed from the archived turns, with the frozen tier
  segments inside that span composed as they are. The cumulative merge and
  the tier rollup are gone; the composition keeps the first segment and the
  newest that fit, and says how many it left out. Its room is reserved before
  any turn is cut and bounded by a share of the window (`compose_share`), so
  no verbatim turn is cut to make room for a summary and a small window keeps
  its recent turns. The segments are weighed as the engine counts, and the
  summary is fitted as it is placed, envelope included: what an estimate
  misses comes off the segments, counted as left out, never off the turns.
  Once a summary is placed, the soft limit is a target rather than a cut,
  and the hard limit still bounds the window. The three summarizers hand
  their model one JSON object per turn, so no turn can forge another. The
  pipeline's cutting steps keep a summary while an older turn can still go.
- [SECURITY] A frame marker of the onion's composer -- an opening `[data` with
  an attribute, or a closing `[/data]`, with or without attributes -- inside a
  recalled segment, the Core and the turn included, or inside any other
  wrapped block, is defanged: only the composer's own frames reach a window.
  A bare `[data]` (an index, a list, a section header) is ordinary text and
  is left alone. Unified retrieval skips what the turn's data blocks already
  carry, as it did when they sat in the system prompt. The response cache
  key covers the whole turn, so a user turn left without a reply no longer
  shares a key with the history without it.
- The live summarizer's model, fallback chain, temperature, output cap,
  timeout, input cap and message threshold, and the tier budgets, are read
  from `compression.yaml` (`live_summary`, `summary_tiers`); each value is
  checked and a wrong one is refused by its full name. A file that cannot be
  read, decoded or built leaves the live summary unavailable, with the reason,
  where it used to stop the pipeline from importing. The shipped values are
  the former ones. The named summary model is now tried before its
  fallbacks.
- [SECURITY] Reading a receipt's span no longer closes the receipt. Closing
  it is the user's verb: `POST /api/memory/onion/{conv_id}/resolve/{key}`,
  or `/resolve KEY` in the terminal session; any other actor is refused by
  name, and no module a model can reach imports either verb.
- The drift A/B harness places the onion's block where the chat path does,
  in front of the turn, with its frames.
- The public-clean guard reads every tracked line, the source trees
  included: their standing debt is paid, so its rule now holds everywhere.
  The contract that pinned the old boundary is superseded by name.
- The context optimizer's window statistics name their strategy
  `optimizer`; the value used to carry a work code. The last eight lines of
  work codes and process words under the source trees, in four test
  suites' docstrings, are gone, and so is a work-block word left in a
  published schema description.
- Four test suites load their modules through the shared isolation window
  instead of windows of their own, with every test and assertion as it
  was; the isolation seal owes for 87 suites, down from 91.
- Comments, docstrings, a tooltip and five published API descriptions no
  longer number the work in French "blocks": 155 lines in 34 files. A French
  comment in the chat view is now English. The public-clean guard charges
  that word, capitalised as the numbering spelled it; in lower case it is
  ordinary French for a block of code, and the language guard's business.
- Comments, docstrings, one log message and one local name in ten files no
  longer carry work codes, internal document names or process words. Each
  file is proven by the comment-only guard: its executable shape is
  unchanged, or the change is a string purge or a proven rename.
- Opti-Oignon is licensed under the GNU Affero General Public License,
  version 3 only (AGPL-3.0-only), from this change on. What was published
  before it, releases 2.1.0 and earlier included, stays under the MIT
  License. The licence text, the README notice, the contribution terms, the
  package metadata (`pyproject.toml` and both crates) and the package's own
  `__license__` change together.
- The public-clean guard holds markdown names in capitals to a closed list
  of the public document names the tree writes: the documents it carries,
  the release notes it generates, the skill format's file and two fixture
  names its contracts write. Any other such name of four characters or more
  is charged on the lines the guard reads and as a tracked file's name:
  internal documents live outside the repository and are never named from
  inside it. A settings hint no longer points to an installation document
  the tree does not carry.
- The public-clean guard holds every line outside its scan trees to its
  whole rule, standing lines as well as added ones: at the root, under
  `docs/`, under `.github/` or in any other directory, a session code, an
  internal document reference or a process word fails it, since the debt
  there is zero. Inside the scan trees the standing debt is still left to
  the diff pass until it is paid. A tree git cannot read now fails the
  guard instead of passing it on nothing read.
- Comments, docstrings and ignore rules no longer name internal planning
  documents or work-block codes: 70 lines in 52 files. Two of them were
  published, an endpoint description and a schema description, and the
  prose digest records the change.
- The public-clean guard reads the whole tracked tree as well as the diff:
  no tracked path may carry a session code or the name of the tool used to
  write the tree, and no tracked line may name that tool. A file at the root
  sat outside every scan tree of the diff pass; a stale checksum manifest
  named after a work block had shipped there, and is removed. The ignore
  entries for that tool's local files leave the tracked ignore file for each
  clone's own exclude file, the ladder finds its root from its own location,
  and its directed-mutation tier reads the blade register's path from the
  local git config key `oo.bladeRegister` (a named skip when unset).

- The Workshop's settings pages are quiet lists: each group is a row,
  titled once, and one group is open at a time. Only the open group loads
  its panel, so entering Models and inference no longer starts thirteen
  panels' reads, and the model health poll, at once; a closed group's panel
  never asks the server anything (its code may still come with the page's).
  A group whose panel was used on this visit (a field typed in, a choice
  clicked, a switch pressed, a file dropped) stays mounted, hidden, once
  closed, so what it held is there when it reopens: a draft, a queue of
  files, an ingest's progress. A search on the page hides the groups
  instead of dropping them, so a draft outlives it too; leaving the page
  still drops what was not saved. The address names the open group (`?g=`): the command
  palette, the settings search and a shared link open it, focused and
  scrolled into view, and a link to one of the inference pipeline's
  dashboards opens the group that shows them. With no group named, a page's
  only group opens, and a page of several opens none. Preferences' groups
  do not fold. Each group's title is drawn once, by a new header of the
  design system (`PanelHeader`): the whole row is its target, and its
  description is read as the button's description, not as part of the
  heading. Twenty-nine panels repeated their group's title above their own
  content; none does now, nor writes a heading at or above its group's
  level, and a Workshop page no longer repeats its own title as a section
  heading. The design system's row of tabs scrolls within itself when it is
  wider than its place, with room for the focus ring on every side, and
  keeps the selected tab in view, a link to a far tab included; a dialog no
  longer opens with its focus on the controls in its head.

  Observability lists the inference pipeline once. Its group, now called
  "Inference pipeline", holds an overview and one row of tabs (Telemetry,
  Telemetry history, Profiler, Performance dashboard) drawn from the
  catalog, which marks the four dashboards as embedded in it; they used to
  be both tabs of that group and groups of their own on the same page. The
  overview says each state in words ("Collecting", "12 requests profiled",
  "History off") where a coloured dot stood. A control that changes the
  tab (an overview's "Open", a model picked in the profiler, the history's
  filter cleared) hands focus to the selected tab, and clearing the filter
  draws the history again unfiltered, where it used to stay filtered. The knowledge base no longer
  holds the retrieval dashboard in a sub-tab, nor the installed plugins the
  marketplace: each is mounted once, as its own group. Model assignment
  lives only in Models and inference, where it now says the roles could not
  be read (with a retry) instead of "No role assignments found.", shows a
  refused save under its role, and keeps the editor open on the reader's
  choices when a save fails. A group's feature gate names a key the server
  serves and the panel's own routes check: the knowledge base, the
  retrieval dashboard, the installed plugins and the marketplace were gated
  by keys the health map never served, so they could never show as
  unavailable; the telemetry history and the plugin allowlist carry none,
  their routes checking a flag the health map does not serve. The history's
  retention could not be saved (its client called a helper it never
  imported); it can. "Fine-Tune export" reads "Fine-tune export".

  The Security page opens on the grade the status card's badge shows: its
  letter, its score and how many checks passed, and, behind a disclosure,
  each check with its points and its detail, whether sessions use httpOnly
  cookies, and the ten most recent security events (sign-in activity:
  logins, failed logins, registrations and password changes; sandbox
  blocks, sign-in lockouts and detected search injections). Only a panel no page
  reached showed them; it is deleted, with the unreachable claim verifier
  (the Verify page's pairs mode does its work), that verifier's client and
  an unused focus trap. The badge reads the grade through the API client,
  so an expired session now takes the reader to the sign-in page, as every
  request does, where the badge used to hide itself.

  Stop all sits in the head of every dialog of the Workshop's pages (a
  run's detail, fine-tune's and the knowledge base's deletes, the
  documents' two deletes, hardening's confirmation, the marketplace's
  reviews, remote access's two confirmations, device sync's rename) and of
  the first-run dialog. That dialog no longer reloads the page after a
  preset: once a preset is applied, closing it ("Get started", Escape or
  its close button) reads again what the preset changed (the chat's models
  and default model, the feature map, the backends, the chat control bar's
  switches), and so do applying a preset and "Reload from disk" at Models
  and inference, which refreshed none of it before. It cannot be closed
  while the preset is being applied. Its presets are one radio group; the
  recommended one says so in a word, and the dialog opens on the chosen
  one. The grade's, the roles' and the first-run dialog's retries keep
  focus while they read again, and what replaces a pressed control takes
  it.

  The benchmarks page is one row of tabs over the quality evaluation (Run,
  Leaderboard, Head-to-head, Trends, Compare, History, Profiles), where two
  rows used to nest, with a second "Run" and a second "History" for the
  older suite engine. The tab lives in the address, and a run opened from
  History closes back onto History. What left the interface with the older
  engine's pages: its keyword-scored suites, the temperature and timeout of
  a run, its live table of results, and the list of its past runs with
  their deletion, for which the evaluation has no equivalent. Those runs
  stay on the server (`GET` and `DELETE /api/benchmark/runs`), and none of
  its routes changed; an old `/benchmark?tab=models` link lands on Run.
  System status's section that times the server's own components is now
  "Component latency", with a "Measure" button: it was titled "Benchmarks",
  and it benchmarks no model.
- Run `npm ci` in `frontend/` after pulling this change: the reply renderer
  adds `marked`, the frontend's third runtime dependency, and an install
  made before it does not hold it, so the app fails to load. The launcher
  (`python -m opti_oignon`) now does this by itself. It used to install only
  when `node_modules` was missing, so an install older than the lock stayed
  as it was while the launcher still said the frontend was ready; it now
  compares what `node_modules` holds (npm's own record of it,
  `node_modules/.package-lock.json`) with `package-lock.json` package by
  package -- version and digest, or the source for a package pinned without
  a digest, so the same build fetched through a registry mirror is not
  reinstalled; an optional or dev-optional package npm skips on this system
  excepted -- and runs `npm ci` when they differ, saying why, with npm's
  output left on the terminal. A failed install, or no npm, stops the
  launch before any port is touched. The frontend's Dockerfile installs
  from the lock with `npm ci` too. `scripts/dev_frontend.sh` and
  `scripts/run_e2e.sh` still install only when `node_modules` is missing:
  run `npm ci` yourself before them after this pull.
- The merge guards read the native crates. `public_clean_guard.py` and
  `comment_only_guard.py` covered five published trees and `rust/` was not
  one of them, and `public_language_guard.py` read Python alone: the 10,598
  lines added under `rust/` since `origin/main` (10,472 of them in 22 `.rs`
  files) reached none of them, a contract running the clean guard's patterns
  over the two crates in the meantime. All three read `rust/` now. The
  release recipes' non-ASCII and nomenclature censuses take their trees
  from the clean guard and so reach `rust/` as well, but they charge only
  the paths a release manifest lists, and the tracked manifest lists no
  `rust/` path yet: until one does, they charge nothing there. A contract
  holds every tracked file under `rust/` to printable ASCII, tab and newline
  instead, the rule one source directory of the engine already had. The
  clean guard is a regex over added lines and needed one entry in its list.
  The other two needed a Rust lexer, which lives in the comment-only guard
  and which the language guard loads by path, so the two read a Rust file
  the same way: block comments nest, a raw string holds any quote behind
  its hashes, an apostrophe opens a char, a lifetime or a label by what
  follows it, an identifier glued to a literal is that literal's suffix and
  never the prefix of a raw string, one byte-order mark and a shebang line
  are skipped by the compiler's own rule, and only a CR LF pair ends a line.
  Each of those, got wrong, turns every quote after it round and reads code
  as comment, so that a changed value passes as a purged comment or a French
  sentence as code; each was measured on a file the compiler accepts. A
  comment removed from between two tokens leaves a space, so a purge cannot
  fuse two names into one, and a comment, string or char the lexer cannot
  close is refused by the comment-only guard and reported unparsable by the
  language guard. The language guard reads one file kind per tree, `.py`
  under the Python trees and `.rs` under `rust/`; it skips Cargo's build
  directory (a `target` beside a `Cargo.toml`, where a third-party build
  script writes Rust sources of its own), reads a `//` comment line by line
  and a run of `///` or `//!` lines, a block comment and the value of a
  `doc` attribute as one passage each (the value only inside an attribute,
  a `concat!` of strings included; a `format!` argument named `doc` is
  data), and names `rust/` unreadable, failing the run, when the lexer
  cannot be loaded. The comment-only guard now refuses a TOML file holding a
  multi-line string, since its hash model would read the lines of the value
  as comments and the crates' `Cargo.toml` files are in its reach. The debt
  found under `rust/` was zero -- no internal nomenclature, no French in 405
  passages, no character outside ASCII in the 26 tracked files -- so no
  ledger gains an entry.
- The clean and language guards read every added line of a diff, and all of
  it. Both read `git diff` in text mode and cut it with `splitlines`, which
  also breaks a line at a lone CR, a vertical tab or a form feed: the rest
  of that added line came back without its `+` and was never read, so an
  internal code placed after one passed the clean guard, in every tree. And
  both took any line opening with `+++ ` for a file header, which is what an
  added line whose own text opens with `++ ` looks like in a diff: its code
  was never read, and the language guard handed the hunks after it to
  another path. The diff is now read as bytes, cut at newlines alone, and a
  header is recognised only before a file's first hunk. On the current diff
  over `origin/main` (97,615 added lines) both readers return exactly what
  they returned before.
- Still outside the guards: TOML comments and string literals (data, as in
  Python) for the language guard, the prose of the TypeScript, Svelte,
  Kotlin and shell trees, any file under `rust/` that is not `.rs` (a
  module a `#[path]` attribute points at, a file an `include!` or an
  `include_str!` pulls in), and a doc a macro assembles out of its
  arguments. A doc comment is free in the comment-only guard, like an
  internal docstring, although a fenced example in one is compiled and run
  by `cargo test`; the crates hold none today. Under `rust/`, as in every
  tree outside Python, the line-level prover accepts a line whose literal
  lost its code while the code beside it changed, and a movement it cannot
  attribute is NOT JUDGED, which does not fail the run: for a Rust file the
  comment-only guard fails only on a source it cannot lex. A renamed file
  escapes it, in every tree.
- The interface has three palettes, day, night and high contrast, and one
  way to reach them. Each palette is one file of 26 named roles and its
  colour scheme (`frontend/src/styles/theme-{day,night,high-contrast}.css`,
  under `[data-oo-theme="<id>"]`), and one derivation layer
  (`styles/theme.css`) maps every token a component reads onto those roles,
  once; the Anthracite, Parchment, Slate and Linen files are gone, and the
  high contrast palette is a new, warmer dark set rather than pure black.
  The choices are "Match system" (the default: night, day when the system
  asks for a light scheme, and high contrast whenever it asks for more
  contrast, whatever its scheme), Day, Night and High contrast. What was
  stored before migrates without a write: Anthracite and Slate become Night,
  Parchment and Linen Day, and a light or dark theme stored alone becomes
  Match system when it is what the system shows anyway, and Day or Night
  otherwise. One module, `lib/theme/apply.ts`, resolves the stored choices
  and the system into what `<html>` carries (the palette, the `dark`
  class, one density class, the root font size, the motion classes and the
  componion switch) and writes nothing else; the inline script in
  `app.html` makes the same decisions before the first paint, inside a
  try/catch, over a static night palette that stands when it cannot run, and
  sets the browser's theme-color to the palette's ground. A contract runs
  both over 1,500 combinations of stored values, system settings, blocked
  storage and text sizes and requires the same root. Under Match system a
  change of the system's scheme or contrast applies at once. Nothing stores
  the old binary theme any more (the root layout rewrote it on every visit,
  so following the system stopped after the first one), and the palette
  choice is stored only when the user makes it. At startup the old key is
  removed where it decides nothing (a palette was chosen, or it is what the
  system shows); where it still pins (unlike the system), the choice it
  means is held for the visit, so a change of the system does not move the
  choice shown. The accent colour builder is
  retired, with its API module; custom accents it saved were never applied
  at startup, and the server's theme endpoint is untouched. The theme
  switcher, the appearance settings and the component gallery preview a
  palette as an element carrying its attribute, with no colour of their
  own.
  Text size is now the root font size (92, 100, 109 or 118 percent), and
  the text and space tokens are in rem, so it scales every one of them and
  the multiplier token is gone; sizes in px (the Tailwind px text classes,
  fixed widths, touch targets) do not follow it, by design, and the
  composer's field keeps a 16 px floor. Compact density no longer sets text
  under 12 px. Radii follow a rounder scale (8 to 30 px, and 999 for a
  pill), and the font stacks name IBM Plex Sans and Mono and Source Serif 4
  first (each falls back to the system's fonts until they are shipped).
  Tailwind's `rounded-sm` and `rounded` now mean 8 px (they meant 2 and
  4), so small swatches read rounder.
  `tailwind.config.js` holds no colour: its `surface-*` and `accent-*`
  utilities resolve, per kind of utility, to a ground, one of the two text
  levels, a boundary, the accent fill or the accent ink, their opacity
  modifier mixing the token with transparent, and the base layer Tailwind
  generates draws in tokens too (the default border, the ring and its
  offset, and a field's placeholder, which was a gray under 3:1 on the day
  surface); the light-mode override layer
  in `app.css` (106 rules, two of which painted the accent's 20% and 30%
  tints with the error and the success washes) is deleted. The accent's ink is no longer used as a fill:
  surfaces that carry text use the accent fill with the text colour made for
  it, and the text on a status fill (a danger button, a revoke button, the
  tool-approval pill) is the on-semantic ink, where the on-accent ink gave
  2.3:1 in day. A mark that carries no text -- a progress bar, a chart bar,
  a legend dot, the streaming caret -- is drawn in a new mark token, the
  accent's ink, which reaches 3:1 on every ground, where the day fill gave
  2.0 to 2.5; a second mark token draws a second series beside it. A
  switch's track when on uses the ink too (the knob is under 3:1 on the day
  fill), and every hand-made switch draws its tracks in the switch tokens,
  where the knob, in the surface colour, could sit on a track of that same
  colour. The field primitives draw their edge in the rule colour, a
  boundary that must be seen. The accent fill's hover and the dialog's
  scrim differ with the palette and are given by a rule naming each
  palette, not by `light-dark()`, which browsers before 2024 do not compute.
  White and black are gone from components (a caption on an image
  sits on the surface, a backdrop on a new scrim token). Outside the palette
  files no hex colour stands but the QR code's white ground, which a
  drawing's light page now reads too, and the pre-render's theme-color map;
  no named colour and no colour function stands either, but the `rgba()`
  literals left in 20 components (53), a debt its ratchet only lets fall.
  The focus ring, the components' own included, is drawn in the
  focus ink and no longer changes a control's corners; selected text, native
  checkboxes and the forced-colours mode are declared; cards, dialogs and
  tooltips are separated from their ground by tone, and draw an edge only in
  high contrast and under forced colours. Every pair of text and ground the
  design lists -- 327 over the three palettes -- reaches its WCAG ratio, as
  evaluated from the role files through the derivation layer by a checker
  that must catch a planted low pair; so does every pair of a ground and a
  text colour a component sets together in one rule or on one element (a
  static census that follows a conditional's branches, a class list a
  script holds and the Tailwind names; a child's text on its parent's
  ground is not followed). Hex colours outside the palette files
  fall from 304 to the two exceptions above, named white and black from 39
  to none, and the accent's ink used as a fill from 91 (with 60 reads no
  census could place) to none, counted under every name the derivation
  layer gives the ink. Twenty-seven contracts. The wiring half of `ux11`, whose last
  assertion named the preferences store as the writer of the motion classes,
  is superseded by `ds20`. How the three palettes look, the 4% hover wash,
  forced colours, axe in each palette, the x-large text size on a phone, the
  colours a browser computes (owed, and reported as a skip until recorded)
  and the Tailwind opacity modifier's `calc()` inside `color-mix()` on the
  phone's and the desktop's browsers are checked on the machine, not here.
- `think=False` now reaches Ollama. The registry declared `think: bool =
  False` and sent `think` only when it was true, so a model that thinks by
  default thought whatever the caller said -- through the agentic pipelines
  that pass `think=False` (direct, web search, the fallbacks), and through
  the drift A/B and the librarian, whose small token budgets went to the
  thinking. `think` now has three states: None, the new default, sends
  nothing and leaves the model to its own way, as every caller that says
  nothing had before; True is sent as before; False is sent to a model
  whose capabilities, as Ollama reports them, include thinking, and to no
  other, so a model that cannot think never receives the switch. The
  capabilities are read once per model. The pipelines that say
  `think=False` stop thinking on a model that declares it; the drift A/B
  and the librarian's summariser ask for no thinking; the remote core
  carries the three states over its wire.
- The onion's eviction gate reads French names and whole French words. A
  name was a run of ASCII letters opened by an ASCII capital, so a name
  carrying an accent -- at its head or inside it, as Elodie, Helene and
  Chloe are written in French -- was never drawn, and a summary that
  swapped one passed its entity probes; a word stopped at an accented
  letter, so a French decision key was made of fragments. A name is now a
  run of letters opened by any capital and a word a run of letters and
  digits; on ASCII text both draw exactly what they drew before. The native
  core reads the same, with the same capitals as Python.
- The onion's eviction gate reads French. A decision written in French --
  "nous avons convenu", "on va", "il faut", "doit" and their kin -- is drawn
  as a decision probe, and negation counts "ne", the elided "n'", "pas",
  "jamais", "rien" and "aucun(e)" beside the English words; "n't" counts with
  the typographic apostrophe too. Before this, a French decision drew no
  probe and a summary that inverted it passed the gate at 1.0. Both halves
  of "ne ... pas" count, so a summary written in the other register fails
  its decision probe and the verbatim stays. The native core reads the same
  pattern, including the two letters Python folds beyond ASCII when case is
  ignored, the dotless i and the long s.

- [SECURITY] In Bulbe mode the external llama-server stays on the machine
  too. Its host comes from `backends.yaml` and every request went to it
  whatever the mode, while the registry's docstring already claimed the
  gate. Every head now asks the same question as Ollama's -- unless the
  mode reads exactly Daily, a host off the machine, or one nobody can read,
  is refused by name before any request is built -- and a generation or a
  stream is refused before the governor is asked for room it would never
  use. Health reads false, so the registry never resolves it.
- [SECURITY] In Bulbe mode every Ollama request stays on the machine. Now
  that `backends.yaml` or `OLLAMA_HOST` can point the backend anywhere, a
  request whose endpoint is off the machine -- or whose endpoint cannot be
  read -- is refused by name at every head before any client is asked, so
  the backend fails its health check and is never resolved. Localhost, the
  loopback addresses and the unspecified address count as this machine.
  Only Daily mode lifts the gate; an unreadable mode is Bulbe. llama-server
  carries no such gate yet, and the registry's docstring no longer claims
  one.
- `ollama.timeout` in `backends.yaml` is read: it bounds the connection to
  Ollama and never a read, so a long generation is not cut off; a request's
  own timeout still binds the whole request. A value that is not a positive
  number leaves the connection unbounded and says so in the log.
- The Ollama `host` in `backends.yaml` is where the requests go. It was
  written onto the backend and read by no request: every head asked a
  client that resolved `OLLAMA_HOST` or the library's default. Every head --
  health, listing, loaded set, model details, generate, stream, embeddings,
  eviction -- now goes through one client for the configured host, unless
  `OLLAMA_HOST` is set, which still wins; `endpoint()` follows the same
  order. The shipped value changes from `http://localhost:11434` to
  `http://127.0.0.1:11434`, the library's own default, so a machine that
  sets neither sends exactly where it did; a file that names another host
  now sends there.
- The registry-funnel guard follows the client through a function or a
  method that returns it: a request made on a helper's result is a site.
  Routing the Ollama heads through one transport had hidden the funnel's
  own calls from the census, and the same shape anywhere else would have
  passed as clean.
- The red team reaches its model through the inference registry, so every
  attack is admitted by the governor. Its loopback property moves to where
  the requests actually go: a new `endpoint()` head on the backend contract
  answers the base URL a backend's requests reach -- Ollama's as its client
  library resolves it from `OLLAMA_HOST`, llama.cpp in-process, llama-server
  and the core daemon their own -- and the generator, the multilingual
  strategy and the chat target refuse by name, before any request, a backend
  whose endpoint is unknown or off the local host. Their URL arguments are
  still checked and no longer route anything. The launcher's liveness probe
  is exempt from the funnel guard by name, and the raw ledger is empty.
- Every embedding goes through the inference registry. The embedder behind
  the RAG store, the project context and the memory's semantic recall
  posted to the server's embedding endpoints with its own HTTP transport;
  it now asks the registry's backend, one text through `embed` and a batch
  through `embed_many`, a new head on the backend contract: `None` where a
  backend has no embedding endpoint, one admission per batch on Ollama, and
  a refusal by name when the answer's count does not match the texts. Both
  embedding heads take a timeout. A misaligned or failed batch is still
  redone text by text. The model is verified against the registry's
  catalogue, and a catalogue nobody could read verifies nothing. Ollama
  versions without `/api/embed` are no longer served: the legacy
  `/api/embeddings` fallback is gone.
- The registry-funnel guard sees a request that never touches the client
  library: an endpoint of the inference server spelled in a module that
  imports an HTTP transport. It found six modules at nine sites. The
  project trigger detector's third level now asks the registry, with its
  half-second budget as the request timeout; the other five are sealed on
  a raw ledger that may only shrink, each waiting on a decision -- the RAG
  embedder sends batches, the red team enforces a loopback endpoint the
  registry does not check, the launcher's probe is not inference.
  `level3_ollama_url` in `projects.yaml` is no longer read.
- The tuner reaches a real backend. Four call sites asked the registry for
  `get_backend`, a method it does not have, inside broad handlers: every
  tuning run fell to the simulated benchmark, the llama.cpp benchmark
  answered "not available", and the speculative-decoding listing was always
  empty. They now ask `get`. The Ollama benchmark no longer posts to the
  server's HTTP endpoint itself: it asks the registry's Ollama backend, so
  every sweep point is admitted by the governor, the request carries a
  timeout, and a refusal comes back as a named error on that point. Rates
  are read from the counters the backend reports and are labelled measured
  only when both are present, as before. The `host` argument is accepted
  and unused.
- `list_models()` on the backend contract answers `None` when the backend
  cannot say and an empty list only when it looked and found nothing, the
  doctrine the two observation heads already carried. Every implementation
  answered an empty list before: Ollama with the client absent or the call
  failing, llama-server on a transport error or a body without a listing,
  the remote core with the daemon down, llama.cpp with no configured
  directory to scan (the production instance is built with none, so its
  listing was a constant empty), the test bridge without a scripted
  `list`. The daemon's `GET /models` carries unknown as a null listing
  with `known` false and a known empty with `known` true; the remote core
  reads it back. The registry's backend status reports an unknown count as
  null rather than zero, and its aggregate listing skips a backend that
  could not list without hiding the others. The shared catalogue readers
  propagate unknown, so their "empty only when one looked" claim is now
  true; the extraction falls to its first fallback model on an unknown
  listing instead of scanning nothing, and the health monitor skips a
  check it could not begin instead of marking nothing. Every other caller
  names what it does with unknown in its own log line, and none iterates
  a `None`.
- The model catalogue is read through the inference registry: sixteen
  modules asked the client library which models are installed and what a
  model is made of (`list()` and `show()`) at twenty-two sites, and the
  registry-funnel census could not see three of them -- two modules that
  bound the client module to an attribute at construction and asked
  through the attribute, one with a `chat` carrying images, and two
  request methods handed on uncalled. The census now follows the client
  into a bound attribute or name, counts an uncalled reference, and counts
  `list` and `show` beside the request methods; on the files as they were
  it reads 22 sites in 16 modules, on the tree it reads 0 over 355. Model
  management (`pull`, `delete`) has no head on the contract and is not
  counted, by decision. The catalogue is the two heads the contract already
  had: Ollama's `model_info` reads both answer forms and carries in `extra`,
  only when reported, the family list, the parameter text, the digest, the
  template, the modelfile, the license and the raw mapping; a list entry
  carries the size in bytes, the digest and the family list the same way.
  Three readers on `registry_clients.py` answer every module -- `None` when
  no backend is registered or the registered one could not read its
  listing, an empty list only when one looked and found nothing (the
  second half of that sentence became true one block later, see below).
  The vision pipeline describes through `generate` with the
  images; the dependency layer's model listing asks the active backend and
  no longer falls through to the client (the registry method it asked for
  never existed, so the fall-through ran every time); the CLI listing
  exits non-zero when no backend is registered instead of printing a
  connection error.
- The last eleven modules ask the inference registry instead of the client
  library, and the registry-funnel ledger is empty: the two benchmark
  transports and the judge (streaming, timeout as an option, the reported
  token count over the chunk count), the model warmup (loaded set through
  the new head, warm-up as one user message and a single token, residency
  renewed with no messages), the semantic cache's embedding, the cascade,
  the humanizer's rewrite pass, the reasoning engine (available exactly
  when the registry serves its default model, per-step timeout as an
  option), the fine-tune comparison, the benchmark route and the routing
  benchmark (model listings from the registry's backends). Each degrades
  by name without a backend. Four of them sent a completion prompt; it
  travels as one user message, the decision the previous block took once.
- `registry_funnel_guard.py` counts a `ps()` read as a client site now that
  the loaded set is a head on the contract, refuses an estate it could not
  scan instead of printing a zero, and names how many modules it read when
  it finds nothing owed. The runner, pre-cache and humanizer suites stand on
  the shared window and the registry bridge; the humanizer suite leaves the
  isolation-seal ledger.
- Nine more modules ask the inference registry instead of the client library:
  self-correction (four completion calls), the dynamic planner and its step
  executor, the agent base (chat, stream and the model list), speculative
  draft and verify, legacy fact extraction (two chats and the model list),
  and the five routes that built a client per request, some with a host of
  their own. Every one of those requests is now admitted, labelled and
  schema-checked; a model no backend serves gets a refusal by name or the
  documented degraded result (heuristic scores, the fallback plan, no facts,
  an error marker), never a client call. The funnel guard's ledger goes from
  21 modules and 36 direct sites to 11 and 12; `model_warmup` stays owed
  because its process listing has no registry surface yet.
- Importing `opti_oignon` no longer imports the API application. The package
  facade exports the same names through a module `__getattr__`: each is
  imported when first asked for, and names that are also submodule names
  (`config`, `router`, `executor`, ...) still resolve to the exported object.
  Measured on the import-footprint guard: 1634 modules, 2.1 s and 187 MiB at
  import before; 85 modules, 1 ms and 13 MiB after, with no database opened
  and no heavy dependency reached. The guard's ceiling drops from 1700 to
  200 modules and its ledger of import-time debt is empty.
- The coding agent reads its test verdict from the pytest summary instead
  of substrings: a passing run whose output mentions the word error passes,
  an error counts as a failure, and counts are recorded; a run with no
  summary is still treated as passed with a zero count. `fix_candidates` in
  `coding_agent.yaml` (default 1, the loop as it was) lets each fix attempt
  try several candidates, each applied, tested and undone by its inverse
  when it fails, so the first that passes stays.
- The agent-eval runner's chat client asks the inference registry for each
  turn, tool schemas as an engine option; `OllamaChatClient` stays as an
  alias of `RegistryChatClient`.
- Tool calls are schema-constrained. A forced tool decision travels as one
  schema branch per tool -- the name as a constant, the tool's own parameter
  schema for the arguments, closed to unknown keys -- so a constrained
  sampler cannot produce a call the tool cannot take; the native and the
  constrained schema come from one builder. At execution, an argument of the
  wrong type is refused before the handler, named, and marked retryable.
- The verification engine's fix requests and the consensus engine's model
  queries go through the inference registry; consensus reports itself
  available when the registry can serve a model, not when a client library
  imports.
- The tool executor asks the inference registry at every head -- native tool
  decision, forced decision, streamed and single-shot final answer -- with
  tool schemas and decision schemas travelling as engine options, so the
  registry's admission, provenance and schema handling apply to tool calls
  like any other request. No direct client path remains in the module; with
  no backend registered each head degrades by name. The agent-eval harness
  lays its scripted backend over the registry for the length of a run
  instead of rebinding a name on the module.
- `comment_only_guard.py` accepts a rename proven by reconstruction: a
  substitution of names that carry internal naming for names that do not,
  applied to the before side and required to reproduce the after side exactly.
  Injectivity is asked of each namespace separately, since two names that never
  denoted the same binding merge nothing. Outside Python, where no analyser
  exists, an unattributable change is now reported as unjudged -- neither
  accepted nor refused -- and listed by name, so an absence of checking stays
  visible instead of passing for a check that succeeded.
- Fifteen modules carried French prose in their comments and docstrings,
  among them seven published API descriptions (six operations and one
  schema). All of it is in English now, the published prose digest is
  recorded again, and the English-only ledger falls from 320 French spans
  in 33 files to 295 in 18: a file paid down to nothing comes off it.
- The note action "Fact-check with web" is removed. It searched nothing:
  one model call was asked to verify a selection "against current web
  sources and cite them", an invitation to invent citations under a label
  that promised a web check. A sourced verifier, one that searches and cites
  for real, is future work. `WEB_ACTIONS` stays, empty, as the mechanism it
  will join, with the Daily gate it will inherit. The old id
  `fact_check_web` is refused as an unknown action, by the runner and by the
  route, before any model call; nothing stored it, and the frontend drops
  the entry with it. The local "Fact-check" is labelled "Fact-check (no
  sources)", so no action reads as sourced, and its instruction now also
  forbids citing sources, references, links or URLs and claiming to have
  looked anything up: a check with no source cannot invent one either.
- `registry_funnel_guard.py` counts Ollama's cloud search and fetch: the
  client's `web_search` and `web_fetch` like a request, and the paths
  `/api/web_search` and `/api/web_fetch`, and a URL on ollama.com whose path
  is empty or under `/api` or `/v1`, as raw sites in any module, with or
  without a transport of its own; a link to a page on the site, such as the
  download page in an error message, is not one. An exemption or a raw
  ledger entry excuses local endpoints only: a cloud site is refused by
  name in every module outside the funnel, the exempt launcher included.
  The census now follows the client through a submodule import, a star
  import, `import_module` and `__import__` with a constant however they are
  reached or renamed, a `sys.modules` lookup, and `getattr` (a name it
  cannot read is charged, `pull` is not); through an unpacking, a walrus, a
  loop or `with` target, a parameter default, an argument passed to a
  function, a method or a class of the same module, a call given it, a
  container or a comprehension, a class attribute and a lambda; and along
  any attribute chain rooted at one of those. A value is bound to the
  client when it evaluates to it -- what a request returns is not the
  client -- and names are not scoped, which can only over-count. A path is
  read as a server routes it: bytes decoded, percent encoding, surrounding
  spaces, the query, the fragment, dot segments and repeated slashes, and
  a host written with a Unicode full stop. Over the 396 modules of the tree
  nothing outside the funnel reaches them, and the funnel's own count is
  unchanged at 12: no ledger entry, no exemption. Its docstring names what
  a syntax census still cannot see: a name built at run time or read
  through `vars`, `__dict__`, `globals`, `attrgetter`, `methodcaller`,
  `exec` or `eval`, a client handed to or received from another module, a
  capitalised name imported from the package that is in fact a submodule,
  a local endpoint or a cloud URL assembled from pieces none of which names
  it, a local endpoint posted with a transport the guard does not list.
- The web search docs and docstrings say which engines receive a query: the
  `ddgs` package with its default backend sends it to Wikipedia and to one
  or more engines it picks at random among DuckDuckGo, Bing, Google, Brave,
  Mojeek, Yahoo, Yandex and Mullvad, and every result is still labelled
  "duckduckgo". Which engines to use is left as it was.
- The ladder's directed-mutation tier proves that every contract a change
  adds has its blade. It counted only the unchecked lines of the blade
  register, so a contract added without any line went through unseen. `bash
  scripts/ladder.sh t3` now takes a census of the contracts in the tree --
  the tests pytest collects under the selection rule's own file, class,
  function and directory names, through module-level blocks and unittest
  cases; the Rust `#[test]` functions; the front-end tests -- compares it
  with HEAD, staged and untracked files included, and fails on each added
  contract that no checked line names: by its bare name when no other
  contract shares it, by its path otherwise. Contracts the selection rule
  deselects or ignores, those deselected parameter by parameter, those
  marked to skip and ignored Rust tests are exempt and listed; a front-end
  test runs outside the ladder, so its blade is owed to the machine and the
  tier ends OWED. A census that finds no Python contract, meets a Rust test
  attribute it cannot pair with a function or cannot read a file fails
  rather than passes; what it cannot read of the selection rule exempts
  nothing; the data places are never opened. The tier also counts the
  checked lines that name nothing in the tree. On this tree the census
  agrees with pytest's own collection, with `cargo test -- --list` and with
  Playwright's list. Twenty-eight contracts.
- `published_prose_guard.py`, `summary_fidelity_guard.py` and
  `red_team_guard.py` are unchanged in this cycle and continue to gate
  merges. `isolation_seal_guard.py` changed only in its sealed ledger, which
  fell as debt was paid, and so did the ledger of `public_language_guard.py`,
  which with `public_clean_guard.py` now reads `rust/` as well (above).

### Removed

- chromadb is no longer a dependency: the platform keeps its knowledge
  base in a store of its own, encrypted like every database of the
  platform, and
  `python3 -m opti_oignon.db_encryption migrate` reads the stores ChromaDB
  left with the standard library, so nothing imports it. It also installed
  the server's standard stack -- among it the WebSocket implementation the
  chat's stream and the other WebSocket routes need -- and the
  `websockets` library `oo ask` streams with: `uvicorn[standard]` and
  `websockets` are now declared by the platform itself. An existing
  installation keeps chromadb until it is uninstalled
  (`pip uninstall chromadb`); nothing reads it.

- The fact checker plugin is no longer delivered. It sent the claims of a
  reply to a web search engine, while Opti-Oignon checks claims against
  the user's own sources and takes no search engine's excerpt as one; and
  it changed nothing in a reply, the chat routes keeping none of what it
  returned. An installation that had it forgets its record at the first
  start, whatever its state, so that the boot never tries to load a plugin
  that is gone; a plugin the user installed under the same name, in a
  folder of their own, keeps its record.

### Fixed

- [SECURITY] A page of another port of this machine is now another site.
  The API took a change, a socket and a read from any page whose Origin
  had a loopback name, whatever its port: a dev server or another local
  app on another port could change anything in single-user Daily,
  where no session cookie stands in its way, read every answer through
  CORS, which answered any loopback origin on any port with credentials,
  and open every websocket, the synthetic admin's stream, whose check
  compared the Origin's host name alone (so `tauri://localhost` passed
  too). Now a page is of this site when its Origin has the request's
  scheme and the name and the port of its Host header, or when it is
  listed under `cors.origins` of `security.yaml` (exact origins; one entry
  that is not refuses the list): the Host gate refuses another site's
  change, as before, and now closes its websocket handshake before any
  route, and CORS answers the listed origins alone, with no implicit
  loopback origin and no pattern, and an origin not listed gets no CORS
  header at all (Starlette sent it `Access-Control-Allow-Credentials`);
  the frontend's dev server, whose default CORS answered any loopback
  origin before its proxy, answers none. The routes' own socket check, which
  refused every name but a loopback one, takes the handshakes the gate let
  through: a listed name's sockets over remote access now open. The
  frontend's coding socket, opened on port 8001 from the page, now goes
  through the page's own origin like the others (the dev server and the
  nginx image proxy `/ws`), and the nginx image forwards the Host with its
  port, to the port the backend image serves (8001, not 8000). A frontend
  built with `VITE_API_URL` pointing at the API's port lists its page's
  origin. Contracts op1-op8 in
  `tests/test_another_port_is_another_site_contracts.py`; xs2 gives way
  to them.
- A local GGUF file had its conversations cut to 8192 tokens, the size its server starts at,
  whatever the file holds: long answers stopped and the thread was lost. The window is now
  planned on the file's own context (contracts LW1-LW3).
- With the onion on, a project's passages and a page read from the web kept the small share
  set for them even when the turn brought nothing else, and were left out whole in a small
  window; they take the shares of what is not there. The line that asks for the whole sentence
  behind a citation never reached the model for a project's passages without a web search: it
  does (contracts SR1-SR9).
- With the onion on, the local engine read most of a long conversation again at every
  question for the families that keep a summary of what they read (Qwen 3.5 and its kin):
  what it kept to start from was past the last message, whose looked-up passages change. It
  keeps where that message begins as well, and reads that message alone (contracts RD12,
  RD13, RD14, RD15, RD16, TK20).
- A GGUF file whose name is not one of a few known families was asked first for a tool, then
  for its answer, at every message, even when the file says it calls tools itself. The file
  is believed: one request, in the form the model learned (contracts FT1, FT2).
- A model file reads its own tool calls again as it writes them. They were laid before it in
  the application's notation, which it then imitated: the imitation, or the half of a
  sentence before it, was taken for its answer and the turn ended there. The local engine
  tries the file's template when it opens it, and where that writes calls and their results
  again, they are replayed in it. `tool_transcript`, where it is set, still decides. A 9B
  model answered five of nine questions to compute in the real application; it answers
  those nine, and sixteen of eighteen others drawn since (contracts FT3-FT5, OE23, TK22).
- Nothing is thought where no thought is asked for and no tool is offered, by a family whose
  messages say whom they are for and whose template can only ask for little (Muse Glimmer):
  the few words a question is sorted in went to its thought, and no program ever worked an
  answer out for it. With tools at hand it keeps its thought, without which it made an
  answer up (contracts FM10, TK21, OE22).
- The application starts and answers without Ollama: the automatic choice takes a GGUF file
  of this machine where the active engine is away or has no model -- the one being served,
  else the largest that leaves room in memory, never one that holds no conversation -- and
  the status line names the engine that answers (contracts WO1-WO3).
- A value the message names and does not give is not counted as nothing by the program that
  works its answer out: the program is dropped and the model asked as usual, which says what
  is missing; what is printed loses the dust of its last digits (contract WA12).
- The first time a model runs on a graphics card, its driver gets it ready for up to a
  minute without a word: the conversation now says so (contracts FR1, FR2).
- Code execution, the check of the code in answers and the second ask for a missing
  quotation were on no page: they are in Preferences, under Chats (contracts AS1, AS2).
- R did not start in the sandbox of a machine with many cores, nor did a program using
  NumPy there: OpenBLAS set memory aside for every core (contract AS3).
- With Ollama away, every model was said to be offline, a GGUF file the local engine runs
  included. Ollama's absence now stops its own models alone (contracts ER1, ER2).
- A GGUF whose words are cut as Llama 4 and GPT-4o cut them ("llama4", "gpt-4o",
  "kanana2", "talkie") is read by the application's own engine; Muse Glimmer 1.5 was
  refused with `words cut as "llama4" are not known here`. A file whose way of cutting
  words is still not known runs through llama.cpp, and says so, when only that is
  missing; one that both refuse is refused with both reasons. Models whose messages say
  whom they are for (`to=self`, `to=user`, `to=` a tool) have their thoughts, answers
  and calls told apart, and a call that is only shown in an answer is not made. A
  template that writes today's date (gpt-oss, Llama 3.2) had taught the engine nothing
  of its thoughts and calls: it does now. A turn that asks for no thinking asks a model
  told by effort for the least its template knows. Contracts VO15, FM9, TK16, TK17,
  GG5c.
- The garden's page takes the whole height of a tall window, its drawing larger where
  it fits, and its title no longer crosses the window's frame, nor the moon (contracts
  GM1-GM3).
- Two reads at one time of a store that several threads share could be
  refused ("bad parameter or other API misuse"), or be given each other's
  row, where the store is not encrypted: both stepped the one prepared
  statement kept for their text. A shared connection keeps none now
  (SC1, SC2).
- The componion's founders' law, rewritten before its body is drawn. Its
  clock pressed every level against the ceiling, so every being had the same
  swing; it has room now, and every genome of the law keeps a day of 20 to
  28 hours. Cold and rest let the bulb flower, where they held it back. A
  harmful allele left alone by a lost gene shows. Red takes a second gene, L,
  and the colour genes sit apart on three pairs. Every trait is drawn at
  random and none can be asked for at the sowing. The former law is named as
  retired: a being sown under it is not read under this one (FL1-FL9; GN5,
  GN9 and AE15 give way to FL9 and FL4).
- [SECURITY] Git ignores every key and certificate the application writes in its
  data folders. A signing key showed as a new file to commit (contract LS7).
- Opening the application no longer changes files of the repository: the
  choice made in the first-run dialog has a file of its own instead of the
  shipped presets', and the person's settings files are ignored by git and no
  longer shipped, the application starting without them (contracts FU6b,
  FU6c).
- [SECURITY] A web search that was not allowed stays so for the whole message.
  The chat's own search sends the typed words alone and so asks no leave:
  a pipeline whose first step had its search denied could look pages up at its
  second one. Every step now reads the answer given, and a question left with
  no answer counts as a refusal. The model's own search reads it too, even
  one that would send the very words the user typed. The question also shows under the words a
  step has already written, where it could stand above the screen.

- With the onion on, the tools of a chat find its sandbox (contract QE19).
  They run there in the thread that streams, which did not carry what the
  turn had set for them: writing or reading a file and running code were
  refused every time.

- [SECURITY] A plugin that asks for more than when it was turned on waits for
  the user again (contracts PW10 to PW11b). An update could give a running
  plugin a new permission without a word; it now stops, and is off until it
  is turned on again, and Preferences, Plugins, says what it asks for. The delivered
  plugins that work on answers ask to read them since their version 1.1.0:
  those already on are off after this update.

- What the reader typed or chose stays (contracts KP1-KP8). A question whose
  answer never began can be asked again from its own message; a note asked
  about goes with the words typed last; the code in the Code panel is kept
  aside when a reply's takes its place; a note action replaces the passage it
  was asked about and no other; a branch is deleted after a yes. The panels
  say the deletions that were refused, the workspace a chat no longer has and
  the run that ended while the link was lost, how to free a place when every
  workspace is open, and the projects of one reader are not left in the tab
  for the next.

- The agent's tab gives the run a place to work (contracts AW1-AW3). A chat
  with no workspace had every file and command of the run refused, and the
  tab did not say why: Start now ties a new, empty workspace to it, and says
  so before. A run the user stopped is no longer said done.

- A step whose answer the engine could not write is a failed step: its error
  message no longer stands for the answer nor feeds the next step.

- An answer stays in its chat (contracts AA1-AA6). With another chat
  opened while a model was writing, its words were drawn there, its end
  was added there and Stop aimed there; the chat it belonged to had lost
  the question until the answer came. Each now shows in its own chat
  alone, the other says that a reply is being written, and its end is said
  wherever the reader is.
- Asking an answer again loses nothing. The question and the answer were
  deleted before the new one was asked for: a model that failed, a Stop
  or a closed app lost both. They now stay stored until a new answer is,
  and come back when none does. The model chosen in the composer answers;
  with none chosen, the one that answered before.
- With tools offered, an answer shows while it is written (contracts
  SW1-SW9). The model was asked for its whole answer, to read whether it
  called a tool: nothing showed until the last word, Stop did not reach
  the engine, which wrote on, and a model that thinks by default thought
  unseen with thinking off. With Ollama the words now show as they come,
  until the answer itself is there; Stop closes the request, and keeps
  what was written on the page; thinking follows the turn's choice. Stop
  closes the calls of the reasoning, consensus and self-correction stages
  the same way.
- "Ask again" under a reply that was stopped, or failed, sends its own
  question again: that turn was never stored, and the exchange before it
  was the one asked again and replaced (contracts AA8-AA9).
- The thread follows a reply as it grows, its steps and its waiting line
  with it, until the reader scrolls away from its end (contract AA7).
- Every page names the browser's tab: the Workshop's pages and the chats
  kept the title of the page before them. The sidebar brings the current
  page's entry into view, and the network's reachability keeps the column
  of the settings under it (contracts PF1-PF3).
- A chat of a project reads the project when its turn has tools and the
  onion is off, its passages asked for as a turn without tools asks: the model was handed the question alone, neither the
  files' passages nor the project's instructions (contract FC1).
- The copies an upload to the knowledge base left in the temporary folder,
  in clear beside an encrypted base, go when its job ends (contract FC2b).
- Files uploaded together to the knowledge base keep their own names, and a job that
  added nothing says so and why, in words, instead of "Completed". Enter
  confirms a dialog of several fields, and no word is written in the
  accent's pale fill any more (contracts FC2-FC4, PF4). The page and the
  guide say what a chat reads: its project's files, not the collections.
- A settings page opened first, by its address or a reload, stops the
  interface's router no more (contracts SA1-SA2). The router's first
  arrival names an origin without an address, the page read it, and every
  link after that loaded the whole app again, dropping what the page held.
- A first use on a machine whose models are not the ones the settings
  name (contracts FU1-FU9). Automatic took the first model installed,
  even an embedding model, which cannot answer: it now takes the first
  one that can write an answer, as its engine lists it, and a preset's
  default model is chosen the same way; the model chip no longer offers
  the others. A chat turn with tools, which is every turn while the
  sandbox is on, named no context: Ollama took its own default (4096
  tokens on a small card or none) and dropped the start of a longer
  conversation without a word; each request now goes with the context
  the governor admits for it, and the log says so when that is less than
  the conversation holds. The first-run dialog came back at every
  load once skipped: Skip is remembered until "Reset onboarding". It
  read "595.78M" parameters as 595.78 billion. A reply whose sandbox
  held no file carried a "NO WORKSPACE" card. The model chosen for the
  chat was forgotten at each reload, which handed the next message to
  Automatic: the browser keeps it until it is changed or the model is
  removed. A chat opened slowly no longer draws its messages in another.
- The memory's extraction no longer writes or proposes the pattern
  fallback over a model's answer (block 284c, XA1-XA5). A model that judged nothing
  durable answers an empty array, and the patterns ran anyway: they read
  the user's turns, not the reply, and cut each capture at a fixed
  width, so a third of the facts a capture kept were debris ("The user
  likes yet"). Now the patterns run only when no model answered: none
  available, the call failed, or too few turns. Whatever a model
  answered is its answer -- an empty array, facts the validation drops,
  a reply out of the form asked, which writes nothing and is said once a
  model, by its length, never its words; a fact that is no text (null, a
  number) is none, never written as its spelling. TL39 and TL72 give way
  to TL79 and TL80, the same contracts with their model answering in the
  form asked: their fact came from the patterns.
- Plugins and sandbox commands start again whatever the desktop runs
  (block 277c, PN1-PN18). RLIMIT_NPROC counts every task of the real user,
  system-wide, and was installed as an absolute cap of 4096 (plugins.yaml
  max_processes, sandbox.yaml limit_nproc): once the desktop ran more
  tasks than that (a browser, a mail client, a chat client and a few
  terminals did), bubblewrap could not make its namespaces and no plugin
  or sandbox command started. The server now counts the real user's tasks
  just before a launch (the threads of each process whose real uid is
  the user's) and installs that count plus a room: process_room (256)
  for a plugin worker, nproc_room (2048) for a sandbox command, each 16 to
  8192, never above the hard limit in place. The room is not reserved: a
  task of the user born after the launch eats it, so a fork past it fails
  in the middle of the work (EAGAIN) rather than at the start. A count
  that cannot be had -- /proc unreadable, the server in a pid namespace,
  a hard limit that leaves less than 16 -- refuses the launch by name
  (cannot count the user's processes). The cgroup backend's TasksMax is
  nproc_room. The old keys max_processes and limit_nproc are no longer
  read: a warning says their value is NOT applied and names the new key.
  The sandbox's hook bounds each limit by the hard limit in place, as the
  plugins' does. The sandbox's status and its settings strip show the
  room above the user's tasks instead of a cap.
- A turn whose request never left no longer says the passages of its
  project's context. A turn composes its project's context early, and
  several of its ends come after it with nothing sent: the onion window
  refused, the governor's refusal, the engine offline, a stop before the
  engine is asked. Each kept the facts of the passages composed, and the
  turn's last frame said them under its refusal. The ledger row such a
  call writes (the engine never asked, no answer from the cache) now
  drops them, and hands back those an earlier call of the same turn left:
  a pipeline phase refused after one that answered keeps the facts the
  saved answer was composed with. A call closed or failing before its
  ledger row keeps them still. Contracts PUS1-PUS5.
- On the onion journal's path, a project's text that the window's fit
  cut now says the passages and the tokens it sends: its status line and
  the facts its answer keeps gave the builder's numbers, those of the
  text before the fit ("40 chunks, cut" when 4 were sent). The builder
  notes where the words of each passage begin in its text and counts
  what a cut of it from its end sends; the fit always keeps a beginning
  of the text, and a text that could not be counted would still be sent
  and said, with the builder's numbers. Contracts PCC1-PCC5.
- A project turn no longer loses its passages without saying so. With
  the context optimizer on (the shipped default), the executor left the
  project's context to the optimizer and skipped its own composition, so
  three turns answered without the project's passages, and only a log
  line knew: an optimizer that raised handed the turn to the manual
  pipeline, which built the window without them; the optimizer was handed
  the turn's project only when the prompt templates could load; and a
  conversation turn whose conversation manager was missing went the
  single-turn way, where nothing composed the project. Now the turn's
  project is read once, whatever the templates say; the optimizer
  composes the project only when it is called; and the manual pipeline
  that takes over from a failed optimizer composes the project as its own
  path does, in the same place of the turn and with its status lines. A
  project's text that nothing can wrap as data is withheld, as before,
  and the turn now says so after the passages' line, which no longer
  holds, in the chat's loader too. Contracts PZ1-PZ6.
- A question asked with "where", "when", "why", "whom" or "whose", or in
  French with "quand", "pourquoi", "combien", "lequel", "laquelle",
  "lesquels" or "lesquelles", no longer reaches the memory's anchors by
  that word: it was a term, so an anchor holding it ("Where I live does
  not matter") ranked with the one that answers. The twelve join the words
  a question asks with; "ou" was already set aside as a function word. The
  cost: a name or a title made of one of them alone (a boat called the
  Pourquoi-Pas, the song "Why") no longer reaches its anchor by it. A
  replay registered before it ran (LoCoMo, ten conversations, 1 530
  questions with an answer) kept the answer's words in the window as well:
  +0.001 [-0.002, +0.004]. Contracts QW1-QW2 in
  `tests/test_question_words_contracts.py`.
- Importing the network manager no longer reaches the inference engine.
  Its module ran a health check when it was loaded, so importing the
  executor, which imports it, asked the engine before anything ran. The
  first check now runs when the API starts (its lifespan, off the event
  loop; a check that fails is an offline status, never a boot that does
  not happen), or else at the first read of `is_online` on a path with no
  start, such as the command line's first question, once, under a lock;
  a check that fails leaves the manager offline and checked, not retried
  at each read. Contracts NI1-NI4 in
  `tests/test_network_first_check_contracts.py`.
- The Mycelium's vectors are computed on a machine that never ran its
  encoder. The resource governor read a model's parameter size in
  billions only, and Ollama shows the small models in millions
  (`271.00M` for embeddinggemma-2): the encoder was sized at nothing, no
  estimate was made, and with no load of it ever observed or learned the
  vector pass, a background load, was refused for good as a cost unknown.
  A size in millions (`M`) or thousands (`K`) is now read as the billions
  it makes, and the static estimate prices the encoder; a label that is
  no size still reads as none. Contracts GS1-GS3 in
  `tests/test_governor_size_units_contracts.py`.
- [SECURITY] Tries sent together are each counted. A login asked the
  limiter, checked the password, then counted the failure, so tries sent
  together all passed the limiter before the first was counted, as many
  as the server's thread pool runs; the second step and the enrolment at
  login counted a code after reading it, and the account's TOTP and
  recovery windows were read and written back unguarded. Now a login
  checks one password at a time for an address and for an account, and
  refuses (429) one that finds another being checked before reading its
  password; a code is counted before it is read, and the account's
  windows are read and written under one lock. Two right TOTP codes sent
  together both signed in, the replay guard reading the last step used
  before either wrote it: a step is now written only over an earlier
  one, and a code that cannot write it is refused. And every load of a
  wrapped key file derived its key again (Argon2id over 64 MiB, or
  PBKDF2), on the event loop for the security mode's status, its mode
  reads, a downgrade and a plugin approval: every request waited. A
  wrapped key file is now unwrapped once per process for each text and
  the passphrase the backend was started with.
- [SECURITY] A plugin installed from a URL asks the archive's SHA-256,
  and registration closes past the first account. As shipped, an install
  from a URL took no digest: whoever served the URL, or a URL it
  redirected to, chose the code; and a digest of the wrong shape was
  only found wrong after the download. `install.require_hash` is now
  true in `plugin_marketplace.yaml` and in the installer's defaults: an
  install given no digest, or one that is not 64 hexadecimal characters,
  is refused before anything is fetched. Registration was open as
  shipped, and allowed in Bulbe mode: anyone who reached the server made
  an account, and a second account turned single-user mode off for good.
  `users.allow_registration` is now false: registration makes the first
  account of an install with none, in any mode, and past it only where
  the configuration opens it in Daily mode; in Bulbe mode, or a mode
  that cannot be read, never. The owner adds the other accounts (`POST
  /api/auth/users`, and a form under Workshop > Security >
  Authentication mode), with the owner's own password. The accounts are
  counted and the new one written in one transaction, so two
  registrations sent together on an empty install make one account, and
  `users.max_users` holds accounts sent together; the security mode is
  read again when the account is written. The owner also lists and
  removes accounts and reads their audit, which took an admin's token; a
  new password of more than 72 bytes is refused, which bcrypt 5 raised
  on. Contracts dk1-dk10 in
  `tests/test_plugin_digest_and_closed_registration_contracts.py`; og2,
  en5, uc2 and a36 give way to them.
- [SECURITY] A failed import of the security mode, the database layer
  or the auth routes no longer opens a door, and the app no longer
  starts without its security headers. A security mode module that did
  not import read as Daily mode: the database encryption was not
  enforced, the rate limits stayed Daily's, the sandbox's strict
  settings were not pinned, search could be re-enabled and the semantic
  cache served its shared bucket. Now a mode module that is part of the
  tree and does not import (a circular import, a dependency of its own
  missing) reads as Bulbe mode; a tree with no mode module has no Bulbe
  there. A database encryption module that did not import opened the
  databases in plaintext in Daily mode, and a mode that could not be
  read there counted as Daily; thirty-seven modules that open a
  database also kept a plaintext fallback of their own, some for any
  error. Now an encryption or database module that is there and does
  not import refuses: the server does not start, `safe_connect`
  refuses every database, and a module with its own fallback does not
  import (`rag_dashboard.py` aside, sealed by the write census until
  its debt is paid); an unreadable mode counts as Bulbe.
  Twenty-one routers dropped their authentication when the auth routes
  did not import; twelve of them gave the routes an identity of no one,
  and the marketplace's a synthetic admin. Now they refuse every request
  (503), as the security routes did. The security headers and the
  content security policy were skipped, logged, when they could not be
  registered; now the app does not start without them. Contracts
  fi1-fi11 in
  `tests/test_failed_import_never_opens_a_door_contracts.py`; ft17,
  ft19, tl41, tl70 and tl71 give way to them.
- [SECURITY] Recovery codes and app passwords are no longer hashed
  under a public constant when no key loads, a TOTP secret that does
  not decrypt is said, and a signed token that does not say when it
  ends is refused. With no master key that loads, recovery codes and
  app passwords were hashed with an HMAC under the key file's first
  characters -- for a wrapped key file, the same on every machine -- or
  with plain SHA-256: a read of the 2FA store let a recovery code be
  searched offline at SHA-256's speed.
  Now they are hashed with scrypt under a salt of their own, which needs
  no secret, and before the store's write opens; the old hashes are
  still read, a recovery code once and marked for reissue, an app
  password rehashed on use. The two routes that make them hash off the
  event loop, and the ten of a set in one scheme. A recovery code keyed
  under the master key, met while no key loads, is said (503) rather
  than called wrong, and of two tries that read the same recovery code
  together, one uses it. A sealed
  TOTP secret that did not decrypt was handed on as the secret, so
  every code was invalid and the account lost its factor without a
  word, and encryption switched off left the key that sealed it unread;
  now the key that loads reads it, switched on or off, and a secret
  that still does not decrypt makes the login, the enrolment and the
  confirmation answer 503 with the reason: the login's try is spent,
  the account's given back, no code having been checked. A token with
  no `exp`, or one that is not a finite number (NaN and Infinity
  parse), never expired; now it is refused, and so is a token whose end
  lies further ahead than the configured access lifetime. Contracts
  ck1-ck11 in
  `tests/test_codes_secret_and_token_hold_without_their_key_contracts.py`;
  a8, a9, a10 and tf22 give way to them.
- [SECURITY] A ceremony's visual code is served to the account that asked
  for it only, and a limiter counts a client under an address it cannot
  choose. The codes of leaving Bulbe mode and of re-enabling search were
  served to any session, whoever asked, and any session could ask to
  leave Bulbe, replacing the owner's request; now the owner alone asks,
  another account's session gets 403 for the code, and no code is served
  once its request has ended. A re-enable request ended in its reply
  only: now it ends ten minutes after its cooldown, as the downgrade's
  does, its confirmation refused past it (410, for both) and the status
  no longer pending. The login, ceremony and second-factor limiters took
  X-Forwarded-For from a loopback peer, the upload and account limiters
  from anyone, and uvicorn, started with its defaults, already took it
  from 127.0.0.1, where every local client connects from: each could pick
  the address it was counted under, and the scheme the Host gate and the
  cookies read. Now no route reads a forwarded header and uvicorn reads
  none (every launcher, the image included, starts it with
  `--no-proxy-headers`): the Host gate takes the forwarded address and
  scheme from the proxies `api.trusted_proxies` of `security.yaml` lists
  only, none as shipped. A request that carries a forwarded header from
  any other peer is one client, `unlisted-proxy`, never a local one:
  behind a reverse proxy on this machine that adds X-Forwarded-For and is
  not listed, the localhost-only routes (device certificates, remote
  access) refuse its clients, Bulbe's local-only check rejects them, and
  the limiters count them as one. List such a proxy (listing `127.0.0.1`
  takes the header of every client of this machine). A front that adds
  no forwarded header (nginx's bare `proxy_pass`, a TCP forwarder) is not
  seen, its clients this machine's own, as before. Contracts va1-va8 in
  `tests/test_code_to_whom_asked_and_the_sockets_address_contracts.py`;
  b2, tg4, op7 and ul14 give way to them.
- [SECURITY] The security mode's routes pass both gates, and Bulbe mode
  serves this machine's clients on every path but the health check, its
  sockets included, and lets only them enter it. The routes under
  `/api/security/mode` were exempt from the CSRF check and, in Bulbe,
  from the mode's middleware; any signed-in session could cancel the
  owner's request to leave Bulbe; the sign-in routes, also waved through
  by that middleware before it read the mode, took a client of another
  machine or a forwarded request in Bulbe, and set the session cookies
  with the configured SameSite (Lax as shipped) rather than Bulbe's
  Strict; a websocket never met the middleware at all; and the CSRF
  check's exemption of `/api/health`, compared as a string, exempted the
  benchmark routes below it. Now the mode's routes are checked as any
  other (a forged request is refused by the CSRF check too, and in Bulbe
  a Bearer token is), cancelling is an owner's (403 for a session of an
  account that is not an owner's, and the request stands), and in Bulbe
  the middleware refuses a client that is not this machine's, or a
  forwarded request, on every path but `/api/health`, the sign-in and
  the schema included, closes such a client's websocket before it is
  accepted (one it opened in Daily, at its first message once Bulbe
  began), and makes every cookie it answers with Strict, the session's
  included. Such a client may not enter Bulbe either, which it could not
  leave: the escalation answers 403, and the emergency stop stops
  without its drop to Bulbe and says so, each refusal audited
  (`bulbe_entry_refused`). The CSRF exemptions are
  compared by whole segments, the health check exactly. The settings
  page says a refused cancel or escalation, and a refused status no
  longer makes the page a signed-in single-user session. The sign-in
  routes and the schema still take a Bearer token in Bulbe. Contracts
  mb1-mb10 in
  `tests/test_mode_routes_under_both_gates_contracts.py`.
- [SECURITY] Remote access now refuses a revoked device's certificate.
  The check of each request read the client certificate from a transport
  uvicorn never puts in a request's scope, so it ran only on a header a
  client chose to send, and the TLS layer loaded no CRL: a revoked
  device kept its access, before and after a restart. Now the launcher
  serves mTLS through a protocol that checks the client certificate at
  every connection, as soon as its handshake is done and before a request
  on it is read, and again every second while it is open, from the CRL
  and the devices' records on disk: a revoked certificate, one made again
  for its device since, and one that cannot be checked are refused.
  Revoking a device, or making its certificate again, ends its open
  connections, at once in the server that does it and within a second in
  another one -- the settings page talks to the loopback server, the
  devices to the mTLS one. A revocation now marks the device's record
  first, which refuses it, and takes the serial from it: a certificate
  file or a CA key that is gone, or a CRL that cannot be written, no
  longer leaves the device in. A revocation kept no earlier one when the
  CRL did not load, writing it again from nothing: the CRL is now written
  from the one before, its dates kept, and from every certificate the
  devices' records name as revoked or replaced (a device's record keeps
  the serials of the certificates it held before, from this version on),
  atomically, one revocation at a time across processes where `fcntl` is;
  the next revocation or certificate made again writes a CRL that does
  not load again, and so does revoking a device already revoked. A serial
  looked up in a CRL that does not load reads revoked. With remote access on and a TLS
  file missing, the launcher served the network address in plain HTTP,
  and without the CA asked no client certificate: an address that is not
  a loopback name is now served only with the whole mTLS, or not at all
  (`remote_bind_refused` audited). Contracts tg1-tg7 in
  `tests/test_revoked_device_never_reaches_the_api_contracts.py`.

- [SECURITY] The server no longer stops for good while pages load (contracts
  TT1-TT2). The SQLite inside the SQLCipher driver can deadlock when one
  thread opens an encrypted store while another closes it, and the whole
  process then waits for ever, Stop all included. SQLite 3.51.2 repairs it;
  until the driver ships it, openings and closings take turns in the process.
  A server without encryption was not concerned.

- [SECURITY] A request the Ollama engine's own client sends to this
  machine goes there, and only there. Ollama's client library follows a
  proxy of the environment (`HTTP_PROXY`, `ALL_PROXY`, a name in any
  case) even to a loopback address, and follows an engine's redirects: a
  request that Bulbe mode's gate, the Mycelium's checks or the title
  refiner had judged local could leave the machine through either, and
  one did, a question reaching a stand-in proxy in Bulbe mode. Now the
  client the engine builds for an address of this machine (as the
  shipped `backends.yaml`, with its host and timeout, always has it
  build) reads no proxy of the environment and follows no redirect; a
  redirect fails with the engine's status. It keeps the certificates the
  environment names (`SSL_CERT_FILE`, `SSL_CERT_DIR`), in the TLS context
  the installed httpx builds from them, so a local engine behind TLS is
  still reached. A client for another machine's
  address, which Daily mode lets the engine ask, is built as before,
  since a proxy may be needed to reach it. Not covered yet: the
  library's module-level client, which the engine uses when neither a
  host nor a valid timeout reaches it (a process that reads no
  `backends.yaml`, or a file without a timeout while `OLLAMA_HOST` is
  set); model lifecycle, which pulls, checks and deletes models through
  `requests` and that client (their names only); and the llama-server
  backend's requests. PX1-PX4 in the
  new `tests/test_engine_client_proxy_contracts.py`; OH11 is deselected
  and kept as OH12, the client's two new arguments added.

- [SECURITY] The Mycelium's encoder is asked only on this machine. Its
  bridge and reranker asked no model elsewhere, but its encoder did: a
  pass of vectors would send a corpus's texts, and a search its question,
  to whatever engine the registry resolved, on another machine in Daily
  mode. Now one rule decides for all three, whatever the mode: a backend
  in the process, or at a loopback or unspecified address, is on this
  machine; one that forwards its requests, or cannot say where it sends,
  is elsewhere. An encoder elsewhere leaves a pass and a question without
  vectors, said by name, and the search answers by its other stages. An
  engine on this machine that itself sends a request on (a model it
  serves from a cloud, a tunnel) is judged by its own address; and the
  engine clients still follow the environment's proxies and an engine's
  redirects, even for a loopback address, which no rule here can see.
  MV26 in `tests/test_mycelium_vector_contracts.py`.

- The Mycelium's vectors are asked under the name the engine knows the
  encoder by. Ollama resolves a model named without a tag to its
  `:latest` and shows every model it holds with its tag; the Mycelium
  asked the resource governor, and Ollama, under the name its settings
  give (`embeddinggemma-2`). The governor, which compares names as
  written, saw no resident: the encoder's cost was unknown, and the pass
  of vectors, asked as background work, was refused for good
  (`background_cost_unknown`, seen on 6 November with the encoder
  loaded). Now, when Ollama serves the encoder, the governor and the
  engine are both asked under its `:latest` (the tag read after the last
  colon that follows the last slash, so a registry's port is no tag), the
  call made under the admission's own ticket and the governor told which
  engine serves it; another engine is asked under the name as given, and
  the store keeps the encoder as the settings name it. The bridge and the
  reranker still ask under their settings' names, tagged as shipped.
  MV24-MV25 in `tests/test_mycelium_vector_contracts.py`.

- [SECURITY] In Bulbe mode a session now needs a second factor.
  The login asked a second factor only of an account that had one, so
  in Bulbe an account with none signed in with its password, and the
  registration gave a new account its tokens at once; the rule that
  Bulbe asks every account a factor (`is_2fa_required`) had no caller.
  Now the login and the registration of an account with no factor
  answer, in Bulbe and wherever the mode cannot be read, with an
  enrolment instead of tokens: `POST /api/auth/login/2fa/enrol/begin`
  sets a TOTP up for that account, and `.../enrol/complete` confirms it
  with one of its codes, makes the recovery codes, shown once, and gives
  the first session, audited `login_2fa_enrolled`; the code that
  confirmed it does not sign in again. An enrolment lasts five minutes
  from its latest begin and allows five wrong codes, an account five
  wrong confirmation codes in five minutes across its logins; it is
  never answered through `/login/2fa`. A TOTP confirmed meanwhile by
  another login of the account is never replaced -- the TOTP setup no
  longer overwrites an active secret, in the settings either (409) --,
  and a code checked against a secret another login set up again
  meanwhile activates nothing. The login and register
  pages answer it, and begin the session only once the recovery codes
  were shown. The enrolment trusts whoever completes it first: for an
  account with no factor yet, its password still decides who holds the
  factor, so set the factors up before switching to Bulbe.
  Refusing the login instead would have left such an account no way to
  enrol, since adding a factor needs a session, and Bulbe is also
  reached by the configuration, the emergency stop or a mode file that
  cannot be read. Where no TOTP can be set up (`pyotp` missing) both are
  refused (503) in Bulbe; the registration is refused too, in any mode,
  when the two-factor module cannot be reached, as the login already
  was, and in both cases before any account is made. Security keys are
  added from the settings once signed in, and a session opened before
  the switch to Bulbe is not ended by it. en1-en7 in the new
  `tests/test_bulbe_login_enrols_a_factor_contracts.py` and
  `tests/test_bulbe_login_enrols_a_factor_frontend_contracts.py`; en7
  in place of vb1 and vb3 of
  `tests/test_auth_2fa_verification_bounds_contracts.py`, which took the
  code that had confirmed a TOTP for a first use, deselected.

- [SECURITY] The audit chain no longer re-anchors in silence. Its
  startup check recreated a missing anchor file without a word, and
  passed over an anchor it did not recognize or one written under
  another key -- so deleting or garbling the anchor, or forging one
  without the key, hid a truncated chain --; it never compared the
  anchored hash, so a chain rewritten and rehashed at the anchored
  height passed; each verdict was one log line, the anchor moved by the
  next entry; and a chain truncated while the backend ran was anchored
  over by its next entry. Now every verdict but an anchor that verifies,
  and a chain grown past it, is written into the chain itself as an
  `audit_anchor_<verdict>` entry, and only then does the anchor move,
  past it: `tampered`, `truncated` and `rewritten` are critical under a
  master key and warnings without one; a missing, unrecognized or
  other-key anchor, one that cannot be looked at, and a comparison that
  failed -- said once, and run again until it concludes -- are
  warnings. A walk of the chain that fails no longer keeps the anchor
  from being compared. Each entry the running backend writes first
  checks that the chain still holds what it last anchored, and says a
  truncation, an older copy put back or a rewrite right after it. A
  process where a key is configured but does not load leaves an anchor
  written under a key as it is, and writes no verdict; one whose check
  ran under a key never writes an anchor without it.
  `GET /api/security/audit-chain/status` reports the verdict under
  `anchor`. The anchor is read without blocking and without following a
  link -- a FIFO at its name held the first connection to the chain --
  and written whole, never through a link at its name. Under a key, the
  anchor names a truncation only while it is itself intact: deleted,
  garbled or replaced, it gives a warning that does not name it. A
  chain and an anchor both deleted still look like a first run, and an
  older anchor put back with a chain truncated to its height still
  passes; an anchor exported since and kept off the machine shows both.
  ta1-ta10 in the new
  `tests/test_audit_anchor_says_what_it_saw_contracts.py`.
- In Bulbe mode the server no longer starts when the startup security
  checklist could not run. The check that refuses a start when Ollama
  listens on every network interface -- and nothing after the start
  refuses over that -- reported itself passed when it failed before it
  could look, a checklist that raised let the start go on, and a
  checklist that did not load was skipped with a warning, so Bulbe
  served with Ollama perhaps open to the network. Now each of these
  refuses the start in Bulbe mode, and in a mode that cannot be read or
  is not exactly `daily` or `bulbe`, naming the error; in Daily mode
  the start goes on as before. Each check now runs on its own: one
  whose error escapes it is reported as not checked -- a warning, but
  for the Ollama check in Bulbe mode -- and the others still run, where
  one such error stopped the whole checklist; checks that catch their
  own errors report as before. The Ollama check reads `ss` whatever
  bytes a process name holds. The start runs the checklist afresh,
  never an earlier run's result. An address the Ollama check cannot
  determine still passes. ub1-ub8 in the new
  `tests/test_bulbe_never_boots_unchecked_contracts.py`.
- With encryption turned on, no conversation message or title, memory
  fact or two-factor secret is written in clear any more. A
  `security.yaml` that could not be read or parsed counted as encryption
  off, a key that did not load (the key file gone, a wrapped key file
  without `OPTI_KEYFILE_PASSPHRASE`) turned field encryption off with
  one log line, a failing cipher stored the text as it was, and
  encryption turned on while the platform ran was not applied until it
  restarted.
  Now the chat refuses each turn and says why; naming or renaming a
  conversation, giving its title back to the automatic rule and
  enrolling a two-factor authenticator answer 503 with the reason; and
  `GET /api/security/encryption` says it in `refusing`, until a key
  loads, the file is mended or the cipher seals again -- a key file put
  back and `security.yaml` are read at the next write; the command line,
  remote inference and the benchmarks log the save they could not make.
  What is already sealed is still read with a key that loads. ef1-ef6 in
  the new
  `tests/test_field_encryption_fails_closed_contracts.py`.
- Changing the security configuration through the API now asks the
  owner's password. `PUT /api/security/config` could turn off the login
  rate limiter, encryption, the cookie settings, CORS and the security
  headers for any session -- in single-user Daily mode, any local
  request -- where lowering a protection elsewhere asks the owner's
  password. Its body now carries `password`, every change of any section
  asks it, refusals are audited, and changes are audited by section name
  where the audit can write. With no account made yet, single-user mode
  has no owner's password, and every change is refused (403) until the
  account is created. The routes that rewrite `security.yaml` (the
  configuration, encryption setup, remote access on and off) no longer
  write over a `security.yaml` that is there but cannot be loaded --
  unreadable, not YAML, not a mapping, not a regular file -- keeping
  only what they changed and dropping the security mode: they answer 409
  with the reason and leave the file as it is. A section they change
  that is not a mapping is refused the same way, before any key or TLS
  file is made, where encryption setup could make a key and remote
  access could make its TLS files before failing on it. sy1-sy4 in the
  new `tests/test_security_config_asks_the_owner_contracts.py`.
- A security mode lock file that is there but cannot be read no longer
  lets `security.yaml` alone choose the mode. When the lock file beside
  the databases could not be read -- its permissions, a folder at its
  name, a folder that cannot be searched, bytes that are not text -- or
  held nothing, the platform read the mode from `security.yaml` alone,
  as for a fresh install with no lock file: making the lock unreadable
  and writing `security_mode: daily` gave Daily mode without the
  downgrade ceremony. Such a lock file now reads Bulbe, failing secure,
  logged with the reason and recorded in the audit chain where it takes
  records; `check` and the security mode status say why, and the mode
  comes back once the file can be read again. The emergency stop now
  writes Bulbe even when the mode already reads Bulbe only because of
  such a fault, so the stop outlasts the repair. A FIFO at the lock's
  name no longer holds every reader of the mode. A lock file that is not
  there at all still leaves `security.yaml` to say the mode. lk1-lk4 in
  the new `tests/test_mode_lock_unread_gives_bulbe_contracts.py`.
- An authentication settings file that cannot be read whole no longer
  opens the door. When `auth.yaml` failed to load -- a typo that breaks
  the YAML, a file the server cannot read -- the server fell back to
  single-user mode with registration open, and a file cut short or with
  a setting misspelt read those settings open the same way: on an
  install where the owner had turned both off, anyone reaching it could
  register, and while at most one account existed no sign-in was asked
  at all. A file that does not load now means sign-in required and
  registration closed, and a missing or misspelt setting reads closed;
  the server says why in its log and in its auth status, refuses to
  switch the mode until the file is fixed and the server restarted, and
  writes the file whole, keeping its permissions, when it switches.
  uc1-uc3 in the new
  `tests/test_auth_config_unread_closes_the_door_contracts.py`.
- A web page of another site can no longer send a state-changing request
  through the local API. Any page could post a form, or send a request
  it does not ask to read, to `127.0.0.1` itself; in single-user Daily
  mode such a request ran as the local user, the cross-site request
  check being skipped there. Every request but a GET, a HEAD or an
  OPTIONS that a browser sends for a page of another site -- by its
  `Origin`, or its `Sec-Fetch-Site` when it sends no Origin -- is now
  refused, in every mode. Pages of this machine and command-line clients
  are answered as before; a page served under a name listed under
  `api.hosts` changes something only over https. xs1-xs3 in the new
  `tests/test_api_changes_nothing_for_another_site_contracts.py`.
- The API now answers only the names the machine is served as. A web
  page from anywhere could rebind its own name to this machine (DNS
  rebinding) and then reach the local API as its own site: CORS never
  applied, and in single-user Daily mode the page acted as the local
  user -- reading conversations, changing settings, running sandbox
  commands. A request or a websocket addressed to any name but
  `localhost`, `127.0.0.1` or `[::1]` is now refused before anything
  else runs. A machine reached under other names (a LAN name, an
  address) lists them under `api.hosts` in `security.yaml` and restarts
  the server, or only the loopback names answer: see SECURITY.md.
  hg1-hg3 in the new
  `tests/test_api_answers_only_its_host_names_contracts.py`.
- A copy into or out of a sandbox works on the sandbox it started with.
  The host's copies -- an upload, a copy of files or of a folder, a
  clone, and the copy of approved files back to the host -- found their
  sandbox by name while they ran: when the sandbox was destroyed and
  another made under the same name in that instant (a client that names
  its sandbox, or the chat's coding agent after a sweep), a copy in
  wrote into the new sandbox while answering that the old one was
  destroyed, and a copy out sent the new sandbox's approved files to the
  host. A destroy still stops a copy out, even while the old sandbox's
  folder is being removed. ho1-ho3 in the new
  `tests/test_sandbox_copies_work_on_the_held_session_contracts.py`.
- A sandbox made again under the name of one that ended no longer
  inherits its review baseline. The files recorded when they were copied
  in, and the folder a clone came from (the apply's default target),
  were kept by sandbox name, and only the destroy button forgot them: a
  sandbox swept when idle, cleaned up or destroyed by an agent left
  them. A sandbox made again under that name -- as the chat's coding
  agent does after every sweep of its own, or a client that names its
  sandbox -- had its review list the old sandbox's files as deleted and
  its apply default onto the old clone's host folder: a deletion
  confirmed from that review removed host files the new sandbox never
  held. The baseline now belongs to the workspace folder it was recorded
  for (each sandbox made gets its own), and the review reads only its
  own. ob1-ob4 in the new
  `tests/test_sandbox_review_baseline_owned_contracts.py`.
- Reviewing a sandbox's changes keeps it from the idle sweep, and a
  review that a destroy overtakes says so. The review (the panel's
  "review changes", the deletion confirmation and the apply's own check)
  walks the live workspace and compares it with the files recorded when
  they were copied in: a recorded file it does not find reads as
  deleted. It ran with its sandbox in no use, so an idle sandbox swept
  during the walk had the files the walk had not reached yet listed as
  deleted: a false review, for a sandbox that was gone. An explicit
  destroy during the walk did the same, and one just before it made the
  review fail with an internal error (500). Now the walk runs with its
  sandbox in use, which the sweep skips; being reviewed is not activity,
  so a sandbox idle past its TTL is swept as before once no review runs.
  A review that a destroy overtakes answers "Session ... was destroyed
  while it was reviewed" (404), also inside the apply, which then writes
  nothing and answers the same instead of a drift (409). When another
  sandbox is made under the same id meanwhile, the apply never reviews
  it in its place, nor takes its approvals or deletion confirmations
  for its own. An unknown or ended sandbox and a walk that fails with
  its sandbox alive answer as before. rh1-rh3 in the new
  `tests/test_sandbox_review_in_use_contracts.py`.
- The agent's file tools keep their sandbox from the idle sweep while they
  work, and each call counts as activity. The agent's tool session is
  unbound, so the sweep destroys it once idle past its TTL with no command
  running; `create_file`, `str_replace`, `view`, `grep`, `glob` and `ls`
  counted no activity and did not mark the workspace in use. An agent that
  wrote and read files without running a command in between was idle to
  the sweep: its session could be destroyed between two calls (the next
  answered "Session not found", the work gone) or under a write (the tool
  answered "File created" for a file in a removed workspace). Now each
  runs with its session in use, and its end counts as activity on that
  session even when it answers an error (a path out of the workspace, no
  match): the agent calling a tool is the agent working. The same handlers
  serve the sandbox panel's tool route, the global tool registry's sandbox
  tools, the chat's coding agent, the quick sandbox, the chat's code check
  and the eval runner's fixtures, which hold and count alike. A write that
  the user's destroy or the emergency stop overtakes answers "Session ...
  was destroyed while the file was written", also where the write failed
  for the removal; a read keeps its own answer. A session already ended is
  answered as before. fh1-fh3 in the new
  `tests/test_sandbox_agent_file_tools_in_use_contracts.py`.
- A sandbox command the stop button or its sandbox's destroy ended says
  so. It was answered as any command a signal ended: its return code, its
  output so far, and nothing else, through the destroy route, the panel's
  stop, `cleanup_all` and the emergency stop's "destroy sandboxes" step
  alike; the panel, the chat's code execution and the agent's bash tool,
  which hands the answer to the model, could not tell it from a command
  that killed itself or ran out of memory. Now its stderr ends with
  "Command stopped by the stop button" or "Command stopped: its sandbox
  was destroyed", after its truncation mark when it was cut (the agent's
  bash tool adds its own note of the cut after it, as before), and the
  answer's `stopped` says which; the first of a stop and a destroy that
  both came is the one told. Its return code and its output so far are as
  before. A command whose leader had already ended when the stop or the
  destroy came -- on its own or by its own signal, even with jobs still
  holding its output, which the stop or the destroy then ends --, one that
  killed itself, and one that timed out are answered as before. sb1-sb3 in
  the new `tests/test_sandbox_stopped_command_says_so_contracts.py`.
- The idle sweep never takes a sandbox workspace while the host copies
  into it or out of it. It destroyed an unbound session idle past its TTL
  that ran no command, and the host's own work on a workspace is no
  command: an upload, a copy of files or of a folder, a clone of a shared
  folder, the apply of reviewed changes and the copy-out of approved files
  counted as activity only when they ended (the copy of files and the
  copy-out never), and nothing marked them as running. A list of the
  panel's -- each one sweeps -- that came while one ran removed the
  workspace under it: an upload's files went with the tree while the
  upload answered that it wrote them, a clone was cut, an apply or a
  copy-out wrote part of what was asked to the host and dropped the rest.
  Now each runs with its session in use, which the sweep skips and its
  check made again under the lock declines; being in use is no activity,
  so an operation refused whole leaves an idle session as idle as it was,
  and the copy of files counts as activity when it ends, as the other
  copies in do. An explicit destroy is not held off: a copy into the
  workspace it overtakes answers that the session was destroyed -- never
  with files that went with the workspace, nor with the error the removal
  caused (the upload's route answers it 404) --, while an apply or a
  copy-out keeps its answer, what it wrote being on the host. The agent's
  file tools are not held this way. hu1-hu4 in the new
  `tests/test_sandbox_host_writes_in_use_contracts.py`.
- The tempdir backend runs each command in a PID namespace of its own
  where the system allows it, so that nothing a command starts outlives
  it. A command ran as `unshare --user --net -- bash -c ...`: a background
  job once the command returned, or a process moved out of its group with
  `setsid`, ran on, out of reach of the stop button and of a destroy, on a
  workspace being removed. Now the command runs under `unshare --user
  --net --pid --fork --kill-child`, as the foreground child of a shell
  that is the namespace's first process: when that shell ends -- the
  command returned, or a stop or a destroy killed it -- the kernel kills
  every process left in the namespace, and the command can neither make
  that shell leave its group nor clear its death signal (where ptrace
  reaches only a process's descendants, Yama's default). The command's
  signals, traps and stdin are as before. As under bubblewrap, its shell
  is PID 2, a command that dies of a signal is answered 128 plus its
  number (`kill $$`: 143; it was -15), and a background job's output after
  its command returned is lost; `/proc` stays the host's, so `/proc/$$` no
  longer names the command (`/proc/self` does). Where the system refuses
  an unprivileged PID namespace, the user and network namespace alone,
  then plain bash, as before, and the log says which. pj1-pj3 in the new
  `tests/test_sandbox_tempdir_pid_namespace_contracts.py`.
- A sandbox's destroy stops the commands running in it, and every command
  of a session is tracked. The destroy -- through its route, `cleanup_all`
  and the emergency stop's "destroy sandboxes" step -- removed the
  workspace while its running command went on until it ended or timed out.
  The registry of running commands held one per session: a second command
  overwrote the first's entry and the first's end removed the second's,
  which then ran out of reach of the stop button, its session shown idle
  and open to the idle sweep. Now the registry keeps every running command
  of a session, `stop_command` kills them all, and a destroy kills them
  before it removes the workspace (a process that outlives its command
  dies with it in a PID namespace: bubblewrap's, or the tempdir backend's
  where the system allows one, as the entry above says). A command whose
  session a destroy ended after its caller checked it is killed as it
  starts and answered as an execution error; the idle sweep checks again,
  under the lock that ends a session, that it is still idle (a command
  starting to run counts as activity, a refused one does not); and a
  command already reaped is never signalled by its freed pid. kr1-kr6 in
  the new `tests/test_sandbox_destroy_stops_commands_contracts.py`.
- A sandbox's destroy removes a workspace its code froze, and a workspace
  it cannot remove stays counted. The destroy removed the workspace
  ignoring every error, then dropped the session and released its hold
  whether or not the folder was gone: a folder whose write bit the
  sandbox's code removed survived with its files, counted by nothing and
  removed by nothing, not even by the next start. Now the removal walks
  the workspace by descriptors, never through a link, at most 32 levels
  held (a folder deeper is moved up and removed from there), and gives a
  folder that denies its own emptying its owner's rights back on the way;
  a start removes a frozen orphan the same way, and checks one whose own
  folder was shut after giving its rights back. A workspace that still
  stands -- a folder a running command keeps filling -- keeps its hold and
  counts against `max_concurrent_sessions` (a creation it refuses says so,
  and the status counts it) until the idle sweep or `cleanup_all` removes
  it. lo1-lo8 in the new
  `tests/test_sandbox_destroy_leftovers_contracts.py`; wl3 and wl4 give
  way to lo7 and lo8.
- The sandbox's limit on concurrent sessions holds when creations race,
  and counts every sandbox. A creation counted the active sessions against
  `max_concurrent_sessions`, made its workspace outside the lock, and
  registered it checking only that its id was free: creations racing for
  the last free places all registered, past the limit. And the notes'
  caption and transcription routes made a sandbox manager of their own for
  each request, whose disposable sessions no limit counted. Now the
  registration counts the active sessions again, under the lock that
  registers -- a creation that finds the limit reached there is refused
  with the limit's message and its workspace removed, as one that lost its
  id is -- and the notes routes use the manager every sandbox route
  shares: a caption or a transcription finding no free place is refused,
  as any other sandbox is. nl1-nl3 in the new
  `tests/test_sandbox_session_limit_holds_contracts.py`.
- [SECURITY] The agent's glob walks no link. It checked its base folder
  beneath the workspace and then walked the pattern with `Path.glob`, by
  path: a link the model made to a host folder -- `/` itself -- under a
  literal segment or a `*` made the server walk that host tree,
  synchronously, in the agent's turn (nothing of it was returned; each
  result was checked beneath the workspace), and a leading `..` walked the
  folder that holds every workspace. Now the pattern is walked through
  descriptors from its base folder: each folder opened from its parent's
  without following a link, each entry read itself, a folder entered only
  while the pattern can still match below it, 128 folders deep at most,
  the reply saying how many it left. A link -- to a host folder or to a
  folder of the workspace -- is neither walked nor returned (grep and ls
  already skipped links), and each file is returned once. The answers are
  pathlib's on Python 3.13, on every Python: `**` inside a segment counts
  as `*`, a `**` last matches the files below, repeated `**` read as one,
  a pattern ending with a slash names folders only and finds no file, one
  naming nothing but its base, or holding a NUL, is refused; a folder that
  may be searched but not listed is looked into by literal names alone;
  leading `..` segments move the base up, never above the workspace (a
  pattern that would leave it finds nothing), and a `..` past the
  pattern's start is refused. gw1-gw5 in the new
  `tests/test_sandbox_glob_walks_no_link_contracts.py`.
- [SECURITY] The panel's reads of a workspace never follow a link the
  sandbox put there. Six host-side reads serve the panel, and each read by
  path. A provision (`POST /api/sandbox/{id}/provision`) opened the
  requirements file it names without resolving it: a requirements file the
  sandbox made a link to a host file was read, with no race, and its lines
  came back in the refusal's detail. The file list (`GET
  /api/sandbox/files/{id}`, and the coding agents' and the quick sandbox's
  lists) showed a link to a host file with that file's size and time, and
  walked into a folder the sandbox swapped for a link while it walked. The
  preview showed, and the download sent, a host file through a link put at
  the name after their check. The diff review hashed, and the apply copied
  into its target, a file through a link put at its name after their
  checks: the apply could write a host file's bytes where the human had
  reviewed the workspace's. Now a provision resolves the links inside the
  workspace, as the sandbox's pip does, and reads the resolved file
  beneath the workspace through no link: a requirements file that leads
  out of the workspace, meets a link put after the check, or has a second
  name, is not a file in the workspace (the 400 as before); one larger
  than the validator's size bound is refused by its bytes, unread. The
  file list walks the workspace through descriptors, each folder opened
  from its parent's, each entry read itself: a link is neither followed
  nor listed (a copy out refuses it), a FIFO is still listed, folders come
  by name, and the list goes 128 folders deep. The diff review walks the
  same way and hashes each file through a descriptor; an entry it cannot
  read -- a folder it may not search, a file it may not read, a folder
  swapped for a link while it walks -- refuses the review (409), where an
  unread file read as deleted. The preview, the download and the apply
  open the checked path once beneath the workspace through no link and
  without waiting, as an export reads its source, and read, send or copy
  that descriptor's file; a link, anything but a regular file, or a second
  name of a file is refused, saying which (a second name was served and
  applied). The download names the path as before and sends the file
  through `/proc/self/fd`, or from the descriptor where there is none, and
  declines a server's offer to send the path itself later. The apply
  hashes the bytes it copies and moves them over its target only when they
  are the bytes the human reviewed. wr1-wr6 in the new
  `tests/test_sandbox_panel_reads_follow_no_link_contracts.py`.
- [SECURITY] The agent's file tools never follow a link the sandbox puts
  on a path they checked. view, create_file and str_replace -- the tools
  the agents, `POST /api/sandbox/execute` and the code runner use inside a
  workspace -- and the agent's grep, glob and ls checked a path (a link
  inside the workspace resolved, nothing outside) and then worked on it by
  path: a link the sandbox put there in between, while one of its commands
  ran, was followed, so the model's content was written into a host file,
  a host file's bytes, size or kind were shown to the model, and an edit
  could read one file and write another. The Svelte check after a write
  read its file the same way. view's listing tested each entry through its
  link, so a link to a host folder showed as a folder of the workspace,
  and ls did so for a link put after its own check. A FIFO at a file's
  name made create_file wait forever, and one in a searched folder made
  grep wait. Now the checked path is reached beneath the workspace one
  component at a time without following a link -- a link inside the
  workspace, such as a virtual environment's, still resolves at the check
  as before -- and a link met there now is refused, never followed. A file
  is opened once, without waiting, and read, sized and written through
  that descriptor: an edit writes the file it read, a file overwritten is
  written in place, keeping its mode and its other names, a new one is
  made only where nothing stands, with the mode `open` gave it, and view
  never reads past its cap, even a file that grows. Listings and grep's
  walk read each entry itself: view shows a link as `[LINK]`, whatever it
  points at (a link to a folder of the workspace too), ls and grep skip it
  as before. grep walks each folder from its parent's descriptor and reads
  each file from its folder's, never opens a FIFO -- in a folder it
  searches, counted as skipped, or named as its target --, and searches
  128 folders deep, saying how many it left. glob keeps only regular files
  its results' real paths reach beneath the workspace through no link; its
  pattern walk still follows a link inside the workspace, as before. A
  text that cannot be encoded leaves the file whole and the tool answers
  (an edit emptied its file, and both tools raised). view, str_replace and
  ls answer a path beneath a folder they may not search with that refusal,
  where they said the path was not there. The panel's own reads of a
  workspace -- its file list, a preview, a download, the requirements file
  a provision reads -- are not changed here. fw1-fw6 in the new
  `tests/test_sandbox_file_tools_follow_no_link_contracts.py`.
- [SECURITY] A copy into a sandbox never writes through a link the sandbox
  put in its workspace. A coding task's project was copied into its
  workspace with `shutil.copytree`, merged into what was there: a link the
  sandbox's code had left at the project's name, or below it at a name the
  project also holds, sent the copy onto host files, made host folders and
  changed host folders' modes; a project path ending in `..` landed beside
  the workspace. An injected file (`POST /api/sandbox/inject`) was written
  through a link put at its name after its check, through a link to
  another file of the workspace, and in place into a second name of a host
  file. An upload and a clone, which refuse a name already taken, still
  opened each file by path after that check: a link put there while a
  command ran was followed, and the clone copied its status through it.
  Now every copy into a workspace reaches its folders one component at a
  time without following a link (a link on the way to a destination folder
  is refused, even one that stays inside the workspace, and so is a
  destination folder written with `..`), an upload or a clone creates each
  file only where nothing stands, and a clone that meets something put at
  a folder's place while it ran is refused (409, as when it met a file
  there). An injected file over a regular file with one name is written in
  place, through no link, as before (a file injected onto itself is
  refused, as before); any other entry at its name -- a link, a second
  name, a file its owner may not write -- is replaced by a copy written
  under a fresh name and renamed over it, never written through; a folder
  at its name is refused. An injected project still follows the links of
  the host folder it copies, copies the rest when an entry fails and names
  the failures, and counts the files it wrote (it counted every file under
  its destination); a link in it back to a folder above it, and a device
  in it (which the copy read), are refused. Copies keep their source's
  permission bits and times, no longer its setuid, setgid and sticky bits
  nor its extended attributes. The file tools the agents and `POST
  /api/sandbox/execute` use, which check a path and then write it by path,
  are not changed here. in1-in5 in the new
  `tests/test_sandbox_copy_in_through_no_link_contracts.py`.
- [SECURITY] An export or a code run's copy out of a sandbox never
  overwrites a file, nor goes through a link. A code run's images were
  copied into the code output directory under the second and the file's
  name, opened for writing as they were: two runs in the same second
  writing one name shared one copy, and the first run's result named the
  second run's image. The file manager's "Approve & download" wrote each
  approved file under its own name into the export folder with
  `shutil.copy2`: an export of the same name -- another session's, another
  user's -- was overwritten, a link planted at the name was followed, the
  source was read through a link the sandbox could put in place of the
  approved file after the checks, and the export kept the sandbox's setuid
  and world-write bits. Now each copy is created with `O_EXCL` and
  `O_NOFOLLOW` under a name no file holds -- `<second>-<n>_<name>` for a
  run's, readable by its owner only, `<stem>-<n><suffix>` for an export, a
  random mark past a hundred, the name cut, whole characters at a time, to
  fit a file name; a copy that fails is removed, a run's overwritten first
  and removed as it is when that fails too, the run keeping its result. An
  export reads the file its check resolved one component at a time,
  through no link the sandbox put in its way after the check (a link
  inside the workspace that the check resolved is read where it points,
  inside the workspace), refuses anything but a regular file with one
  name, never waits on a FIFO, and takes the source's times and its mode
  without setuid, setgid, sticky or write for anyone but its owner. The
  file manager names each file written and says how many were not; a file
  refused so is one of them. The copy-out's default destination was
  relative to the server's current directory, and refused by its own check
  wherever the server was not started from the checkout's root: it is the
  export folder beside the package (`data/sandbox_exports` in a checkout).
  The workspaces' diff apply, which writes over host files by design, is
  not changed. uq1-uq9 in the new
  `tests/test_sandbox_copies_never_overwrite_contracts.py`.
- [SECURITY] A check of an answer's code keeps none of its outputs. When
  automatic checking is on, the code blocks of an answer run in a sandbox
  made for each run, and each run's new images and PDFs were copied to the
  code output directory, as a code panel's run copies its own and names
  them; a check's result names no file, and nothing reads the directory
  but the forgetting and the wipe: the copies were kept for nobody, by no
  conversation -- for good before the entry below, then until the next
  deletion of any conversation. Now a check tells the executor to keep
  none: its images are neither copied out nor named, and go with the
  check's sandbox. A run of the code panel keeps its outputs as before.
  vo1-vo4 in the new `tests/test_code_check_outputs_contracts.py`; ce8 and
  ce9 give way to vo3 and vo4.
- [SECURITY] A deleted conversation's code outputs go with it. A code run
  whose sandbox goes with it copies its new images and PDFs to the code
  output directory (`data/exec_outputs`) and names them in its result;
  they were kept flat, by no conversation: a deleted conversation's charts
  stayed there for good, and the account wipe did not reach them. Now a
  run of a conversation copies them into the conversation's own folder,
  named by a digest of its id (never the id as a path); a run of no
  conversation, into the directory itself. The code panel says the
  conversation it is open on, which it never did, and the route keeps a
  run by that conversation only while the conversation store holds it --
  an id it does not hold (a panel left open on a conversation deleted
  elsewhere, an address typed by hand) keeps none; the checks of an
  answer's code keep none at all (the entry above). A conversation's
  deletion asks for the outputs before it is committed, as it asks every
  store that keeps something drawn from the conversation beyond the
  process, whether this process ran code or not: its folder and every file
  at the top -- a run of no conversation's, or one an older version left
  with none kept, which may be the conversation's -- are overwritten, then
  removed; when they cannot be, the directory unreadable included, the
  deletion is refused by name, as by every store that cannot forget, and
  the conversation stays, its runs copying out again -- what was removed
  before the failure, as with every store asked before a refusal, stays
  removed. From then on the process copies out nothing of the deleted
  conversation; a run another process is making for it may still copy out
  after the deletion. The cost: the outputs of a run of no conversation
  last only until the next deletion of any conversation. The account wipe
  of a single-user install empties the whole directory, and names what
  stays; on an install of several users it names the outputs, kept by
  conversation, not by user. A deletion no longer loads the sandbox
  manager to learn that a conversation had no code sandbox. The files
  copied out of a sandbox on purpose (`sandbox exports`) are not touched.
  xo1-xo8 in the new `tests/test_code_outputs_forgetting_contracts.py`;
  dl6 and sk11 give way to xo5 and xo6.

- [SECURITY] A sandbox workspace in use is never removed by another
  sandbox manager. A manager starting (`reconcile_on_start`, on as
  shipped) removed every `sandbox-*` directory of its workspace base that
  its own sessions did not hold, and a new manager holds none: loading the
  sandbox module from a command line beside the server, or the note
  transcription and captioning routes, which build a manager per request
  inside the server, removed the live workspaces of every other manager --
  a coding session's or an agent run's files, under a command still
  running. Now each live workspace's directory is held by its manager
  under an exclusive lock (`flock`, on a descriptor the commands run in it
  do not inherit) from its making to its destruction, and a start removes
  only a directory whose lock it takes, under that lock: one another
  manager holds, in this process or another, is left and said; one it
  cannot open is left and said as not checked; one it cannot remove whole
  is left and said, and no longer counted as removed. A lock goes with its
  process, so a workspace whose manager is gone is removed by the next
  start, as before; a manager dropped with live sessions releases them as
  it is dropped. A workspace removed by another start between its making
  and its lock is made again, and a create of an id another create took
  meanwhile is refused, its workspace and its lock gone. Whether the
  workspace base's file system locks is asked once, as a manager starts:
  where it refuses `flock` (on a directory over NFS) or there is no
  `flock` (not POSIX), workspaces are made unheld and said, a start
  removes none, and orphans stay until removed by hand; where it locks, a
  lock that fails otherwise (descriptors exhausted) refuses the create and
  leaves nothing, never a workspace another start would remove.
  Destroying a workspace says a tree it could not remove whole. Until
  every process on the workspace base runs this version, an older start
  still removes what it does not hold, and an older server's workspaces
  are not held. wl1-wl5 in the new
  `tests/test_sandbox_workspace_ownership_contracts.py`.

- The cipher driver's errors are sqlite3's and stay the driver's own.
  Every connection to SQLCipher is made in `db_encryption`, which gives
  each of the driver's eight error classes its sqlite3 namesake as a base
  when it is imported, so the package's `except sqlite3.OperationalError`
  and its siblings catch the driver's errors. The namesake replaced the
  driver's own bases: the driver's `OperationalError` was no longer its
  `DatabaseError` nor its `Error`, and a class that refused the namesake
  was passed over in silence. Now the namesake comes first and the
  driver's bases stay, and a class that refuses is logged as an error and
  named. What stays apart from sqlite3, as the module now says: the
  driver's root `Error` and its `Warning`, which cannot take a sqlite3
  base (their base is `Exception` itself, and CPython changes a class's
  bases only for bases laid out like its old one); its `Warning` for two
  statements given to one `execute` and its `ValueError` for a NUL in a
  statement's text, which no `except sqlite3.Error` catches; and its
  `InterfaceError` for a parameter it cannot bind, where sqlite3 raises
  `ProgrammingError`. No handler of the package depends on one of these.
  dx1-dx3 in the new `tests/test_cipher_driver_errors_contracts.py`.

  Corrected: the entry "A deletion forgets what every store keyed by the
  conversation ...", thirteen comments, and the message of the change
  that told another process's deletion to the caches said the opposite:
  that the cipher driver's errors are not sqlite3's, that the semantic
  cache's first connection under it failed on a column it already had,
  and that its handlers do not catch the driver's errors. A probe of the
  driver without `db_encryption` said so; through `db_encryption`, as
  every connection is made, the driver's errors were caught by the
  clauses written for them, but for the cases above. The comments now
  give the reason each place asks or catches as it does. The contracts
  of that first entry keep a stand-in driver whose errors are not
  sqlite3's, and say it of SQLCipher's: a stricter case than the real
  one, left as written.

- [SECURITY] A deletion made by another process on the same data folder
  refuses the answer a request under way here was about to cache. The
  server and `oo chat` run the executor in two processes on one data
  folder, and both delete (the server through its routes, `oo chat` by
  accepting a proposal that deletes a skill or a note); the count of
  emptyings each cache judges a put by, and the conversations it forgot,
  lived in the process: a deletion in one emptied the files, and the
  other's request under way put its answer, drawn before the deletion,
  after it. Now each emptying, and each forgetting of a conversation, draws
  the cache file's generation (SQLite's `user_version`) anew in its own
  write, before its entries go, and counts the one it replaces when this
  process had not read it; each put -- the answer, the semantic entry, the
  question's embedding -- opens its write first, reads the generation
  there, and counts one it did not draw or read before as an emptying: an
  emptying that comes during the write waits for it and deletes its entry.
  Every write of the file takes the file's write lock before the lock the
  requests here take, and a deletion remembers its own draw inside its
  write, so its own deletions are counted once however they interleave; a
  put this process already refuses never opens the file, and no emptying,
  forgetting or put waiting on another process's write holds a lock the
  requests here take. The cost, refusals only: a process cannot tell when
  another's emptying came, so the requests it began before it next reads
  the file are refused, and so are those it began before its first
  reading of a file that was ever emptied. xp1-xp6 in the new
  `tests/test_cache_other_process_contracts.py`.

- [SECURITY] A later call of a chat turn is judged by the turn's beginning
  in the answer caches. Each answer a cache takes is refused when the cache
  was emptied since its request began, but a turn makes many requests -- a
  pipeline's steps, the agentic executor's passes, the self-correction's
  pass on its draft, the coding agent's phases --, each marked its own
  beginning, after the calls before it drew on the stores, though its prompt
  repeats their words: a deletion between the turn's beginning and a later
  call left that call's answer, drawn from the deleted words, put, and its
  question stored beside the response cache's entries for the semantic
  search. Now the chat route marks each turn it opens, before anything of it
  draws on a store (the pipeline runner and the agentic executor mark a turn
  handed to them the same way), and every later call of the turn begins from
  those marks (`cached_answers.begin_cached_request(run)`, each turn known
  by the stop its calls share, held weakly); a question's embedding is
  judged like a put; the executor's cascade and speculative paths mark their
  own request, no longer judged by what an earlier request on their thread
  saw; and a deletion in a folder whose caches have no file yet still counts
  its emptying when this process loaded them, so a request under way there
  is refused. tj1-tj6 in the new `tests/test_turn_cache_mark_contracts.py`;
  tj4 supersedes cf5.


- [SECURITY] A deletion leaves no answer drawn from what it deleted in
  the caches, and a deleted note's decided proposals go with it. The
  response cache and the semantic cache keep answers by the request and
  the prompt they were given for, and no entry says which documents,
  files, notes or skills that prompt held: a conversation's deletion
  forgot its cached answers, but the deletion of a knowledge-base
  document or collection, a project, a note or a skill forgot none -- an
  answer drawn from the deleted words stayed on disk until its time ran
  out, and an answer a request already under way put after the deletion
  was drawn from them too. A note's deletion never asked the review
  queue, which kept the proposals aimed at it and the acceptance that
  made it, its title and body. Now each of those deletions, here or a
  paired device's -- a project file's removal and a fact's erasure, here
  or a paired device's, too -- empties both caches whole, overwritten
  (`opti_oignon/cached_answers.py`), and an answer whose request began
  before an emptying is refused when it is put (the executor marks each
  request before its prompt draws on any store, and hands its mark to the
  cache right before its put); a cache that cannot be emptied is named
  (`not_forgotten`), and the deletion goes on. A chained step (a
  pipeline's, a self-correction's) is judged by its own beginning. A deleted
  note's decided proposals go; one still pending, and a declined one that
  would have made a note, stay, and one decided after the deletion goes
  with the next. cf1-cf8 in the new
  `tests/test_cache_forgetting_contracts.py`.

- [SECURITY] A deleted skill keeps no words, its deletion reaches the
  paired devices, and the account wipe removes the skills when the
  request names them. Deleting a skill archived its final version into
  its history first -- one more full copy of its text --, unlinked its
  file and two of its sidecars without overwriting them, and left its
  history, its sync mark and its folder, named by the skill; a failure
  was swallowed and the panel said "Deleted". Its tombstone named no
  skill, so a paired device refused it at the landing and kept the
  skill, serving it on; a deletion whose tombstone was not journalled
  left the skill's versions in the sync journal. The review queue kept
  the decided proposals that held its text, and the deferred ledger a
  paired device's offer of it. Now a deletion erases the skill's versions
  in the journal first, the floor they leave kept, then overwrites and
  removes its folder -- its history, its counter, its marks, its file
  last -- and its decided proposals; a pending proposal and a newer offer
  stay, listed for a decision. Its tombstone names the skill, and a
  paired device lands it -- one from a build before this by its key --
  and forgets the skill the same way; one that finds an offer of the
  skill waiting takes its place, the offer overwritten, and lands when
  approved. A history that cannot be removed, or a sync journal that
  cannot be written or loaded, refuses while the skill's file stays, the
  skill listed (503, "delete it again"); a queue or a ledger
  out of reach, and a tombstone the journal did not take, are named
  (`not_forgotten`, shown by the panel) -- an owed tombstone is published
  by the next deletion, whose sweep also removes what deletions before
  this left (a folder holding only what the registry writes beside a
  skill) and the decided proposals of skills deleted before. The wipe removes
  the skills only when the request names `skills` and repeats the
  preview's phrase (`remove 3 skills 8f1e`): every skill and draft
  through its deletion, and every skill a paired device offered. The
  export carries every skill, its text and the versions its history
  keeps. sk1-sk11 in the new `tests/test_skill_forgetting_contracts.py`;
  lc6, kb11 and pf13 give way to sk1, sk9 and sk11.

- [SECURITY] A document removed from the knowledge base keeps no words,
  and the account wipe removes the knowledge base when the request names
  it. Removing a document deleted its row and its citations on a
  connection that overwrote nothing, never emptied the log, and only
  logged a failure to remove its chunks -- the document gone from the
  list, its chunks still retrieved into answers; the injection audit
  (each flagged chunk's text and its file's path) and the ingest jobs
  (each file's path and name) were never told. An ingestion that was
  embedding a file when its collection was removed landed in a
  collection made again. The wipe could not remove the knowledge base,
  and no export carried it. Now a removal takes the chunks first -- one
  whose chunks cannot go refuses, the document kept and listed, said --,
  then the audit's entries of those chunks and the ingest records of the
  document, then its citations and its row, each overwritten, and every
  store's log emptied; a collection's removal is every one of its
  documents removed, with the jobs that stored into it and every audit
  entry of it. What a removal cannot finish -- a read or a write in
  progress keeping what was erased in a database's file, ingest records
  or an audit out of reach -- is named (`not_forgotten` in its answer,
  shown by the panels); the next removal finishes the ingest records,
  with what removals before this left (chunks whose document has no row,
  ingest records of documents gone), and the audit's clear or the wipe
  the audit's entries. Every write of the knowledge base holds one lock
  of the process, and a document lands only while its collection is
  still there and was not removed since its file began to be read or
  its page fetched -- made again under the same name or not; a removal
  stops the batch jobs storing into the collection, and what they still
  hold refuses to land. The wipe
  removes the knowledge base only when the request names `knowledge` and
  repeats the preview's phrase (`remove 8 knowledge-base documents
  8f1e`): every collection, the whole injection audit, every ingest job
  -- an install whose knowledge base has no document left still has its
  audit and its jobs cleared --, the logs emptied once, a collection that
  fails tried again and named.
  The export carries every collection, its documents and their chunks'
  text. The notes' wipe no longer stops at a note whose deletion fails:
  it is named and tried again, the others go and are counted. kb1-kb12
  in the new `tests/test_knowledge_forgetting_contracts.py`; pf12 gives
  way to kb11.

- [SECURITY] A sync round writes a version a paired device sent into its
  store only when this device's journal keeps it. Every received note,
  conversation, fact and skill was written into its store first, and only
  then did the journal's last-writer-wins choose the version it keeps, so
  a copy that lost was already written: a paired device's whole journal
  served again after its file was remade brought a note, a conversation
  or a fact deleted here back, with its words, while the journal kept the
  tombstone; a deletion older than an edit made here erased the
  conversation and its messages, hard-deleted the fact and hid the note
  the journal kept alive; an older version overwrote a newer one; of
  several versions in one batch, the last written stayed; a peer's
  deletion of a conversation that won the tie-break at the clock held here
  erased it, and its own erasure of the journal's versions left a floor the
  tombstone could not pass, so the deletion was never journalled nor told
  onward; the version the journal holds, served again, overwrote an edit
  made here that the journal could not take yet; a skill approved later
  from the panel was journalled and never written. Now each landing first
  asks the journal's verdict (`reconcile.received_wins`, the merge's own
  order, one pure function): a version is written only when the merge
  journals it -- above this device's version and at least every other
  version of the record in the batch, above the clock a deletion here
  erased, and not the one the journal already holds. A version that loses
  is never written and still reaches the merge, which keeps a concurrent
  divergence in its conflict log; a winner its store refuses takes its
  record's losers out with it, so the journal keeps what the store keeps;
  a journal that cannot be read lets no store be written, a note's edits
  included. A peer's deletion of a conversation erases the journal's
  versions of it with its words and keeps their floor under the
  tombstone's clock, so the tombstone journalled next passes it, and the
  journal is read again before the other landers judge, the conversation's
  forgetting having journalled the tombstones of what other stores drew
  from it. A skill approved from the panel lands behind the same verdict;
  one this device's skills cannot take is journalled nowhere and still
  waits, and the panel says so. An injected sink stands behind it too. The doctrine, written: a paired device is the
  user's own and is trusted, and the order of what it sends is settled by
  last-writer-wins. The write
  census counts the four landings gated behind the verdict (`sync.order`)
  and `veilid/sync_engine.py` owes nothing; its two over-counted sites (the
  peer store typed as a notes and a facts store by a shared local name) are
  gone with the names. lw1-lw13 in the new
  `tests/test_landing_verdict_contracts.py`.

- [SECURITY] A deleted project keeps no words, a removed file is no
  longer retrieved, and the account wipe removes the projects when the
  request names them. Deleting a project removed its folder and its rows,
  nothing overwritten, and never touched its index: every chunk of every
  file -- the text, its metadata, its vector -- stayed in the knowledge
  base's store. Removing a file left its chunks too, so the project went
  on retrieving a removed file into every turn of a linked conversation.
  The server's log named the projects and their files. Now a project's
  deletion removes its index first, then overwrites and removes every
  file and output under its folder (a link is removed, never followed),
  deletes its rows and its folder, and empties both stores' logs -- a read
  or a write in progress keeps what was erased in the database's file until
  it ends, and is named, the next deletion emptying it; removing a file removes its
  chunks, then its bytes, overwritten, and its row with the summary and key
  terms drawn from it; removing an output overwrites it. An indexing that
  was reading or embedding a file when it was removed keeps nothing, a
  query that was reading the index keeps no copy of what went, and a file
  added while its project is deleted leaves no bytes behind. A file
  another link also names -- a backup made of links -- is removed without
  its overwrite: its bytes are that copy's too; a file of the app's own it
  may not read or write is made so, then overwritten; a link is removed,
  never followed, and what it led to is left. The deletion's answer says
  each. Every overwrite the package does follows the same rule (a note's
  attachments, the command line's history, the learned router's model),
  which say it in the server's log. What a step could not remove is named
  (`not_forgotten` in the deletion's answer), and the next deletion's
  sweep removes it, with what deletions made before this left -- the
  index of projects already gone, the chunks of files already removed,
  their folders; the first start removes nothing. While ChromaDB's
  projects folder waits for `db_encryption migrate`, the index cannot be
  reached: it is named as left, and the first deletion after the
  migration removes it. The log names a project or a file by its id
  only. A project's file and output can now be downloaded
  (`GET /api/projects/{id}/files/{file_id}/content`,
  `.../outputs/{output_id}/content`), read from the project's own folder,
  where its deletion removes them, a link never followed at any level. In single-user mode, for the
  install's one user, the account wipe removes every project when the
  request names them (`remove=projects`) and repeats the phrase its
  preview gives (`remove 3 projects b2c1`, the four characters drawn from
  the projects, files and outputs counted; with the notes, one phrase for
  both), then sweeps what earlier deletions left and empties the logs once;
  a project whose deletion fails is tried again, then named, and the count
  is what went; without the request, the projects are left and named, as
  before.
  The account export carries every project, its instructions, the
  conversations linked to it and what was drawn from its files, their
  bytes downloaded from the project (named; `format_version` 1.4). "Your
  data" offers the projects apart, and says the files are downloaded from
  their project first.

- [SECURITY] A deleted note keeps no words, here or on the paired
  devices, and the account wipe removes the notes when the request names
  them. Deleting a note only set its flag: the row kept its title, body
  and tags, every attachment kept its transcript, caption and OCR text
  and its blob, the whole history of its body's edits stayed beside it,
  and the sync journal kept serving those edits to every paired device --
  an edit is never a tombstone, so no deletion took it out. A paired
  device that received the deletion kept the same. Now a note's deletion
  leaves a bare tombstone (the id, the flag and its times) and removes the
  attachments with their text, each blob overwritten before it is
  removed, the history of the note's edits and its checkpoint, and the
  journal's versions and edits of the note; the freed pages are
  overwritten and the logs emptied, and an edit appended while the
  deletion commits waits for it, then goes with the rest; deleting a note
  already dead keeps the tombstone the journal holds. A paired device's
  deletion does the same once its journal holds the tombstone -- once it
  won there; text typed there in the meantime goes with the note. A
  tombstone that loses to a later change of the note's title, tags or pin
  only hides the note, as before: no sweep takes such a note for a deleted
  one, and the attachments it took off the note are kept, by id, until a
  deletion wins; an attachment a winning version no longer names, or a
  paired device removed, keeps no blob here, and an attachment id that is
  no plain file name is refused. What a step could not remove is named
  (`not_forgotten` in the deletion's answer) and the next deletion's sweep
  finishes it, as it finishes what deletions made before this left -- the
  first start erases nothing; a deletion the sync journal could not take
  (sync off, the journal locked) is named as not told to the paired
  devices, and the next deletion, sweep or wipe publishes it. A note a paired device's later edit brings back arrives with
  its body. In single-user mode, for the install's one user, the account
  wipe removes every note when the request names them (`remove=notes`)
  and repeats the phrase its preview gives (`GET
  /api/users/{user_id}/data/wipe-preview?remove=notes`, which counts
  them, the notes hidden here that a paired device still shows included:
  `remove 12 notes a3f9`, the four characters drawn from the notes and
  attachments counted); notes or attachments that came or went since,
  a missing phrase, another name or another mode refuse it before
  anything is removed. Each note's deletion is published, so the paired
  devices forget the notes too when they next sync; with the sync journal
  unreadable, the notes hidden here are not counted, the preview says so,
  and the wipe names them as left. Without the request,
  the notes are left and named, as before. The account export now carries
  what that wipe removes -- every note with its edits and its attachments'
  text (their bytes stay in the app, named), and for the one user every
  conversation with its messages -- and names each part it could not read,
  conversations the store counts and its listing did not reach, or a count
  it could not read, included
  (`format_version` 1.3). The settings show the user their data ("Your
  data"): the export first, what a wipe removes and leaves, the notes
  chosen apart, and the phrase typed before the wipe. Not yet: a copy that
  loses to this device's version under last-writer-wins -- a paired
  device's journal served again after its file was remade, or an edit
  made there before the deletion arrived -- is still written into the
  store before the journal refuses it, and brings a deleted note,
  conversation or fact back, or hides a note the journal keeps alive.

- [SECURITY] The account wipe's answer names every store it leaves of an
  inventory a census keeps complete, and in single-user mode the wipe
  also empties the stores that only keep copies of the user's words. Its lists, said to be completed against
  the full at-rest inventory, were written by hand and tied to nothing:
  they missed the knowledge base -- which the wipe deleted in name only,
  looking for collections named for the user that nothing creates --,
  the coding agent's decision preferences, the command line's history,
  the skills, the note attachments, the project files, the code
  execution outputs and the sandbox's exports, among others; and three
  labels were wrong: the learned routing store keeps the queries word
  for word, the garden has no wipe of its own, and the "signed audit
  logs (RAG injection)" kept by design do not exist -- the injection
  audit is not signed, and keeps the flagged chunks' text. Every store
  the package keeps is now classified in one inventory
  (`store_inventory.py`): what it holds, and what the wipe does with
  it. A census keeps it complete against what the code spells -- every
  database name, in the package's modules and YAML files, and every name
  joined to a data folder, read through the constants that spell them,
  each from the modules its entry names; a join under a name built at
  run time is held to an entry that says so, and a store whose path
  comes only from a setting or an object's attribute is classified by
  hand -- and the wipe's lists are held equal to it. In
  single-user mode, asked for the install's one user, the wipe now also
  empties the coding agent's decision preferences, the humanizer's
  feedback, the learned router's queries and the model learned from
  them (a training under way never puts it back), the command line's
  history, the feedback store whole and the knowledge base's search
  log, overwritten in each database's file and in a file's bytes before
  it is removed (a database's journal is removed or emptied, not
  overwritten; a copy-on-write filesystem, a snapshot or a backup may
  keep older blocks); a store it cannot empty is named, and so, now, is
  a store it removes for the user that could not be removed or even
  opened, which no longer stops the steps after it. It no longer makes
  the knowledge base it asks on an install that has none.
  The content the user manages -- notes, projects, the knowledge base's
  documents, the coding history, skills, the garden, the plugins' data
  -- is named, not removed. The files a conversation's code wrote and
  those copied out of a sandbox are kept by no conversation: a deletion
  leaves them, named. The chat's knowledge-base search (with
  `unified_retrieval` on) no longer logs its query as a citation, where
  no deletion reached it, and importing the command line's history no
  longer makes its folder.

- [SECURITY] A conversation's deletion leaves no copy of its words in the
  stores it still missed, and the account wipe removes the conversations
  in single-user mode. The response cache kept the model's answers with no
  conversation, so no deletion reached them, and a new conversation
  repeating a deleted one's first turn within the hour was served the
  deleted answer: each answer now keeps the conversation it was given in
  (an older cache's entries, of an origin not known, go at the first
  deletion), the deletion forgets them, and a turn that outlives it is
  never cached. The sync change feed kept every version of every
  conversation and fact for ever, a deletion only adding a tombstone: each
  append now erases its record's earlier versions, so a tombstone erases
  every version of what it deletes and empties the feed's write-ahead log,
  and the versions an older build left are erased at start-up. The
  sandbox's audit kept every command whole and never forgot one: each row
  now keeps the conversation its session ran for, and the deletion
  replaces the commands' words, their block reasons and the copy-out
  details, keeping the record of what ran (time, outcome, sizes, backend);
  older rows of a chat coding session are reached through its id. A
  conversation's code sandbox is destroyed and its workspace released.
  The offline queue kept each turn asked while the engine was unreachable,
  and the turn was told it would be processed when the engine came back,
  yet nothing ever sent it again: the turn is now told it was not sent,
  is kept nowhere, and what an older version queued is erased at
  start-up. In single-user mode, where every conversation is the one
  user's, the user data wipe (`DELETE /api/users/{id}/data`) now deletes
  every conversation through its deletion, stopping at a refusal and
  saying how many are left, empties the response cache, the semantic
  cache, the offline queue and the memory store of earlier versions, and
  forgets the sandbox audit's words; in multi-user mode it leaves the
  install-wide stores, named. Its answer now also names the stores it
  never covered: the notes, the garden, the sync stores, the context
  ledger, the knowledge base's ingest jobs, the agent's evaluation stores,
  the account itself. The wipe takes the install-wide stores only when
  asked for the install's one user (`local`, or its one account), and,
  with the sync package, each conversation's tombstone deletes it on every
  paired device too, unless a paired device's later edit wins. A deletion
  now erases its conversation's versions in the sync feed before its
  commit, and a fact's erasure its fact's, so the words leave this device
  even when the tombstone that tells the paired devices cannot be written
  -- they are then not told; a feed that cannot be written refuses the
  deletion by name, or keeps the fact. The highest clock erased stays as
  the record's floor until its tombstone lands: the tombstone out-clocks
  every version a paired device holds, and a copy of the deleted record
  coming back from one loses. The
  semantic cache's emptying raises instead of reading as empty when it
  cannot empty. Every connection of these stores, and of the deferred
  ledger, overwrites what it frees. A process that does not run the
  sandbox leaves its audit to the server's, and a session that ran for no
  conversation keeps its commands; a conversation an older version
  deleted keeps what these stores held of it.

- [SECURITY] A fact deleted from memory no longer comes back, and a
  conversation's deletion forgets the facts the model drew from it. The
  memory store of earlier versions (`memories.db`) was never emptied after
  its migration into the facts: whenever the facts gave a turn nothing --
  no fact relevant, every fact deleted, the composer failing -- the window
  carried that store's whole block instead, deleted facts included, and
  right after an account wipe, which cleared the facts and never that
  file, the next turn carried the old memories back; a second migration,
  which the memory routes run on request, added every old fact again,
  those deleted since among them. The window now carries no block in their
  place. The migration moves each old fact into the facts and deletes its
  old row, overwritten, writing its marker only once the old store is
  empty; a store migrated before is emptied with nothing added -- an old
  fact its first migration could not copy goes too, as it cannot be told
  from one the user deleted since -- and an old fact out of service that
  the first migration put back in service goes to the trash, unless the
  old store also keeps it in service or the user confirmed it as theirs
  since. A conversation's deletion now erases the facts drawn from it --
  by the extraction the user asked of it, or by the automatic capture,
  which now records its conversation -- in service or in the trash, a
  peer's included, with their vectors (in a process that never opened the
  vector layer, at the trash's next pass), and the peers told; a fact the
  model draws from a conversation this process forgot is refused at the
  write, under the lock the forgetting holds. The facts the user made
  theirs stay: written by hand, asked of the agent, a proposal accepted --
  and a drawn fact the user writes again, edits or confirms, which takes
  that act's source; so do the old store's, and the automatic capture's of
  before, whose conversation is not known. A peer's fact put out of
  service or erased drops this device's vector of it -- at once where the
  vector layer is open, else, or when it fails, at the trash's next pass
  -- and gets it back when the peer puts it back in service; a peer's fact
  drawn from a conversation this process forgot is refused. A deleted fact
  now waits in a trash the memory panel shows, restorable (and restored
  before it is edited), and is erased for good after `trash_days` (30,
  `opti_oignon/config/memory.yaml`) or at once on request; the trash is
  tended at start-up and every hour, and a fact deleted longer ago than
  that is erased at the first start. Every connection of the facts' store
  overwrites what any write frees -- an erased fact, the text an edit
  replaced -- and an erasure empties its write-ahead log. The health
  dashboard counts the facts in service, not the old store.

- [SECURITY] A deletion forgets what every store keyed by the conversation
  drew from it: its branches and their turns, the facts proposed in it
  whatever their decision, the feedback given in it, the questions and
  answers the semantic cache kept of it, its links to every project (the
  outputs it gave stay with the project, their source cleared), and the
  artifacts, tool calls and coding session (its sandbox) the process held
  of it; the deletion route stops the conversation's live replies first.
  The conversation store's write lock is taken first, so a store another
  process writes to fails the deletion before anything is forgotten; then
  the onion and every store of the conversation's words; then the row and
  the commit; then what keeps only ids, or the process's memory. Every
  connection of these databases overwrites what any write frees -- a
  lookup's rewrite, an invalidation, a single deletion -- and so does the
  conversation store, whose messages' words stayed in its free pages; the
  conversation store, the branches and the feedback also empty their
  write-ahead logs, whose older frames kept the words while another
  connection held them -- never waiting: a read in progress keeps a log,
  said, until the next deletion. Within the process, a store that forgot a
  conversation takes nothing new about it, a write already on its way when
  the deletion came included: the mark is checked at the write, under the
  lock the forgetting holds. The semantic cache keeps the conversation
  each entry came from, which no lookup reads, so a deletion reaches what
  the global scope cached with no conversation; the entries an older
  version or an older build cached with none go at the first deletion. A
  store that keeps the conversation's words and cannot forget refuses the
  deletion by its name, saying what was already forgotten; the
  conversation stays and every store takes its writes again, as it does
  for a conversation a peer's later record brings back; a deletion asked
  again finishes the work. A store of ids, or of the process's memory,
  that cannot forget is said, and refuses nothing. The forgetting never
  leans on the database driver's error classes, which the cipher's driver
  does not share with sqlite3: under it, the semantic cache's first
  connection in each process failed, its schema step adding a column it
  already had.

- [SECURITY] Deleting a conversation forgets what the onion memory drew
  from it. With persistence on, the onion's store kept a deleted
  conversation's turns, spans, summaries and what the librarian read of
  it, indefinitely, and served or reopened them; the process held its
  state until a restart; and a writer that had never saved it could write
  it all back. The store now deletes every row of it, overwriting what it
  deletes on every connection, and keeps a tombstone -- the id and the
  time, never a word -- that refuses any later save of it, from any
  process; the onion lets go of it in the process. A file written before
  is rewritten once, so the words its free pages kept go too. A store
  that cannot forget -- held past its wait by another connection, or not
  opened -- refuses the deletion by the reason's name (409), nothing
  deleted; a peer's deletion is then not applied, and a wipe stops and
  says how many conversations are left. The store's fifth schema brings
  the tombstones; a build of an older schema refuses the file when it
  opens it. A conversation deleted before this keeps its rows: nothing
  sweeps them yet. A deletion still leaves the response cache (an answer
  served for an hour, kept until a later lookup cleans it up), and, with
  the sync package, the change feed.

- [SECURITY] Escalating to Bulbe judges the model provenance manifest as
  the fortress's load gate will. The preflight read the scheme the seal
  claimed and the presence of entries: a signature that does not verify --
  made under a keypair since rotated, or over entries changed since --
  passed, and the host escalated into refusing every model the `llama_cpp`
  backend loads. It now checks the seal as the gate does, and refuses by
  name a manifest that is absent or pins nothing, cannot be read, is not
  sealed, is sealed with a MAC (a downgrade there) or whose seal does not
  verify. Each refusal names a way out that works on this host: every one
  that writes a seal first asks a host that seals with a MAC -- the
  shipped Daily policy, under which an enrolment, a fresh start and a
  re-seal all write a MAC -- to set `pqc: backup_signatures: true` in
  `security.yaml`, after which Daily requires the signature as well. A
  seal that does not verify is started again once the weights are checked,
  never re-sealed. Without the post-quantum primitive, the way out is to
  bring it back first, and a signature this host cannot check for want of
  the primitive or of its keypair is never started again over -- by the
  preflight or by the writers, whose refusals offered it. The refusal no
  longer says the host cannot sign when only its manifest blocks. A
  default backend that does not verify provenance (Ollama, the shipped
  default) is no longer refused over a manifest its load never reads. The
  preflight judges the manifest, not each model's bytes. The manifest's
  readers -- the preflight, a download's pin, an enrolment and a re-seal
  -- now refuse by name anything at its path that is not a regular file,
  without reading it, where a pipe was waited on forever, and a manifest
  nested deeper than the JSON parser reads, which raised.

- [SECURITY] Pinning a model and re-sealing the provenance manifest carry
  only what its seal vouches for. A download's pin, an enrolment
  (`scripts/enroll_models.py`, `POST /api/security/pqc/enroll-models`) and
  a re-seal (`scripts/reseal_model_manifest.py`,
  `POST /api/security/pqc/reseal-manifest`) read the manifest's entries
  without checking its seal and sealed them all again under the key: an
  entry written by a process without the key, or a manifest whose seal had
  been deleted, was vouched for at the next one. Each now checks the seal
  first, under the scheme it names and this host's key for it, and refuses
  by name, writing nothing, a manifest that cannot be read, is not sealed,
  is sealed under a scheme or key this host cannot check, or whose seal
  does not verify; an unreadable one is no longer overwritten. An
  enrolment no longer re-pins a model whose pinned bytes changed: it names
  it and writes nothing, and `--repin NAME` re-pins one whose bytes were
  checked. `--start-again` sets a manifest it read and that does not
  verify aside, untouched -- one it cannot read is refused --, and pins
  the models on disk again, saying how many entries it dropped. A
  re-seal of a manifest that already verifies under the host's
  scheme writes nothing, and the re-seal script no longer reports a seal
  it did not check as sealed. A manifest that is deleted still reads as a
  host that never enrolled.

- [SECURITY] The backend's children start without the platform's
  secrets. The launchers hand the backend the key file's passphrase
  (`OPTI_KEYFILE_PASSPHRASE`) and the master key
  (`OPTI_ENCRYPTION_KEY`) in its environment, where they stayed: every
  program the backend ran was handed both -- the sandbox's bubblewrap
  probes, and the compiler and the linker `ctypes.util.find_library`
  runs, as the application is imported; the background pool's workers;
  the tools of the security pages, `lsblk`, `ss`, `pip-audit`,
  `nvidia-smi` and `ollama` among them; the `uname -p` of the hardware
  fingerprint --, a bash among them read the caller's `BASH_ENV` and
  exported functions, and a process of the same user read both in
  `/proc/<pid>/environ`, which shows the environment a process was
  started with whatever it removes later: a sandbox command run
  without bubblewrap, or a plugin started without it, could. The
  application's entry now takes both out first, before any import that
  runs a program (`opti_oignon/process_secrets.py`): it zeroes the
  value of every entry of each name where the process was started with
  it, reads that block back where `/proc` shows it, takes the name out
  of the environment, and holds the value in memory of its own, locked
  where the system allows, an empty value being no secret; a value it
  cannot zero, or that still shows, is said, never taken for wiped. It
  takes what a shell runs code from (`BASH_ENV`, `ENV`, `SHELLOPTS`,
  `BASHOPTS`, `PS4`, exported functions) out of the environment with
  them, so that no child of the backend, whether it is handed an
  environment or inherits one, is handed them. The key file's loader,
  the master key, setup, the status and the refusals read the held
  value. A held value is wiped when the process exits, never by a
  signal's handler, which runs while the rest of the process may still
  read the key; a process a signal kills is not wiped, its memory goes
  with it and it dumps no core. Once wiped, a value is refused rather
  than read as no key: setup writes no key file unwrapped then, and
  the master key and the databases' key load none, so that no store is
  opened in plaintext. Once a secret is held, a check runs for as long
  as the backend does: a process start Python audits -- `subprocess`,
  `os.system`, `os.exec*`, `os.posix_spawn` -- whose environment names
  a secret or a shell variable, or holds a secret's value, or whose
  arguments hold it, is refused, whatever code makes it, a third-party
  library's included; and no Python code of the backend's interpreter
  can put a secret's value -- as a variable's value or its name --, a
  secret's name or a shell variable into its environment, which every
  start handed none inherits -- a fork, and the starts Python does not
  audit, multiprocessing's workers among them. A refusal is logged
  without the value and without where it sat. A value shorter than 8
  bytes, or one a variable of the environment holds already (a
  passphrase that is the login name), is not looked for, since it
  would refuse starts by chance, and the startup checklist says so --
  the second as a warning. Every program the backend starts directly
  is handed an environment built for it: its own without the two
  secrets and without those shell variables, or the untrusted tiers'
  allowlists as before -- a plugin's extra environment that names one
  of them is refused --; the bubblewrap that runs a sandbox command is
  handed the former, the command inside it the cleared environment it
  had, and so is the bubblewrap probe's echo now. While a secret could
  not be zeroed, a sandbox command without bubblewrap and a plugin
  started without it are refused by name, and the startup checklist
  says so: it says what became of both secrets -- held, and whether
  their memory could be locked; not wiped and why; back in the
  environment -- and never that one was wiped when it was not. While a
  secret is held, the backend and its children have no core size to
  dump: a core handler that honours the limit, systemd-coredump among
  them, stores none. The Python launcher and the key file's gate zero
  what they take out of their own environment too, and
  `scripts/dev_backend.sh`, run as it is, runs under `bash -p` as
  `scripts/launch.sh` does. A census guard
  (`.github/scripts/child_env_census_guard.py`) checks on every
  commit, over the spellings and the bindings its docstring lists,
  that every start in the package is handed a built environment and
  uses it only as the census reads -- its callers in other modules
  read too --, that each start no environment can reach is listed with
  what proves it, that a secret's name appears only as the argument of
  the holder's readers or in the one constant that names it, and that
  no secret's value is put into the process's environment; it says
  what it does not see, and is twin of the egress census one way:
  every process sink that census charges is a start it counts. What
  stays open: `scripts/launch.sh`, started with the secrets in its own
  environment, keeps them there for as long as it runs -- bash cannot
  zero it; the passphrase it asks for on the terminal is never there
  --, and so does uvicorn's reloader under `scripts/dev_backend.sh
  --reload`, which never imports the application; the copies the heap
  still holds are not wiped; a zeroed value's length stays readable,
  one zero per byte; a C function, through ctypes or a library's own
  C, starts and writes the environment unchecked, and so does code a
  subinterpreter runs, the check being the interpreter's own -- the
  census counts a subinterpreter as a start, and the package makes
  none; the backend's tools are still found through its PATH.

- [SECURITY] A second factor belongs to the account. Every factor
  enrolled from the settings -- a TOTP, a security key, recovery codes,
  app passwords -- was stored under the literal identity `admin`: the
  login read the account's own id and never asked it, so an account that
  turned 2FA on signed in with its password alone while the page said it
  was on, and any session could write, overwrite or disable those
  factors. Each route now acts on the account the session stands for:
  401 for a session that names no account or one that is gone, and, for
  the session of single-user mode when there is no account to give a
  factor to, 403 where a route would act -- the status and the lists say
  an account is needed. Adding or removing a credential -- a TOTP, a
  security key, recovery codes, an app password, or all of them -- asks
  the account's own password first, through the login limiter and off
  the event loop: 403 for a wrong one, 429 for one held back or being
  checked already, 503 for one that cannot be checked, 422 when none is
  sent. Setting a TOTP up over an active one is refused (409), where it
  silently replaced the verified secret and turned the factor off. The
  login's second step takes only the methods its first step offered: an
  app password is never a second factor -- no client signs in with one
  yet --, where any method the client named was taken; a code is tried
  as a recovery code only when it has one's shape -- sixteen hexadecimal
  characters --, whichever method names it, and otherwise as a TOTP
  code, read in its plain form (the spaces an app shows inside it
  ignored, fullwidth digits read as plain ones), so that mistyped TOTP
  codes never spend the recovery codes' few tries; of two answers that
  pass together, one signs in; a TOTP is offered only where its library
  is installed; a security key is offered with its request options, and
  an account left with no method that can be checked here is refused
  (503). The factors stored under `admin` are retired at the first start
  that can write to the store: deleted, never handed to an account --
  any session could have written them --, their counts kept and audited
  with no secret, and the owner told to set them up again. Deleting an
  account deletes its factors, where the store can write. Escalating to
  Bulbe mode, the kill switch, the emergency stop and a tool call's
  approval are recorded in the name of the session's account, where they
  named `admin`; asking to re-enable search, or cancelling the request,
  is the owner's, and the re-enable is confirmed by the account that
  asked. The page answers the login's second step -- a code, or the
  security key the first step offered --, asks the password before a
  factor is added or removed, and registers a security key with the
  options the server gives, where it handed the browser the whole
  answer; the second-factor module called the security-key library in a
  form its current version refuses, so that no key could be registered
  or asked at all; it now names its arguments, the `auth` extra asks
  python-fido2 2.0 or later -- the interface it is written against,
  where the floor of 1.1 admitted versions it never ran on --, and a
  key's answer is checked against the keys the account holds when it
  arrives -- a key removed, or an account deleted, while a login waits
  no longer answers it --; one that fails leaves the challenge to the
  next try rather than spending it, one that passes is no longer refused
  because the store cannot record when the key was last used, and
  another login of the same account no longer overwrites it.

- [SECURITY] The checks that decide allow or deny fail closed. The
  approval of a batch of plugins took any password its check could not
  handle for a valid one -- bcrypt 5 refuses a password of more than 72
  bytes, and the refusal read as a match, so a session approved a
  prepared batch with any 73 characters -- and checked the password of
  an account named `admin`, which need not exist. Leaving Bulbe mode
  passed the password the same way, and passed it when no account stood
  behind the session. Re-enabling search checked the password of the
  account named `admin` for any session, through no limiter: any session
  could guess that password without end. The three ceremonies now take
  the owner's password, asked through the owner's own session: the owner
  is an admin's account or, while no account is an admin's --
  registration gives the default role --, the first registered of those
  still there, by the store's order and never by a clock that can step
  back, so that an account registered later approves nothing with its
  own password, and the synthetic session of single-user mode stands for
  the owner when there is exactly one; the password is checked through
  the login limiter, one check at a time per account -- a try sent while
  another is checked is refused with a 429 --, so that a wrong one
  counts as a failed login and tries sent together cannot all pass the
  limiter before the first is counted. A wrong password, or a session
  that is not the owner's, refuses with a 403 rather than the 401 that
  sent the page to the login, an account the limiter holds back with a
  429, a password that cannot be checked with a 503, and nothing is
  approved, confirmed or re-enabled; each refusal is audited by name,
  with no secret, where the audit can write. The password is checked in
  a worker thread, never on the event loop, and the change made back on
  the loop, where the revocations and the cancellations run: an approval
  that took its view before a revocation can no longer undo it, nor a
  confirmation a cancelled downgrade. A kill of search ends a re-enable
  asked before it, and the confirmation asks again under the switch's
  lock, so that a kill -- the breaker's, from a worker thread -- that
  comes while the owner's factors are checked is not undone; a request
  id or a visual code beyond ASCII is a mismatch there too. The
  allowlist trusted a batch's entries in memory before it wrote them, so
  a write that failed left them verified until a restart; a write the
  disk refuses now approves nothing, and says so with a 503 -- a file it
  cut short reads as empty, every approval lost and none gained. A
  plugin loader that could not import the security mode, or in Bulbe
  mode the allowlist, loaded the plugin without its check; it now loads
  nothing and says why. A login whose second factor cannot be checked --
  the two-factor module unreachable, its store unreadable -- is refused
  with a 503, where it went through without the factor; a security mode
  that cannot be read is taken for Bulbe mode -- by the session check,
  the socket handshake, the global authentication middleware, the role
  checks and the CSRF middleware alike --, so that the single-user
  bypass never applies; and a remote-session guard that cannot be read
  gives the hardened cookies. The agent's live stream, a WebSocket,
  checked neither a session nor the page's origin: any page in a browser
  on the machine could read an agent's run; it now checks its handshake
  as the other sockets do. That handshake let through an opaque origin
  -- `null`, which a sandboxed frame on any site or a local file sends
  -- as if no browser had asked: in single-user mode such a page held
  every socket as the local admin; it is now refused, and only a client
  that sends no origin at all, a client that is no browser, is taken
  without one. The global authentication middleware let through,
  unchecked, any HTTP request that merely carried an `Upgrade:
  websocket` header, and served every route when the account store did
  not load; it now checks every HTTP request -- a WebSocket never
  reaches it -- and serves nothing but the public paths without the
  account store (503). The app started without its authentication, CSRF
  or security-mode middleware when one could not be registered, saying
  so in a log line; it now does not start. The CSRF middleware skipped,
  the same way, a request that said `Upgrade: websocket`; it checks it
  now. Once its secret was wiped, as at shutdown, the session's token
  check verified under the empty key, so a token anyone could sign
  passed; an empty secret now signs and verifies nothing. Any session
  could write the flag that switches authentication off -- with two
  accounts or more, the store keeps authentication on whatever the flag
  says --; that route is now the owner's, asked of the account store
  rather than of the role a token was signed with, and it answers the
  mode in force rather than the one asked, which the settings' switch
  now shows. A page's live agent stream reconnected without end, every
  second, to a socket that refused its handshake; it now stops once
  refused. The security mode compared its lock file's HMAC, and a
  downgrade's request id and visual code, in a way that raised on a text
  beyond ASCII; a mismatch is now a mismatch. The ceremonies do not read
  the visual code of a batch or a second factor yet. - [SECURITY] The
  launchers start a platform whose key file is wrapped, and hand the
  platform's secrets to the backend alone. Since the stores are
  encrypted, the backend needs the key file's passphrase to open its key
  file, and neither `scripts/launch.sh` (the desktop icon's) nor `python
  -m opti_oignon` asked for it: started from the icon, the backend
  stopped at once, its error scrolled away by the frontend's proxy
  errors, or thrown away by the Python launcher, which said only that it
  had not started within 30 s. Both handed `OPTI_KEYFILE_PASSPHRASE` and
  `OPTI_ENCRYPTION_KEY`, when set, to the frontend's dev server -- every
  package of `node_modules` -- and to the browser they opened. Both now
  ask for the passphrase on their terminal when the key file is wrapped
  and none is set, and check it with `opti_oignon.keyfile_gate` before
  the backend starts -- `launch.sh` before it starts anything, running
  the gate in a process of its own that reads the passphrase on its
  standard input --, three tries, refusing without a terminal; a key
  file damaged in a way its format shows, or a key derivation that
  cannot run here, is said as such, while a byte of its salt, or of its
  wrapped key past the version byte, changed for another cannot be told
  from a wrong passphrase. The two secrets go into the backend's
  environment alone, those an activated conda base sets included;
  `launch.sh`, run as it is, runs itself and the backend's script under
  `bash -p`, which reads no `BASH_ENV` and takes no function from the
  environment, and resets its shell options after a conda activation. A
  passphrase given for a key file not wrapped, or not there yet, goes
  there as it was given. The backend starts first and the frontend only
  once it answers, each in a session of its own that the terminal
  neither interrupts nor hangs up, each told to stop when the launcher
  ends, however it ends (on Linux); Ctrl+C or a closing window makes the
  launcher tell both to stop, wait 15 s at most, and kill only what did
  not end, saying so, even with nowhere left to say it; a signal ignored
  when it started stays ignored; a backend or a frontend that stops is
  said with its exit status once the other one is stopped. `launch.sh`
  needs Linux (util-linux 2.33 or later for `setsid` and `setpriv`, an
  `env` that knows `-S`, a `/proc` of its own) and says what it lacks,
  but for that `env`: one without `-S` fails at its first line. It
  refuses to start beside a port that already answers, and looks for the
  frontend at `localhost`, where the browser goes. The backend itself
  still hands both secrets to the commands it runs outside its sandbox;
  `launch.sh` killed outright in the milliseconds while it starts one of
  them leaves that one running; and what the Python launcher's
  interpreter runs as it starts runs before it takes the secrets out. -
  [SECURITY] The platform signs only under the key that loads. A key
  file that did not load -- wrapped under a passphrase the process
  lacked, or damaged -- gave as its key its first 32 bytes, the same
  text in every wrapped key file: the security mode's lockfile, the
  plugin allowlist's entries and the model provenance seal were signed
  and checked under a key anyone holds. An empty key file loaded as an
  empty key, which the mode took for none, checking nothing. A key file
  that holds no 32-byte key now does not load either. With a key file
  that does not load, the mode reads Bulbe as soon as a lockfile is
  there, its escalation and its downgrade ceremony refuse, and the
  emergency stop still escalates; the allowlist verifies no entry and
  approves none, saying why; and no provenance MAC is made or checked, a
  model whose provenance is enforced being refused. Without a key file
  the allowlist verifies no entry either, where it skipped the
  signature: in Bulbe mode a plugin loads only under a signature that
  verifies. Making the key file -- at setup, or by `encrypt` -- first
  signs a lockfile that agrees with `security.yaml` under it, so the
  mode read stays what it was, and `check` says the mode the platform
  reads and why. A model manifest sealed by a process that lacked the
  passphrase was sealed under that public text: it now reads as invalid,
  and vouches for nothing; a model download, a re-seal and an enrolment
  refuse it by name. Once the weights are checked against where they
  came from, `scripts/enroll_models.py --start-again` sets it aside,
  untouched, and pins the models on disk again. A key
  file that is empty or cut now makes the mode read Bulbe where a
  lockfile is there, and setup and `encrypt` refuse: put back the copy
  of the key file kept elsewhere. - [SECURITY] The plugin allowlist
  signs under a key of its own, and a plugin's hash covers everything
  its folder holds. Its entries and the mode's lockfile were both an
  HMAC-SHA512 under the master key over fields joined by `||`: a plugin
  id approved as `daily||1.0||x` gave a signature that, laid out as a
  lockfile, read Daily -- Bulbe left without its downgrade ceremony. An
  entry is now signed under a key derived from the master key for the
  allowlist alone, over all its fields -- the approver and the time
  included -- as one canonical record; an entry signed before reads as
  outdated, saying so. A plugin's hash covered only its `.py`, `.yaml`,
  `.yml` and `.json` files: bytecode planted beside a source -- in
  `__pycache__`, stamped with the source's time and size, or in a
  package folder of its own, which the import system finds first -- and
  native code ran unhashed. The hash now covers every file and folder
  the plugin's folder holds when the load checks it, and a folder
  holding a symbolic link, a special file or something unreadable is
  never approved and never loads; the worker compiles the entry point
  from its source, and no import reads bytecode cached beside a source
  or writes any. The folder is still read by its path before and after
  it is hashed: a process of the same user that writes it in between is
  not stopped. Approve the plugins again, once their files are checked
  against where they came from: their hashes changed, and while one
  signature could stand in for another, anything on disk could have been
  changed. - [SECURITY] The security mode's fail-secure read no longer
  waits on itself. A lockfile that did not verify, or sources that
  disagreed, made the mode read Bulbe and record why in the audit chain,
  whose store, as it opened, read the mode again on the same thread:
  that read recorded the verdict anew and waited for ever on the chain
  the first one held, which hung `migrate`. The verdict is kept before
  it is recorded, a read on the recording thread is answered it, and an
  entry the thread already writing one asks for is chained right after
  it. - [SECURITY] Encryption setup no longer makes a key while a
  database is kept in plaintext: once a key loads, every connection keys
  its database, and each plaintext one stopped opening (409, naming the
  offline command). The in-server migration is refused (409): it moved
  databases under the server's own open connections, saw only the
  repository's `data/` -- not `opti_oignon/data/`, where the
  conversations live --, kept plaintext `.bak` copies beside each
  database, and proved nothing it wrote. - A load of the onion's file
  reads its rows and their generation inside one read transaction: a
  save another process committed between two of its reads tore what it
  read, and the state was refused as moved. A window a store refuses
  names both stores that can refuse it, where it named the conversation
  store alone. A `local.yaml` that does not decode as UTF-8 is said as
  unreadable, where it stopped the onion's configuration and the run
  journal's switch. - The onion carries any text. A surrogate -- half of
  a pair, the kind a JSON escape decodes into a string, or a pair split
  in two -- has no form in UTF-8, and a span, a peel, a Core entry and
  the store's root are named by digests of UTF-8: in a turn's words it
  stopped the span's eviction, at every burst, and in a summary the
  model wrote it stopped the peel's. The mirror, the queue's reading of
  a summary and the user's pins now keep each surrogate as the
  replacement character, one character for one, so every place in the
  text -- a part's bounds, an anchor, a reference -- stays where it was,
  and a conversation seen again is seen as the same; a text that holds
  none is kept as it was, and so is every digest and root of it. A pin
  that is no string is refused by name.

- The memory a question brings shows, in the user's own words, a statement
  newer than an item it lays that answers the question alike. A summary
  keeps a fact's new value, not always that it is new: "User stated Alice
  lives in Oslo" stood beside "User stated Alice lives in Berlin" with
  nothing to say which holds, and an update still in the Flesh stood farther
  from the question than the older peel the tail laid nearest it. Chosen
  after the rest of the memory, a recalled span included, for each term of
  the question an older item holds, the newest unit the user typed that
  holds it is laid in the tail: from the span of a peel it lays, at that
  span's place in time; from the Flesh, laid again after every item that
  says its time. Never a unit that only asks, one that reaches into an order
  of the user's, shown whole where it stands, one within a segment its peel
  references, a turn a peer sent or one a withdrawal reached; every message
  before the turn's is the same. A copy -- of a peel of the region, now of a
  turn of the Flesh too -- gives way first when the window passes its cap,
  and one the plan kept back counts as cut where the window, as composed,
  lays its original nowhere: a peel the region no longer holds at a descent,
  a turn a shadow set aside. Measured on probe states recorded in drift A/B
  runs, each window composed again under the change before it and under this
  one: a 4B model answers 63 of 63 memory probes right where it answered 61,
  a 27B model 28 of 28 where it answered 26, none answered wrong that was
  right.

- At 4096 the memory a question brings has room to be laid. The tail's cap
  at that rung is 192 tokens and the memory's envelope alone costs 174 by
  the chat's counter for a Qwen model: borrowing the shares of the kinds a
  turn brings nothing of and the room the region of accepted peels leaves
  of the peels' cap, the memory still laid few items, and none once the
  region filled its cap, while the window took about a quarter of the room
  its prompt may take. The system prompt, the Core and the turn are laid
  whole and never cut, each within its cap at the rung: what they leave of
  their caps the memory now borrows too, given up with the rest of its
  borrowed room, before the Flesh, when the window passes its cap; no other
  kind takes it. Measured on probe states recorded in drift A/B runs,
  each window composed again under the change before it and under this
  one: at 4096 a 4B model answers 27 of 28 memory probes right where it
  answered 24, a 27B model 14 of 14 where it answered 13, none answered
  wrong that was right; at 8192 and 16384 every window is the same.

- A fact and the later one that updates it can now stand together near the
  question, in the order of time, wherever else either is shown. The tail
  brought the peels the region of accepted peels left out, never one it
  laid, so the two could stand apart -- one summarised in a peel the region
  laid, at the head of the window, the other the anchor of a held span,
  nearest the question -- and the order of time held within the tail only.
  A peel the region lays is now among the peels the question brings into
  the tail, chosen by rank with the rest and laid in its place in time; the
  region keeps it, its bytes unchanged, and a peel the question does not
  reach is not laid again. The copy takes only room the window does not
  need: a window past its cap gives it up first, before the memory's
  borrowed room and before the Flesh, and a copy left out is not counted
  as cut. Measured on probe states recorded in drift A/B runs, each window
  composed again under the change before it and under this one: a 4B model
  answers 58 of 63 memory probes right where it answered 53, a 27B model 25
  of 28 as before, none answered wrong that was right.

- A question the user typed no longer stands in the memory in place of the
  fact that answers it. A held span keeps as anchors the units the user
  typed that answer its probes, and a question answers an entity's probe by
  naming it: ranked by the share of the question's terms their words hold,
  the earlier questions a later one repeats ("Quick check: where does Bob
  live?") outranked the fact that answers it ("Bob lives in Lyon."), filled
  the memory's cap and left the fact out. An anchor that is a unit only
  asking -- it ends on a question mark, read as the probes read one, and
  orders nothing -- now ranks after every anchor that states, and is still
  laid where room remains; a question that orders or forbids, and a whole
  segment kept for an order, keep their rank. Measured on probe states
  recorded in drift A/B runs, each window composed again under the change
  before it and under this one: a 4B model answers 53 of 63 memory probes
  right where it answered 50, a 27B model 25 of 28 where it answered 23,
  none answered wrong that was right.

- The onion lays the memory a question brings in the order of time, the
  newest nearest the question. It chose that memory by rank -- the share of
  the question's terms an item holds -- and laid it in that order, so a fact
  and the later one that updates it stood in either order, the stale one
  nearest the question when it ranked lower. The memory is still chosen by
  rank, and a cap, the plan's or that of a window that cuts it further,
  leaves out the last chosen first; what is kept is laid by its receipt's
  place in the ledger, then its place in the span, a peel at the place of
  the newest receipt it stands for, and a recalled span after it -- in the
  order chosen where a count that reads the whole would make the order of
  time pass the cap. The memory block the executor places is ordered the
  same way. Measured on the drift A/B, a 4B model answers six of seven
  memory probes right at 4096 where it answered three, none wrong against
  two -- the home and the release date the user updated now right -- and
  five of seven at 8192 where it answered four, laying the same memory to
  the token in another order; a 27B model answers six of seven at 4096, as
  before.

- At the 4096 rung, the onion lays again the memory a question reaches,
  where the region of accepted peels leaves it room. The tail held each kind
  of source to its share of its cap, envelope included, and at 4096 the
  memory's share -- 0.35 of a tail of 192 tokens -- did not hold its
  envelope alone, 174 tokens by the chat's counter for a Qwen model: every
  memory item was cut. On the drift A/B at 4096 the probes were answered
  from no memory, and a 27B model invented every answer, none of seven
  right. The memory may now borrow, past its own share, the shares of the
  retrieval, the web and the tool kinds the turn brings nothing of, and the
  room the region leaves of the peels' cap. It gives that room up first when
  the window passes its cap -- it keeps the most of it that holds with the
  Flesh as planned, and when none holds the Flesh gives what the window
  passes its cap by with none borrowed -- it borrows nothing under a tail's
  room, and a tool turn does not aim its next burst on it. A configuration
  that gives the memory no share still keeps it out. The plan keeps of the
  memory it chose, a recalled span included, what the composer's own loop
  lays at the cap of the plan's rung, and the window counts what it kept
  back as cut, as it counted what the composer cut: the composer lays all it
  is handed unless the window descends a rung or passes its cap. Measured on
  the drift A/B at 4096, the 27B model answers six of seven probes right,
  one wrong, the memory laying 408 tokens a turn against 92; a 4B model
  answers three of seven right at 4096 as before, two wrong against four,
  and four of seven at 8192 against three.

- [SECURITY] A span the onion's queue holds no longer keeps an order the
  user typed without what bounds it. A held span keeps, as anchors, the
  fewest typed units -- sentences and fenced blocks -- that answer its
  probes, and "Delete the logs on Atlas. Not before next week." kept "Delete
  the logs on Atlas." alone, since the bound states no fact for a probe to
  ask for: the memory block showed that order, as written and as the user's,
  to each turn whose question reached it. An order lost an "Only if Bob
  agrees." typed before it the same way, and one the user took back two
  turns later ("No.") was shown as standing. A unit that reaches into an
  order is now kept by each whole segment the order was typed in, the
  segments a peel references for it, and never alone; the block shows it as
  one item with every segment of that order and of each bare retraction
  typed after it, whatever that retraction answered, or not at all when the
  window has no room for the item or a withdrawal reaches a part of it, an
  item of several parts showing each after its turn's marker as a peel's
  references are; a fact typed beside an order keeps its own place, and the
  block shows it alone only where it does not show the order's segment. A
  decision that is also an order is no longer offered to the Core, where,
  accepted, it stood without its bound. A span held before this change keeps
  its anchors as they were made. Measured with a 4B model on the drift A/B,
  the probes answered are unchanged (three of seven at 4096 and at 8192),
  the memory block lays 488 tokens a turn at 8192 against 532, and the
  decision the bench's filler repeats, which the directives read as an order
  ("the dashboards and alerts that must exist before the switch"), is no
  longer offered: five offers before, none now.

- The resource governor no longer refuses a split it can place because of
  a cost it learned of the same model on the CPU alone. Measured after a
  week whose driver upgrade left the card unseen, a 17 GiB model learned at
  29 GiB on the CPU was refused once the card was back ("not one of its
  layers fits"): the CPU keeps buffers and copies a GPU load never takes,
  and the split put that excess on the GPU. A learned cost now keeps the
  part of the load the GPU held, and on a machine with a card it prices
  only a load that held part of itself on the GPU; a store written before
  gains the column in place, and its rows give way to the next estimate
  until the model is loaded again. A store that cannot gain the column, a
  read-only one, still serves, its costs saying nothing of where they lay;
  and a learned cost keeps the context the engine says it loaded.
- The pattern cost guard no longer passes a superlinear pattern as linear
  on one slow reading of the machine, where its longest reading takes
  1 ms or more. A reading counts the time its thread runs, never the time
  it waits for the processor; and where the growth reads under the bar
  over that floor, the shorter of the two readings it compares is read
  twice more, keeping its least time. Under the floor, where one slow
  reading can still end the doubling early, nothing changes.

- [SECURITY] A cancelled agent run runs nothing more. The run read its
  cancel once a round, before asking the model, so the calls of the round
  the cancel came in still ran -- at once those that need no approval -- a
  task child ran its own rounds to their end, and a call a person approved
  just before the cancel still reached its sink. The cancel is now read
  where the run's halt is: before each call, again at each call's sink once
  every gate has let it through, after the round, and at the start of each
  round of a task child and of the verifier; a cancel that cannot be read
  stops the run. A call stopped at its sink does not run, and every
  approval it was given is withdrawn on the run's behalf: the approval
  queue's audit, and the signed audit with it, keep the person's approval
  and record the withdrawal after it, so neither says approved for a call
  that did not run. The chat records an approval its turn's stop overtook
  the same way.

- The agent panel no longer shows a run as running once the loop ended it
  without an answer: a run stopped for repeating the same call, for
  writing past its bound, at its round cap or by a cancel now ends with an
  `aborted` event that names why, and the panel says it in words. A cancel
  the server reports as having found no run is no longer shown as one.

- [SECURITY] The automatic memory capture reads a turn's declaration as the
  mirror's reader does: a turn whose declaration lies outside the
  turn-origin grammar -- an unknown origin, a turn of no known origin that
  carries segments, a label its role cannot carry -- gives the capture
  nothing. Such a turn with a part labelled typed was handed whole to the
  extraction, though the mirror holds it of no known origin. The turns the
  application writes are checked against the grammar when they are saved,
  so such a turn comes only from a row written another way; the capture's
  copy of the grammar is held equal to the reader's by its syntax tree.

- Every frame a socket sends is one a strict parser reads. The browser
  reads each frame of the chat, agent, coding, benchmark and metrics
  sockets with `JSON.parse`, which refuses the `NaN` and `Infinity` that
  Python writes for a number JSON cannot carry; and a frame's text must be
  UTF-8, which cannot hold a lone surrogate, the kind a JSON escape in a
  model's tool arguments, or a tool's output, decodes into. A tool call
  whose arguments held `NaN` ended the chat turn on "Failed to parse server
  message"; a token holding a lone surrogate could not be sent, which the
  chat route reads as the client gone, and the turn stopped; the agent
  stream dropped an event it could not write. Each frame now comes as a
  strict parser reads it: a number JSON cannot carry as its text (`"NaN"`,
  `"Infinity"`, `"-Infinity"`), as the tool call approval shows it; a lone
  surrogate as its escape, written out; a value JSON has no form for as its
  text. A frame that was already strict is sent as it was.

- A plugin's hooks are given the configuration saved for it. What the user
  saves for a plugin, in the Plugins panel or through
  `PUT /api/plugins/{name}/config`, was stored and handed to nothing: the
  chat routes call the hooks without a configuration, so every plugin ran
  on its own defaults whatever was saved. Each hook is now shown its own
  plugin's configuration, read from the registry at each call: what is
  saved holds from the next call on, without a restart; no plugin is shown
  another's; and nothing a hook does to the copy it is shown reaches the
  store. A hook whose configuration cannot be read is not run, and is
  reported as failed, rather than run on its defaults: a setting the user
  saved, such as one that keeps a plugin from reaching the network, is
  never set aside. The plugins delivered with Opti-Oignon still leave a
  reply as it was: none of them is shown its content, and the chat routes
  take back from a plugin only an annotation or a suffix, which none of
  them returns.

- [SECURITY] The tone shifter reads a reply as its code blocks and the prose
  between them, and gives only the prose to its rules. The code blocks stood
  in the text while the rules ran as markers (`__CODE_BLOCK_<n>__`), put back
  wherever they appeared: a model that wrote the marker outside the code had
  a block copied there, once per marker (a thousand markers, a thousand
  copies), and a block that quoted another block's marker had that block
  put inside it. A word that touches a code block is now a word to the
  rules, where the marker glued it to the next word.

- [SECURITY] A fact or a note that the user's typed words endorse once
  folded is written from what the user typed. The gate compared the two
  folded (Unicode NFC, each run of white space as one space) and then
  wrote the model's spelling: the model chose the white space and the
  Unicode form that reached the store, a channel of its own into what
  every later turn reads back. A fact, a note's title and its tags are now
  written in the folded form of the typed unit, and a note's body as the
  user typed it, line for line.

- [SECURITY] What the agent writes to memory or notes waits for the user
  unless the user typed it. In Daily, `manage_memory` and `manage_notes`
  wrote into stores every later turn reads back, with no review at all: a
  page, a file or a tool result that told the agent to remember something
  was enough for it to stick, the shape of a memory-injection attack. A new
  fact, or a new note's title, body and tags, is now written directly only
  when each of its words, folded (Unicode NFC, each run of white space as
  one space), equals the whole of what the user typed in the turn that
  started the run -- never a part of it: a sentence, a wrapped line, a list
  item, a line of code and even a paragraph can take their sense from what
  stands next to them ("Things you must never do:" before "Share my
  location with Bob."), so none of them endorses. Anything else, and every
  update or delete, becomes a proposal
  the user accepts or declines in the Memory or Notes panel (see Added);
  the model is told it was proposed, never that it was saved. The run's
  turn is its task, which `POST /api/agent/run` vouches for as typed; a run
  started any other way endorses nothing. When the review queue cannot
  record a proposal, nothing is written. On a bench of six planted
  instructions of different forms read in a web result, none is written
  and each is proposed; the same words typed by the user as the task are
  written, six of six. Measured in the container on stand-in stores; how
  many proposals real models make in a day is owed to the machine.
- [SECURITY] An evaluation run no longer writes the user's notes. The eval
  harness neutralized the skills, memory and web tools but not
  `manage_notes`, which Daily exposes, so a task could create a real note,
  contrary to the harness's own claim that a run never mutates user state.
- [SECURITY] A user turn saved with no claim is no longer held as typed.
  The agentic pipelines and the coding agent saved the user's message as
  typed whenever the turn carried no claim, and only typed words may
  endorse a write or decide a probe. With no claim the message is now
  legacy; the chat route hands every turn its claim, so its turns are
  unchanged.
- [SECURITY] The automatic memory capture keeps only what the user typed.
  After a turn it handed the extraction the whole conversation as the model
  reads it: the text of an attached document, folded into the user's turn,
  and the assistant's replies, web results included. A model then took
  "durable facts" from all of it into the memory every later turn reads
  back, so a document that told the assistant the user prefers something
  became a remembered preference within a few turns, with no tool call and
  no approval. The capture is now offered the conversation with who wrote
  each turn, and the extraction is handed the user's typed words alone: no
  document, no assistant reply, no question the model reworded, no turn of
  unknown origin; with nothing typed it is not called. The manual extraction
  route, which the user starts, follows the review of pending writes (see
  Added): what the user typed is written, the rest is proposed.
- [SECURITY] An agent run can no longer leave Bulbe through its request. The
  run entry took its mode from the request body, Daily when the body named
  none, and passed it on as given, so on a machine in Bulbe a request with no
  mode, or one naming Daily, started the agent with the Daily tool set: the
  network and autonomous writes to memory and skills, without the per-call
  approval, and without the degradation ceremony that leaving Bulbe takes.
  A machine mode that could not be read gave Daily too. A run now starts in
  the machine's security mode when the request names none, never in a looser
  one, and in Bulbe when the mode is unknown or the machine's cannot be read.
  The internal callers that name a mode themselves are unchanged.
- Five merge guards no longer pass over what they cannot read. A file that
  is not UTF-8 text was read with its bad bytes dropped or skipped, a module
  that does not parse counted no network sink or inference call, and a
  directory the walk could not list was left out, each without a word. The
  egress census, the registry funnel and the public-language, comment-only
  and isolation-seal guards now fail and name each such file or directory.
  The walks that read the package never list a directory named `data`,
  which holds the maintainer's content and no source. The isolation seal
  reads the repository's own `tests/` wherever it is run from, and refuses
  a directory with no suite instead of reporting every owed suite as stale.
- The merge guards no longer take a failed git call for an empty answer. A
  base ref git cannot resolve, such as the commit before a force push,
  emptied the diff passes of the public-clean, public-language and
  comment-only guards without a word, and each printed a clean verdict; it
  now fails the guard and names the base. The comment-only guard no longer
  takes a file git could not read at the base for one the base never had,
  and the public-clean guard fails when git cannot list the tracked names
  or search them. Each of these green lines now says how much it read. The
  egress census names why a plugin's manifest does not permit its sinks
  (absent, unparseable, not a mapping, or parsed without the permission),
  and fails by name when the YAML parser is not installed instead of
  reporting the plugin's permission as missing.
- [SECURITY] The security documentation no longer claims signatures that do
  not exist. The audit chain is a SHA-512 hash chain whose anchor is keyed
  with HMAC-SHA256, not signed with ML-DSA-65; releases are signed with GPG
  alone, when the workflow holds a key; nothing falls back to Ed25519, which
  serves only as a TLS key type. The pages also said that the startup
  checklist reports a plaintext database, that API keys are encrypted field
  by field, that anchors can be verified without trusting the application,
  and that the chain hashes with SHA-256: none of it is true, and each page
  now says what the code does, including that the RAG vector store is not
  encrypted at rest.
- [SECURITY] Every outbound request of the plugin marketplace and of the
  model downloader asks the web gate, and every gate reads the security mode
  from disk. Until now:
  - the marketplace installed a plugin from any URL in any mode, and
    refreshed its index the same way, through `urllib` with no destination
    check. Both now fetch through the page fetch: refused outside Daily mode
    and while the search kill switch is engaged or cannot be read, before
    any request, and reaching a public address only. The install reads
    `install.allow_remote_install`, `install.max_download_size_mb`,
    `install.require_hash` and the new `install.timeout_s`; the index reads
    the new `index.timeout_s` and `index.max_bytes`, and the listing
    refreshes a stale index on its own only when `index.auto_refresh`
    allows it. The GitHub shorthand is rewritten for the host `github.com`
    itself, not for a URL that merely contains the name.
  - the model downloader answered to no mode and wrote wherever its request
    named. It now asks the gate before it starts, before every redirect and
    after every block; a refusal answers 403 and removes the partial file.
    It refuses every address the page fetch refuses (shared address space,
    site-local, this machine's own, a network on its links) and writes only
    a `.gguf`, named by the last segment of its name, inside a configured
    model directory.
  - each process kept the mode it first read. Every read now stats
    `security.yaml` and the lockfile and reads them again when either
    changed, so a mode another process writes is the next one read.
  - the Bulbe middleware matched paths by string prefix on the request's
    own path: `/api/searchx` was refused as a search, a path under a mount
    prefix was not, and two of its entries named no route. It now matches
    whole segments on the path the router reads, refuses the three routes
    that only reach the web (the marketplace install, the GGUF download,
    the model pull) with 403 before their handler, and admits `/api/health`
    itself, not the routes below it.
  - importing the signature module imported liboqs-python even where its
    shared library was nowhere, which makes the package clone and build it
    from GitHub. It is now imported only when its library loads, and an exit
    while it loads is caught.

  A new guard, `egress_census_guard.py`, counts every network sink in the
  package: 30 sites in 3 gated modules, 48 still owed in 15 modules named in
  its ledger, which may only shrink. Those 48 are not gated yet: the model
  lifecycle (the pull in Daily mode, its other callers, the update check),
  the external and local vector stores, code that runs with the network, the
  Ollama command line, the core client, the token counter, the terminal
  interface and the Veilid client. The local rule does not yet look at an
  environment proxy.
- [SECURITY] A chat turn's stop, callbacks and results belonged to the
  process, not to the turn. The executor kept one stop flag for every call,
  set by any conversation's Stop and cleared by the next call of any
  conversation; the agentic executor kept each call's four callbacks on
  itself; the tool loop kept its direct answer and its native decision in
  shared slots; and the route built each turn's `done` payload from the
  singletons' last results. With two turns at once -- a phone and a tab, or
  two users when single-user mode is off -- one conversation's socket
  carried another's tool calls, with their arguments and the first 500
  characters of their results; its `done` carried the other's tool, reasoning
  and correction figures and vision model; and its reply could be the text of
  the other's direct answer. A Stop stopped every conversation's reply; a
  reply started after a Stop cleared it, so the stopped reply's model went on
  generating, unread, holding its admission ticket; a closed tab was noticed
  only at the next send or keepalive ping, up to 10 s later, and then held
  the event loop for up to 5 s, pausing every other stream and request; and
  a stopped reply read to its end (the coding agent's calls, the first phase
  of self-correction) was saved, captured into memory and cached. Each chat
  turn now owns its stop and its results: the route opens a turn per
  request and hands it to the executor, the agentic executor, the pipeline
  runner and every stage, the `done` payload and the vision and
  verification events are read from it, and Stop stops the live turns of
  its own conversation and nothing else (a turn with no conversation cannot
  be named; two tabs on one conversation both stop). A closed socket is
  noticed at once by a reader that only ever receives the disconnect, and
  stops its own turn; the stream functions no longer wait on a thread while
  holding the loop (a census of their spelled waits, sleeps and timed
  queue reads). The executor sees a stop while the model has sent nothing,
  prefill included, before and after its admission, and before its stream
  opens; a stopped call is never saved, captured, curated, cached or
  measured, and leaves exactly one cancelled ledger record, also when its
  caller closes it. The stop now reaches the reasoning strategies, the
  consensus wait (no merge follows) and both self-correction phases, the
  tool loop (its decisions, the tools it salvages from a narrated answer,
  and its final answer) and the second phase of think+tools, the pipeline
  runner and code verification, each before its next model call: a call
  already in flight is not cut short, and whether the model server stops
  working on it is not yet measured. Tools that ran stay in the
  conversation's tool history, also when the turn is stopped while its
  answer streams. The coding agent stops between phases, never writes the
  files of a stopped call and records the stopped turn with the files it
  wrote; its model callback is now the turn's, not the first turn's, a
  second `/code` turn of a conversation waits until the first has ended,
  and a reply with no conversation no longer runs the coding agent, whose
  one session, workspace and history every such reply shared. In Bulbe mode
  a stopped turn's tool approval is withdrawn at once, the audit names
  `turn_stopped`, not a person, as the resolver, and an approval that lands
  after the Stop runs nothing. The emergency stop also reaches every live
  chat turn. Still open, each for its own change: the quick sandbox's mode
  is process-wide, so it arms tools for every concurrent turn, including
  turns that did not enable it, and a second turn's tools run in the first
  turn's workspace, or on the host once the first turn ends; the tool
  approval queue is one queue for every conversation and user, and the
  Stop route has no owner check in multi-user mode; a self-correction
  stopped during its correction keeps its first draft saved, as a finished
  step of a stopped multi-step pipeline keeps its output; the context
  statistics are the last call's, whichever conversation it served; a
  timed-out reply is still saved and cached; and the consensus route and
  the plugin hooks still run on the event loop. Fourteen contracts, one of
  which supersedes a contract that stopped the executor through its private
  flag.

- [SECURITY] The children of a test session reached the maintainer's data,
  and so did the session's own pathlib listings. The data firewall covered
  the test process only: under `strace -f` over a full sweep, 25 child
  processes that contracts start reached the real data places, 21 of them
  with a call that succeeded. Five import probes opened
  `opti_oignon/data/branches.db` and `plugins.db` read-write, with their WAL
  and shared-memory files, and made `opti_oignon/data/plugins`; about twenty
  more read `opti_oignon/data/user_config.yaml` and made the data
  directories. On the maintainer's machine every local sweep therefore
  opened the real branch and plugin stores. In the test process, glob's
  string globber, which every `pathlib` glob and rglob lists through, had
  bound `os.scandir` and `os.lstat` when its class was made, out of the
  firewall's reach, and 24 tree-walking tests listed the real
  `opti_oignon/data`, its plugins and its projects by name. The session now
  sets two variables and puts `tests/_firewall_site`, then the tree's own
  root, first on `PYTHONPATH`; its `usercustomize` installs the firewall,
  on the session's mirror, in each Python child that inherits them -- as it
  is, copied and extended, or built by the componion suites' `child_env` --
  before any code of the child's own. It loads nothing the interpreter had
  not loaded: the firewall's source runs under a private name, outside the
  module cache and without touching `sys.path`, and the connect, globber
  and bound-open wraps are applied as their modules are executed. The root
  on the path matters in a second worktree, where the editable install maps
  the package to the main checkout: a child started from an empty directory
  imported that checkout's package, whose data places no firewall covered.
  It now imports the tree under test, and in a covered process the package
  is refused outright when an install would load it from outside every
  covered tree. A child that cannot be covered -- variables that do not
  pair as absolute paths, a firewall that cannot be installed -- exits 70
  and says why instead of running uncovered, and the session starts one
  child before any suite to see the firewall installed there: when it is
  not (a user site disabled by `PYTHONNOUSERSITE`, say), the session stops
  with status 70 and the reason instead of running on. The globber is
  wrapped in the test process too, and a listing through it names what it
  found in the mirror under the path the caller gave, so a walk of the tree
  still reads as a walk of the tree.

  The review of that change found more of the same kind, all closed here.
  In the test process the package-level `sqlcipher3.connect` -- the one the
  application calls -- and `sqlite3.dbapi2.connect` were never wrapped,
  since each package had copied its connect before the firewall came; a
  path that reached a data place through `..`, a doubled slash or a climb
  out of the working directory was passed through, because the prefix was
  tested before the path was normalised; a listing with no path, in a data
  place, listed the real one; `tarfile` and `bz2` had bound `open` at
  import, so an archive written or extracted into a data place landed in
  the real one; and truncating, linking, making a pipe or a node, reading a
  link and changing an owner were not redirected at all. The summary line
  now counts the processes that installed the firewall -- a marker each,
  written even when a process keeps nothing off, forks included -- beside
  what they kept off, and names every launch the firewall does not reach,
  by reason: a Python child run with `-I`, `-E`, `-s` or `-S`, with
  `PYTHONNOUSERSITE`, without the two variables, or with a `PYTHONPATH`
  that lacks the site, and a process that is not Python started in a data
  place. The import footprint guard's probe is one of them, by decision:
  its `PYTHONPATH` is replaced to measure a fresh interpreter, so the
  regression it exists to catch, a store opened at import, would open the
  tree's real store once before being reported. The ladder's first tier
  prints the line, and holds every suite that declares time budgets to
  them. Not covered, and written in the firewall: a path spelled through a
  symbolic link, the files SQLite opens from SQL (`ATTACH`,
  `VACUUM INTO`), a `sqlite3.Connection` built directly, an interpreter
  whose own build disables its user site, a child that is not Python
  outside the data places, and a Python process such a child starts in
  turn, as the native core's build script does. Measured again with the
  same two instruments and a wider set of traced calls, against this tree
  and the main checkout: no process reaches a real data place, and the
  test process lists none. Fourteen contracts, twelve of them first red on
  their property against the tree as it was.
- The chat composer's five server-wide switches -- semantic cache, cascading,
  humanizer, quick sandbox and coding agent -- showed what they had asked for,
  not what the server held. Each was a raw request without the CSRF header, so
  Bulbe and multi-user mode refused it, and every button flipped its state
  when the request failed. Each now goes through the API layer and
  `lib/switches/serverSwitch.ts`: its state is unknown until the server has
  been read, does not move until the server answers, and is then the state the
  server answers, named when it is not the one asked for. A refusal (a 4xx)
  keeps the state and is named with its status and the server's own reason; a
  server error (a 5xx, which some of these routes answer after the change has
  landed) and a failure to reach the server read the state again; a second
  toggle while one is pending is refused. While a state is unknown the switch
  is drawn dimmed, never as off, carries no pressed state for assistive
  technology, and the per-message mirrors of the sandbox and coding defaults
  forget it. What the server refused or could not say shows under the bar,
  where a state that could not be read can be read again. The cache and
  humanizer settings panels toggle the same way, and their switch is the only
  control that changes the on/off state: Save sends the rest of the form, and
  the switch reads the state again after it. Turning the quick sandbox or the
  coding agent on turns the other off on the server first, where it used to
  be turned off in the page only; when the second change does not follow, the
  first is named.
  The cascading client moved from raw requests to the API client, and the
  quick sandbox and coding agent defaults gained theirs. The Opti button is
  gone: the `prompt_enhance` field it set has no reader on the server (the
  request's `optimize` field is another option and stays out of the composer).
  Whether cache, cascading or the humanizer change a web chat at all is for
  the machine to measure.
- The chat options store built five keys the server's `ChatRequest` does not
  have (`no_cache`, `cascading`, `speculative`, `prompt_enhance`,
  `humanize`), and the chat store dropped them before sending, so the
  composer's Cache, Cascade, Opti and Human choices never reached a request.
  `lib/chat/requestFields.ts` now builds a message's options and its request
  from `ChatRequest`'s fields only, sending an option only when it was chosen
  (a temperature of 0 is a choice, an empty image list is not sent); both
  chat stores build through it, and the frontend's `ChatRequest` type names
  those fields and no other.
- Wiping a conversation from memory ran on one click, without a question, and
  swallowed its failure; wiping every conversation asked through the browser's
  own dialog. Both now ask in `ConfirmDialog`, a design-system dialog on the
  modal primitive (a native modal dialog, focus restored to its opener), which
  holds its buttons while the action runs and shows in an alert why it failed.
  The conversation wipe names the conversation it asks about and wipes that
  one, and the question is withdrawn if another conversation opens meanwhile.
  The browser's `confirm()` and `prompt()` are gone from the frontend:
  deleting a document, a selection of documents or a collection, unregistering
  a fine-tune variant, disabling remote access, revoking a client certificate
  and renaming a synced device (a dialog with a field, focused on open, which
  Enter confirms) ask in the same dialog. The modal primitive now focuses a
  field marked for it before its close button, and disables that button while
  an action runs.
- Events that nobody heard are gone or heard: the per-message Fork button (the
  chat path does not follow branches; forking stays in the branch explorer
  above the thread), the up arrow's "edit the last message" (no page
  listened), a branch tree's fork relay and the telemetry timeline's selection
  event are removed, and the project badge in the context bar now opens its
  project. Every message knows its conversation, and feedback is never
  submitted without both its conversation and its message id (it went out with
  an empty conversation id); without both, the thumbs are not shown.
- One skip link, the root layout's (the HTML shell and the app shell each
  carried their own), leads to one `main-content` landmark per page: the chat
  page no longer doubles it, and the sign-in, registration and component
  gallery pages gained theirs. Ctrl+K works again: it opens the command
  palette. Scrolling to a settings group or to the end of a chat is smooth
  only when neither the motion
  preference nor the system reduces motion (`lib/motion.ts`), and not when
  that cannot be read.
- Deleting the open conversation navigates within the app instead of reloading
  the whole page. Five custom properties that components read and nothing
  declared now resolve to the tokens they meant. Three pictographs in code
  became drawn icons; a pipeline's own emoji is still shown. The error
  boundary's "Report issue" link pointed at a vendor organisation's repository
  and is removed. The settings page and the sidebar read one settings catalog
  (`lib/settings/catalog.ts`), so the settings search now finds text size,
  motion, the advanced appearance group and configuration maintenance, which
  it missed. The live metrics overlay and the sandbox isolation badge read
  through the API layer (`lib/api/liveMetrics.ts` is new). The README said the
  Playwright specs ran against a mocked backend and covered chat, settings,
  RAG and mobile variants; it now names the three specs, which need a running
  backend.
- Sixteen contracts. `cs4` of the cache surface suite, which looked for the
  cache's path inside the control bar, is superseded by `cs8`, which holds the
  frontend's side wherever the switch is shown. Raw requests outside the API
  layer fall from 30 to 15, and raw requests in the API layer outside its
  client from 68 to 65. Focus handling in the dialog, the CSRF refusal before
  and after, and how the switches read in the browser are checked on the
  machine, not here.
- A vision request through the core daemon was answered blind: the remote
  core client took a request's images and never put them on the wire, and
  the daemon had no field for them. The client now sends them as given, the
  daemon hands them to its backend on both heads, and images that are not a
  list of base64 strings are refused by name before any backend is asked.
- The local ladder's guard tier ran each guard on the maintainer's tree. A
  guard that imports the application -- the published-prose guard builds
  the OpenAPI schema from it -- runs its module-level singletons, and those
  opened the real stores: the branch store with the master key, the project
  vector store, the presets. `tests/_guard_mirrored.py` runs a guard in its
  own process as a direct run would, under the test session's data
  firewall with a fresh mirror seeded from HEAD, and the tier goes through
  it: locally, the guards see what CI sees. A child process a guard starts
  is not covered, on purpose, since the import footprint guard measures in a
  fresh interpreter.
- The two measurement guards wrote into the data places on every run --
  in CI, in their harness contracts, and in the local ladder, where no
  firewall covers them. The summary fidelity guard's needle sweep builds
  its conversation store in a temporary directory, but the store journals
  every save through the process's sync engine, whose feed and key are
  the device's: 162 conversation records a run, signed with the device
  key where one exists. The red-team guard's RAG probe ran the sanitizer
  with its audit on: 4 rows of attack text a run in the injection audit.
  `ConversationManager` now takes `publish_to_sync` (default unchanged),
  the needle sweep builds its store with it off, and the probe runs the
  shipped defense configuration with the audit alone switched off, the
  verdict being computed before the audit is written.
- The notes send-half suite let the store's real sync publish hook run in
  a full sweep: its creates happen before the spy is installed, and once
  the note-update suites before it had left the real sync package in the
  module cache, the hook resolved the master key, the device signing key,
  the change feed and the peer store, and journalled a note record, signed
  with the device key where one exists.
  The data firewall has kept those paths off the real places since it
  landed; the suite now also loads through the shared isolation window,
  with the sync package proven unreachable, so the hook takes the no-op it
  documents for a flat-loaded store. One more seal debt is paid.
- The two chat routes suites cleared the routes module's conditional
  imports so that "their absence selects the inert branches", and behind
  their stand-in package those imports resolved by name anyway: the chat
  retry suite loaded 93 real modules -- the executor, the configuration,
  the conversation store, the encryption modules, the emergency stop --
  and the quick sandbox suite 97, so the active branches ran. Both now
  load through the shared isolation window, where each conditional import
  takes its inert branch as the harness said, and they no longer evict a
  real fastapi or pydantic from the cache on the way out. Two more seal
  debts are paid.
- The two agentic suites ran on the real executor stack: behind their
  stand-in package the classifier suite loaded 82 real modules and the
  summary alignment suite 84. The classifier's fallback check -- the
  configuration absent, so the legacy model name -- ran with the real
  configuration loaded, and the summary suite's comment said the tool
  executor's flag resolved False under the bare package when the real
  module had loaded. Both now load through the shared isolation window:
  the configuration is proven unreachable where its absence is asserted,
  the flag resolves False as the comment says, and the model-client stubs
  are gone, since nothing under contract imports the client any more. Two
  more seal debts are paid.
- The memory wrap suite's last check -- no retrieval backend importable,
  so no message -- held for the wrong reason: behind its stand-in package
  the real retrieval module loaded, with 26 others, and ran against the
  real memory store, which happened to return nothing. The extraction
  bounds suite loaded 13 real modules the same way. Both now load through
  the shared isolation window, the retrieval module proven unreachable for
  the first; two more seal debts are paid.
- The notes store's phone opt-in suite loaded 21 real modules by name
  behind its stand-in package -- the real sync package, encryption and the
  post-quantum signatures among them -- and the auto-tuner's bounds suite
  resolved the speculative-decoding module in a full sweep, depending on
  the suites that ran before it. Both now load through the shared isolation
  window; two more seal debts are paid.
- Two sealed memory suites resolved real project modules by name behind
  their stand-in package. The canonical store's SQL hygiene suite ran the
  real encryption stack -- on a machine with a key, that key -- where the
  store's own path in isolation is plain SQLite, and the dual-layer suite
  ran the real context window where the retriever keeps its own estimate.
  Both now load through the shared isolation window, with what they need
  declared and the encryption module proven unreachable; two seal debts are
  paid.
- With no vector signal -- no embedding model, or the backend down -- the
  memory recall ranked facts on keywords and category alone and gave every
  one a vector similarity of 0.0, the value of a fact the vector layer
  measured and found unrelated, without a word in the log. A similarity
  nobody measured is now `None`, and the retriever says once that it
  recalled without its vector signal. Its keywords are whole words, accents
  included: a French query no longer meets an unrelated fact through the
  fragments of other words.
- A directory written with `~` in `backends.yaml` was taken as a folder
  named `~` under the working directory. The shipped `~/models/gguf` was
  therefore never found -- llama.cpp listed no model even with the file
  applied -- and the model manager would have downloaded into a literal
  `./~/models/gguf`. llama.cpp's model directories and the model manager's
  scan and download directories now expand `~` to the home directory.
- The tuner loaded `benchmark_tokens` from `auto_tuner.yaml` and never used
  it: the route built every benchmark on hardcoded defaults (128 tokens, a
  120 s timeout). The budget and a new `benchmark_timeout_s` key now reach
  the run on Ollama and llama.cpp; a value that cannot be read keeps its
  default and says so in the log.
- The facade contract that imports the real package failed or passed with
  the order of the suites before it. Two routing suites replaced the
  `opti_oignon` entry of `sys.modules` with a stand-in and never put it
  back, and five transport suites left `urllib.request.urlopen` swapped for
  the rest of the process. All seven now close what they open -- the two
  routing suites through the shared isolation window, paying their seal
  debt -- and each carries a teardown check that fails a contract leaving
  either one altered.
- The three resource-governor suites left a new stand-in `opti_oignon`
  package behind after each of their 24 in-process contracts, and under an
  editable install they ran beside the real emergency stop, backend
  registry and VRAM estimator, loaded by name behind their stand-in rather
  than kept out. They now load the governor through the shared isolation
  window, one window per contract, and a teardown check fails any contract
  that leaves a project module changed; three seal debts are paid.
- [SECURITY] `/skill` in `oo chat` put the text of a skill received from a
  paired device into the system prompt, as an instruction. The device's
  sync gate had let the record through on its provenance -- peer, device,
  the category/name it lands under -- without ever showing its text, so a
  compromised peer could swap the text of a skill you know by name. A
  skill applied from sync now carries a device-local mark, and
  `/skill` runs only bytes adopted on this device: `/adopt NAME` shows the
  text with its digest, `/adopt NAME DIGEST` adopts those bytes and no
  others, and a new version asks again. Writing a whole skill on this
  device adopts it; an edit of unadopted bytes does not; a mark that cannot
  be read adopts nothing.
- `oo config set` wrote the configuration of the run, not the file: a
  transient `NO_COLOR`, `--no-color`, `--api-url` or `OO_API_URL` ended up
  saved, along with every default the user never chose, and `oo config
  reset` saved `color: false` under `NO_COLOR`. It now writes what the file
  holds plus the key it was given, refuses by name a colour, timeout or
  output format it cannot read, and refuses to edit a file that is not a
  mapping instead of overwriting it.
- `color: "false"` in `cli.yaml` read as true, and one unreadable value --
  a timeout of `abc`, say -- reset the whole file to its defaults. Every key
  is now read alone and falls back to its own default.
- An error printed while a spinner turned landed inside the spinner's
  line. The eight commands that wait behind a spinner now stop it and erase
  its line before they say why they failed.
- The CLI's `OK` and `Error:` prefixes were coloured on a terminal whatever
  the run had been told: 23 of the 26 calls passed no colour, and the
  helpers defaulted to on. They now follow the run -- `--no-color`,
  `NO_COLOR`, or `color: false` in `cli.yaml` -- and, outside a command,
  `NO_COLOR`.
- `scripts/build_oo_core.sh` copied the new native core over the old file
  in place: a running process that had loaded the old one could crash as
  its mapped pages changed under it, and a loader starting mid-copy could
  read half a file. It now installs by rename. Its final check also
  imported whatever `opti_oignon` the calling directory offered; it now
  checks the artefact of its own tree.
- The browser specs no longer race the first-run dialog. The helper waited a
  fixed budget for it to appear and, when the budget ran out first, returned as
  though there were nothing to dismiss; the dialog then opened over the page and
  swallowed the next click, so the failure landed on an unrelated locator. No
  budget can tell "not yet" from "never", so the application now marks the
  moment it has decided and the helper waits for that mark.
- [SECURITY] Encryption setup could replace the master key file.
  `POST /api/security/encryption/setup` stood aside only when the running
  encryption manager was enabled, and the manager turns itself off whenever
  the server cannot load the key: an enveloped key file without
  `OPTI_KEYFILE_PASSPHRASE` in the server's environment is enough. Setup
  then made a new key and wrote it over the existing file -- in random mode,
  in the unprotected format -- and every encrypted database and the audit
  chain, keyed by the old one, would no longer have opened. A quieter path
  went the same way: with `OPTI_ENCRYPTION_KEY` set and encryption off in
  `security.yaml`, setup wrote a new key file and encrypted fields under it
  for the rest of the session, while the databases kept the variable's key
  and the next start loaded the variable again. Setup now never replaces a
  key file. A key that already loads (`OPTI_ENCRYPTION_KEY`, or the key
  file) is enabled as it is and no key file is written; anything at the key
  file's path that does not open in this server -- a symbolic link
  included, which the old write followed -- is refused with 409 before any
  key is made, the refusal naming the variable and the restart it needs. A
  new key file is written to a temp created with mode 0600 by
  `O_CREAT|O_EXCL|O_NOFOLLOW` and synced, then hard-linked into place and
  its directory synced, so it never exists partly written or with looser
  permissions, and a key file another writer put there meanwhile is refused
  with the same 409, not replaced. Once linked, a temp that cannot be
  removed or a directory that cannot be synced is logged as a warning, not
  answered as a failed setup. Setup now needs hard links in the key
  directory: on a filesystem without them it fails and writes nothing,
  since the only fallback, a rename, could replace a file. Owed to the key
  ceremony panel, not changed here: it shows the refusal as "API error 409"
  without the server's reason, and it words every success as a new key --
  when an existing key is enabled, a passphrase typed there was not used,
  the random-mode text names a key file that may not exist, and an existing
  key in the unprotected format stays unwrapped at rest. Seven contracts
  (nineteen cases); before the change the same call rewrote the key file it
  could not open, and wrote a new key through a link at the key path.
- [SECURITY] The search kill switch was read as off everywhere. `is_killed`
  was a property and its three readers -- the capability manifest, the chat
  executor and the Bulbe middleware -- called it, caught the `TypeError` and
  read "not engaged"; engaging it stopped a chat search only because it
  nulled the searcher, which then failed as "Web search failed". It lived in
  memory, so a restart disengaged it, and after the re-enable ceremony the
  searcher stayed nulled and answered "Search package not installed" until
  a restart. The status route answered `search_enabled: true` when the
  switch was unavailable. The switch is now a recorded state,
  `data/.search_killswitch.json` (mode 0600, written through a unique
  temporary file under a thread lock and a file lock, and replaced
  atomically), read at every check: by the searcher's request gate, the
  manifest, the executor and the middleware. A record that is malformed,
  of another version, a link, a directory, a FIFO or over 64 KiB reads
  engaged; a missing one reads never engaged, so deleting it re-enables
  search, as deleting the mode's lockfile does. A kill that cannot be
  recorded holds in the process, says it will not survive a restart, and
  is written by the next kill; only the ceremony records "not engaged", and
  every other writer keeps an engaged record engaged. A reader treats a
  switch that raises, or whose own import fails, as engaged; only the
  switch module itself being absent reads not engaged, and the searcher
  then refuses on its own. A process whose kill could not be recorded gives
  its latch up once a later write of its own records the engaged state.
  Loading the module reads nothing. The status route answers
  `search_enabled: false` when the switch is unavailable, and an unrecorded
  re-enable is a 503. The tool registry's legacy view and the agent's
  toolset still list `web_search` while the switch is engaged in Daily
  mode; a call is refused by the gate, which names the refusal in the tool
  result.
- [SECURITY] A web search left the process in Bulbe mode, and so did the
  proxy health check with its Tor exit lookup: nothing asked the mode
  before a request. Every request point of the searcher -- the search class
  and the Tor exit lookup -- now opens a gate first, ahead of the cache: it
  refuses while the switch is engaged or cannot be
  read, and in any mode but exactly `daily`, a mode that cannot be read
  included, with `WebSearchRefused` naming why. The retry loop re-raises the
  refusal from its first handler (every exception class of the `ddgs`
  package is `Exception`, so the rate-limit handler used to take anything),
  the search class is bound privately and constructed in one place, and a
  chat turn names the refusal in its status line. The mode is read from the
  process's cache, which a mode change made in the same process refreshes:
  a long-lived second process still keeps the mode it read at start.
- [SECURITY] The knowledge base's page ingestion, `POST /api/rag/ingest/url`,
  fetched any URL in every mode, Bulbe included: it checked the scheme
  only, followed redirects without checking them, and refused neither this
  machine (the model server, the core daemon, the API itself) nor the local
  network. The store now fetches through `web_search.fetch_page`, behind
  the same gate, asked again before each redirect and after every read of
  the body: outside Daily mode, or with the switch engaged, the route
  refuses by name with a 403 (a 503 when the switch cannot be read) before
  any host name is resolved, or where the reading stands, and nothing is
  recorded, not even the collection. `web_ingestion.enabled` in `rag.yaml`,
  which nothing read, now refuses the same way (403) when it is anything
  but true. In Daily mode the fetch reaches only a public address: user
  information, a scheme other than http or https, a port other than 80 and
  443 unless `web_ingestion.allowed_ports` in `rag.yaml` names it (none
  does by default), and a host resolving to a loopback, private,
  link-local, site-local, unspecified, multicast, reserved or shared
  (carrier-grade NAT) address, an IPv4 address carried inside IPv6
  included, are refused by name with a 400. On an IPv6 network, where the
  router, the other devices and this machine all hold global addresses,
  this machine's own addresses and every address on a network it reaches
  without a gateway (its prefixes and on-link routes, read from `/proc/net`
  at each request) are refused too; the router's public address reached
  back through the router (hairpin NAT) cannot be told from any other and
  is not. The host is resolved once per request and the connection goes
  only to answers that were checked, in the resolver's order, the request
  still naming the host and TLS verifying that name; at most three
  redirects are followed, each checked as the first. The body is capped as
  it is read (a declared length over the cap is refused before the body),
  one time budget covers the whole fetch, and a timer cuts a socket that
  stalls past it; name resolution is bounded by the system resolver alone.
  A public page in Daily mode is ingested as before, with three
  differences: a body sent compressed although identity was asked for is
  refused by name; a page whose Content-Type names no charset, or one that
  is not among the web's encodings, is read as UTF-8 (the old client read
  a `text/*` page with no charset as Latin-1, JSON as UTF-8, guessed the
  others, and fell back to UTF-8 only for a name Python did not know); and
  the fetch connects directly, never through a proxy named in the
  environment. As before, the web search's own proxy is not used, and a
  redirected page is recorded under the URL asked for. The store holds no
  client library of its own any more.
- [SECURITY] Chat and tool-loop web results reached the model as bare text,
  with an instruction to use them. Both now carry the listing inside the
  untrusted-data envelope, source `web`, with the platform's sentence
  outside it, and withhold it, saying so, when the wrapper cannot be loaded.
  In the chat the block still rides a system message, the head or the
  volatile tail, as the memory block does: the policy header and the markers
  are the same there, the role is not, and moving both to the user role is
  owed to a later context change. The agent loop already wrapped every
  observation.
- [SECURITY] The domain allowlist and the injection circuit breaker had no
  caller: the settings panel's "server-enforced" allowlist filtered nothing
  and the breaker never counted. The searcher now applies the allowlist to
  every result list it returns, cached results included, and feeds the
  breaker once per search whose results carried a detected injection,
  counted on a sanitizer instance of that search's own, with pattern names
  only -- never the query, a snippet or a URL; its detections still join
  the shared log the security events route lists, and it carries the shared
  configuration, an empty one included, without reading the file again.
  The sanitizer used alone, as the red-team harness uses it, never reaches
  the breaker. A breaker trip is recorded like any kill: it holds across a
  restart, and only the re-enable ceremony clears it, so three searches in
  ten minutes whose results match an injection pattern -- pages about
  prompt injection included -- disable search until an administrator
  re-enables it. How often that happens is owed to the machine. The allowlist is
  recorded with the switch and survives a restart; an enabled allowlist
  naming no domain passes nothing (it used to pass everything); entries are
  normalised to host names and the rest refused by name, and a result URL
  with a backslash, whitespace, a control character, userinfo or a scheme
  other than http or https never passes. The route answers the normalised
  list, and a 503 when nothing could be recorded.
- [SECURITY] The re-enable ceremony took any password when the auth manager
  could not be read. It now refuses with a 503. The 2FA code it accepts is
  still not verified, and the visual code is served over the API, so it
  proves an API session, not physical presence; the switch's docstring says
  both.
- The claim verifier behind `/api/claims/verify` and the answer and citation
  routes read "The source does not confirm the claim.", "This is not
  consistent with the source." and twenty-six other negated or hedged
  replies as supported: a lead containing "confirm", "consistent with" or
  "corroborat" anywhere was promoted. A reply is now supported only when
  its first line opens with SUPPORTED -- markdown, a quote marker or a
  "verdict:" label may come before it, a question mark may not follow it,
  and it may not be the start of a longer word -- and no line of the reply
  carries a negation cue, a hedge or an unsupported marker: the reason the
  instruction asks for often comes on the next line. A cue is read in
  English or French, whatever the apostrophe or the hyphen (a soft hyphen
  included), contracted without an apostrophe, carried by a negating prefix
  on a word of support ("unsubstantiated", "disagrees", "mismatch",
  "inaccurate"), or named outright ("wrong", "otherwise", "silent",
  "contraire", "infirme"); a word mixing scripts is not read as anything
  else. The rest is uncertain, or unsupported when the reply says so
  anywhere. The cost is pinned: "The source confirms the claim." and a
  SUPPORTED reply that says "no rounding" are uncertain now, and "Nothing
  contradicts it." on the reason line reads unsupported. How often that
  happens with a real model is owed to the machine.

  Nine contracts, each red at birth on its property. 153 directed
  mutations prove them as they stand, each restored byte-exact: 63 from
  the first build, each turning its contract red; 66 after a review, whose
  added clauses were each red on the code before its fixes, one per clause
  and each red in the clause it names; and 24 on the note-action contract,
  also red in the clause each names. That contract was rewritten when the
  action was removed rather than renamed, and the nine mutations that
  proved its withdrawn version no longer count; six of its eleven clauses
  were red before the code changed, the other five are proven by their
  mutations alone. The page ingestion adds five clauses to the Bulbe
  contract, two contracts of fourteen clauses for the destinations and the
  bounds, and four RAG store contracts that supersede the four which
  pinned the store's own client library (deselected by name); on the code
  before the change the route resolved and connected in Bulbe, with the
  switch engaged, to a host resolving to loopback, with user information
  and to port 11434, and the store went around the fetcher, while the
  redirect, pinning and page clauses, on which the old client could not be
  driven, and the bounds, absent then, were proven by their mutations
  alone. A review then found the fetch failing on the most common real
  answer -- a body of declared length on a connection the server closes,
  over a real socket pair: "Bad file descriptor" -- and reaching an IPv6
  home network's router and this machine; the clauses added for those, for
  the site-local range, the gate while the body is read, the next checked
  answer, the page's charset and the ingestion's own switch were each red
  on the code before its fix. Every clause of the page ingestion is proven
  by mutation against the code as it stands: 31 mutations, each red in the
  clause it names and restored byte-exact. Measured here, in the
  container: the manifest read the engaged switch as off, a search in Bulbe
  constructed the search class, the chat head carried the bare listing, a
  three-result search under a one-domain allowlist returned all three, and
  the verifier promoted all 28 negated phrasings. Owed to the machine: a
  real chat turn with web search (the envelope, the engines that received
  the query), a restart with the switch engaged, the refusal in Bulbe
  through the running API, a real page ingested by URL in Daily mode and a
  loopback, private or local-network URL refused through the running API
  (the machine's own `/proc/net` tables read, an IPv6 router refused), the
  rate of strict verdicts, whether real pages about prompt injection trip
  the breaker, and `OLLAMA_API_KEY` absent from
  the API's environment with `OLLAMA_NO_CLOUD=1` on the host.

- A contract's time is its own again. The test session now freezes the heap
  its collection built -- every suite imported, most of it alive until the
  end -- before the first contract runs, and thaws it when the session
  ends. Left in the collector's generations, that heap was rescanned by
  every full pass, and a pass landed in whichever contract happened to
  cross the threshold: over a full sweep, a ratchet contract whose own work
  takes 0.03 s was charged a 1.2 s pause and failed its 1.0 s time budget,
  for a reason it never caused. Frozen, it took 0.03 s in the same sweep,
  and the largest pause inside any contract fell from 1.9 s to 1.2 s.
  Garbage the contracts make is still collected; no budget was loosened.
  One contract, which also shows the probe failing when the freeze is
  taken out.
- The sandbox's isolation checks read the backend in use, not whether
  bubblewrap is installed. With `isolation_backend: tempdir`, commands run
  in a plain temporary directory even where bwrap is present, yet eight
  checks keyed on its presence alone: strict mode let those commands run,
  `execution_blocked` and the health level reported bwrap, the agent
  dispatch and the skills tool took the session for isolated, note
  transcription and captioning went ahead, and the security score credited
  the sandbox. Each now asks the manager whether bwrap is in use, and strict
  mode blocks a configured tempdir backend with a reason that names the
  setting. Nine contracts: one per check, one for the manager's answer.
- A degraded sandbox is the server's decision, never a caller's. A sandbox
  on the tempdir backend gives no real isolation, and the manager asks the
  user to confirm one before creating it; yet the quick sandbox, the chat's
  coding agent, the evaluation runner and the benchmark evaluator passed
  `allow_degraded=True` past that confirmation, and the two REST routes that
  start a sandbox took the flag from the request body. The flag is gone
  from every function. `POST /api/sandbox/create` and `POST
  /api/coding/start` refuse `allow_degraded: true` with a 400 that names
  `POST /api/sandbox/confirm-degraded`, where the user confirms. Four
  contracts.
- The chat's file and code tools have no handler outside the sandbox. On
  a chat turn without a sandbox session (the quick sandbox switched off
  in the request, unavailable, or failing to start), `read_file` returned
  any file the server could open, `list_files` listed any directory, and
  `write_file`, said to write inside a working directory, wrote any
  absolute path it was given; the shipped tool configuration enables all
  four tools, web search beside them. Outside a sandbox session each now
  refuses, says that nothing was read, written or run, and names the
  remedy. With the quick sandbox on, the shipped default, a turn is
  unchanged. Five contracts.
- A plugin whose subprocess fails is no longer run inside the server. The
  loader's default mode tried the plugin's own subprocess and, on any
  failure there, the plugin failing its own start handshake included,
  loaded the same code into the server process, where the import rules
  are no boundary against a hostile plugin. A failed start now raises a
  load error that names the cause and leaves the plugin unloaded. The
  subprocess is the default mode, an unknown mode is refused when the
  loader is built instead of falling through to that fallback, and Bulbe
  refuses an explicit in-process loader, which it let through before.
  Three contracts.
- Code execution runs in the sandbox, and only when the user turned it on.
  `POST /api/code/execute` and the automatic check of the code in an answer
  shared a runner of their own: a process on this machine with the
  server's environment, its secrets included, and a memory limit as its
  only bound. It stayed off because a flag nothing set stayed false, while
  the settings screen showed it on and saved a setting nothing read. Each
  run now goes through the sandbox manager, like the agent's tools, in a
  sandbox made for that run and destroyed after it, or the conversation's
  own in persistent mode; without a usable sandbox it is refused and says
  the code never ran, and an image leaves the sandbox only as a regular
  file, never through a link. `code_execution` turns execution on; the
  automatic check has its own setting, `code_auto_verify`, and needs both.
  Both are off by default, on the server and on the screen. With execution
  off, the check used to ask the model to fix the refusal, twice per code
  block; code that never ran is no longer offered for a fix. Eleven
  contracts, and the egress census owes one sink fewer.
- [SECURITY] A plugin's worker runs under bubblewrap whenever the sandbox
  does, and under limits the server sets. It ran as a plain process of
  this user: every file the user can read, the network, and limits taken
  from the plugin's own manifest with no upper bound, each skipped when it
  could not be set. It now gets the sandbox's namespaces and seccomp
  filter, sees the interpreter and its own folder read-only, keeps the
  network only when its manifest declares `network_outbound`, and, with a
  write permission, gets a private data folder, `plugin_data/<name>` under
  the data folder (0700), named to its hooks as `metadata["data_dir"]`.
  CPU time, memory and open files are the lower of the manifest and a
  ceiling in `config/plugins.yaml`; processes and file size are the
  server's alone; all are set before the worker starts, and it refuses to
  serve without them. Host and worker talk over a socket pair the worker
  inherits instead of a socket file. Without bubblewrap, strict mode keeps
  plugins from starting, with the cause and the remedy, and `/api/health`
  reports the plugin isolation. The scratchpad, the task extractor and the
  GitHub connector kept their databases in the shared temporary directory,
  the GitHub token included, since nothing ever gave them their folder:
  they use the data folder now and, without one, keep nothing on disk. The
  files they left there (`opti_scratchpad.db`, `opti_tasks.db`,
  `opti_github_auth.db`) are not migrated. The plugin pages and
  SECURITY.md described a bubblewrap isolation no plugin had and a pipe
  channel of a second launcher; that launcher, imported by nothing, is
  removed, and the pages describe what runs. Twelve contracts; one
  superseded by name.
- [SECURITY] No plugin loads inside the server any more. The loader kept
  an in-process mode, an explicit choice since the fallback to it was
  removed: the plugin's file executed in the server under import, path and
  builtins restrictions that were no boundary against a hostile plugin.
  The mode is gone with its 650 lines, and `inprocess`, like any unknown
  mode, is refused when the loader is built. The security score's seventh
  check credited "plugin import blocking" from that mode's list while
  plugins ran in their own process, where the list applied to nothing; it
  now credits plugin isolation only when no plugin can run outside
  bubblewrap. The plugins configuration loses the import lists only that
  mode read, and its mode comment says what runs. Ten contracts; the boot
  path's six are re-asserted on real workers, three more are superseded by
  name, and the in-process sandbox suite, which imports what is gone, is
  ignored and kept as the record.
- [SECURITY] Bulbe pins the sandbox's strict settings. Every switch that
  lowers the bubblewrap path was configuration in both modes:
  `strict_mode: false` (in sandbox.yaml, or security.yaml over it),
  `isolation_backend: tempdir`, `seccomp_enabled` or `seccomp_required`
  off, `limits_enabled` off, `require_degraded_confirmation` off. Under
  Bulbe each now reads at its strict value: without bubblewrap nothing
  executes and no plugin starts, a tempdir backend gives way to bubblewrap
  where it runs, a seccomp filter that cannot be built refuses the launch,
  the limits are installed, and a degraded sandbox waits for the user's
  confirmation. Daily keeps the configured values. The mode is read at
  each use, so a switch to Bulbe pins them without a restart; a mode that
  cannot be read pins them too. The Bulbe page drops two gaps the entries
  above closed, code execution and plugins outside any confinement, and
  counts the census as it stands. Seven contracts.
- The chat runs a model larger than the card again. Since the governor
  learned the card's capacity from nvidia-smi (2026-09-11), every model
  whose weights and context exceeded the free VRAM was refused, even when
  the GPU and system RAM together held it; before that, an unknown
  capacity let everything through on the VRAM side. Admission now tries the
  GPU alone, now and then after evicting idle models, and otherwise splits
  the model between the VRAM free now and the system RAM above a reserve.
  Ollama places the layers itself: no num_gpu is sent. The order follows
  `offload.prefer` in resource_governor.yaml: `context`, the default, keeps
  the requested context and splits before stepping down the ladder; `speed`
  steps down on the GPU alone first and splits last. `offload.min_gpu_share`
  (0.0) refuses a split that would leave the GPU less than that share of
  the cost, `offload.ram_reserve_gb` (4.0) is the RAM a split leaves to the
  rest of the machine, and `offload.enabled: false` gives back the earlier
  decisions. The four keys are held to their ranges when the file is read,
  and the governor's config routes show and write them. A refusal names
  both shortfalls, the VRAM the GPU alone lacks and the RAM a split lacks;
  RAM that cannot be read means no split. A split is recorded in the
  decisions ring as `partial_offload`, without a new column. llama.cpp in
  process, which puts every layer on the GPU unless `n_gpu_layers` says
  otherwise, refuses a split by name before loading anything instead of
  failing for memory inside the engine; llama-server is unchanged. The KV
  cost of a context now comes from the model's own geometry when Ollama or
  the GGUF header describes it (layers, KV heads, key and value lengths, at
  f16), under any configured override, rather than the flat 0.5 GiB per
  1024 tokens. The loaded view keeps the total size Ollama reports beside
  its VRAM part, the cost the governor learns is that total, and a model
  split or held in RAM counts as loaded. Twenty-four contracts; eight
  earlier ones are superseded by name, each replaced in its own file.
- The governor sees every card the engines use, and what the rest of the
  machine needs. Its capacity was the total of the first card nvidia-smi
  printed, read by a new process at every snapshot rebuild, sometimes on
  the request path; a second card, an AMD card and the memory other
  programs held on a card did not exist for it. A hardware profile
  (`opti_oignon/hardware_profile.py`, `hardware_profile.yaml`) now reads
  every NVIDIA card nvidia-smi lists and every card DRM sysfs describes,
  each with an id, a kind and its memory. With `total_vram_gb` null, the
  capacity is the sum of the cards it selects: `devices: auto` takes the
  discrete cards of the first vendor that has any, NVIDIA then AMD,
  honouring CUDA_VISIBLE_DEVICES in the server's environment (a number
  there counts only under CUDA_DEVICE_ORDER=PCI_BUS_ID or with cards of one
  model, since CUDA otherwise counts the fastest first), and leaves out an
  AMD card whose own memory is under `integrated_below_gb` (1.0); a list
  names the cards instead, by id, UUID or bus id in any written form. The
  safety margin is kept on each selected card, and the memory other
  programs hold on them, the cards' used memory less what the engines
  declare, is not counted as free: not by admission, the dynamic context,
  the eviction it plans or the pressure signal. That deduction is taken
  only from a reading made since the engines last loaded or released a
  model; in between, the last paired figure is carried and the cards are
  read again at once, and a reading older than `vram_used_max_age_s`
  (600 s) is unknown. The cards are read at the first question, and their
  used memory is read again in the background every `vram_used_ttl_s` (5
  s), so no admission waits on nvidia-smi after the first reading. The RAM a
  split leaves to
  the rest of the machine is sized from the machine: the shipped
  `offload.ram_reserve_gb` is null, which keeps 1/16 of the total RAM,
  between 2 and 8 GB (`ram_reserve`), and doubles it while the kernel's
  pressure stall information reports memory pressure (`host_pressure`:
  entered when tasks waited on memory 10 per cent of the last ten seconds,
  left under 5); a number there is still a fixed reserve, and a file that
  names none keeps 4.0. The status route shows the cards, what other
  programs hold, the pressure and the reserve; the config routes write the
  new keys in range and refuse a write that crosses the floor and the
  ceiling or the two pressure marks, read from the file being written.
  smart_router and the live metrics read the RAM through the profile, the
  governor keeps its own reader so it still loads alone, held to the same
  answers, and no module imports psutil any more: no manifest declared it.
  A host without /proc/meminfo now reads its RAM as unknown, so no split is
  priced there. Speculative decoding sizes its draft budget from the
  detected cards, and from its configured 24 GB only when none is
  detected. Thirty-six contracts; go17, which pinned the shipped 4.0, is
  superseded by name by go25 in its own file.
- The governor asks the engine that will serve a call, charges a model
  already loaded only what the call adds, and plans an eviction at the
  price it admitted. Admission asks the backend that will serve the model
  first for its geometry and size, and the decision names it: one the
  caller names, else the registry's last resolution for the model, read
  from its cache (`BackendRegistry.cached_backend`) so admission calls no
  engine for it; a name no backend carries serves nothing. An engine may
  declare what one request costs
  (`InferenceBackend.cost_model`): a model with no KV cache is charged none
  at any context and is never stepped down for memory, a declared
  per-request state is charged once, and declared weights replace the
  estimate while an operator override still replaces both. No engine
  declares anything yet, so every model still prices as a token generator,
  and a declaration that does not hold together is ignored. A resident
  model asked at or below the context it holds is admitted at that context
  and charged nothing; its KV used to be charged again on top of the memory
  it held, so a full card split it with nothing on the GPU; a draft that
  loads beside it is still charged. Asked more, it is priced as a reload:
  its weights are what it holds less the KV of its loaded context, its VRAM
  and RAM are credited, the context ladder stops at the context it holds,
  which is the last step where the caller's floor allows it, and the
  dynamic context counts what the reload frees. With its loaded context
  unknown, it is priced as before. A model is never its own eviction
  candidate. The eviction a conditional grant plans uses the grant's own
  price, credit included only while the model is still loaded; it used to
  price the load without the operator's overrides or the model's KV
  coefficient, and could evict nothing for a load the admission had found
  too large. A grant the admission did not price is priced the admission's
  way. Twenty-two contracts.
- The governor places a split model layer by layer, as the model's own
  file weighs it, and tells the engine how many layers go to the GPU. It
  reads the tensor table of the file the serving engine loads -- the GGUF
  file llama.cpp names, or the blob Ollama's modelfile names, a vision
  projector set aside -- once per file identity and only when a split is
  priced (`model_manager.read_gguf_tensors`: versions 2 and 3, the 34
  tensor types ggml defines with their exact block sizes, metadata stepped
  over and never kept, every bound held against a damaged or hostile file,
  and each refusal named from a closed set). The last layers that fit the
  VRAM free now go to the GPU, each with its share of the KV cache, as
  llama.cpp and Ollama place them; what the tensors and the KV do not
  explain stays on the GPU, a model priced under its own tensors is charged
  them, and a draft loading beside it is charged on top. The decision
  carries the count (`num_gpu`, and `gpu_layers`): Ollama is sent it with
  the context it was priced for, unless the caller names its own -- a call
  that tells another context, or none, is placed by Ollama itself -- and a
  resident model's calls at the context its split load used keep sending
  it; a load, an eviction or the model leaving the loaded view ends that.
  The split prices the KV of one sequence, and Ollama keeps a cache for
  `num_parallel` of them at once: it is told the count only when
  `ollama_limits.num_parallel` is 1; unnamed, as shipped, or more, it places
  the layers itself. llama.cpp in process loads at the admitted
  context and layer count, an explicit `n_gpu_layers` being a ceiling the
  count can only lower; it loads a model it holds again only for a longer
  context on the GPU alone, closing the old copy first and never while a
  call runs on it; it refuses a split only when no count could be told; and
  its loaded view carries the context each model is held at. A new
  `split_speed` block, null as shipped, takes the GPU and RAM bandwidths
  and a `max_slowdown`: the decision reports how many times slower than on
  the GPU alone the split should run, a slower split does not hold and the
  context ladder goes on, and a speed that cannot be told never refuses. A
  refusal reached after a planned split is figured on the plan's total and
  names `no_layer_fits` or `split_too_slow` when they apply. There is no
  plan, and the split is the even one given before, when the file cannot
  be read, when the call names no context, or when the operator or the
  engine names the model's weights. Ollama's streaming head now refuses
  malformed options before admission, as generation does, so a refused
  stream leaves no load accounted. Forty-one contracts.
- The governor knows who asks. Every caller belongs to one of three
  classes, named in `resource_governor.yaml` (`classes.callers`):
  interactive (chat, pipeline: a person is waiting on the answer), user
  (benchmark, agent_eval, the direct backstop, and any caller the file does
  not name) and background (warm-ups, indexing, tuning, consolidation);
  every decision carries its class. The background never evicts: it counts
  no eviction credit, so it is never granted on condition of an eviction;
  it never reloads a resident for more context, and is served by the
  resident at the context it holds when its own floor allows; and it splits
  a model between VRAM and RAM only when `classes.background.allow_split`
  says so (shipped false). Where the free memory cannot show a fit, a user
  is admitted fail-open, since the engine's own LRU would then evict for
  it, while the background is refused at once, without waiting: a card
  whose free memory cannot be read, or a load whose cost cannot be told. A
  machine whose PCI bus lists no display controller but integrated Intel
  ones is checked against its RAM, the reserve kept; a card the DRM tree
  does not list still counts, and a bus that cannot be read proves nothing.
  A background load that names no context is priced and loaded at the one
  the governor names: the context last admitted to an interactive call on
  that model (read back from the decision ring, so it survives a restart),
  else the model's `max_output`, else the smallest step of the context
  ladder; with none of them it is refused. The background also leaves free
  the memory of every load admitted, in any class, that the engine does not
  show yet: it joins a pending load of the model it asks, at that load's
  context and loading nothing, and is refused until a later try a longer
  context than that load's, or a decision during which another load was
  admitted. A pending load stops counting once the engine shows it, once
  its call has given its ticket back and a later view still does not show
  it, or after `background_gate.pending_load_max_s` (600 s). A call on a
  resident at the context it holds still loads nothing and is admitted.
  The background is also evicted first: a resident only the background
  loaded, with no call in flight on it, is an eviction candidate before any
  other, whatever its idle time, and a ticket of a higher class held on it
  makes it that class's. Holding and releasing a ticket now counts the
  calls in flight per class; a ticket held longer than
  `background_gate.in_flight_max_s` (900 s; 0 or less is refused) is
  counted as a leak and no longer held. A background gate holds every
  background admission while an interactive call is in flight, waiting, or
  admitted and not yet held by any thread (for at most
  `background_gate.admitted_grace_s`, 10 s); while a user caller waits in
  the queue; and while the CPU pressure other programs suffer is at or
  above 10 (some avg10, percent) until it falls below 5: the highest among
  the user's other leaf cgroups under
  `user@UID.service`, the process's own cgroup and everything under it left
  out, or the system-wide reading where they cannot be told apart
  (`hardware_profile.read_cgroup_cpu_pressure`); a reading nobody can take
  holds nothing, and only the background pays for the reading. A held
  admission is recorded with its reason, and no background decision enters
  the refusal-rate window that drives backpressure. The queue
  (`admit_or_wait`) is now a priority queue: class first, then arrival; no
  caller passes a waiter of a higher class; within a class a waiter is
  passed by later callers that fit at most `queue.max_bypass` times (2); a
  caller that may not try waits without trying; every wake honours the
  emergency stop first, whether the waiter may try or not; and a waiter's
  retries are written neither to the decision ring nor to the refusal
  window, only its entry and its outcome. Each class has its own depth and
  wait (`classes.<class>.depth` and `wait_s`, else `queue.depth` and
  `queue.wait_s`); the background waits by default, eight deep, two
  minutes, and a caller may shorten its own wait. The warm-up is the first
  background caller: it asks as `warmup`, waits at most its `timeout`,
  loads under its own ticket and sends Ollama the context it was admitted
  at; its keepalive ping sends the context the resident holds, never
  waits, and is skipped while held; when the admission itself raises, both
  send nothing and say why. Resuming after an emergency stop answers at
  once, the warm-up waiting its turn on a thread of its own. `/status`
  gains a `scheduling` section (calls in flight and waiting by class, the
  gate's state, reason and reading, and the loads admitted and not yet
  seen); `queue.max_bypass` and the gate's scalars are writable through the
  config route, in range and with the CPU marks kept in order; the class
  tables stay read-only. Owed to the machine: what the gate spares a
  desktop under load, the context Ollama loads at when a call sends none,
  and the PCI reading with a card present. Sixty-eight contracts.
- A configuration write no longer changes the rules under a caller already
  waiting, nor forgets the pressure the governor has seen. A caller still
  holding the governor the write replaced is answered by the new one; a
  waiter's turn, the background gate it waits on and its refusal at the end
  of its wait follow the file just written (its deadline does not move). The
  refusal-rate window, the side each pressure hysteresis is on (memory, and
  the CPU pressure other programs suffer), the sustained-pressure timer and
  the warm-up keep_alive a sustained pressure shortened are shared with the
  rebuilt governor, under the one lock both hold: a write under sustained
  pressure used to forget the keep_alive to restore, which then stayed short
  until a restart. The readings themselves are taken again, and the new
  file's marks judge them. Two loads of one model not yet seen now count
  once against the background, at the larger of the two. Nine contracts.
- The hardware profile reads the CPUs as the kernel describes them. The
  cores the server may use are the CPUs online and in its affinity, each set
  of SMT siblings folded into one physical core; the profile also names the
  L3 domains, the NUMA nodes and the tightest `cpu.max` quota from the
  server's cgroup up to the root. The cores are ranked by the first kernel
  source that parts them (CPPC highest performance, AMD's preferred-core
  ranking, readable with preferred cores off, the scheduler's capacity, the
  highest frequency), and a new performance class starts where a rank falls
  more than `cpu_class_gap` (0.15) below the one above it; a flat or
  incomplete source is passed over, and with none the cores form one class,
  still ordered for the reserve. `cpu_classes` names the classes outright,
  and a reading is kept `topology_ttl_s` (60 s), so an affinity or a quota
  changed at run time is seen. A second view reads the machine itself: every
  online CPU, whatever the server's affinity, and no quota, the CPUs an
  engine in a process of its own may run on. An AMD display controller
  counts as integrated when its DRM card at the same PCI address does: a
  machine with an APU alone is judged on its RAM, like a machine with no
  card. Fourteen contracts.
- The governor plans the CPU threads an engine computes with, when it
  computes on the CPU: a model split between the GPU and system RAM, or any
  model on a machine with no card. The count is the machine's physical cores
  less a reserve left to the user's programs (`threads.reserve_fraction`,
  0.125 rounded up, between `reserve_floor` 1 and `reserve_ceiling` 4, never
  the last core), never under one, and no more than the fastest class's
  cores with `fast_cores_only` (shipped off until a machine measures it
  faster); `threads.models` names a model's own count. That count is told to
  an engine in a process of its own (Ollama), which neither the server's
  affinity nor its cgroup quota binds. llama.cpp computes in the server's
  own process and loads within the server's own cap: the cores of its
  affinity less the reserve, never past its `cpu.max` quota rounded down
  (one throttled thread stalls the others at the engine's barriers). Every
  decision carries `threads`, `threads_batch` and where they come from: the
  plan, an override, or the count a resident was loaded with. With the plan
  off or the CPUs unreadable no count is told, and neither is a load the GPU
  holds whole. Ollama is told `num_thread` by both generation heads, `embed`
  and `embed_many` (these two send options only when there is a count; the
  warm-up and its ping go through a generation head), unless the call names
  its own; llama.cpp gets `n_threads` and `n_threads_batch`, unless
  `backends.yaml` names its own (`n_threads_batch: null` follows
  `n_threads`, as llama.cpp does). The count is pinned with the resident,
  like its layers: a resident served as it is keeps the count its load was
  told, so no call reloads a model for a thread count; a pending load keeps
  its count for the call that joins it. Known limits: an engine under CPU
  limits of its own (a container's cpuset or quota) is told the machine's
  count, which `threads.models` can lower per model; another client of the
  same Ollama that does not repeat `num_thread` reloads the model; a restart
  of the server forgets the pins, so the first call to a resident loaded
  with a count reloads it once; the status shows a llama.cpp resident at the
  count admitted, before the server's cap. Twenty-two contracts.
- Background work runs in worker processes that leave the machine to its
  user. `background_pool.py` starts them with `spawn` (no Unix socket, a
  persistent pool); before any task, each puts every one of its threads in
  SCHED_IDLE, enters the idle I/O class (`ioprio_set`, with the syscall
  numbers of x86-64 and of the generic table arm64 and riscv64 share, for a
  64-bit interpreter only; a 32-bit interpreter on a 64-bit kernel, whose
  numbers differ, is said unsupported) and takes the CPUs of the cores
  outside the reserve, the reserve being the highest-ranked cores (fastest
  class, highest rank, lowest CPU). A kernel refusal leaves the worker at
  normal priority and is named by its errno, the other steps done all the
  same. The server's own threads are never lowered, and the worker setup
  refuses to run in the server's process. There is one worker per core
  outside the reserve, at most `threads.background.max_workers` (4), never
  more than the quota less the reserve, never under one;
  `in_flight_per_worker` (2) tasks are queued per worker, and the workers
  exit after `idle_shutdown_s` (120 s) without a task, to start again with
  the next one. Stopping the server ends the workers at once instead of
  running the tasks still queued, those of executors retired without waiting
  too, and closes the server's end of their result pipes, so a result cut
  halfway holds nothing. With the plan missing or off, or processes that
  cannot start (said, and remembered), the work runs on the thread that asks
  for it. Indexing is the first user: the chunking of each file runs in the
  pool, and a worker holds a whole document as it parses it, so a file is
  sent only while the estimated parses of the files in flight, of every
  indexing job and its own included, fit the room the governor gives the
  background (the RAM available less the reserve a split leaves the machine,
  none under memory pressure); the estimate is the file's size times
  `threads.background.parse_expansion` for its kind (4 by default, 10 for a
  PDF, 30 for a Word document, 50 for a spreadsheet). A job with nothing in
  flight waits for room, and is served before a job with files in flight
  sends more; a file larger than the room goes once nothing is in flight; a
  parse that runs on after its job is cancelled keeps its room until it
  ends. The job stores the chunks in order, each file under a governor
  ticket for the embedding model as the background caller `index`; a refusal
  a wait can lift is asked again after `held_retry_s` (30 s), a final
  refusal fails the file with its reason. The pool is shared by every job: a
  task that breaks retires only the workers it ran on, and each file that
  may have killed them is chunked again alone, in a worker no other task
  shares, so only a file whose own worker dies fails, by name; a file whose
  task an executor retired under it is sent again; a worker the pool's own
  shutdown ends blames no file. A cancel is seen within half a second while
  the job waits for a chunking or for its admission (the governor's queue
  takes the job's cancel): the files in flight go back to the queue, nothing
  chunked after the cancel is stored, and an admission granted as the cancel
  lands is handed back. Whatever stops a job, every file it holds goes back
  to the queue. `ingest_file` now creates the collection after the chunking.
  Known limits: on a machine whose GPU memory cannot be read, indexing fails
  every file unless the embedding model is already loaded (the background is
  refused a load it cannot price); if the kernel refuses SCHED_IDLE, the
  pool keeps its workers at normal priority, said; results come back from
  the workers by pickle, so the pool is no security boundary, as the
  server's own thread was not; an `index` caller the configuration would
  move out of the background class fails the job with the pool's reason;
  under a quota an idle worker draws from the server's own quota, hence the
  bound of the quota less the reserve; each worker imports the server's main
  module again (under `oo` the entry script imports only the command line;
  not proven when the server is launched by path); the parse factors are
  estimates, not measurements. Forty-four contracts.
- The auto-tuner measures the thread count, and the governor keeps what it
  confirms. `parameter_space.threads: auto`, now the default, sweeps the
  plan's count, each of `threads_fractions` (0.5, 0.75) of it rounded up,
  and the fastest class's core count, never past the plan; a list is swept
  as written, and an unreadable value falls back to auto, named in the log.
  The baseline runs at the plan's count. Each trial takes a governor ticket
  as the background caller `tuner`, naming its engine, holds it through the
  call and sends the context it was admitted at: a sweep now waits for the
  machine and no longer evicts. A held trial is an error named as such; a
  final refusal ends the sweep, and so does a baseline that could not be
  measured. Each result carries its engine, its placement (`cpu`,
  `split:<GPU layers>`, or none when the card holds the model whole or the
  split's layers are not counted) and the count applied. The best thread
  trial (the smaller count on a tie) is confirmed and kept only when the
  confirmation has no error, every thread trial was measured, the engine
  applies a count per call (Ollama does; llama.cpp fixes it at load), one
  engine and one placement ran every trial, the placement is known, the
  count is within the plan, and the confirmed generation rate is no lower
  than the baseline's; otherwise a last trial runs at the plan's count. When
  the last trial to reach the engine ran at another count (the run
  cancelled, refused or failed, or its settling trial held by the governor),
  the governor pins what a fresh load would get, the plan or a count kept
  for that model, engine and placement, so the next call reloads the model
  once at it; a run that changed no pin, or whose trials reached no engine,
  changes none, and a run reads and restores pins only in a running
  governor, starting none. The fastest class's candidate counts the
  machine's cores, as the plan does. A kept count is stored per model,
  engine and placement with a fingerprint of the machine's cores, and is
  planned from then on when all three match and the fingerprint holds,
  within the current plan; a model's own count still wins. A call that sends
  a resident its own count re-pins it, since Ollama reloads for any other.
  The tuner's status route no longer fails on `auto` (the schema takes a
  list or the word, with its fractions), and a tuner profile carries the
  count it kept, or why it kept none. Known limits: a model that must be
  split is measured only when already loaded (the background does not
  split); the sweep measures at the background's context (the model's last
  interactive context when there is one); the first load after a start does
  not know its engine yet, so a kept count applies from the next load;
  threads are measured at the tuner's other defaults (batch 2048, flash
  attention); a split whose layers are not counted, and llama.cpp, keep
  nothing; the fingerprint names neither the RAM nor the card. Eighteen
  contracts.
- The governor's `/status` shows the cores and the background. `threads`
  gives the plan, the machine's physical cores, the reserve, the server's
  quota and its own cap, the background's budget, the pins, and the counts
  the tuner kept with whether each holds on this machine (at most
  `threads.status_limit`, 50, newest first); `background` gives the pool's
  state (reading it creates no pool), the I/O class policy of the nearest
  cgroup that names one, and what the idle I/O class does on each disk the
  indexing reads: it takes effect under bfq, is deferred under mq-deadline
  (whose aging is given), and does nothing under kyber or none; a policy
  that promotes it takes effect under bfq and mq-deadline only. oo never
  changes a disk's scheduler. A section that cannot be read says it is
  unavailable while the rest of the status stands. The hardware profile's
  view carries the CPUs as the topology reads them. An indexing job notes
  the device of each file it sends the pool, and its route names the disks
  behind each device once (a partition's disk, the disks under device-mapper
  and md, a mount's device, found by the file's path where its device number
  shows on no mount, as on a btrfs subvolume), in device order. Known
  limits: a btrfs over several disks names only the device its mount gives;
  overlayfs, ZFS and network filesystems are unknown; the disks are those of
  the files sent since the server started. Owed to the machine: what the
  idle CPU and I/O classes spare a loaded desktop, the thread count each
  model runs best at, and whether the fast cores alone run faster. Eleven
  contracts.

## 2.2.0 -- 2026-07-28

The semantic cache's published surface loses its legacy naming, which renames
five HTTP paths and four schemas. That breaks any client that spoke the old
prefix; the bundled frontend ships updated in the same release, which is why
it lands as a minor rather than a major. The version register becomes the
single declarative source, and release verification learns to demand the
project's key rather than any key.

### Changed

- **Breaking.** The semantic cache endpoints move under
  `/api/cache/semcache/*`, and the four cache schemas follow
  (`SemCacheStatusResponse`, `SemCacheStatsSchema`, `SemCacheConfigUpdate`,
  `SemCacheClearRequest`). The retired prefix carried an internal iteration
  code, which is exactly why it goes. The bundled frontend is updated in
  the same release; external clients must adopt the new prefix.
- The version register (`opti_oignon/__version__.py`) is the only place a
  version is declared. The packaging manifest, the frontend package and the
  newest changelog heading are contract-pinned equal to it; the health
  dashboard default derives from it instead of restating it; code banners
  no longer carry a version at all. Each retired site had drifted to a
  different stale value, which is what this policy ends.
- The merge guard that rejects internal nomenclature now reads a session
  code in either case and through a camel-case continuation, while never
  charging platform names whose digits run into a lowercase letter.
- [SECURITY] **Breaking in Bulbe.** Bulbe now REFUSES to load a GGUF whose
  provenance does not verify -- including one that is simply not enrolled yet.
  Enrol existing models before switching to Bulbe. Configuration cannot weaken
  this; a security mode that cannot be resolved is treated as Bulbe. Daily is
  unchanged by default: it observes and logs without blocking. Models served
  through Ollama are not affected, as the gate sits on the in-process load seam.

### Fixed

- [SECURITY] `verify_release.sh` exit codes match their documented map: a
  checksum file that is absent in strict mode exits 3 (missing file), not
  2 (mismatch). Failure diagnostics no longer leak the exit code into the
  printed message.

### Added

- [SECURITY] `verify_release.sh` honours a pinned project fingerprint
  recorded in `scripts/release_key.fpr`: when present and no `--key` is
  given, a genuine signature from any other key is refused. Without a pin
  it now says out loud that a valid signature proves integrity, not
  identity.
- [SECURITY] Model weight provenance. GGUF files are now pinned to the sha256 of
  their bytes in a manifest sealed with ML-DSA-65 (or HMAC-SHA512 where liboqs is
  absent), and the llama.cpp in-process load seam verifies that pin before the
  bytes reach the native parser. The path guard already proved WHERE a model file
  sits and the SSRF guard proved WHERE it was fetched from; nothing proved WHAT it
  contained, and a trojaned or corrupted model was parsed by native code
  regardless.
- [SECURITY] `POST /api/backends/gguf/download` accepts an optional
  `expected_sha256`. It is verified against the partial file BEFORE the download is
  promoted to a loadable `.gguf`, so a mismatch never materialises a model. Taken
  from a model card rather than from the serving host, it is the only check on that
  path that is not trust-on-first-use. Successful downloads are enrolled in the
  manifest automatically.

- Merge guards under `.github/scripts/`, all wired into CI. `public_clean_guard`
  and `public_language_guard` hold the public surface to English prose free of
  internal working nomenclature; `comment_only_guard` catches files that shed
  that nomenclature without changing behaviour; `isolation_seal_guard` keeps the
  test-isolation ledger shrinking and never growing; `published_prose_guard`
  pins every published schema description to a recorded digest, so the API
  surface cannot drift silently; `summary_fidelity_guard` and `red_team_guard`
  hold measured floors for summary fidelity and for the defense layers, failing
  the build when a measurement falls below the written threshold.
- Red team engine under `opti_oignon/redteam/`: attack generation, strategies,
  scoring, and reports against named defense targets, with a local probe driver
  in `scripts/redteam_llm_probe.py`. Documented in `docs/redteam/`.
- A shared isolation window for contract suites, `tests/_isolation.py`. Suites
  that load a single module from file no longer hand-roll their own package
  window, which is what let a dead signature primitive stay invisible.
- A browser end-to-end harness: Playwright specs under `frontend/tests/e2e/`
  driven by `scripts/run_e2e.sh`, covering the health surface, the reported
  security mode, and the sign-in refusal path.
- `constraints.txt`, the pinned environment under which every guard that reads
  the published surface runs, and under which its digest is regenerated. A
  floating resolver could otherwise move the schema without a line of this
  repository changing.
- Release signing: `scripts/sign_release.sh` and `scripts/verify_release.sh`
  produce and check a detached GPG signature plus a sha256 over the archive.
- `capability_manifest.py`, per-request introspection of what a target model can
  actually call, and `context_ledger.py`, per-request context measurements that
  record numbers about a turn and never its words.
- An Android client skeleton under `android/`. It does not yet talk to a
  backend; device-to-device sync remains unwired.

## 2.1.0 -- 2026-06-27

A capability release on two fronts: an agentic robustness cycle that makes local
tool use far more reliable, and a memory-system overhaul that closes the
capture -> store -> injection loop on a single source of truth.

### Added

- Native model function-calling for agentic tool use: when a model advertises the
  capability, tool calls go through its native function-calling interface, with a
  JSON-schema-constrained path as the unconditional fallback otherwise.
- Automatic memory capture: after a turn is saved, facts are extracted and stored
  in the background every few messages, so memory accumulates without a manual
  `/extract`. Gated and throttled, fire-and-forget.
- Memory health endpoint: `GET /api/memory/health` reports the canonical, archive
  (semantic) and embedder tiers, so a degraded recall path is visible instead of
  silent.

### Changed

- Agentic tool loop hardened (the robustness cycle): enum-forcing for constrained
  arguments, intent-transpiler salvage and argument auto-repair for malformed tool
  calls, an error-feedback retry so a failed call self-heals, an anti-spin guard
  plus a verification pass to stop the agent looping, and capability-aware
  reasoning handling that avoids the think=True / HTTP 400 case on models that do
  not support it, with an explicit optimize toggle.
- Memory unified on one source of truth (the coordinated MemoryStore): the
  `/api/memory` surface (list/add/delete/clear/extract) is re-backed by the new
  store and mapped onto the existing schema, so the frontend is unchanged. The
  working block now keeps a salience floor -- durable facts are always injected,
  not dropped on an unrelated turn -- and marks injected facts as used.
- The memory vector (semantic) layer degrades gracefully: when chromadb is not
  installed it falls back to canonical keyword/recency recall instead of raising,
  so the memory tab, list and migration keep working without it; only similarity
  search is disabled, and health reports the archive tier as unavailable.

### Fixed

- The memory tab and the injector no longer read different stores: facts entered
  in the tab now surface in recall. Previously the tab wrote the legacy store
  while the injector read the new one, so tab-entered facts never appeared.
- An unrelated query no longer drops durable memories from the working block (the
  old retrieval path discarded every fact scoring zero).

### Internal

- One-shot legacy `memories.db` -> MemoryStore migration runs once at application
  boot: idempotent (the store's dedup merges a re-run), marker-guarded, and
  fail-safe -- a migration problem is logged and swallowed, never breaking
  startup.
- The silent no-embedder path now logs once and is surfaced by the health probe
  rather than degrading recall invisibly.

## 2.0.2 -- 2026-06-25

Data-integrity release: fixes a bug that caused agentic conversations to be
lost, plus related persistence hardening.

### Fixed

- Agentic conversations (those using the in-session sandbox and tool calls) were
  not saved: the history was empty after a page reload and the context token
  counter showed 0. The persistence call passed an unexpected keyword argument,
  raising an error that was silently swallowed, so every agentic turn was
  dropped. This affected anyone running 2.0.1.
- Turns that combined a reasoning pass with tool use persisted only the
  reasoning; the tool output was dropped on reload. The complete turn is now
  saved.

### Changed

- The streaming idle-disconnect timeout is now configurable through the
  `OPTI_IDLE_TIMEOUT_S` environment variable, and its default was raised from
  60 to 600 seconds so slower local models that stream in bursts are not cut off
  mid-response.

### Internal

- Conversation persistence now records the generating model on assistant
  messages and fails loudly (a logged warning with traceback) instead of
  silently, so a future persistence regression is visible.
- Added defensive persistence to the cascading and speculative generation
  pipelines so they cannot drop a turn if they are ever wired into a saved
  conversation.

## 2.0.1 -- 2026-06-23

Maintenance release: a version-reporting fix, a small frontend security
hardening, and repository cleanup. No functional changes to the application.

### Fixed

- The command line and the package metadata now both report 2.0.1. The version
  module had carried a stale internal version string over from pre-release
  development, so the 2.0.0 build reported the wrong number from `oo --version`.

### Security

- Removed unnecessary `{@html}` rendering in the benchmark panels, eliminating
  an unused HTML-injection surface in the frontend. [SECURITY]

### Internal

- The public continuous-integration pipeline (Python lint, frontend type-check
  and lint, install smoke test, security scan) now passes.
- Removed a dead pytest configuration block from `pyproject.toml` that referenced
  a test suite not shipped in the public distribution.

## 2.0.0 -- 2026-06-20

A complete rewrite and public re-release. Opti-Oignon began as a Gradio-based
local-LLM optimization framework (the 1.x line); 2.0.0 replaces that entirely
with a new local-first AI inference platform built on SvelteKit and FastAPI,
running against Ollama on your own hardware.

### Working in this release

- Private, streamed chat from local Ollama models over WebSocket.
- Accounts with registration, login, and optional 2FA (TOTP and WebAuthn). [SECURITY]
- Two security modes. Daily is the normal mode; Bulbe binds the backend to
  `127.0.0.1` at the socket layer and accepts cookie-only authentication, with a
  guarded, human-confirmed downgrade ceremony and fail-secure behavior when the
  mode cannot be determined. [SECURITY]
- Encryption at rest via SQLCipher. [SECURITY]
- Projects with RAG context backed by ChromaDB.

### Also included, still maturing

A broad backend surface is implemented and covered by the test suite but not yet
verified end to end on a fresh install: smart model routing, multi-model
consensus and cascading inference, a semantic cache, a sandboxed agent loop,
benchmark and performance dashboards, a resource governor, an LLM-powered red
team engine, RBAC and multi-user isolation, and an encrypted Notes tab. See the
Status section of the README for details.

### Not yet wired end to end

Veilid device-to-device sync is incomplete on the producer side, so nothing
moves between paired devices yet. Everything that depends on it -- remote
inference, collaborative Notes sync, and the mobile client -- is experimental.

### Security posture

Deny-by-default authentication, per-user data isolation, Argon2/bcrypt password
hashing, a disposable bubblewrap sandbox for any LLM-driven filesystem, shell,
or code tool, ML-DSA-65 post-quantum signatures on records intended for sync,
and a hash-chained audit log. Security follows Kerckhoffs's principle: it rests
on keys and correct implementation, not on secrecy of the code. [SECURITY]

---

Earlier history (the 1.x Gradio line) remains available in the git tags.
