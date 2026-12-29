//! One session: its workspace on the server, its runs, and the way back to the folder.
//!
//! Nothing reaches the folder without a yes to the very diff that was shown: the server refuses to write one that
//! moved since. Deletions are asked for apart.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::api::{in_path, Api};
use crate::{contract, folder, live, show};

pub const HELP: &str = "\
/diff      show what changed since the folder was copied, or last written
/apply     show it, then write it to your folder if you say yes
/open      see the copy in your file explorer, to take from it what you want
/plan TASK reads and proposes how to do it; nothing can be written or run
/go        do the last plan
/status    how this session is set
/tools     what the agent can use here, and what each does
/continue  go on from where the last task stopped, in a new conversation, with the same copy;
           what follows it is added to the task
/notes     what it noted here; /notes drop N takes line N back
/index     let it search the whole folder by its Mycelium, kept up to date; /index forget removes it
/write     a long document from a project's files, each sentence checked against its source
/undo      put the copy back as it was before the last task
/check CMD the command that must pass after each task (/check off to stop)
/keep PATH a file or folder that must stay as it is (/keep off to stop)
/contract  turn on or off the look at what the check saw of each task
/skill NAME TASK gives a task with a skill to follow; /skill lists them
/think LEVEL how long the model may think before each reply: off, low, medium, high
/ask       ask again for each call, once all were allowed
/verify    turn the second pass that checks each result on or off
/new       forget the earlier tasks of this session; the copy stays
/help      list the commands
/quit      end the session; changes not written are asked about
Anything else is a task. Ctrl+C stops the run, not the session.";

const REMEMBERED: usize = 6;
const KEPT: usize = 4000;
/// How long a model may think before each reply: the server's own levels.
pub const THINKING: [&str; 4] = ["off", "low", "medium", "high"];
/// How many times a task is given again when its check fails.
pub const REPAIRS: usize = 3;
const CHECK_END: &str = "oo-check-ended:";
const PATCH: &str = ".agent/undo";
// What a task noted goes with what it did: put aside with the copy, and put back with it.
const NOTES: &str = ".agent/notebook.md";

/// What a person answers to a call that is held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Allowed {
    No,
    Once,
    /// This one, and every call of the session after it.
    All,
}

impl Allowed {
    /// As it was typed: nothing but these words is a yes.
    pub fn read(typed: &str) -> Allowed {
        match typed.trim().to_lowercase().as_str() {
            "y" | "yes" => Allowed::Once,
            "a" | "all" => Allowed::All,
            _ => Allowed::No,
        }
    }
}

/// Where a session speaks and asks.
pub trait Screen {
    fn say(&mut self, text: &str);
    fn wrong(&mut self, text: &str);
    fn confirm(&mut self, question: &str) -> bool;
    /// The same of a call the agent would make, which can be answered for the whole session.
    fn allow(&mut self, question: &str) -> Allowed {
        if self.confirm(question) { Allowed::Once } else { Allowed::No }
    }
    /// A run begins.
    fn begins(&mut self) {}
    /// A run goes on: what the server says it is doing now.
    fn waits(&mut self, _status: &Value) {}
    /// A tool begins, on what it works on.
    fn calls(&mut self, tool: &str, on: &str) {
        self.say(&format!("  {} {}", show::line(live::doing(tool)), show::line(on)));
    }
    /// One line of a list: a name, and what is said of it.
    fn names(&mut self, name: &str, said: &str) {
        self.say(&format!("  {name:<18} {said}"));
    }
    /// A file was changed: its rows are those of `show::edit`.
    fn edited(&mut self, path: &str, whole: bool, (more, less, rows): (usize, usize, Vec<String>)) {
        self.say(&format!("  {} {}  +{more} -{less}", if whole { "wrote" } else { "edited" }, show::line(path)));
        rows.iter().for_each(|row| self.say(row));
    }
}

pub(crate) type Done<T> = Result<T, String>;

pub struct Session<A: Api, S: Screen> {
    pub api: A,
    pub screen: S,
    pub(crate) folder: PathBuf,
    name: String,
    pub(crate) model: String,
    pub verify: bool,
    /// How long the model may think before each reply; the server's own choice when empty.
    pub think: String,
    /// What the task under way was given to follow.
    skill: String,
    pub check: String,
    pub tries: usize,
    /// What must stay as it is, each with the digest of what it was, None until it is read; then whether the check
    /// is tried without the change.
    pub kept: Vec<(String, Option<String>)>,
    pub contract: bool,
    /// The digest of the copy kept before the task, and what the last attempt failed.
    seal: String,
    failed: String,
    /// Whether the last run gave an answer, the last one told.
    answered: bool,
    id: String,
    /// Whether the copy outlives the server.
    lasts: bool,
    conversation: String,
    told: Vec<(String, String)>,
    /// The next run goes on from the last one's, and what the check said before it.
    resumes: bool,
    before: String,
    /// The model's last words, as they came.
    spoken: String,
    /// The calls that began and whose end is not told yet: each tool, and the change it asks for. Then whether more
    /// than one waits, which makes each end say whose it is.
    begun: Vec<(String, Value)>,
    several: bool,
    /// The machine's mode, as the server said it; empty when it did not.
    pub mode: String,
    planned: Option<String>,
    saved: bool,
    /// Whether every call of the agent runs without being asked about: the person's "a", until /ask or the end.
    all: bool,
    pub(crate) stop: Arc<AtomicBool>,
    pub pause: Duration,
}

pub(crate) fn text(value: &Value, key: &str) -> String {
    value.get(key).and_then(Value::as_str).unwrap_or("").to_string()
}

pub(crate) fn rows<'a>(value: &'a Value, key: &str) -> &'a [Value] {
    value.get(key).and_then(Value::as_array).map_or(&[], Vec::as_slice)
}

/// `text` as one word of a shell.
pub(crate) fn quoted(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}

fn last_chars(text: &str, longest: usize) -> String {
    let count = text.chars().count();
    text.chars().skip(count.saturating_sub(longest)).collect()
}

fn ending(name: &str) -> &'static str {
    match name {
        "cancelled" => "stopped",
        "max_rounds" => "stopped at its limit of rounds",
        "doom_loop" => "stopped: it repeated the same call",
        "no_progress" => "stopped: its last rounds brought nothing new",
        "context_full" => "stopped: the thread had no room left",
        "error" => "failed",
        _ => "done",
    }
}

/// What the server says of the folder's index, in one line.
fn indexed(said: &Value) -> String {
    let files = said.get("files").and_then(Value::as_u64).unwrap_or(0);
    let more = show::line(&text(said, "said"));
    let and = if more.is_empty() { more.clone() } else { format!(" ({more})") };
    match text(said, "state").as_str() {
        "working" => format!("Mycelium: indexing this folder{and}."),
        "ready" => format!("Mycelium: {files} files of this folder can be searched{and}."),
        "yours" => format!("Mycelium: {files} files can be searched, in your own corpus {}, which you keep up to date yourself.", show::line(&text(said, "corpus"))),
        "failed" => format!("Mycelium: this folder is not indexed: {more}"),
        _ => "Mycelium: this folder is not indexed.".into(),
    }
}

/// The ends a task can be gone on from.
const GOES_ON: [&str; 5] = ["context_full", "max_rounds", "no_progress", "doom_loop", "cancelled"];

impl<A: Api, S: Screen> Session<A, S> {
    /// Make the workspace, copy the folder there and bind a conversation to it; a failure leaves none behind.
    pub fn open(api: A, screen: S, folder: PathBuf, left_out: &[String], model: String,
                stop: Arc<AtomicBool>) -> Done<(Self, u64)> {
        let name = folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let label: String = format!("oo code: {name}").chars().take(80).collect();
        let made = api.post("/api/sandbox/create", json!({"label": label}))?;
        let mut session = Self {
            api, screen, folder, name, model, verify: false, think: String::new(), skill: String::new(),
            resumes: false, before: String::new(), check: String::new(), tries: 1, kept: Vec::new(),
            contract: true, seal: String::new(), failed: String::new(), answered: false,
            id: text(&made, "session_id"), lasts: made.get("lasts").and_then(Value::as_bool).unwrap_or(false),
            conversation: String::new(), told: Vec::new(), spoken: String::new(), planned: None,
            begun: Vec::new(), several: false, mode: String::new(),
            saved: false, all: false, stop,
            pause: Duration::from_millis(250),
        };
        match session.bind(&label, left_out) {
            Ok(files) => Ok((session, files)),
            Err(why) => {
                session.close();
                Err(why)
            }
        }
    }

    fn bind(&mut self, label: &str, left_out: &[String]) -> Done<u64> {
        if self.id.is_empty() {
            return Err("the server gave no workspace".into());
        }
        let source = self.folder.to_str().ok_or("the folder's path is not text")?;
        let mut asking = json!({"src_path": source});
        if !left_out.is_empty() {
            asking["left_out"] = json!(left_out);
        }
        let copied = self.api.post(&format!("/api/sandbox/{}/clone", self.id), asking)?;
        let talk = self.api.post("/api/conversations", json!({"title": label}))?;
        self.conversation = text(&talk, "id");
        self.api.post("/api/sandbox/bind", json!({"conversation_id": self.conversation, "session_id": self.id}))?;
        Ok(copied.get("copied_files").and_then(Value::as_u64).unwrap_or(0))
    }

    /// What becomes of a copy left with its changes: it is kept, encrypted, or goes with the server.
    pub fn left(&self) -> &'static str {
        if self.lasts {
            "the copy is kept with its changes, among the saved workspaces of the application"
        } else {
            "the copy lasts only as long as the server runs, its changes with it"
        }
    }

    /// Remove the workspace; the conversation, which holds no file, stays with the others.
    pub fn close(&mut self) {
        let id = std::mem::take(&mut self.id);
        if !id.is_empty() {
            if let Err(why) = self.api.delete(&format!("/api/sandbox/{id}")) {
                self.screen.wrong(&format!("the workspace was not removed: {}", show::line(&why)));
            }
        }
    }

    // -- A run ---------------------------------------------------------------------------------------------------

    /// What a task comes with: the project's instructions, the earlier tasks, and the check that failed. The server
    /// hands them to the model as data, apart from the task.
    fn documents(&self, checked: Option<&str>) -> Vec<Value> {
        let mut found = Vec::new();
        if let Some((name, words)) = folder::instructions(&self.folder) {
            found.push(json!({"name": format!("The project's instructions ({name})"), "kind": "file",
                              "content": words}));
        }
        if !self.told.is_empty() {
            let said: Vec<String> =
                self.told.iter().map(|(task, answer)| format!("Task: {task}\nAnswer: {answer}")).collect();
            found.push(json!({"name": "Earlier in this session, oldest first", "kind": "retrieved",
                              "content": last_chars(&said.join("\n\n"), folder::READ)}));
        }
        if !self.kept.is_empty() {
            found.push(json!({"name": "Files and folders that must stay as they are", "kind": "file",
                              "content": self.names("\n", str::to_string).chars().take(folder::READ).collect::<String>()}));
        }
        if let Some(output) = checked {
            let failed = if self.failed.is_empty() { &self.check } else { &self.failed };
            let name: String =
                format!("The check failed after the last attempt: {failed}").chars().take(200).collect();
            found.push(json!({"name": name, "kind": "tool", "content": last_chars(output, folder::READ)}));
        }
        found
    }

    /// One task to its end: a way back kept, then attempts, each from the copy as it was, until one passes the check.
    /// The last one stays when none does. Without a check, or a way back, there is one attempt.
    pub fn work(&mut self, task: &str) -> Done<String> {
        self.stop.store(false, Ordering::SeqCst);
        self.hold()?;
        self.keep()?;
        let told = self.told.clone();
        let mut left = self.tries.max(1) - 1;
        loop {
            let ended = self.attempt(task)?;
            if ended != "check_failed" || left == 0 || !self.saved {
                return Ok(ended);
            }
            if !self.restore()? {
                self.screen.wrong("the copy could not be put back: the last attempt stays");
                return Ok(ended);
            }
            // What a failed attempt said of its work is not true of the copy any more.
            self.told.clone_from(&told);
            self.screen.say(&format!("Starting over from the copy as it was; {left} attempt(s) left."));
            left -= 1;
        }
    }

    /// The run, then the check, and the task again with the check's output while it fails.
    fn attempt(&mut self, task: &str) -> Done<String> {
        let mut ended = self.run(task, false, None)?;
        for attempt in 0..=REPAIRS {
            if ended != "done" || (self.check.is_empty() && self.kept.is_empty()) {
                return Ok(ended);
            }
            let listed = if self.check.is_empty() || !self.contract { None } else { self.look("list", "", "")? };
            self.failed.clone_from(&self.check);
            let (mut passed, mut output) =
                if self.check.is_empty() { (true, String::new()) } else { self.checked()? };
            // After the check, which could move them too.
            let held = if self.kept.is_empty() { None } else { self.look("kept", "", "")? };
            if self.stopped() {
                return Ok("cancelled".into());
            }
            let moved = contract::names(held.as_deref().unwrap_or(&[]), "moved", 20);
            if !moved.is_empty() {
                if passed {
                    self.failed = "files that must stay as they are".into();
                }
                passed = false;
                output.push_str(&format!("\nThese files must stay as they are, and changed: {moved}\n"));
            }
            let check = show::line(&self.failed);
            if passed {
                if !self.check.is_empty() {
                    self.screen.say(&format!("The check passes: {check}"));
                }
                self.observe(listed, held.is_some())?;
                self.stopped();
                return Ok(ended);
            }
            let last = attempt == REPAIRS;
            self.screen.wrong(&format!("The check fails: {check}{}", if last { "" } else { "; trying again" }));
            let shown = show::plain(&output);
            let lines: Vec<&str> = shown.trim().lines().collect();
            for row in &lines[lines.len().saturating_sub(show::OBSERVED)..] {
                self.screen.say(&format!("    | {}", row.chars().take(200).collect::<String>()));
            }
            if !last {
                ended = self.run(task, false, Some(&output))?;
            }
        }
        Ok("check_failed".into())
    }

    /// Whether Ctrl+C came while nothing of the agent's ran: said, and heard once.
    fn stopped(&mut self) -> bool {
        let raised = self.stop.swap(false, Ordering::SeqCst);
        if raised {
            self.screen.say("[stopped]");
        }
        raised
    }

    fn plan(&mut self, task: &str) -> Done<()> {
        self.planned = None;
        self.stop.store(false, Ordering::SeqCst);
        if self.run(task, true, None)? == "done" {
            self.planned = Some(task.to_string());
            self.screen.say("/go does it; or type what to change.");
        }
        Ok(())
    }

    fn bash(&self, command: String) -> Done<String> {
        let done = self.api.post("/api/sandbox/execute", json!({
            "session_id": self.id, "tool_name": "bash", "arguments": {"command": command, "timeout": 120}}))?;
        Ok(text(&done, "result"))
    }

    fn checked(&self) -> Done<(bool, String)> {
        // Its output is kept in a file and its end printed: the sandbox keeps the start of a long one, and would lose
        // the mark that says how the check ended.
        let output = self.bash(format!(
            "mkdir -p {PATCH}; ( cd {} && ( {}\n) ) > {PATCH}/check.txt 2>&1; code=$?; tail -c {} {PATCH}/check.txt; \
             echo; echo {CHECK_END}$code", quoted(&self.name), self.check, folder::READ))?;
        Ok(match output.rsplit_once(CHECK_END) {
            Some((head, code)) => (code.split_whitespace().next() == Some("0"), head.to_string()),
            None => (false, output),
        })
    }

    /// What must stay as it is, by its names.
    fn names(&self, between: &str, shown: fn(&str) -> String) -> String {
        self.kept.iter().map(|(name, _)| shown(name)).collect::<Vec<_>>().join(between)
    }

    /// One look at the workspace, by the mode of the contract's script; None when nothing could be compared.
    fn look(&self, mode: &str, listed: &str, asked: &str) -> Done<Option<contract::Found>> {
        if matches!(mode, "list" | "try") && !self.saved {
            return Ok(None);
        }
        let keep = if asked.is_empty() { self.names("\n", str::to_string) } else { asked.to_string() };
        let marks: Vec<&str> = self.kept.iter().map(|(_, mark)| mark.as_deref().unwrap_or("")).collect();
        let output = self.bash(contract::command(&[
            ("MODE", mode), ("NAME", &self.name), ("CHECK", &self.check), ("KEEP", &keep),
            ("MARKS", &marks.join("\n")), ("SEAL", &self.seal), ("LISTED", listed)]))?;
        Ok(contract::found(&output))
    }

    /// Read what each name to keep holds now, once; a name nothing answers to is said, and not held.
    fn hold(&mut self) -> Done<()> {
        let unread: Vec<String> =
            self.kept.iter().filter(|(_, mark)| mark.is_none()).map(|(name, _)| name.clone()).collect();
        for name in unread {
            let found = self.look("mark", "", &name)?.unwrap_or_default();
            let at = self.kept.iter().position(|(one, _)| *one == name).unwrap_or_default();
            if let Some((_, mark)) = found.iter().find(|(word, _)| word == "marked") {
                self.kept[at].1 = Some(mark.clone());
                continue;
            }
            self.kept.remove(at);
            let why = if found.is_empty() { "the copy could not be read" } else { "nothing in the copy has this name" };
            self.screen.wrong(&format!("Not held: {}: {why}", show::line(&name)));
        }
        Ok(())
    }

    /// Say what held and what nothing observed, once a task passed; the next tasks are told it too.
    fn observe(&mut self, listed: Option<contract::Found>, held: bool) -> Done<()> {
        let mut said = Vec::new();
        if !self.kept.is_empty() {
            let names = self.names(", ", show::line);
            said.push(if held { format!("Held: stayed as it was: {names}") }
                      else { format!("Not observed: whether these stayed as they were: {names}") });
        }
        if !self.check.is_empty() && self.contract {
            let listed = listed.and_then(|found| found.into_iter().find(|(word, _)| word == "listed"));
            said.extend(contract::rows(match listed {
                Some((_, digest)) => self.look("try", &digest, "")?,
                None => None,
            }));
        }
        said.iter().for_each(|row| self.screen.say(row));
        if let Some((_, answer)) = self.told.last_mut().filter(|_| self.answered && !said.is_empty()) {
            answer.push_str(&format!("\n\nLooked at after this answer:\n{}", said.join("\n")));
        }
        Ok(())
    }

    fn keep(&mut self) -> Done<()> {
        let said = self.bash(format!(
            "mkdir -p {PATCH} && {{ [ -f {NOTES} ] && cp {NOTES} {PATCH}/notebook.md || rm -f {PATCH}/notebook.md; }} && \
             tar -cf {PATCH}/before.tar {} && sha256sum < {PATCH}/before.tar && echo kept",
            quoted(&self.name)))?;
        self.saved = said.trim().ends_with("kept");
        self.seal = said.trim().chars().take(64).collect();
        if !self.saved {
            self.screen.say("(no way back could be kept for this task: /undo will not work)");
        }
        Ok(())
    }

    fn restore(&self) -> Done<bool> {
        let name = quoted(&self.name);
        let said = self.bash(format!(
            "tar -tf {PATCH}/before.tar > /dev/null && rm -rf {name} && tar -xpf {PATCH}/before.tar && \
             {{ [ -f {PATCH}/notebook.md ] && cp {PATCH}/notebook.md {NOTES} || rm -f {NOTES}; }} && echo restored"))?;
        Ok(said.trim().ends_with("restored"))
    }

    fn undo(&mut self) -> Done<()> {
        if !self.saved {
            self.screen.say("There is nothing to undo.");
            return Ok(());
        }
        if !self.restore()? {
            return Err("the copy could not be put back".into());
        }
        self.saved = false;
        self.told.pop();
        self.screen.say("The copy is as it was before the last task.");
        Ok(())
    }

    /// Have the folder indexed, say how far that is, or have the index removed ("forget").
    fn index(&mut self, rest: &str) -> Done<()> {
        let place = format!("/api/sandbox/{}/index", self.id);
        match rest {
            "" => {
                let now = self.api.get(&place)?;
                let there = text(&now, "state");
                if there != "none" {
                    self.screen.say(&indexed(&now));
                }
                if !matches!(there.as_str(), "working" | "yours") {
                    let said = self.api.post(&place, json!({}))?;
                    self.screen.say(&if there == "ready" { "It is brought up to date now.".into() } else { indexed(&said) });
                    self.screen.say("It goes on by itself; /index again says where it is.");
                }
            }
            "forget" => {
                let said = self.api.delete(&place)?;
                let gone = said.get("forgotten").and_then(Value::as_bool).unwrap_or(false);
                self.screen.say(if gone { "The index of this folder is removed." } else { "There was no index made here to remove." });
            }
            _ => self.screen.say("/index has this folder indexed; /index forget removes that index."),
        }
        Ok(())
    }

    /// An index there already is follows the folder as it is now; where there is none, how to have one is said.
    pub fn follow(&mut self) {
        let place = format!("/api/sandbox/{}/index", self.id);
        let Ok(said) = self.api.get(&place) else { return };
        match text(&said, "state").as_str() {
            "ready" if self.api.post(&place, json!({})).is_ok() => self.screen.say("Mycelium: the index of this folder is brought up to date."),
            "none" => self.screen.say("Mycelium: this folder is not indexed; /index lets the model search all of it."),
            "yours" | "failed" => self.screen.say(&indexed(&said)),
            _ => {}
        }
    }

    /// Show the notebook of the workspace, or take a line of it back ("drop N").
    fn notes(&mut self, rest: &str) -> Done<()> {
        let place = format!("/api/sandbox/{}/notebook", self.id);
        let words: Vec<&str> = rest.split_whitespace().collect();
        let said = match words.as_slice() {
            [] => self.api.get(&place)?,
            ["drop", number] if number.bytes().all(|one| one.is_ascii_digit()) => {
                self.api.post(&format!("{place}/{number}/take-back"), json!({}))?
            }
            _ => {
                self.screen.say("/notes shows what it noted here; /notes drop N takes line N back.");
                return Ok(());
            }
        };
        let lines = rows(&said, "lines");
        if lines.is_empty() {
            self.screen.say("It has noted nothing here yet.");
        }
        for one in lines.iter().rev() {
            let struck = text(one, "struck");
            let struck = if struck.is_empty() { struck } else { format!(" ({})", show::line(&struck)) };
            let number = one.get("number").and_then(Value::as_u64).unwrap_or(0);
            self.screen.say(&format!("#{number}{struck} {}: {}", show::line(&text(one, "kind")), show::line(&text(one, "text"))));
        }
        Ok(())
    }

    /// Go on with the task that stopped before its end, in a conversation of its own: the workspace goes there with
    /// what the last run left, and the check says first where things stand. Its task, or none when nothing was left.
    fn go_on(&mut self, added: &str) -> Done<Option<String>> {
        let said = self.api.get(&format!("/api/sandbox/handover?conversation_id={}", self.conversation))?;
        let Some(left) = said.get("handover").filter(|left| left.is_object()) else {
            self.screen.say("Nothing was left to go on from: the last task ended, or did nothing.");
            return Ok(None);
        };
        let task = match text(left, "task") {
            task if added.is_empty() => task,
            task => format!("{task}\n\n{added}"),
        };
        let title: String = format!("oo code: {}", self.name).chars().take(80).collect();
        let talk = text(&self.api.post("/api/conversations", json!({"title": title}))?, "id");
        if let Err(failed) = self.api.post("/api/sandbox/handover",
                                           json!({"conversation_id": self.conversation, "to": talk})) {
            // An answer that was lost is no refusal: where the workspace is says which.
            let there = self.api.get(&format!("/api/sandbox/bind/{talk}"))?;
            if text(&there, "session_id").is_empty() {
                let _ = self.api.delete(&format!("/api/conversations/{talk}"));
                return Err(failed);
            }
        }
        self.conversation = talk;
        self.resumes = true;
        if !self.check.is_empty() {
            let (passed, output) = self.checked()?;
            self.failed = self.check.clone();
            self.before = if passed { String::new() } else { output };
            self.screen.say(&format!("The check {} where it stopped: {}",
                                     if passed { "passes" } else { "fails" }, show::line(&self.check)));
        }
        Ok(Some(task).filter(|task| !task.trim().is_empty()))
    }

    /// Give the agent one task and follow it to its end; how it ended, by name. The stop flag stops the run.
    pub fn run(&mut self, task: &str, plan: bool, checked: Option<&str>) -> Done<String> {
        if self.stopped() {
            return Ok("cancelled".into());
        }
        let events = self.api.events();
        let before = std::mem::take(&mut self.before);
        let checked = checked.or(if before.is_empty() { None } else { Some(before.as_str()) });
        let mut asking = json!({"task": task, "model": self.model, "verify": self.verify,
                                "conversation_id": self.conversation, "documents": self.documents(checked)});
        if plan {
            asking["plan"] = json!(true);
        }
        if !self.think.is_empty() {
            asking["think"] = json!(self.think);
        }
        if !self.skill.is_empty() {
            asking["skill"] = json!(self.skill);
        }
        if std::mem::take(&mut self.resumes) {
            asking["resume"] = json!(true);
        }
        self.api.post("/api/agent/run", asking)?;
        self.screen.begins();
        self.begun.clear();
        let (began, mut live) = (Instant::now(), Value::Null);
        let (mut asked, mut answer) = (HashSet::new(), String::new());
        loop {
            if self.stop.swap(false, Ordering::SeqCst) {
                self.screen.say("stopping...");
                self.api.post("/api/agent/cancel", json!({}))?;
            }
            let status = self.api.get("/api/agent/status")?;
            let running = status.get("running").and_then(Value::as_bool).unwrap_or(false);
            // The last answer is counted as the run ends: what it took in all is said then.
            if let Some(now) = status.get("live").or_else(|| status.get("spent")) {
                live.clone_from(now);
            }
            if running {
                self.answer(&mut asked)?;
            } else {
                // The last events travel apart from the state: they are given the time to come.
                std::thread::sleep(self.pause);
            }
            self.print(&events, &mut answer);
            if !running {
                let ended = text(&status, "stop_reason");
                let rounds = status.get("rounds").and_then(Value::as_u64).unwrap_or(0);
                self.screen.say(&format!("[{}, {rounds} rounds]", ending(&ended)));
                if let Some(sum) = live::sum(&live, began.elapsed().as_secs()) {
                    self.screen.say(&sum);
                }
                self.answered = !answer.trim().is_empty();
                if self.answered {
                    self.told.retain(|(earlier, _)| earlier != task);
                    self.told.push((task.to_string(), answer.trim().chars().take(KEPT).collect()));
                    let over = self.told.len().saturating_sub(REMEMBERED);
                    self.told.drain(..over);
                }
                if GOES_ON.contains(&ended.as_str()) {
                    self.screen.say("/continue goes on from there, in a new conversation with the same copy.");
                }
                return Ok(ended);
            }
            self.screen.waits(&status);
            std::thread::sleep(self.pause);
        }
    }

    fn print(&mut self, events: &Receiver<Value>, answer: &mut String) {
        while let Ok(event) = events.try_recv() {
            let data = event.get("data").cloned().unwrap_or(Value::Null);
            let content = show::plain(&text(&data, "content"));
            match event.get("kind").and_then(Value::as_str).unwrap_or("") {
                "model_output" if !content.trim().is_empty() => {
                    self.spoken = text(&data, "content");
                    self.screen.say(content.trim());
                }
                "asked_again" if text(&data, "for") == "answer" => self.screen.say("  asked once more for the answer"),
                "call_unreadable" => self.screen.say("  the model's call could not be read: asked to write it again"),
                "asked_again" => self.screen.say("  citations: asked once more for their sentences"),
                "round_start" if data.get("task").is_none() => self.begun.clear(),
                "tool_started" => {
                    let tool = text(&data, "tool_name");
                    self.screen.calls(&tool, &text(&data, "on"));
                    self.begun.push((tool, data.get("edit").cloned().unwrap_or(Value::Null)));
                    self.several = self.begun.len() > 1;
                }
                "tool_result" => self.ended(&data),
                "verifier_output" if !content.trim().is_empty() => {
                    self.screen.say(&format!("  check: {}", content.trim()));
                }
                "notebook" => self.screen.say(&format!(
                    "  notebook: {} line(s) of the earlier tasks handed to it",
                    data.get("lines").and_then(Value::as_u64).unwrap_or(0))),
                "context_full" => self.screen.say(
                    "  the thread is nearly full: it was asked to finish this step and say what comes next"),
                "reply_cut" => self.screen.say(
                    "  its reply was cut for want of room: it was asked to say it in fewer words"),
                "forecast" => {
                    let held = data.get("held").and_then(Value::as_bool).unwrap_or(false);
                    let came = if held { "held".to_string() }
                               else { format!("missed, {}", show::line(&text(&data, "ended"))) };
                    self.screen.say(&format!("  expected: {} -> {came}", show::line(&text(&data, "expected"))));
                }
                "thought_ended" => {
                    let cut = data.get("cut").and_then(Value::as_bool).unwrap_or(false);
                    self.screen.say(&format!(
                        "  thought: about {} tokens, then asked to act on it{}",
                        data.get("tokens").and_then(Value::as_u64).unwrap_or(0),
                        if cut { " (ended in the middle of a line)" } else { "" }));
                }
                "error" => self.screen.wrong(&show::line(&text(&data, "error"))),
                "compaction" if data.get("window").is_some() => {
                    let count = |key| data.get(key).and_then(Value::as_u64).unwrap_or(0);
                    self.screen.say(&format!(
                        "  context: {} of {} tokens held; older results and rounds are kept in the workspace",
                        count("after"), count("window")));
                }
                "done" => {
                    *answer = text(&data, "final_text");
                    // What the citations' check and the look at its names add, and the answer kept when that is not the
                    // last one said.
                    if ["citations", "named"].iter().any(|key| data.get(key).is_some_and(|found| !found.is_null())) {
                        let rest = if self.spoken.is_empty() { None } else { answer.strip_prefix(self.spoken.as_str()) };
                        let rest = show::plain(rest.unwrap_or(answer.as_str()));
                        if !rest.trim().is_empty() {
                            self.screen.say(rest.trim());
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// A call's end: the change it made to a file, or what it gave. One that began in sight, alone, is not named again.
    fn ended(&mut self, result: &Value) {
        let tool = text(result, "tool_name");
        let begun = self.begun.iter().position(|(one, _)| *one == tool).map(|at| self.begun.remove(at).1);
        let ran = result.get("executed").and_then(Value::as_bool).unwrap_or(false);
        let given = text(result, "observation");
        if let Some(edit) = begun.as_ref().filter(|edit| edit.is_object() && ran && !given.trim_start().starts_with("Error")) {
            let whole = edit.get("whole").and_then(Value::as_bool).unwrap_or(false);
            self.screen.edited(&text(edit, "path"), whole, show::edit(&text(edit, "old"), &text(edit, "new")));
            // What the file's own checker found in it.
            if let Some((_, found)) = given.split_once("[diagnostics]") {
                show::plain(found).trim().lines().take(show::OBSERVED)
                    .for_each(|row| self.screen.say(&format!("    | {}", row.chars().take(200).collect::<String>())));
            }
            return;
        }
        let named = begun.is_some() && ran && !self.several;
        show::call(result).iter().skip(usize::from(named)).for_each(|row| self.screen.say(row));
    }

    /// Learn what the server is set to; one that does not say is taken as it is.
    pub fn learn(&mut self) {
        if let Ok(said) = self.api.get("/api/agent/tools") {
            self.mode = show::line(&text(&said, "mode"));
        }
    }

    /// The skills a task can be given, each with when it serves; none where the server does not say.
    pub fn skills(&self) -> Vec<(String, String)> {
        let said = self.api.get("/api/agent/coding-skills").unwrap_or(Value::Null);
        // A name goes on the line that is typed: one that is no plain word is not offered.
        let plain = |name: &str| !name.is_empty() && name.chars().all(|one| one.is_ascii_alphanumeric() || "-_.".contains(one));
        rows(&said, "skills").iter().map(|one| (text(one, "name"), text(one, "when"))).filter(|(name, _)| plain(name)).collect()
    }

    /// How this session is set, one thing after the other.
    pub fn about(&self) -> Vec<(&'static str, String)> {
        let or = |one: &str, none: &str| show::line(if one.is_empty() { none } else { one });
        let on = |one: bool| if one { "on" } else { "off" }.to_string();
        let mut all = vec![
            ("model", or(&self.model, "the application's choice")), ("think", or(&self.think, "medium")),
            ("check", or(&self.check, "none")), ("verify", on(self.verify)),
        ];
        if !self.mode.is_empty() {
            all.insert(0, ("mode", self.mode.clone()));
        }
        all
    }

    fn status(&mut self) -> Done<()> {
        self.learn();
        let kept = self.names(", ", show::line);
        let mut all = self.about();
        all.extend([
            ("look at the check", if self.contract { "on" } else { "off" }.to_string()), ("attempts", self.tries.to_string()),
            ("agent's calls", if self.all { "all allowed; /ask asks again" } else { "asked one by one" }.to_string()),
            ("must stay", if kept.is_empty() { "nothing".to_string() } else { kept }),
            ("tasks remembered", self.told.len().to_string()),
            ("changed files", rows(&self.changes()?, "entries").len().to_string()),
            ("folder", show::line(&self.folder.to_string_lossy())),
        ]);
        all.iter().for_each(|(name, said)| self.screen.names(name, said));
        Ok(())
    }

    fn tools(&mut self) -> Done<()> {
        let said = self.api.get("/api/agent/tools")?;
        for (sandboxed, title) in [(true, "On the copy, shut in:"), (false, "Beside it, each under its own rule:")] {
            self.screen.say(title);
            for one in rows(&said, "tools") {
                if one.get("sandboxed").and_then(Value::as_bool).unwrap_or(false) == sandboxed {
                    let (name, what) = (text(one, "name"), text(one, "what"));
                    self.screen.names(&show::line(&name), &show::line(live::purpose(&name).unwrap_or(&what)));
                }
            }
        }
        self.screen.say(&format!("In {} mode. /skill lists the skills, /status how the session is set.", show::line(&text(&said, "mode"))));
        Ok(())
    }

    /// Ask for each call of this session the server holds; each is asked once.
    fn answer(&mut self, asked: &mut HashSet<String>) -> Done<()> {
        let pending = self.api.get("/api/security/tool-approval/pending")?;
        for held in rows(&pending, "pending") {
            let id = text(held, "approval_id");
            if id.is_empty() || text(held, "conversation_id") != self.conversation || !asked.insert(id.clone()) {
                continue;
            }
            let allowed = if self.all {
                // Nothing is asked, and it is still seen.
                self.screen.say(&show::allowed(held));
                Allowed::All
            } else {
                show::held(held).iter().for_each(|row| self.screen.say(row));
                self.screen.allow("Allow this call?")
            };
            if allowed == Allowed::All && !self.all {
                self.all = true;
                self.screen.say("The agent's calls are no longer asked about in this session; /ask asks again. What is written to your folder still is.");
            }
            let verdict = if allowed == Allowed::No { "deny" } else { "approve" };
            if let Err(why) =
                self.api.post(&format!("/api/security/tool-approval/{}/{verdict}", in_path(&id)), json!({}))
            {
                self.screen.wrong(&format!("the answer came too late: {}", show::line(&why)));
            }
        }
        Ok(())
    }

    // -- Back to the folder ----------------------------------------------------------------------------------------

    pub fn changes(&self) -> Answered {
        self.api.get(&format!("/api/sandbox/{}/diff", self.id))
    }

    fn show(&mut self, diff: &Value) -> Done<bool> {
        let entries = rows(diff, "entries");
        if entries.is_empty() {
            self.screen.say("Nothing changed.");
            return Ok(false);
        }
        let mount = text(diff, "cloned_mount");
        for entry in entries {
            let (kind, path) = (text(entry, "kind"), text(entry, "path"));
            self.screen.say(&format!("{}  {}", show::line(&kind), show::line(&path)));
            for row in self.change(&kind, &path, &mount)? {
                self.screen.say(&row);
            }
        }
        Ok(true)
    }

    fn change(&self, kind: &str, path: &str, mount: &str) -> Done<Vec<String>> {
        if kind == "deleted" {
            return Ok(Vec::new());
        }
        let new = self.api.get(&format!("/api/sandbox/preview/{}/{}", self.id, in_path(path)))?;
        if new.get("is_binary").and_then(Value::as_bool).unwrap_or(false) {
            return Ok(vec![format!("    (not text, {} bytes)", new.get("size").unwrap_or(&Value::Null))]);
        }
        let own = path.strip_prefix(mount).and_then(|rest| rest.strip_prefix('/')).filter(|_| !mount.is_empty());
        let old = match own.filter(|_| kind == "modified") {
            None => String::new(),
            Some(rest) => match std::fs::read_to_string(self.folder.join(rest)) {
                // The preview reads each line's end as one character, so yours is read the same way.
                Ok(words) => words.replace("\r\n", "\n").replace('\r', "\n"),
                Err(_) => return Ok(vec!["    (your file cannot be read as text: the change is not shown)".into()]),
            },
        };
        let mut found = show::change(&old, &text(&new, "content"));
        if new.get("truncated").and_then(Value::as_bool).unwrap_or(false) {
            found.push("    (the file is long: its end is not shown)".into());
        }
        Ok(found)
    }

    /// Show the diff, ask, and write it; whether nothing is left to write.
    pub fn apply(&mut self) -> Done<bool> {
        let diff = self.changes()?;
        if !self.show(&diff)? {
            return Ok(true);
        }
        let paths = |gone: bool| -> Vec<String> {
            rows(&diff, "entries").iter().filter(|e| (text(e, "kind") == "deleted") == gone)
                .map(|e| text(e, "path")).collect()
        };
        let (writes, gone, place) = (paths(false), paths(true), self.folder.display().to_string());
        let yes = !writes.is_empty()
            && self.screen.confirm(&format!("Write {} file(s) to {place}?", writes.len()));
        let drop = !gone.is_empty()
            && self.screen.confirm(&format!("Delete {} file(s) from {place}?", gone.len()));
        if !yes && !drop {
            self.screen.say("Nothing was written.");
            return Ok(false);
        }
        let at = format!("/api/sandbox/{}", self.id);
        // What an earlier writing left approved, one that failed or an answer since changed, is no yes to this one.
        self.api.post(&format!("{at}/reject"), json!({}))?;
        if yes {
            self.api.post(&format!("{at}/approve"), json!({"paths": writes}))?;
        }
        if drop {
            self.api.post(&format!("{at}/confirm-deletions"), json!({"paths": gone}))?;
        }
        let done = self.api.post(&format!("{at}/apply"), json!({"diff_hash": text(&diff, "diff_hash")}))?;
        for entry in rows(&done, "refused") {
            self.screen.wrong(&show::line(&format!("{}: {}", text(entry, "path"), text(entry, "error"))));
        }
        self.screen.say(&format!(
            "{} written, {} deleted", rows(&done, "applied").len(), rows(&done, "deleted").len()));
        // The index follows what was written, where there is one: until then no search reads it.
        let place = format!("{at}/index");
        if self.api.get(&place).is_ok_and(|said| text(&said, "state") == "ready") {
            let _ = self.api.post(&place, json!({}));
        }
        Ok(rows(&done, "refused").is_empty() && yes != writes.is_empty() && drop != gone.is_empty())
    }

    /// What is asked before the session ends: whether it may, its changes written or given up by a yes.
    pub fn leave(&mut self) -> bool {
        let written = match self.changes() {
            Ok(diff) if rows(&diff, "entries").is_empty() => return true,
            Ok(_) => self.apply(),
            Err(why) => Err(why),
        };
        match written {
            Ok(true) => return true,
            Ok(false) => {}
            Err(why) => self.screen.wrong(&format!("the changes were not written: {}", show::line(&why))),
        }
        self.screen.confirm("Leave, and lose what was not written?")
    }

    // -- What is typed ---------------------------------------------------------------------------------------------

    /// One typed line; whether the session goes on.
    pub fn typed(&mut self, line: &str) -> bool {
        let line = line.trim();
        if matches!(line, "/quit" | "/exit") {
            return false;
        }
        if let Err(why) = self.obey(line) {
            self.screen.wrong(&show::line(&why));
        }
        true
    }

    fn obey(&mut self, line: &str) -> Done<()> {
        let (word, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let rest = rest.trim();
        match word {
            "" => {}
            "/diff" => {
                let diff = self.changes()?;
                self.show(&diff)?;
            }
            "/apply" => {
                self.apply()?;
            }
            "/open" => {
                // A file someone's model wrote is not one of the person's own: what opening it does is theirs to weigh.
                if self.screen.confirm("The agent made or changed what is in there: a file you open may run. Open the folder?") {
                    self.api.post(&format!("/api/sandbox/{}/explore", self.id), json!({}))?;
                    self.screen.say("It opens in your file explorer. Copy out what you want to keep: the folder goes with this session.");
                }
            }
            "/undo" => self.undo()?,
            "/status" => self.status()?,
            "/tools" => self.tools()?,
            "/new" => {
                self.told.clear();
                self.planned = None;
                self.screen.say("The earlier tasks are forgotten; the copy stays as it is.");
            }
            "/plan" if !rest.is_empty() => self.plan(rest)?,
            "/check" => {
                if !rest.is_empty() {
                    self.check = if rest == "off" { String::new() } else { rest.to_string() };
                }
                let said = if self.check.is_empty() { "No check is set.".to_string() }
                           else { format!("The check: {}", show::line(&self.check)) };
                self.screen.say(&said);
            }
            "/keep" => {
                if rest == "off" {
                    self.kept.clear();
                } else if !rest.is_empty() && !self.kept.iter().any(|(name, _)| name == rest) {
                    self.kept.push((rest.to_string(), None));
                    self.hold()?;
                }
                let names = self.names(", ", show::line);
                self.screen.say(&if names.is_empty() { "Nothing is held to stay as it is.".to_string() }
                                 else { format!("Must stay as they are: {names}") });
            }
            "/contract" => {
                self.contract = !self.contract;
                self.screen.say(&format!(
                    "The look at what the check saw is {}.", if self.contract { "on" } else { "off" }));
            }
            "/skill" => match rest.split_once(char::is_whitespace) {
                Some((name, task)) if !task.trim().is_empty() => {
                    self.skill = name.to_string();
                    let done = self.task(task.trim());
                    self.skill.clear();
                    done?;
                }
                _ => {
                    let listed = self.api.get("/api/agent/coding-skills")?;
                    for one in rows(&listed, "skills") {
                        let row = format!("{}: {}", show::line(&text(one, "name")), show::line(&text(one, "when")));
                        self.screen.say(&row);
                    }
                    self.screen.say("/skill NAME TASK: a skill is given a task to do.");
                }
            },
            "/think" => {
                let said = if THINKING.contains(&rest) {
                    self.think = rest.to_string();
                    format!("The model may think at the level {rest} before each reply.")
                } else {
                    let now = if self.think.is_empty() { "medium" } else { self.think.as_str() };
                    format!("/think {}; it is now {now}.", THINKING.join(" or "))
                };
                self.screen.say(&said);
            }
            "/ask" => {
                self.all = false;
                self.screen.say("Each call that has to be is asked about.");
            }
            "/verify" => {
                self.verify = !self.verify;
                self.screen.say(if self.verify { "The second pass is on." } else { "The second pass is off." });
            }
            // The planned task again, in the words the user typed: the plan is among the earlier answers the run reads.
            "/go" => match self.planned.take() {
                Some(task) => self.task(&task)?,
                None => self.screen.say("There is no plan to do: /plan TASK makes one."),
            },
            "/notes" => self.notes(rest)?,
            "/index" => self.index(rest)?,
            "/write" => self.long(rest)?,
            "/continue" => {
                if let Some(task) = self.go_on(rest)? {
                    self.task(&task)?;
                }
            }
            _ if word.starts_with('/') => self.screen.say(HELP),
            _ => self.task(line)?,
        }
        Ok(())
    }

    fn task(&mut self, task: &str) -> Done<()> {
        self.work(task)?;
        self.planned = None;
        let count = rows(&self.changes()?, "entries").len();
        if count > 0 {
            self.screen.say(&format!("{count} file(s) changed in the copy: /diff to read them, /apply to keep them."));
            if self.check.is_empty() && self.contract {
                self.screen.say("Not observed: no check is set, so nothing here shows that the work does what was \
                                 asked (/check CMD).");
            }
        }
        Ok(())
    }
}

type Answered = crate::api::Answer;
