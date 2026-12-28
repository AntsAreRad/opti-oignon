//! Long documents from the terminal: planned, written section by section from a project's files and checked against
//! them, by the server's own desk. What a source does not say is shown beside what was written; nothing goes to the
//! folder without a yes, and never over a file that is there.

use std::fs::OpenOptions;
use std::io::{ErrorKind, Write};
use std::path::Path;
use std::sync::atomic::Ordering;

use serde_json::{json, Value};

use crate::api::{in_path, Api};
use crate::session::{rows, text, Done, Screen, Session};
use crate::show;

/// How many sentences to look at are shown in full; the page marks them all.
const SHOWN: usize = 12;
const WAYS: &str = "/write lists your projects; /write PROJECT its long documents; /write PROJECT: WHAT IT IS ABOUT plans and writes a new one; /write PROJECT N goes on with one.";

/// The project a line names, by its name or its number in the list, and what comes after it. A name two of them have
/// is neither's.
fn named<'a>(line: &'a str, projects: &[Value]) -> Option<(usize, &'a str)> {
    let after = |name: &str| {
        let head = line.get(..name.len()).filter(|head| !name.is_empty() && head.to_lowercase() == name.to_lowercase())?;
        let rest = &line[head.len()..];
        (rest.is_empty() || rest.starts_with([':', ' '])).then(|| rest.trim_start())
    };
    let names: Vec<_> = projects.iter().enumerate().filter_map(|(at, one)| {
        let name = text(one, "name");
        after(name.trim()).map(|rest| (name.trim().len(), at, rest))
    }).collect();
    // The longest name first: one may begin another.
    let longest = names.iter().map(|(long, ..)| *long).max();
    let mut fits = names.iter().filter(|(long, ..)| Some(*long) == longest);
    if let (Some((_, at, rest)), other) = (fits.next(), fits.next()) {
        return other.is_none().then_some((*at, *rest));
    }
    (0..projects.len()).find_map(|at| after(&(at + 1).to_string()).map(|rest| (at, rest)))
}

/// The document's sentences: where each stands (its paragraph, its place in it), and the number of its section.
fn sentences(view: &Value) -> Vec<(String, usize, String)> {
    let document = &view["document"];
    let mut out = Vec::new();
    let mut open: Vec<String> = rows(document, "roots").iter().rev().filter_map(Value::as_str).map(str::to_owned).collect();
    // Each section once, whatever the server says.
    let mut left = document["sections"].as_object().map_or(0, serde_json::Map::len);
    while let (Some(name), true) = (open.pop(), left > 0) {
        left -= 1;
        let section = &document["sections"][&name];
        for block in rows(section, "blocks").iter().filter_map(Value::as_str) {
            let count = rows(&document["blocks"][block], "sentences").len();
            out.extend((0..count).map(|at| (block.to_string(), at, text(&view["numbers"], &name))));
        }
        open.extend(rows(section, "children").iter().rev().filter_map(Value::as_str).map(str::to_owned));
    }
    out
}

fn gaps(differs: &Value) -> String {
    let said = |one: &Value, side: &str| { let said = show::line(&text(one, side)); if said.is_empty() { "nothing".into() } else { said } };
    differs.as_array().into_iter().flatten().map(|one| format!("written \"{}\", source \"{}\"", said(one, "statement"), said(one, "sentence"))).collect::<Vec<_>>().join("; ")
}

fn count(value: &Value, key: &str) -> u64 {
    value.get(key).and_then(Value::as_u64).unwrap_or(0)
}

/// How a section ended, in words; then the questions of it that the files leave open.
fn section(report: &Value) -> String {
    let mut said = match text(report, "said").as_str() {
        "" => [("sourced", "sourced"), ("differs", "to check"), ("bare", "without a source"), ("link", "of the model's own")].iter()
            .filter(|(key, _)| *key == "sourced" || count(report, key) > 0).map(|(key, what)| format!("{} {what}", count(report, key))).collect::<Vec<_>>().join(", "),
        "no_passage" => "not written: the project's files hold nothing on it".into(),
        "nothing" => "not written: the model gave no text in the form asked".into(),
        "mute" => "not written: the model gave no readable answer; another may".into(),
        "changed" => "left as it is: its words were changed meanwhile".into(),
        "gone" => "it is no longer in the plan".into(),
        _ => "not written".to_string(),
    };
    for (key, what) in [("silent", "the files do not answer"), ("absent", "found in no file"), ("blank", "no whole sentence was found for")] {
        let open: Vec<String> = rows(report, key).iter().filter_map(Value::as_str).map(show::line).collect();
        if !open.is_empty() {
            said += &format!("; {what}: {}", open.join(" / "));
        }
    }
    if report["cut"] == true {
        said += "; its end may be missing: the model reached the limit of one answer";
    }
    said
}

/// The page saved in the folder under its title, never over a file that is there; its name.
fn saved(folder: &Path, title: &str, page: &str) -> Done<String> {
    let plain: String = title.chars().map(|one| if one.is_alphanumeric() || " -_".contains(one) { one } else { ' ' }).collect();
    let mut plain = plain.split_whitespace().collect::<Vec<_>>().join(" ");
    // A name is counted in bytes, and 255 is the most.
    while plain.len() > 120 {
        plain.pop();
    }
    // A name that begins with a dash is an option to many a command.
    let plain = plain.trim_matches([' ', '-']);
    let plain = if plain.is_empty() { "document" } else { plain };
    for at in 1..100 {
        let name = if at == 1 { format!("{plain}.md") } else { format!("{plain} {at}.md") };
        match OpenOptions::new().write(true).create_new(true).open(folder.join(&name)) {
            Ok(mut file) => return file.write_all(page.as_bytes()).map(|()| name).map_err(|why| why.to_string()),
            Err(why) if why.kind() == ErrorKind::AlreadyExists => {}
            Err(why) => return Err(why.to_string()),
        }
    }
    Err(format!("{plain}.md and ninety-nine others are there already"))
}

impl<A: Api, S: Screen> Session<A, S> {
    /// `/write`: a project's long documents listed, a new one planned and written, or one gone on with.
    pub(crate) fn long(&mut self, rest: &str) -> Done<()> {
        // A Ctrl+C of before is not for this.
        self.stop.store(false, Ordering::SeqCst);
        let projects = self.api.get("/api/projects")?;
        let projects = projects.as_array().map_or(&[][..], Vec::as_slice);
        if rest.is_empty() || projects.is_empty() {
            self.screen.say(if projects.is_empty() { "There is no project yet: make one in the application, with the files to write from." } else { "Your projects:" });
            projects.iter().enumerate().for_each(|(at, one)| self.screen.names(&(at + 1).to_string(), &show::line(&text(one, "name"))));
            self.screen.say(WAYS);
            return Ok(());
        }
        let Some((at, more)) = named(rest, projects) else {
            self.screen.say(&format!("No project goes by that name, or more than one does: its number in the list says which. {WAYS}"));
            return Ok(());
        };
        let place = format!("/api/projects/{}/documents", in_path(&text(&projects[at], "id")));
        if let Some(about) = more.strip_prefix(':').map(str::trim).filter(|about| !about.is_empty()) {
            return self.planned_and_written(&place, about);
        }
        let listed = self.api.get(&place)?;
        let listed = listed.as_array().map_or(&[][..], Vec::as_slice);
        let asked = more.trim_start_matches(':').trim();
        if let Some(one) = asked.parse::<usize>().ok().and_then(|at| listed.get(at.checked_sub(1)?)) {
            return self.written(&format!("{place}/{}", in_path(&text(one, "id"))));
        }
        self.screen.say(if listed.is_empty() { "This project has no long document yet." } else { "Its long documents, the last changed first:" });
        listed.iter().enumerate().for_each(|(at, one)| self.screen.names(&(at + 1).to_string(), &show::line(&text(one, "title"))));
        self.screen.say(WAYS);
        Ok(())
    }

    fn planned_and_written(&mut self, place: &str, about: &str) -> Done<()> {
        if self.no_model() {
            return Ok(());
        }
        let title: String = about.lines().next().unwrap_or("").chars().take(120).collect();
        let made = self.api.post(place, json!({"title": title, "brief": about.chars().take(8000).collect::<String>()}))?;
        self.written(&format!("{place}/{}", in_path(&text(&made, "id"))))
    }

    /// Who writes is named: the application has no choice of its own here.
    fn no_model(&mut self) -> bool {
        if self.model.is_empty() {
            self.screen.say("Choose who writes first: start with --model NAME, or pick it in the opening menu.");
        }
        self.model.is_empty()
    }

    /// One document taken to its end: a plan if it has none, its empty sections, what is to check, and the page.
    fn written(&mut self, at: &str) -> Done<()> {
        let mut view = self.api.get(at)?;
        let mut agreed = false;
        self.screen.say(&show::line(&text(&view["document"], "title")));
        if rows(&view["document"], "roots").is_empty() {
            if self.no_model() {
                return Ok(());
            }
            if !self.indexed(at)? {
                return Ok(());
            }
            self.screen.say("Planning it...");
            self.api.post(&format!("{at}/plan"), json!({"model": self.model}))?;
            let job = self.job(at, &Value::Null)?;
            let steps = rows(&job, "operations");
            if steps.is_empty() {
                self.screen.say(&format!("No plan was made: {}", ended(&job)));
                return Ok(());
            }
            steps.iter().filter(|step| text(step, "op") == "add_section").for_each(|step| {
                let deep = if text(step, "in").is_empty() { "" } else { "  " };
                self.screen.say(&format!("  {deep}{}", show::line(&text(step, "title"))));
            });
            if !self.screen.confirm("Write it so?") {
                self.screen.say("Nothing was written. The document is kept in the project, without this plan.");
                return Ok(());
            }
            agreed = true;
            view = self.api.post(&format!("{at}/change"), json!({"revision": view["revision"], "operations": steps}))?;
        }
        let empty = |view: &Value| rows(view, "order").iter().filter_map(Value::as_str).filter(|name| rows(&view["document"]["sections"][*name], "blocks").is_empty()).count();
        if empty(&view) > 0 && (agreed || self.screen.confirm(&format!("Write its {} empty section(s)?", empty(&view)))) {
            if self.no_model() || !(agreed || self.indexed(at)?) {
                return Ok(());
            }
            self.api.post(&format!("{at}/write"), json!({"model": self.model}))?;
            let job = self.job(at, &view)?;
            if job.is_null() {
                self.screen.wrong("Its work can no longer be followed: another document's began, or the server started again. What was written is kept.");
            } else if text(&job, "state") != "done" {
                self.screen.wrong(&format!("It stopped before its end: {}. What was written is kept.", ended(&job)));
            }
            if count(&job, "unread") > 0 {
                self.screen.say(&format!("{} file(s) of the project are not indexed: nothing was taken from them.", count(&job, "unread")));
            }
        }
        // The sources as they are now, then what is to look at, and the page of that same text.
        let view = self.api.post(&format!("{at}/sources"), json!({}))?;
        self.checked_over(at, &view)?;
        let page = self.api.get(&format!("{at}/page"))?;
        let same = self.api.get(&format!("{at}/job"))?["revision"] == view["revision"];
        if !same {
            self.screen.wrong("It was changed elsewhere while it was checked: /write again to look at it as it is now.");
        }
        if !same || sentences(&view).is_empty() || !self.screen.confirm(&format!("Save it in {}?", self.folder.display())) {
            self.screen.say("It is kept in the project: the application shows it, sentence by sentence with its sources.");
            return Ok(());
        }
        let page = page.as_str().filter(|page| !page.trim().is_empty()).ok_or("the server gave no page")?;
        let name = saved(&self.folder, &text(&view["document"], "title"), page)?;
        self.screen.say(&format!("Saved as {name}. The copy the agent works on does not have it."));
        Ok(())
    }

    /// The project's files are read from their index: those that have none are given one after a yes. Whether there is
    /// anything to write from; a project with no file at all is the server's to judge.
    fn indexed(&mut self, at: &str) -> Done<bool> {
        let files = format!("{}/files", at.split("/documents/").next().unwrap_or(at));
        let held = self.api.get(&files).unwrap_or(Value::Null);
        let held = held.as_array().map_or(&[][..], Vec::as_slice);
        let without: Vec<&Value> = held.iter().filter(|file| file["indexed"] != true).collect();
        let mut ready = held.len() - without.len();
        if without.is_empty() {
            return Ok(true);
        }
        if self.screen.confirm(&format!("{} of the project's {} file(s) are not indexed, and nothing can be taken from them. Index them now?", without.len(), held.len())) {
            for file in without {
                if self.stop.swap(false, Ordering::SeqCst) {
                    self.screen.say("Stopped: the files indexed so far stay so.");
                    return Ok(false);
                }
                let name = show::line(&text(file, "filename"));
                match self.api.post(&format!("{files}/{}/index", in_path(&text(file, "id"))), json!({})) {
                    Ok(done) => {
                        ready += 1;
                        let left: Vec<String> = rows(&done, "mycelium").iter().filter_map(Value::as_str).map(show::line).collect();
                        self.screen.say(&format!("  indexed {name}{}", if left.is_empty() { String::new() } else { format!(", but its Mycelium was not given: {}", left.join("; ")) }));
                    }
                    Err(why) if why.contains("timeout") => {
                        self.screen.wrong(&format!("{name} takes long: it may still be read by the application. Ask again once it is done."));
                    }
                    Err(why) => self.screen.wrong(&format!("{name} could not be indexed: {}", show::line(&why))),
                }
            }
        }
        if ready == 0 {
            self.screen.say("There is no file to write from: nothing was planned or written.");
        }
        Ok(ready > 0)
    }

    /// Follow the desk's job to its end: each section as it begins, and how it ended. Ctrl+C asks it to stop.
    fn job(&mut self, at: &str, view: &Value) -> Done<Value> {
        let (mut now, mut told) = (String::new(), Vec::<String>::new());
        let called = |name: &str| format!("{} {}", show::line(&text(&view["numbers"], name)), show::line(&text(&view["document"]["sections"][name], "title")));
        loop {
            if self.stop.swap(false, Ordering::SeqCst) {
                self.screen.say("stopping...");
                self.api.post(&format!("{at}/stop"), json!({}))?;
            }
            let job = self.api.get(&format!("{at}/job")).map_err(|why| format!("{why}. The server may still be writing: /write shows the document again."))?["job"].take();
            for (name, report) in job["reports"].as_object().into_iter().flatten() {
                if !told.contains(name) {
                    told.push(name.clone());
                    // One that ended between two looks was never seen to begin: it is named.
                    self.screen.say(&if *name == now { format!("    {}", section(report)) } else { format!("  {}: {}", called(name), section(report)) });
                }
            }
            let name = text(&job, "section");
            if !name.is_empty() && name != now {
                self.screen.say(&format!("  {}/{}  {}", count(&job, "done") + 1, count(&job, "total"), called(&name)));
                now = name;
            }
            if text(&job, "state") != "running" {
                return Ok(job);
            }
            std::thread::sleep(4 * self.pause);
        }
    }

    /// What does not stand, each with what was written and what its source says; then what the text says two ways.
    fn checked_over(&mut self, at: &str, view: &Value) -> Done<()> {
        let all = sentences(view);
        if all.is_empty() {
            self.screen.say("Nothing is written in it yet.");
            return Ok(());
        }
        let one = |block: &str, place: usize| &view["document"]["blocks"][block]["sentences"][place];
        let state = |block: &str, place: usize| view["states"][block][place].as_str().unwrap_or("bare");
        let sum = [("sourced", "with a source that says the same"), ("differs", "that their source does not say so"), ("lost", "whose source is no longer in its file"), ("bare", "without a source"), ("link", "of the model's own"), ("own", "of yours")];
        self.screen.say("Checked by rules, sentence by sentence:");
        for (name, what) in sum {
            let count = all.iter().filter(|(block, place, _)| state(block, *place) == name).count();
            if count > 0 {
                self.screen.say(&format!("  {count:>4}  {what}"));
            }
        }
        let doubtful: Vec<_> = all.iter().filter(|(block, place, _)| ["differs", "lost", "bare"].contains(&state(block, *place))).collect();
        for (block, place, number) in doubtful.iter().take(SHOWN) {
            let held = one(block, *place);
            self.screen.wrong(&format!("{number}  written: {}", show::line(&text(held, "text"))));
            for source in rows(held, "supports") {
                let gone = if source["lost"] == true { " (no longer there)" } else { "" };
                self.screen.say(&format!("      source:  {} [{}:{}-{}]{gone}", show::line(&text(source, "said")), show::line(&text(source, "file")), count(source, "first"), count(source, "last")));
            }
            if rows(held, "supports").is_empty() {
                self.screen.say("      source:  none");
            }
            if !rows(held, "differs").is_empty() {
                self.screen.say(&format!("      differs: {}", gaps(&held["differs"])));
            }
        }
        if doubtful.len() > SHOWN {
            self.screen.say(&format!("... {} more, marked in the page.", doubtful.len() - SHOWN));
        }
        let unread = rows(&view["found"], "unread").len();
        if unread > 0 {
            self.screen.wrong(&format!("{unread} of its source files could not be read now: their sentences are counted as they were."));
        }
        let found = match self.api.get(&format!("{at}/clashes")) {
            Ok(found) => found,
            Err(why) => {
                self.screen.wrong(&format!("It could not be compared with itself: {}", show::line(&why)));
                return Ok(());
            }
        };
        let clashes = rows(&found, "clashes");
        for clash in clashes.iter().take(SHOWN) {
            let said = |side: &str| show::line(&text(one(clash[side][0].as_str().unwrap_or(""), clash[side][1].as_u64().unwrap_or(0) as usize), "text"));
            self.screen.wrong(&format!("says it two ways: {}", said("there")));
            self.screen.say(&format!("             and: {}", said("here")));
        }
        if clashes.len() > SHOWN {
            self.screen.say(&format!("... {} more such pairs, shown in the application.", clashes.len() - SHOWN));
        }
        if found["whole"] == false {
            self.screen.say("The text is too long to have been compared with itself all through.");
        }
        Ok(())
    }
}

fn ended(job: &Value) -> String {
    let said = show::line(&text(job, "said"));
    match text(job, "state").as_str() {
        _ if !said.is_empty() => said,
        "stopped" => "it was stopped".into(),
        "" => "the server no longer knows of it".into(),
        _ => "no reason was given".into(),
    }
}
