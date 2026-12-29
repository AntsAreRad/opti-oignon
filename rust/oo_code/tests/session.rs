//! The contracts of `tests/test_oo_code_contracts.py`, over the Rust session.

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::Duration;

use oo_code::api::{Answer, Api};
use oo_code::folder;
use oo_code::session::{Allowed, Screen, Session, REPAIRS};
use serde_json::{json, Value};

#[derive(Default)]
struct Told {
    asked: Vec<(String, Value)>,
    checks: Vec<bool>,
    diff: Value,
    pending: Value,
    ended: String,
    refuses: String,
    waits: usize,
    said: Vec<String>,
    answers: Vec<bool>,
    typed: Vec<&'static str>,
    commands: Vec<String>,
    /// What a run left, and whether the conversation it goes on in has the workspace.
    left: Value,
    bound: bool,
    /// Raised while a check runs, as Ctrl+C does.
    stops: Option<Arc<AtomicBool>>,
    /// What a run says before its end, and what its status says it does.
    events: Vec<Value>,
    live: Value,
    /// What the server says of the folder's index; an older one knows of none.
    index: Value,
    /// What the server says of the copy: nothing, by default, as an older one.
    lasts: Value,
    /// The projects' long documents: what each path answers, and the states the desk's job goes through.
    desk: Value,
    jobs: Vec<Value>,
}

#[derive(Clone, Default)]
struct Fake(Rc<RefCell<Told>>);

impl Api for Fake {
    fn get(&self, path: &str) -> Answer {
        let mut told = self.0.borrow_mut();
        if path == "/api/agent/status" {
            let running = told.waits > 0;
            told.waits = told.waits.saturating_sub(1);
            let ended = if told.ended.is_empty() { "done" } else { &told.ended };
            let mut status = json!({"running": running, "rounds": 1, "stop_reason": ended});
            if told.live.is_object() {
                // As the server does: what it does while it goes, what it took once it has ended.
                status[if running { "live" } else { "spent" }] = if running { json!({"doing": "writing", "written": 9}) } else { told.live.clone() };
            }
            return Ok(status);
        }
        if path.starts_with("/api/projects") {
            if path.ends_with("/job") {
                if let Some(stop) = told.stops.take() {
                    stop.store(true, std::sync::atomic::Ordering::SeqCst);
                }
                let job = if told.jobs.len() > 1 { told.jobs.remove(0) } else { told.jobs[0].clone() };
                let revision = told.desk.get("revision").cloned().unwrap_or(json!(7));
                return if job == "lost" { Err("HTTP 500: gone".into()) } else { Ok(json!({"revision": revision, "job": job})) };
            }
            return told.desk.get(path).cloned().ok_or(format!("HTTP 404: {path}"));
        }
        if path == "/api/agent/tools" {
            return Ok(json!({"mode": "daily", "tools": [{"name": "bash", "what": "Run a command", "sandboxed": true}, {"name": "odd", "what": "Does it", "sandboxed": true},
                                                        {"name": "web_search", "what": "Search\u{1b}", "sandboxed": false}]}));
        }
        if path.ends_with("/pending") {
            return Ok(json!({"pending": told.pending}));
        }
        if path.ends_with("/diff") {
            return Ok(told.diff.clone());
        }
        if path.starts_with("/api/sandbox/handover?") {
            return Ok(json!({"handover": told.left}));
        }
        if path.starts_with("/api/sandbox/bind/") {
            return Ok(json!({"session_id": if told.bound { "s1" } else { "" }}));
        }
        if path == "/api/sandbox/s1/index" {
            return if told.index.is_null() { Err("HTTP 404".into()) } else { Ok(told.index.clone()) };
        }
        if path == "/api/sandbox/s1/notebook" {
            return Ok(json!({"lines": [{"number": 2, "kind": "Open", "text": "the encoding.", "struck": ""},
                                       {"number": 1, "kind": "Decided", "text": "one pass.", "struck": "taken back"}]}));
        }
        assert!(path.contains("/preview/"), "{path}");
        Ok(json!({"content": "new\n", "size": 4}))
    }

    fn post(&self, path: &str, body: Value) -> Answer {
        let mut told = self.0.borrow_mut();
        told.asked.push((path.to_string(), body.clone()));
        if !told.refuses.is_empty() && path == told.refuses {
            return Err("HTTP 409: no".into());
        }
        if path.starts_with("/api/projects") {
            if let Some(stop) = path.ends_with("/index").then(|| told.stops.take()).flatten() {
                stop.store(true, std::sync::atomic::Ordering::SeqCst);
            }
            return Ok(told.desk.get(format!("POST {path}")).cloned().unwrap_or(Value::Null));
        }
        Ok(match path {
            "/api/sandbox/create" => json!({"session_id": "s1", "lasts": told.lasts}),
            "/api/conversations" => json!({"id": "c1"}),
            "/api/sandbox/execute" => {
                let command = body["arguments"]["command"].as_str().unwrap();
                if command.contains("oo-check-ended:") {
                    let code = i32::from(!told.checks.remove(0));
                    told.commands.push(command.to_string());
                    if let Some(stop) = told.stops.take() {
                        stop.store(true, std::sync::atomic::Ordering::SeqCst);
                    }
                    json!({"result": format!("2 failed\noo-check-ended:{code}\n")})
                } else {
                    json!({"result": if command.contains("rm -rf") { "restored" } else { "kept" }})
                }
            }
            "/api/sandbox/s1/index" => json!({"state": "working", "said": "reading its files"}),
            _ if path.ends_with("/apply") => json!({"applied": [{}], "deleted": [], "refused": []}),
            _ => json!({"copied_files": 2}),
        })
    }

    fn delete(&self, path: &str) -> Answer {
        self.0.borrow_mut().asked.push((format!("DELETE {path}"), Value::Null));
        if path.ends_with("/index") {
            return Ok(json!({"forgotten": self.0.borrow().index["state"] == "ready"}));
        }
        Ok(Value::Null)
    }

    fn events(&self) -> Receiver<Value> {
        let (send, receive) = channel();
        for event in &self.0.borrow().events {
            send.send(event.clone()).unwrap();
        }
        send.send(json!({"kind": "done", "data": {"final_text": "It is done."}})).unwrap();
        receive
    }
}

impl Screen for Fake {
    fn say(&mut self, text: &str) {
        self.0.borrow_mut().said.push(text.into());
    }
    fn wrong(&mut self, text: &str) {
        self.say(text);
    }
    fn confirm(&mut self, question: &str) -> bool {
        self.say(question);
        self.0.borrow_mut().answers.remove(0)
    }
    fn allow(&mut self, question: &str) -> Allowed {
        let typed = self.0.borrow_mut().typed.pop();
        match typed {
            Some(typed) => {
                self.say(question);
                Allowed::read(typed)
            }
            None if self.confirm(question) => Allowed::Once,
            None => Allowed::No,
        }
    }
}

impl Fake {
    fn sent(&self, end: &str) -> Vec<Value> {
        self.0.borrow().asked.iter().filter(|(path, _)| path.ends_with(end)).map(|(_, body)| body.clone()).collect()
    }
    fn open(&self, folder: &Path) -> Result<Session<Fake, Fake>, String> {
        let stop = Arc::new(AtomicBool::new(false));
        let (mut session, _) = Session::open(self.clone(), self.clone(), folder.into(), &[], String::new(), stop)?;
        session.pause = Duration::ZERO;
        Ok(session)
    }
}

/// A folder of a test's own, gone with it: some hold hundreds of others, and what every run left would fill the disk.
struct Place(std::path::PathBuf);

impl std::ops::Deref for Place {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for Place {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn place(name: &str) -> Place {
    let path = std::env::temp_dir().join(format!("oo_code_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).unwrap();
    Place(path)
}

#[test]
fn co1_a_session_that_cannot_be_bound_leaves_nothing() {
    let fake = Fake::default();
    fake.0.borrow_mut().refuses = "/api/sandbox/bind".into();
    assert!(fake.open(&place("co1")).is_err());
    assert_eq!(fake.0.borrow().asked.last().unwrap().0, "DELETE /api/sandbox/s1");
}

#[test]
fn co2_nothing_is_written_without_a_yes() {
    let folder = place("co2");
    std::fs::write(folder.join("a.py"), "old\n").unwrap();
    let fake = Fake::default();
    fake.0.borrow_mut().diff = json!({"cloned_mount": "p", "diff_hash": "h1", "entries": [
        {"path": "p/a.py", "kind": "modified"}, {"path": "p/b.py", "kind": "deleted"}]});
    let mut session = fake.open(&folder).unwrap();
    fake.0.borrow_mut().answers = vec![false, false];
    assert_eq!(session.apply(), Ok(false));
    assert!(fake.sent("/approve").is_empty() && fake.sent("/apply").is_empty());
    assert!(fake.0.borrow().said.iter().any(|row| row == "-old"));
    fake.0.borrow_mut().answers = vec![true, false];
    assert_eq!(session.apply(), Ok(false));
    assert_eq!(fake.sent("/approve"), [json!({"paths": ["p/a.py"]})]);
    assert_eq!(fake.sent("/apply"), [json!({"diff_hash": "h1"})]);
    assert!(fake.sent("/confirm-deletions").is_empty());
}

#[test]
fn co3_the_task_travels_alone() {
    let folder = place("co3");
    std::fs::write(folder.join("AGENTS.md"), "Use tabs.").unwrap();
    let fake = Fake::default();
    let mut session = fake.open(&folder).unwrap();
    session.typed("Add a test");
    session.typed("Now document it");
    let runs = fake.sent("/agent/run");
    assert_eq!((&runs[0]["task"], &runs[1]["task"]), (&json!("Add a test"), &json!("Now document it")));
    assert_eq!(runs[0]["documents"][0]["content"], "Use tabs.");
    assert_eq!(runs[0]["documents"].as_array().unwrap().len(), 1);
    assert_eq!(runs[1]["documents"][1]["kind"], "retrieved");
    assert!(runs[1]["documents"][1]["content"].as_str().unwrap().contains("It is done."));
    assert!(runs[0].get("plan").is_none());
}

#[test]
fn co4_a_failed_check_gives_the_task_again() {
    let fake = Fake::default();
    let mut session = fake.open(&place("co4")).unwrap();
    session.check = "pytest -q".into();
    fake.0.borrow_mut().checks = vec![false, true];
    assert_eq!(session.work("Fix it"), Ok("done".into()));
    let runs = fake.sent("/agent/run");
    assert_eq!(runs.len(), 2);
    let last = runs[1]["documents"].as_array().unwrap().last().unwrap().clone();
    assert!(last["kind"] == "tool" && last["content"].as_str().unwrap().contains("2 failed"), "{last}");
    fake.0.borrow_mut().checks = vec![false; 10];
    fake.0.borrow_mut().asked.clear();
    assert_eq!(session.work("Fix it"), Ok("check_failed".into()));
    assert_eq!(fake.sent("/agent/run").len(), REPAIRS + 1);
    fake.0.borrow_mut().ended = "cancelled".into();
    fake.0.borrow_mut().asked.clear();
    assert_eq!(session.work("Fix it"), Ok("cancelled".into()));
    assert_eq!(fake.sent("/agent/run").len(), 1);
}

#[test]
fn co13_an_attempt_that_fails_leaves_nothing_to_the_next() {
    let fake = Fake::default();
    let mut session = fake.open(&place("co13")).unwrap();
    (session.check, session.tries) = ("pytest -q".into(), 3);
    fake.0.borrow_mut().checks = [vec![false; REPAIRS + 1], vec![true]].concat();
    assert_eq!(session.work("Fix it"), Ok("done".into()));
    let runs = fake.sent("/agent/run");
    assert_eq!(runs.len(), REPAIRS + 2);
    assert_eq!(runs.last().unwrap()["documents"], json!([]));
    let restored = fake.sent("/execute").iter().filter(|b| b.to_string().contains("rm -rf")).count();
    assert_eq!(restored, 1);
    fake.0.borrow_mut().checks = vec![false; 100];
    fake.0.borrow_mut().asked.clear();
    assert_eq!(session.work("Fix it"), Ok("check_failed".into()));
    assert_eq!(fake.sent("/agent/run").len(), 3 * (REPAIRS + 1));
}

#[test]
fn co5_a_held_call_is_asked_once_and_only_ours() {
    let fake = Fake::default();
    let mut session = fake.open(&place("co5")).unwrap();
    {
        let mut told = fake.0.borrow_mut();
        told.pending = json!([{"approval_id": "a1", "conversation_id": "c1", "tool_name": "web_search"},
                              {"approval_id": "a2", "conversation_id": "other", "tool_name": "bash"}]);
        told.waits = 3;
        told.answers = vec![false];
    }
    session.run("Look", false, None).unwrap();
    assert_eq!(fake.sent("/tool-approval/a1/deny").len(), 1);
    assert!(fake.sent("/a2/deny").is_empty() && fake.sent("/a2/approve").is_empty());
}

#[test]
fn co29_a_allows_the_calls_of_the_session_and_nothing_else() {
    for (typed, due) in [("y", Allowed::Once), (" YES ", Allowed::Once), ("a", Allowed::All), ("A", Allowed::All), ("all", Allowed::All),
                         ("", Allowed::No), ("n", Allowed::No), ("any", Allowed::No), ("ya", Allowed::No), ("o", Allowed::No)] {
        assert_eq!(Allowed::read(typed), due, "{typed}");
    }
    let folder = place("co29");
    std::fs::write(folder.join("a.py"), "old\n").unwrap();
    let fake = Fake::default();
    let mut session = fake.open(&folder).unwrap();
    let held = |id: &str, talk: &str| json!({"approval_id": id, "conversation_id": talk, "tool_name": "web_search", "arguments": {"query": "larousse"}});
    let waits = |calls: Value| {
        let mut told = fake.0.borrow_mut();
        told.pending = calls;
        told.waits = 3;
    };
    let asked = || fake.0.borrow().said.iter().filter(|row| *row == "Allow this call?").count();
    // One yes is for one call.
    waits(json!([held("a1", "c1")]));
    fake.0.borrow_mut().typed = vec!["y"];
    session.run("Look", false, None).unwrap();
    waits(json!([held("a2", "c1"), held("a3", "c1"), held("b1", "other")]));
    fake.0.borrow_mut().typed = vec!["a"];
    session.run("Look", false, None).unwrap();
    assert_eq!((asked(), fake.sent("/a2/approve").len(), fake.sent("/a3/approve").len()), (2, 1, 1));
    // The next task too, each call seen; never another conversation's.
    waits(json!([held("a4", "c1"), held("b1", "other")]));
    session.run("Look again", false, None).unwrap();
    assert_eq!((asked(), fake.sent("/a4/approve").len()), (2, 1));
    assert!(fake.sent("/b1/approve").is_empty() && fake.sent("/b1/deny").is_empty());
    assert_eq!(fake.0.borrow().said.iter().filter(|row| row.as_str() == "  allowed: web_search query=larousse").count(), 2);
    // What is written to the folder is still asked about.
    fake.0.borrow_mut().diff = json!({"cloned_mount": "p", "diff_hash": "h1", "entries": [{"path": "p/a.py", "kind": "modified"}]});
    fake.0.borrow_mut().answers = vec![false];
    assert_eq!(session.apply(), Ok(false));
    assert!(fake.0.borrow().answers.is_empty() && fake.sent("/approve").iter().all(|body| body.get("paths").is_none()));
    session.typed("/status");
    assert!(fake.0.borrow().said.iter().any(|row| row.contains("agent's calls") && row.contains("all allowed")));
    // And it is taken back.
    session.typed("/ask");
    waits(json!([held("a5", "c1")]));
    fake.0.borrow_mut().typed = vec!["n"];
    session.run("Look", false, None).unwrap();
    assert_eq!((asked(), fake.sent("/a5/deny").len()), (3, 1));
}

#[test]
fn co7_a_plan_is_asked_as_one_and_go_does_it() {
    let fake = Fake::default();
    let mut session = fake.open(&place("co7")).unwrap();
    session.typed("/go");
    assert!(fake.sent("/agent/run").is_empty());
    session.typed("/plan Move the parser");
    session.typed("/go");
    let runs = fake.sent("/agent/run");
    assert!(runs[0]["plan"] == json!(true) && runs[1].get("plan").is_none());
    assert_eq!(runs[1]["task"], "Move the parser");
    session.typed("/undo");
    session.typed("/undo");
    assert!(fake.0.borrow().said.iter().any(|row| row == "There is nothing to undo."));
    assert!(!session.typed("/quit"));
}

#[test]
fn co8_the_home_folder_is_never_copied() {
    let home = place("co8");
    let project = home.join("project");
    std::fs::create_dir_all(&project).unwrap();
    assert!(folder::refused(&home, &home).is_some() && folder::refused(Path::new("/"), &home).is_some());
    assert!(folder::refused(home.parent().unwrap(), &home).is_some());
    assert!(folder::refused(&project, &home).is_none());
    for name in [".env", "server.pem", "main.py"] {
        std::fs::write(project.join(name), "x").unwrap();
    }
    assert_eq!(folder::secrets(&project, &[]).len(), 2);
    assert_eq!(folder::secrets(&project, &[".env".to_string()]).len(), 1);
}

#[test]
fn co14_a_yes_serves_once() {
    let folder = place("co14");
    let fake = Fake::default();
    fake.0.borrow_mut().diff = json!({"cloned_mount": "p", "diff_hash": "h1", "entries": [
        {"path": "p/a.py", "kind": "added"}]});
    let mut session = fake.open(&folder).unwrap();
    fake.0.borrow_mut().asked.clear();
    fake.0.borrow_mut().answers = vec![true];
    assert_eq!(session.apply(), Ok(true));
    let order: Vec<String> =
        fake.0.borrow().asked.iter().map(|(path, _)| path.rsplit('/').next().unwrap().to_string()).collect();
    assert_eq!(order, ["reject", "approve", "apply"]);
}

#[test]
fn co15_a_check_that_prints_much_keeps_its_verdict() {
    let folder = place("co15").join("it's p");
    std::fs::create_dir_all(&folder).unwrap();
    for (check, code) in [("yes word | head -c 300000", "0"), ("yes word | head -c 300000; exit 3", "3"),
                          ("echo fine # said", "0")] {
        let fake = Fake::default();
        let mut session = fake.open(&folder).unwrap();
        session.check = check.into();
        fake.0.borrow_mut().checks = vec![true];
        session.work("Fix it").unwrap();
        let command = fake.0.borrow().commands[0].clone();
        let done = std::process::Command::new("bash").args(["-c", &command]).current_dir(folder.parent().unwrap())
            .output().unwrap();
        let kept = String::from_utf8_lossy(&done.stdout[..done.stdout.len().min(65536)]).into_owned();
        assert!(kept.trim_end().ends_with(&format!("\noo-check-ended:{code}")), "{check}: {} bytes", kept.len());
    }
}

#[test]
fn co16_leaving_never_loses_the_work_unasked() {
    let diff = json!({"cloned_mount": "p", "diff_hash": "h1", "entries": [{"path": "p/a.py", "kind": "added"}]});
    for (refuses, answers, leaves) in [("/api/sandbox/s1/apply", vec![true, false], false),
                                       ("/api/sandbox/s1/apply", vec![true, true], true),
                                       ("", vec![false, false], false), ("", vec![true], true)] {
        let fake = Fake::default();
        let mut session = fake.open(&place("co16")).unwrap();
        fake.0.borrow_mut().refuses = refuses.into();
        fake.0.borrow_mut().diff = diff.clone();
        fake.0.borrow_mut().answers = answers;
        assert_eq!(session.leave(), leaves, "{refuses}");
    }
    let fake = Fake::default();
    let stop = Arc::new(AtomicBool::new(false));
    let (mut session, _) =
        Session::open(fake.clone(), fake.clone(), place("co16b").to_path_buf(), &[], String::new(), stop.clone()).unwrap();
    (session.pause, session.check, session.tries) = (Duration::ZERO, "pytest -q".into(), 3);
    fake.0.borrow_mut().checks = vec![false; 20];
    fake.0.borrow_mut().stops = Some(stop);
    assert_eq!(session.work("Fix it"), Ok("cancelled".into()));
    assert_eq!(fake.sent("/agent/run").len(), 1, "Ctrl+C during a check starts nothing again");
}

#[test]
fn ho8_an_answer_that_was_lost_is_no_refusal() {
    for bound in [true, false] {
        let fake = Fake::default();
        let mut session = fake.open(&place("ho8")).unwrap();
        {
            let mut told = fake.0.borrow_mut();
            (told.left, told.bound) = (json!({"task": "Write it"}), bound);
            told.refuses = "/api/sandbox/handover".into();
        }
        session.typed("/continue");
        let deleted = fake.0.borrow().asked.iter().any(|(path, _)| path == "DELETE /api/conversations/c1");
        assert_eq!((fake.sent("/agent/run").len(), deleted), (usize::from(bound), !bound));
    }
}

#[test]
fn co23_a_folder_too_large_says_what_weighs_and_which_projects_it_holds() {
    let place = place("co23");
    for (name, size) in [("old/a.zip", 3_000_000), ("work/one/.git/x", 10), ("work/one/main.py", 20), ("away/b.bin", 9_000_000),
                         ("two/.git", 5), ("s\u{1b}[31m/c", 1_000_000), ("note.txt", 7), ("far/a/b/c/d/.git/x", 1)] {
        let file = place.join(name);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::File::create(file).unwrap().set_len(size).unwrap();
    }
    std::os::unix::fs::symlink(place.join("old"), place.join("link")).unwrap();
    let said = folder::too_large(&place, &["away".to_string()], folder::WEIGHED);
    let lines: Vec<&str> = said.lines().collect();
    assert!(lines[0].contains("is too large to copy") && !said.contains('\u{1b}'), "{said}");
    assert!(!said.contains("away") && !said.contains("link"), "{said}");
    assert_eq!(lines[1].split_whitespace().collect::<Vec<_>>(), ["3.0", "MB", "1", "file(s)", "old"]);
    assert!(lines[2].starts_with("  1.0 MB"), "{said}");
    assert_eq!(*lines.last().unwrap(), "Projects in it: two, work/one. Give one with --dir, or start oo code from it.");
    assert!(folder::too_large(&place, &[], 3).lines().nth(1).unwrap().contains("at least"));
}

#[test]
fn co27_a_project_is_found_beside_a_heavy_folder() {
    let place = place("co27");
    for name in ["git/tool/.git/HEAD", "git/tool/part/.git/HEAD", "away/x/.git/HEAD", "far/a/b/c/.git/HEAD"] {
        let file = place.join(name);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, "x").unwrap();
    }
    for heavy in 0..10 {
        for at in 0..60 {
            std::fs::create_dir_all(place.join(format!("h{heavy}/deep/down/{at}"))).unwrap();
        }
    }
    let said = folder::too_large(&place, &["away".to_string()], 60);
    assert!(said.contains("Projects in it: git/tool. Give one"), "{said}");
    let said = folder::too_large(&place, &["away".to_string()], folder::WEIGHED);
    assert!(said.contains("Projects in it: git/tool. Give one"), "{said}");
}

#[test]
fn co22_what_becomes_of_the_copy_is_said() {
    for (said, lasts) in [(json!(true), true), (json!(false), false), (Value::Null, false)] {
        let fake = Fake::default();
        fake.0.borrow_mut().lasts = said;
        let session = fake.open(&place("co22")).unwrap();
        assert_eq!(session.left().contains("the copy is kept"), lasts, "{}", session.left());
        assert_eq!(session.left().contains("only as long as the server runs"), !lasts, "{}", session.left());
    }
}

#[test]
fn co20_a_server_that_is_not_started_is_said_so() {
    // A port nobody listens on. One listened on and let go may still be held: a program another test starts has it, from
    // its fork until it runs.
    let said = oo_code::api::Http::new("http://127.0.0.9:1", Duration::from_secs(5)).get("/x").unwrap_err();
    assert!(said.starts_with("Opti-Oignon is not started") && said.contains("scripts/launch.sh"), "{said}");
}

#[test]
fn nr3_the_notebook_is_shown_and_a_line_taken_back() {
    let fake = Fake::default();
    let mut session = fake.open(&place("nr3")).unwrap();
    session.typed("/notes");
    let said = fake.0.borrow().said.clone();
    assert!(said.ends_with(&["#1 (taken back) Decided: one pass.".into(), "#2 Open: the encoding.".into()]), "{said:?}");
    for asked in ["/notes drop ../x", "/notes x", "/notes drop 2"] {
        session.typed(asked);
    }
    assert_eq!(fake.0.borrow().asked.iter().filter(|(path, _)| path.contains("/notebook")).count(), 1);
    assert_eq!(fake.sent("/api/sandbox/s1/notebook/2/take-back").len(), 1);
}

/// What was said after the run began.
fn said_of(events: Value, live: Value) -> Vec<String> {
    let fake = Fake::default();
    let mut session = fake.open(&place("live")).unwrap();
    {
        let mut told = fake.0.borrow_mut();
        told.events = events.as_array().unwrap().clone();
        (told.waits, told.live) = (2, live);
        told.said.clear();
    }
    session.run("Look", false, None).unwrap();
    let said = fake.0.borrow().said.clone();
    said
}

fn result(tool: &str, ran: bool, given: &str) -> Value {
    json!({"kind": "tool_result", "data": {"tool_name": tool, "executed": ran, "reason": "error", "observation": given}})
}

#[test]
fn co24_a_call_is_told_as_it_begins_and_a_change_is_shown_once_it_is_made() {
    let begins = |tool: &str, on: &str, edit: Value| json!({"kind": "tool_started", "data": {"tool_name": tool, "on": on, "edit": edit}});
    let edit = json!({"path": "a.py", "old": "x = 1\n", "new": "x = 2\n", "whole": false});
    let said = said_of(json!([begins("bash", "ls", Value::Null), result("bash", true, "a.py")]), Value::Null);
    assert_eq!(said[..2], ["  runs ls", "    | a.py"], "alone, it is named once");
    let said = said_of(json!([begins("str_replace", "a.py", edit.clone()), result("str_replace", true, "replaced\n[diagnostics]\nline 1: odd")]), Value::Null);
    assert_eq!(said[..5], ["  edits a.py", "  edited a.py  +1 -1", "-x = 1", "+x = 2", "    | line 1: odd"]);
    // What was not made is not shown as made.
    for (ran, given) in [(false, "refused"), (true, "Error: not found")] {
        let said = said_of(json!([begins("str_replace", "a.py", edit.clone()), result("str_replace", ran, given)]), Value::Null);
        assert!(!said.iter().any(|row| row.contains("edited") || row.starts_with(['+', '-'])), "{said:?}");
        assert!(said.iter().any(|row| row.contains(given)), "{said:?}");
    }
    // Two at once, whose ends come after: each says whose it is.
    let said = said_of(json!([begins("bash", "ls", Value::Null), begins("grep", "x", Value::Null), result("bash", true, "1"), result("grep", true, "2")]), Value::Null);
    assert_eq!(said[..6], ["  runs ls", "  searches the files for x", "  ran  bash", "    | 1", "  ran  grep", "    | 2"]);
    // A server that says no beginning is followed as before.
    assert_eq!(said_of(json!([result("bash", true, "1")]), Value::Null)[..2], ["  ran  bash", "    | 1"]);
}

#[test]
fn na5_the_names_an_answer_gives_that_are_nowhere_are_said_once() {
    let folder = place("na5");
    let fake = Fake::default();
    let mut session = fake.open(&folder).unwrap();
    // The stand-in's own last words end every run after these.
    fake.0.borrow_mut().events = vec![json!({"kind": "model_output", "data": {"content": "It is `a_b`."}}),
                                      json!({"kind": "done", "data": {"final_text": "It is `a_b`.\n\nNamed in the answer: `a_b`", "named": ["a_b"]}})];
    session.typed("look");
    let said = fake.0.borrow().said.join("\n");
    assert_eq!((said.matches("It is `a_b`.").count(), said.matches("Named in the answer: `a_b`").count()), (1, 1), "{said}");
}

#[test]
fn co25_what_a_run_took_is_said_and_only_when_it_is_known() {
    let live = json!({"total": {"read": 5610, "written": 412}, "last": {"written_speed": 103.4}});
    assert!(said_of(json!([]), live).iter().any(|row| row == "  0 s; 5.6k tokens read, 412 written at 103 a second"));
    assert!(!said_of(json!([]), Value::Null).iter().any(|row| row.contains("tokens")));
}

#[test]
fn co26_the_tools_and_the_settings_are_listed() {
    let fake = Fake::default();
    let mut session = fake.open(&place("co26")).unwrap();
    assert_eq!(session.about()[0].0, "model", "a mode nobody said is not shown");
    session.typed("/tools");
    session.typed("/check pytest -q");
    session.typed("/status");
    assert_eq!(session.about()[0], ("mode", "daily".to_string()));
    let said = fake.0.borrow().said.clone();
    assert!(said.iter().any(|row| row == "  bash               runs a command in the copy") && said.iter().any(|row| row == "  odd                Does it") && !said.concat().contains('\u{1b}'), "{said:?}");
    let (shut, beside) = (said.iter().position(|row| row.contains(" bash ")).unwrap(), said.iter().position(|row| row.contains("web_search")).unwrap());
    assert!(shut < beside && said.iter().any(|row| row.starts_with("  check ") && row.ends_with("pytest -q")), "{said:?}");
}

#[test]
fn co30_the_copy_opens_in_the_explorer_after_a_yes_alone() {
    let fake = Fake::default();
    let mut session = fake.open(&place("co30")).unwrap();
    fake.0.borrow_mut().answers.push(false);
    session.typed("/open");
    assert!(fake.sent("/explore").is_empty(), "nothing opens without a yes");
    fake.0.borrow_mut().answers.push(true);
    session.typed("/open");
    assert_eq!(fake.sent("/explore").len(), 1);
    let said = fake.0.borrow().said.concat();
    assert!(said.contains("a file you open may run") && said.contains("Copy out what you want"), "{said}");
}

#[test]
fn ix1_the_folder_is_indexed_when_asked_and_followed_when_it_is() {
    let folder = place("ix1");
    let fake = Fake::default();
    let mut session = fake.open(&folder).unwrap();
    let said = |fake: &Fake| std::mem::take(&mut fake.0.borrow_mut().said).join("\n");
    let posted = |fake: &Fake| fake.sent("/index").iter().filter(|body| body.is_object()).count();
    let set = |fake: &Fake, index: Value| fake.0.borrow_mut().index = index;
    // An older server says nothing of it: neither do we.
    session.follow();
    assert!(!said(&fake).contains("Mycelium") && posted(&fake) == 0);
    // None: it is offered, never made without being asked.
    set(&fake, json!({"state": "none", "said": ""}));
    session.follow();
    assert!(said(&fake).contains("/index") && posted(&fake) == 0);
    session.typed("/index");
    assert!(said(&fake).contains("indexing this folder (reading its files)") && posted(&fake) == 1);
    // At work: how far, and no second pass.
    set(&fake, json!({"state": "working", "said": "now their \u{1b}[2Jmeaning"}));
    session.typed("/index");
    let shown = said(&fake);
    assert!(shown.contains("meaning") && !shown.contains('\u{1b}') && posted(&fake) == 1, "{shown}");
    // There: it follows the folder at each opening, and says how much can be searched.
    set(&fake, json!({"state": "ready", "files": 12, "said": ""}));
    session.follow();
    assert!(said(&fake).contains("up to date") && posted(&fake) == 2);
    session.typed("/index");
    assert!(said(&fake).contains("12 files") && posted(&fake) == 3);
    session.typed("/index forget");
    assert!(said(&fake).contains("is removed") && fake.sent("/index").iter().any(Value::is_null));
    // The person's own corpus is theirs: said, never touched.
    set(&fake, json!({"state": "yours", "files": 3, "corpus": "oo"}));
    session.follow();
    session.typed("/index");
    assert!(said(&fake).matches("your own corpus oo").count() == 2 && posted(&fake) == 3);
    // What went wrong is said, and asking again tries again.
    set(&fake, json!({"state": "failed", "said": "no file of this folder"}));
    session.typed("/index");
    assert!(said(&fake).contains("no file of this folder") && posted(&fake) == 4);
    session.follow();
    assert!(said(&fake).contains("no file of this folder") && posted(&fake) == 4);
    // What is written to the folder is read again by the index, where there is one.
    fake.0.borrow_mut().diff = json!({"diff_hash": "h", "entries": [{"path": "a.py", "kind": "modified", "binary": false}]});
    for (state, more) in [("ready", 1), ("none", 0), ("yours", 0)] {
        set(&fake, json!({"state": state}));
        fake.0.borrow_mut().answers = vec![true];
        let before = posted(&fake);
        session.typed("/apply");
        assert_eq!(posted(&fake) - before, more, "{state}: {}", said(&fake));
    }
}

const ROOST: &str = "/api/projects/p%201/documents";

/// A document as the server shows one: two sections, `written` or not.
fn roost(written: bool) -> Value {
    let source = |said: &str, lost: bool| json!({"file": "bats.md", "first": 3, "last": 4, "page": null, "said": said, "lost": lost});
    let blocks = if written {
        json!({"b3": {"sentences": [{"text": "The colony fell.", "own": "", "supports": [source("The colony fell.", false)], "differs": []},
                                    {"text": "It held 60 animals.\u{1b}[2J", "own": "", "supports": [source("It held 54 animals.\u{1b}[2J", false)],
                                     "differs": [{"kind": "number", "statement": "60", "sentence": "54"}]}]},
               "b4": {"sentences": [{"text": "It held 54 animals.", "own": "", "supports": [], "differs": []},
                                    {"text": "It moved.", "own": "", "supports": [source("It moved north.", true)], "differs": []}]},
               "b5": {"sentences": [{"text": "Third.", "own": "", "supports": [], "differs": []}]}, "b6": {"sentences": [{"text": "Last.", "own": "", "supports": [], "differs": []}]}})
    } else {
        json!({})
    };
    let held = |name: &str| if written { json!([name]) } else { json!([]) };
    json!({"id": "d1", "title": "Bats", "revision": 7, "order": ["s2", "s1"], "numbers": {"s1": "1", "s2": "1.1", "s3": "1.2", "s4": "2"},
           "document": {"title": "The bats: ../a roost", "brief": "", "roots": if written { json!(["s1", "s4"]) } else { json!([]) },
                        "sections": {"s1": {"title": "Where", "children": ["s2", "s3"], "blocks": held("b3")}, "s3": {"title": "Third", "children": [], "blocks": held("b5")},
                                     "s4": {"title": "Last", "children": [], "blocks": held("b6")}, "s2": {"title": "Counts\u{1b}[2J", "children": [], "blocks": held("b4")}},
                        "blocks": blocks},
           "states": {"b3": ["sourced", "differs"], "b4": ["bare", "lost"], "b5": ["bare"], "b6": ["bare"]}})
}

fn writing(fake: &Fake) {
    let mut planned = roost(false);
    planned["document"]["roots"] = json!(["s1"]);
    let mut told = fake.0.borrow_mut();
    told.desk = json!({"/api/projects": [{"id": "p 0", "name": "Roost"}, {"id": "p 1", "name": "Roost north"}],
                       ROOST: [{"id": "d1", "title": "Bats"}],
                       format!("POST {ROOST}"): {"id": "d1"},
                       format!("{ROOST}/d1"): roost(false),
                       format!("POST {ROOST}/d1/change"): planned,
                       format!("POST {ROOST}/d1/sources"): roost(true),
                       format!("{ROOST}/d1/clashes"): {"clashes": [{"here": ["b4", 0], "there": ["b3", 1], "differs": []}], "whole": false},
                       format!("{ROOST}/d1/page"): "# Bats\n"});
    told.jobs = vec![json!({"kind": "plan", "state": "running", "section": "", "reports": {}}),
                     json!({"kind": "plan", "state": "done", "section": "", "reports": {}, "operations": [{"op": "add_section", "title": "Where"}, {"op": "add_section", "in": "@1", "title": "Counts"}]}),
                     json!({"kind": "write", "state": "running", "section": "s2", "done": 0, "total": 2, "reports": {}}),
                     json!({"kind": "write", "state": "done", "section": "", "done": 2, "total": 2, "unread": 1,
                            "reports": {"s1": {"said": "", "sourced": 1, "differs": 1}, "s2": {"said": "no_answer", "silent": ["How many?"]}}})];
}

/// A session whose model is chosen.
fn by(fake: &Fake, folder: &Path) -> Session<Fake, Fake> {
    let (mut session, _) = Session::open(fake.clone(), fake.clone(), folder.into(), &[], "m".into(), Arc::default()).unwrap();
    session.pause = Duration::ZERO;
    session
}

#[test]
fn wl1_a_long_document_is_planned_written_checked_and_saved_only_after_a_yes() {
    let folder = place("wl1");
    let fake = Fake::default();
    writing(&fake);
    let mut session = by(&fake, &folder);
    let said = |fake: &Fake| std::mem::take(&mut fake.0.borrow_mut().said).join("\n");
    fake.0.borrow_mut().answers = vec![true, true];
    session.typed("/write roost NORTH: The bats of the north");
    let shown = said(&fake);
    // The project whose name is the longest that fits, its id as one part of a path.
    assert_eq!(fake.sent("/documents"), [json!({"title": "The bats of the north", "brief": "The bats of the north"})]);
    assert_eq!((fake.sent("/d1/plan"), fake.sent("/d1/write")), (vec![json!({"model": "m"})], vec![json!({"model": "m"})]), "{shown}");
    assert_eq!(fake.sent("/d1/change")[0]["operations"].as_array().unwrap().len(), 2);
    assert_eq!(fake.sent("/d1/change")[0]["revision"], 7);
    for part in ["Write it so?", "1/2  1.1 Counts", "  1 Where: 1 sourced, 1 to check", "\n    not written; the files do not answer: How many?", "1 file(s) of the project are not indexed",
                 // Each sentence that does not stand, in reading order: what is written, and what the source says.
                 "1  written: It held 60 animals.", "source:  It held 54 animals.", "[bats.md:3-4]", "written \"60\", source \"54\"",
                 "1.1  written: It held 54 animals.\n      source:  none", "source:  It moved north. [bats.md:3-4] (no longer there)",
                 "says it two ways: It held 60 animals.", "and: It held 54 animals.", "too long to have been compared"] {
        assert!(shown.contains(part), "{part:?} is not in\n{shown}");
    }
    let numbers: Vec<_> = shown.lines().filter_map(|line| line.split_once("  written: ")).map(|(number, _)| number).collect();
    assert_eq!(numbers, ["1", "1.1", "1.1", "1.2", "2"], "in reading order: {shown}");
    assert!(!shown.contains("written: The colony fell.") && !shown.contains('\u{1b}'), "{shown}");
    assert_eq!(std::fs::read_to_string(folder.join("The bats a roost.md")).unwrap(), "# Bats\n");
    assert!(shown.contains("Saved as The bats a roost.md"), "{shown}");
    // Again, a file being there: another name, the first left as it is.
    std::fs::write(folder.join("The bats a roost.md"), "mine").unwrap();
    fake.0.borrow_mut().desk[format!("{ROOST}/d1")] = roost(true);
    fake.0.borrow_mut().answers = vec![true];
    session.typed("/write 2 1");
    assert_eq!(std::fs::read_to_string(folder.join("The bats a roost.md")).unwrap(), "mine");
    assert!(folder.join("The bats a roost 2.md").exists() && fake.sent("/d1/write").len() == 1, "{}", said(&fake));
    // A no writes nothing.
    fake.0.borrow_mut().answers = vec![false];
    session.typed("/write 2 1");
    assert!(std::fs::read_dir(&folder).unwrap().count() == 2 && said(&fake).contains("kept in the project"));
}

#[test]
fn wl5_files_not_indexed_are_indexed_first_after_a_yes() {
    let folder = place("wl5");
    let files = ROOST.replace("/documents", "/files");
    let open = |all: bool| {
        let fake = Fake::default();
        writing(&fake);
        fake.0.borrow_mut().desk[format!("POST {files}/f2/index")] = json!({"status": "ok", "mycelium": ["its links\u{1b}"]});
        fake.0.borrow_mut().desk[&files] = json!([{"id": "f 1", "filename": "bats.md", "indexed": false}, {"id": "f2", "filename": "old.md", "indexed": !all},
                                                  {"id": "f3", "filename": "odd\u{1b}.bin", "indexed": false}]);
        fake
    };
    let said = |fake: &Fake| std::mem::take(&mut fake.0.borrow_mut().said).join("\n");
    // Asked before a plan is made of nothing; one that cannot be indexed is named, and the rest goes on.
    let fake = open(true);
    fake.0.borrow_mut().refuses = format!("{files}/f3/index");
    fake.0.borrow_mut().answers = vec![true, true, true];
    by(&fake, &folder).typed("/write roost NORTH: The bats of the north");
    let shown = said(&fake);
    assert!(shown.contains("3 of the project's 3 file(s) are not indexed") && shown.contains("odd") && !shown.contains('\u{1b}'), "{shown}");
    let asked: Vec<String> = fake.0.borrow().asked.iter().map(|(path, _)| path.clone()).filter(|path| path.ends_with("/index") || path.ends_with("/plan")).collect();
    assert_eq!(asked, [format!("{files}/f%201/index"), format!("{files}/f2/index"), format!("{files}/f3/index"), format!("{ROOST}/d1/plan")], "{shown}");
    assert!(shown.contains("HTTP 409") && shown.contains("Saved as"), "{shown}");
    assert!(shown.contains("indexed old.md, but its Mycelium was not given: its links") && shown.contains("indexed bats.md\n"), "{shown}");
    // A no: nothing is planned where nothing could be read, and it goes on with what can be.
    for all in [true, false] {
        let fake = open(all);
        fake.0.borrow_mut().answers = vec![false, true, true];
        by(&fake, &folder).typed("/write roost NORTH: The bats of the north");
        assert_eq!((fake.sent("/index").len(), fake.sent("/d1/plan").len()), (0, usize::from(!all)), "{}", said(&fake));
    }
    // None could be indexed: nothing is planned either.
    let fake = open(true);
    fake.0.borrow_mut().desk[&files] = json!([{"id": "f3", "filename": "odd.bin", "indexed": false}]);
    fake.0.borrow_mut().refuses = format!("{files}/f3/index");
    fake.0.borrow_mut().answers = vec![true, true];
    by(&fake, &folder).typed("/write roost NORTH: The bats of the north");
    assert_eq!((fake.sent("/index").len(), fake.sent("/d1/plan").len()), (1, 0));
    // Ctrl+C while the first is read ends it there, and nothing is planned.
    let (fake, stop) = (open(true), Arc::new(AtomicBool::new(false)));
    let (mut session, _) = Session::open(fake.clone(), fake.clone(), place("wl5b").to_path_buf(), &[], "m".into(), stop.clone()).unwrap();
    fake.0.borrow_mut().answers = vec![true, true, true];
    fake.0.borrow_mut().stops = Some(stop);
    session.typed("/write roost NORTH: The bats of the north");
    let shown = said(&fake);
    assert!(shown.contains("Stopped: the files indexed so far stay so."), "{shown}");
    assert_eq!((fake.sent("/index").len(), fake.sent("/d1/plan").len()), (1, 0), "{shown}");
}

#[test]
fn wl2_a_long_document_is_not_begun_without_what_it_needs() {
    let folder = place("wl2");
    let fake = Fake::default();
    fake.0.borrow_mut().desk = json!({"/api/projects": []});
    let mut session = fake.open(&folder).unwrap();
    let said = |fake: &Fake| std::mem::take(&mut fake.0.borrow_mut().said).join("\n");
    session.typed("/write");
    assert!(said(&fake).contains("no project yet"));
    writing(&fake);
    session.typed("/write");
    let shown = said(&fake);
    assert!(shown.contains("Roost north") && shown.contains("/write PROJECT: WHAT"), "{shown}");
    session.typed("/write Roosting: x");
    assert!(said(&fake).contains("No project goes by that name"));
    session.typed("/write Roost north");
    assert!(said(&fake).contains("Bats"));
    // Nobody is chosen to write: said before a document is made.
    session.typed("/write Roost north: x");
    assert!(said(&fake).contains("Choose who writes") && fake.sent("/documents").is_empty());
    // A plan refused, then none given: nothing written, nothing asked about saving.
    let mut session = by(&fake, &folder);
    fake.0.borrow_mut().answers = vec![false];
    session.typed("/write Roost north: x");
    assert!(said(&fake).contains("Nothing was written") && fake.sent("/d1/change").is_empty() && fake.sent("/d1/write").is_empty());
    fake.0.borrow_mut().jobs = vec![json!({"state": "failed", "said": "the model is not there", "operations": []})];
    session.typed("/write Roost north: x");
    assert!(said(&fake).contains("No plan was made: the model is not there") && std::fs::read_dir(&folder).unwrap().count() == 0);
}

#[test]
fn wl3_ctrl_c_stops_the_writing_and_what_was_written_is_shown() {
    let folder = place("wl3");
    let fake = Fake::default();
    writing(&fake);
    let stop = Arc::new(AtomicBool::new(false));
    let (mut session, _) = Session::open(fake.clone(), fake.clone(), folder.to_path_buf(), &[], "m".into(), stop.clone()).unwrap();
    session.pause = Duration::ZERO;
    half(&fake);
    let jobs = vec![json!({"state": "running", "section": "s2", "total": 2}), json!({"state": "running", "section": "s2", "total": 2}),
                    json!({"state": "stopped", "section": "", "reports": {}})];
    // One of before, that nothing heard, is not for this one.
    stop.store(true, std::sync::atomic::Ordering::SeqCst);
    fake.0.borrow_mut().jobs = jobs.clone();
    fake.0.borrow_mut().answers = vec![true, false];
    session.typed("/write 2 1");
    assert!(fake.sent("/d1/stop").is_empty(), "{}", fake.0.borrow().said.join("\n"));
    // While it writes.
    fake.0.borrow_mut().jobs = jobs;
    fake.0.borrow_mut().stops = Some(stop.clone());
    fake.0.borrow_mut().answers = vec![true, false];
    session.typed("/write 2 1");
    let shown = fake.0.borrow().said.join("\n");
    assert_eq!(fake.sent("/d1/stop").len(), 1, "{shown}");
    assert!(shown.contains("It stopped before its end: it was stopped") && shown.contains("Checked by rules"), "{shown}");
}

/// The document planned, its sections empty.
fn half(fake: &Fake) {
    let mut half = roost(false);
    half["document"]["roots"] = json!(["s1"]);
    fake.0.borrow_mut().desk[format!("{ROOST}/d1")] = half;
}

#[test]
fn wl4_what_goes_wrong_is_said_and_nothing_is_taken_for_another() {
    let folder = place("wl4");
    let fake = Fake::default();
    writing(&fake);
    let mut session = by(&fake, &folder);
    let said = |fake: &Fake| std::mem::take(&mut fake.0.borrow_mut().said).join("\n");
    // Two projects of one name: neither is taken; the number tells them apart.
    fake.0.borrow_mut().desk["/api/projects"] = json!([{"id": "p 0", "name": "Roost"}, {"id": "p 1", "name": "roost"}]);
    session.typed("/write Roost: x");
    assert!(said(&fake).contains("more than one") && fake.sent("/documents").is_empty());
    // One opened by its number is named, and its empty sections are written after a yes alone.
    half(&fake);
    fake.0.borrow_mut().answers = vec![false, false];
    session.typed("/write 2 1");
    let shown = said(&fake);
    assert!(shown.contains("The bats: ../a roost\n") && shown.contains("Write its 2 empty section(s)?") && fake.sent("/d1/write").is_empty(), "{shown}");
    // The desk took up another document; then an answer that does not come.
    fake.0.borrow_mut().jobs = vec![Value::Null];
    fake.0.borrow_mut().answers = vec![true, false];
    session.typed("/write 2 1");
    let shown = said(&fake);
    assert!(shown.contains("can no longer be followed") && shown.contains("Checked by rules") && !shown.contains("before its end"), "{shown}");
    fake.0.borrow_mut().jobs = vec![json!("lost")];
    fake.0.borrow_mut().answers = vec![true];
    session.typed("/write 2 1");
    assert!(said(&fake).contains("The server may still be writing"));
    // Sources that could not be read, and a comparison that failed, are said: the text is still offered.
    writing(&fake);
    let mut written = roost(true);
    written["found"] = json!({"unread": ["bats.md"]});
    written["document"]["title"] = json!("-rf");
    {
        let mut told = fake.0.borrow_mut();
        told.desk[format!("{ROOST}/d1")] = written.clone();
        told.desk[format!("POST {ROOST}/d1/sources")] = written;
        told.desk.as_object_mut().unwrap().remove(&format!("{ROOST}/d1/clashes"));
        told.answers = vec![true];
    }
    session.typed("/write 2 1");
    let shown = said(&fake);
    assert!(shown.contains("1 of its source files could not be read") && shown.contains("could not be compared with itself: HTTP 404"), "{shown}");
    assert!(folder.join("rf.md").exists() && !folder.join("-rf.md").exists(), "a file's name taken for an option: {shown}");
    // Changed elsewhere since it was checked: what would be saved is not what was shown.
    fake.0.borrow_mut().desk["revision"] = json!(8);
    session.typed("/write 2 1");
    assert!(said(&fake).contains("changed elsewhere") && std::fs::read_dir(&folder).unwrap().count() == 1);
}
