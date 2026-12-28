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
use oo_code::session::{Screen, Session, REPAIRS};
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
    commands: Vec<String>,
    /// What a run left, and whether the conversation it goes on in has the workspace.
    left: Value,
    bound: bool,
    /// Raised while a check runs, as Ctrl+C does.
    stops: Option<Arc<AtomicBool>>,
    /// What the server says of the copy: nothing, by default, as an older one.
    lasts: Value,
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
            return Ok(json!({"running": running, "rounds": 1, "stop_reason": ended}));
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
            _ if path.ends_with("/apply") => json!({"applied": [{}], "deleted": [], "refused": []}),
            _ => json!({"copied_files": 2}),
        })
    }

    fn delete(&self, path: &str) -> Answer {
        self.0.borrow_mut().asked.push((format!("DELETE {path}"), Value::Null));
        Ok(Value::Null)
    }

    fn events(&self) -> Receiver<Value> {
        let (send, receive) = channel();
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

fn place(name: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("oo_code_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).unwrap();
    path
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
        Session::open(fake.clone(), fake.clone(), place("co16b"), &[], String::new(), stop.clone()).unwrap();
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
    let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
    let said = oo_code::api::Http::new(&format!("http://{free}"), Duration::from_secs(5)).get("/x").unwrap_err();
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
