//! The contracts of `tests/test_oo_code_impact_contracts.py`, over the Rust session and a real shell.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::Duration;

use oo_code::api::{Answer, Api};
use oo_code::contract;
use oo_code::session::{Screen, Session};
use serde_json::{json, Value};

const CHECK: &str = "grep -rq 'a + b' .";

#[derive(Default)]
struct Told {
    place: PathBuf,
    /// The agent's work, one list of files a run.
    runs: Vec<Vec<(&'static str, &'static str)>>,
    asked: Vec<Value>,
    said: Vec<String>,
}

#[derive(Clone, Default)]
struct Fake(Rc<RefCell<Told>>);

impl Api for Fake {
    fn get(&self, path: &str) -> Answer {
        Ok(if path == "/api/agent/status" { json!({"running": false, "rounds": 1, "stop_reason": "done"}) }
           else { json!({"entries": [{"path": "p/add.py", "kind": "modified"}]}) })
    }

    fn post(&self, path: &str, body: Value) -> Answer {
        let mut told = self.0.borrow_mut();
        let place = told.place.clone();
        if path == "/api/agent/run" {
            told.asked.push(body.clone());
            if !told.runs.is_empty() {
                for (name, words) in told.runs.remove(0) {
                    std::fs::write(place.join("p").join(name), words).unwrap();
                }
            }
        }
        if path == "/api/sandbox/execute" {
            let command = body["arguments"]["command"].as_str().unwrap();
            let done = Command::new("bash").args(["-c", command]).current_dir(place).output().unwrap();
            return Ok(json!({"result": String::from_utf8_lossy(&done.stdout)}));
        }
        Ok(json!({"session_id": "s1", "id": "c1"}))
    }

    fn delete(&self, _path: &str) -> Answer {
        Ok(Value::Null)
    }

    fn events(&self) -> Receiver<Value> {
        let (send, receive) = channel();
        send.send(json!({"kind": "done", "data": {"final_text": "It is fixed."}})).unwrap();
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
    fn confirm(&mut self, _question: &str) -> bool {
        false
    }
}

impl Fake {
    fn rows(&self) -> Vec<String> {
        self.0.borrow().said.iter().filter(|row| row.starts_with("Held: ") || row.starts_with("Not observed: "))
            .cloned().collect()
    }
}

fn open(name: &str, runs: Vec<Vec<(&'static str, &'static str)>>, check: &str) -> (Session<Fake, Fake>, Fake) {
    let place = std::env::temp_dir().join(format!("oo_contract_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&place);
    std::fs::create_dir_all(place.join("p")).unwrap();
    for (file, words) in [("add.py", "a - b\n"), ("notes.md", "Adds.\n"), ("mine.txt", "mine\n")] {
        std::fs::write(place.join("p").join(file), words).unwrap();
    }
    let fake = Fake::default();
    (fake.0.borrow_mut().place, fake.0.borrow_mut().runs) = (place.clone(), runs);
    let stop = Arc::new(AtomicBool::new(false));
    let (mut session, _) =
        Session::open(fake.clone(), fake.clone(), Path::new(&place).join("p"), &[], String::new(), stop).unwrap();
    (session.pause, session.check) = (Duration::ZERO, check.into());
    (session, fake)
}

#[test]
fn im1_im2_what_the_check_saw() {
    let (mut session, fake) = open("im1", vec![vec![("add.py", "a + b\n")]], CHECK);
    session.work("Fix it").unwrap();
    assert_eq!(fake.rows(), ["Held: the check fails without this change, and passes with it."]);
    let (mut session, fake) = open("im1b", vec![vec![("add.py", "a + b\n")]], "test -f add.py");
    session.work("Fix it").unwrap();
    assert!(fake.rows()[0].starts_with("Not observed: the check passes without this change too"));
    let (mut session, fake) = open("im1c", Vec::new(), "true");
    session.work("Fix it").unwrap();
    assert_eq!(fake.rows(), ["Not observed: this task changed no file."]);
    let (mut session, fake) = open("im2", vec![vec![("add.py", "a + b\n"), ("notes.md", "New.\n")]], CHECK);
    session.work("Fix it").unwrap();
    assert_eq!(fake.rows()[1], "Not observed: the check passes without the change to: notes.md");
}

#[test]
fn im4_what_must_stay_stays() {
    for (name, check) in [("im4", CHECK), ("im4b", "")] {
        let runs = vec![vec![("add.py", "a + b\n"), ("mine.txt", "yours\n")], vec![("mine.txt", "mine\n")]];
        let (mut session, fake) = open(name, runs, check);
        session.typed("/keep *.txt");
        assert_eq!(session.work("Fix it"), Ok("done".into()));
        let asked = fake.0.borrow().asked.clone();
        assert_eq!(asked.len(), 2);
        let last = asked[1]["documents"].as_array().unwrap().last().unwrap().to_string();
        assert!(last.contains("mine.txt") && last.contains("must stay as they are"), "{last}");
        assert_eq!(fake.rows()[0], "Held: stayed as it was: *.txt");
    }
    let (mut session, fake) = open("im4c", vec![vec![("mine.txt", "yours\n")]], "");
    session.typed("/keep nope.txt");
    session.typed("/keep mine.txt");
    assert!(fake.0.borrow().said.contains(&"Not held: nope.txt: nothing in the copy has this name".to_string()));
    assert_eq!(session.work("Fix it"), Ok("check_failed".into()));
    assert!(fake.rows().is_empty());
    assert_eq!(session.work("Another"), Ok("check_failed".into()), "what a failed task moved is no new start");
}

#[test]
fn im5_im7_nothing_unseen_is_held_and_the_next_task_is_told() {
    let (mut session, fake) = open("im5", vec![vec![("add.py", "a + b\n")]], "");
    session.typed("Fix it");
    assert!(fake.rows().len() == 1 && fake.rows()[0].contains("no check is set"));
    session.typed("/check test -f add.py");
    session.typed("And then");
    session.typed("Last");
    let told = fake.0.borrow().asked[2]["documents"][0]["content"].to_string();
    assert!(told.contains("Looked at after this answer:\\nNot observed: this task changed no file."), "{told}");
    session.typed("/contract");
    fake.0.borrow_mut().said.clear();
    session.typed("Again");
    assert!(fake.rows().is_empty());
}

#[test]
fn im5_what_did_not_end_compared_nothing() {
    assert!(contract::found("oo-contract\tseen\t\n").is_none());
    assert!(contract::found("oo-contract\tnothing_kept\t\noo-contract-ended\n").is_none());
    assert_eq!(contract::found("oo-contract\tblind\ta.py\noo-contract-ended\n").unwrap().len(), 1);
    assert!(contract::rows(None)[0].starts_with("Not observed: "));
    let many: contract::Found =
        (0..9).map(|n| ("blind".into(), format!("{n}.py"))).chain([("more:blind".into(), "4".into())]).collect();
    assert_eq!(contract::rows(Some(many)),
               ["Not observed: the check passes without the change to: 0.py, 1.py, 2.py, 3.py, 4.py, 5.py and 7 more"]);
}

/// The level asked for travels with the task, and none travels when none was asked for.
#[test]
fn tb7_the_level_of_thought_travels_with_the_task() {
    let (mut session, fake) = open("think", vec![vec![], vec![]], "");
    session.run("Do it", false, None).unwrap();
    session.think = "low".into();
    session.run("Do it", false, None).unwrap();
    let told = fake.0.borrow();
    assert_eq!((told.asked[0].get("think"), told.asked[1]["think"].as_str()), (None, Some("low")));
}

/// A skill is given to the one task it was named for, and none to the next.
#[test]
fn cs5_one_task_has_its_skill() {
    let (mut session, fake) = open("skill", vec![vec![], vec![], vec![]], "");
    for line in ["/skill fix-bug", "/skill fix-bug The total is wrong", "And now this", "/skill review /go"] {
        session.typed(line);
    }
    let told = fake.0.borrow();
    let given: Vec<_> = told.asked.iter().map(|one| (one["task"].as_str(), one.get("skill").and_then(Value::as_str))).collect();
    assert_eq!(given, [(Some("The total is wrong"), Some("fix-bug")), (Some("And now this"), None), (Some("/go"), Some("review"))]);
}
