//! The shared terminal: what runs, on which answer, and what goes back. Only harmless commands, in a folder of its own.

use std::cell::Cell;
use std::fs;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use oo_code::terminal::{handle, serve, Person};
use serde_json::{json, Value};

/// Answers from a list; "code" types the code the question shows.
struct Fake {
    answers: Vec<&'static str>,
    said: Vec<String>,
}

impl Person for Fake {
    fn say(&mut self, text: &str) {
        self.said.push(text.to_string());
    }

    fn answer(&mut self, question: &str) -> String {
        self.said.push(question.to_string());
        let next = if self.answers.is_empty() { "" } else { self.answers.remove(0) };
        if next == "code" {
            question.chars().filter(char::is_ascii_digit).collect()
        } else {
            next.to_string()
        }
    }
}

fn place(name: &str) -> PathBuf {
    let at = std::env::temp_dir().join(format!("oo_terminal_{}_{name}", std::process::id()));
    let _ = fs::remove_dir_all(&at);
    fs::create_dir_all(&at).unwrap();
    at
}

fn ask(at: &PathBuf, command: &str, answers: &[&'static str]) -> (Value, Vec<String>) {
    let mut person = Fake { answers: answers.to_vec(), said: Vec::new() };
    let said = handle(command, at, at, &mut person, &AtomicBool::new(false), &|| false);
    (said, person.said)
}

#[test]
fn tm5_nothing_runs_without_the_right_answer() {
    let at = place("tm5");
    fs::write(at.join("a"), "words\n").unwrap();
    assert_eq!(ask(&at, "cat a", &["y", "y"]).0,
               json!({"ran": true, "ended": "exit code 0", "output": "words\n", "withheld": false}));
    assert_eq!(ask(&at, "cat a", &["y", "n"]).0["output"], "", "the output is a second answer");
    for answers in [&[][..], &["n"], &["code"]] {
        assert_eq!(ask(&at, "cat a", answers).0["ran"], false);
    }
    for answers in [&["y"][..], &["yes"], &[""], &["12345"]] {
        assert_eq!(ask(&at, "touch b", answers).0["ran"], false, "{answers:?}");
    }
    assert!(!at.join("b").exists());
    assert_eq!(ask(&at, "touch b", &["code"]).0["ran"], true);
    assert!(at.join("b").exists());
    let (said, shown) = ask(&at, "touch c\u{202e}", &["code", "y"]);
    assert_eq!(said["ran"], false);
    assert!(shown.iter().any(|row| row.contains("\\u{202e}")), "{shown:?}");
}

#[test]
fn tm6_what_was_agreed_to_is_what_runs() {
    let at = place("tm6");
    let mut person = Fake { answers: vec!["code"], said: Vec::new() };
    let said = handle("touch d", &at, &at, &mut person, &AtomicBool::new(false), &|| true);
    assert_eq!((said["ran"].as_bool(), at.join("d").exists()), (Some(false), false), "the asker had left");
    fs::write(at.join("e"), "1").unwrap();
    let (first, there) = (Cell::new(true), at.join("e"));
    let said = handle("rm e", &at, &at, &mut Fake { answers: vec!["code"], said: Vec::new() }, &AtomicBool::new(false),
                      &|| { if first.replace(false) { fs::write(&there, "more than before").unwrap(); } false });
    assert_eq!((said["ran"].as_bool(), there.exists()), (Some(false), true));
}

#[test]
fn tm7_a_command_has_no_terminal_no_variable_and_leaves_nothing() {
    let at = place("tm7");
    std::env::set_var("OO_TEST_SECRET", "hush");
    fs::write(at.join("a.sh"), "env; (read x < /dev/tty) 2>/dev/null && echo asked; sleep 30 &\nhead -c 200000 /dev/zero | tr '\\0' a")
        .unwrap();
    let begun = std::time::Instant::now();
    let (said, _) = ask(&at, "sh a.sh", &["code", "y"]);
    let output = said["output"].as_str().unwrap();
    assert!(!output.contains("hush") && !output.contains("asked"), "{}", &output[..200]);
    assert!(output.contains("more bytes not kept") && output.len() < 70_000);
    assert!(begun.elapsed() < Duration::from_secs(10));
}

#[test]
fn tm8_the_door_is_the_user_s_own_and_opened_once() {
    let at = place("tm8");
    let (door, stop) = (at.join("door"), Arc::new(AtomicBool::new(false)));
    let (inside, raised, folder) = (door.clone(), stop.clone(), at.clone());
    let window = thread::spawn(move || {
        let mut person = Fake { answers: vec!["y", "y"], said: Vec::new() };
        serve(&inside, &folder, &folder, &mut person, &raised)
    });
    let mut stream = (0..100).find_map(|_| {
        thread::sleep(Duration::from_millis(20));
        UnixStream::connect(door.join("terminal.sock")).ok()
    }).unwrap();
    stream.write_all(b"{\"command\": \"echo hello\"}\n").unwrap();
    let mut said = String::new();
    stream.read_to_string(&mut said).unwrap();
    assert_eq!(serde_json::from_str::<Value>(&said).unwrap()["output"], "hello\n");
    let mut other = Fake { answers: Vec::new(), said: Vec::new() };
    assert!(serve(&door, &at, &at, &mut other, &AtomicBool::new(true)).unwrap_err().contains("already shared"));
    stop.store(true, Ordering::SeqCst);
    window.join().unwrap().unwrap();
    assert!(!door.join("terminal.sock").exists());
    let open = at.join("open");
    fs::create_dir(&open).unwrap();
    fs::set_permissions(&open, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    assert!(serve(&open, &at, &at, &mut other, &AtomicBool::new(true)).is_err());
}

#[test]
fn tm11_what_leaves_its_group_ends_too_and_an_unseen_letter_is_shown() {
    let at = place("tm11");
    let lasts = format!("33.{}", std::process::id());
    fs::write(at.join("b.sh"), format!("setsid sh -c 'sleep {lasts}; true' &\necho gone")).unwrap();
    let begun = std::time::Instant::now();
    assert_eq!(ask(&at, "sh b.sh", &["code", "y"]).0["output"], "gone\n");
    assert!(begun.elapsed() < Duration::from_secs(10), "the window waits for what was left behind");
    let alive = fs::read_dir("/proc").unwrap().flatten()
        .filter_map(|entry| fs::read(entry.path().join("cmdline")).ok())
        .filter(|line| String::from_utf8_lossy(line).contains(&lasts)).count();
    assert_eq!(alive, 0, "something still runs behind the answer");
    assert!(ask(&at, "cat a\u{3164}b", &[]).1.iter().any(|row| row.contains("\\u{3164}")));
}
