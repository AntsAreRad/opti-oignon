//! The shared terminal: a window the person opens, where an agent's commands wait for them.
//!
//! The window decides, whoever asks: each command is read (`review`), shown whole with what it would do, and run only
//! on an answer typed here. What it wrote goes back to the model on a second answer. Closing the window ends it all.

use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use rustix::process::{getpid, getuid, kill_process, kill_process_group, set_child_subreaper, waitpid, Pid, Signal,
                      WaitOptions};
use serde_json::{json, Value};

use crate::review::{review, Level};
use crate::show;

/// The longest question read, and the most of an output that is kept.
const ASKED: usize = 64 * 1024;
const KEPT: usize = 64 * 1024;
const LASTS: Duration = Duration::from_secs(120);
const PAUSE: Duration = Duration::from_millis(50);

/// The person at the window.
pub trait Person {
    fn say(&mut self, text: &str);
    /// What they typed; nothing when they gave no answer.
    fn answer(&mut self, question: &str) -> String;
}

/// Four digits no one can type before having read them.
fn code() -> Result<String, String> {
    let mut bytes = [0u8; 2];
    fs::File::open("/dev/urandom").and_then(|mut file| file.read_exact(&mut bytes)).map_err(|why| why.to_string())?;
    Ok(format!("{:04}", u16::from_le_bytes(bytes) % 10_000))
}

fn refused(why: &str) -> Value {
    json!({"ran": false, "why": why})
}

/// One command, from its reading to its answer. `gone` says whether the one who asked has left.
pub fn handle(command: &str, here: &Path, home: &Path, person: &mut dyn Person, stop: &AtomicBool,
              gone: &dyn Fn() -> bool) -> Value {
    let read = review(command, here);
    person.say("");
    person.say("The agent asks to run, on this machine:");
    // Escaped, so that nothing in it can move or hide a part of the line.
    person.say(&format!("  {}", command.chars().map(|c| if c == ' ' || c.is_ascii_graphic() || (c.is_alphanumeric() && !show::hidden(c)) {
        c.to_string()
    } else {
        c.escape_unicode().to_string()
    }).collect::<String>()));
    for row in read.reasons.iter().map(|why| format!("  ! {why}")).chain(read.targets.iter().map(|at| format!("  > {at}"))) {
        person.say(&show::line(&row));
    }
    let agreed = match read.level {
        Level::Refused => {
            person.say("Refused: it was not run. You can type it yourself in another window.");
            return refused(&format!("refused by the terminal: {}", read.reasons.join("; ")));
        }
        Level::Plain => matches!(person.answer("Run it? [y/N] ").as_str(), "y" | "Y" | "yes"),
        Level::Strict => {
            let Ok(code) = code() else { return refused("the terminal could not ask") };
            person.answer(&format!("To run it, type {code}; anything else refuses: ")) == code
        }
    };
    if !agreed {
        person.say("Not run.");
        return refused("the user did not allow it");
    }
    if gone() || stop.load(Ordering::SeqCst) {
        person.say("Not run: the agent has stopped asking.");
        return refused("the run had stopped");
    }
    // The files may have changed while the question was open: what was agreed to is what runs.
    let again = review(command, here);
    if (again.level, &again.reasons, &again.targets) != (read.level, &read.reasons, &read.targets) {
        person.say("Not run: what it would do changed while you were reading.");
        return refused("what it would do changed before the answer");
    }
    let (ended, output) = match run(command, here, home, stop) {
        Ok(done) => done,
        Err(why) => return refused(&format!("it could not be started: {why}")),
    };
    for row in output.lines() {
        person.say(&format!("  {row}"));
    }
    person.say(&format!("[{ended}]"));
    let shared = output.is_empty()
        || matches!(person.answer("Give this output to the model? [y/N] ").as_str(), "y" | "Y" | "yes");
    json!({"ran": true, "ended": ended, "output": if shared { output.as_str() } else { "" }, "withheld": !shared})
}

/// One command at a time: what it leaves behind is told by being this window's child.
static RUNNING: Mutex<()> = Mutex::new(());

/// The processes whose parent is this window.
fn children() -> Vec<Pid> {
    let own = getpid().as_raw_nonzero().to_string();
    fs::read_dir("/proc").into_iter().flatten().flatten().filter_map(|entry| {
        let pid: i32 = entry.file_name().to_str()?.parse().ok()?;
        let stat = fs::read_to_string(entry.path().join("stat")).ok()?;
        // Its name, between brackets, may hold anything: the state and the parent follow the last one.
        (stat.rsplit_once(')')?.1.split_whitespace().nth(1)? == own).then(|| Pid::from_raw(pid)).flatten()
    }).collect()
}

/// End all that the command left running, in its group or out of it: an orphan becomes this window's child.
fn end_all() {
    let begun = Instant::now();
    while begun.elapsed() < Duration::from_secs(5) {
        let left = children();
        if left.is_empty() {
            return;
        }
        for pid in left {
            let _ = kill_process(pid, Signal::KILL);
            let _ = waitpid(Some(pid), WaitOptions::NOHANG);
        }
        thread::sleep(Duration::from_millis(5));
    }
}

/// Run `command` from `here`, with no terminal to ask a password on and no variable of the window's own.
fn run(command: &str, here: &Path, home: &Path, stop: &AtomicBool) -> Result<(String, String), String> {
    let _one = RUNNING.lock().unwrap_or_else(|held| held.into_inner());
    set_child_subreaper(Some(getpid())).map_err(|why| why.to_string())?;
    let mut child = Command::new("/usr/bin/setsid")
        .args(["/bin/sh", "-c", command])
        .current_dir(here)
        .env_clear()
        .envs([("PATH", "/usr/bin:/bin:/usr/local/bin"), ("LANG", "C.UTF-8"), ("TERM", "dumb")])
        .env("HOME", home)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|why| why.to_string())?;
    let group = Pid::from_child(&child);
    let pipes: [Option<Box<dyn Read + Send>>; 2] =
        [child.stdout.take().map(|pipe| Box::new(pipe) as _), child.stderr.take().map(|pipe| Box::new(pipe) as _)];
    let readers: Vec<_> = pipes.into_iter().flatten().map(|mut pipe| thread::spawn(move || {
        let (mut kept, mut piece, mut lost) = (Vec::new(), [0u8; 8192], 0usize);
        while let Ok(read) = pipe.read(&mut piece) {
            if read == 0 {
                break;
            }
            let room = KEPT.saturating_sub(kept.len()).min(read);
            kept.extend_from_slice(&piece[..room]);
            lost += read - room;
        }
        (kept, lost)
    })).collect();
    let begun = Instant::now();
    let ended = loop {
        if let Some(status) = child.try_wait().map_err(|why| why.to_string())? {
            break status.code().map_or("ended by a signal".to_string(), |code| format!("exit code {code}"));
        }
        if stop.load(Ordering::SeqCst) {
            break "stopped by you".into();
        }
        if begun.elapsed() > LASTS {
            break format!("stopped after {} s", LASTS.as_secs());
        }
        thread::sleep(PAUSE);
    };
    // Whatever it left behind ends with it, or its pipes would never close.
    let _ = kill_process_group(group, Signal::KILL);
    let _ = child.wait();
    end_all();
    let mut text = String::new();
    for reader in readers {
        let (kept, lost) = reader.join().map_err(|_| "its output could not be read".to_string())?;
        text.push_str(&show::plain(&String::from_utf8_lossy(&kept)));
        if lost > 0 {
            text.push_str(&format!("\n[{lost} more bytes not kept]\n"));
        }
    }
    Ok((ended, text))
}

/// The question on `stream`: one line of JSON holding a command.
fn question(stream: &mut UnixStream) -> Option<String> {
    let (mut held, mut piece) = (Vec::new(), [0u8; 4096]);
    while !held.contains(&b'\n') {
        let read = stream.read(&mut piece).ok().filter(|read| *read > 0)?;
        held.extend_from_slice(&piece[..read]);
        if held.len() > ASKED {
            return None;
        }
    }
    let said: Value = serde_json::from_slice(&held).ok()?;
    said.get("command")?.as_str().map(str::to_string)
}

/// Whether the other end of `stream` has closed.
fn left(stream: &UnixStream) -> bool {
    let mut piece = [0u8; 1];
    let _ = stream.set_nonblocking(true);
    let said = (&*stream).read(&mut piece);
    let _ = stream.set_nonblocking(false);
    !matches!(said, Err(why) if why.kind() == ErrorKind::WouldBlock)
}

/// Listen in `folder`, this user's alone, until `stop`: one command at a time, each from `here`.
pub fn serve(folder: &Path, here: &Path, home: &Path, person: &mut dyn Person, stop: &AtomicBool) -> Result<(), String> {
    fs::DirBuilder::new().recursive(true).mode(0o700).create(folder).map_err(|why| why.to_string())?;
    let held = fs::symlink_metadata(folder).map_err(|why| why.to_string())?;
    if !held.is_dir() || held.uid() != getuid().as_raw() || held.permissions().mode() & 0o077 != 0 {
        return Err(format!("{} is not this user's alone", folder.display()));
    }
    let at = folder.join("terminal.sock");
    if UnixStream::connect(&at).is_ok() {
        return Err("a terminal is already shared with the agent: close it first".into());
    }
    let _ = fs::remove_file(&at);
    let door = UnixListener::bind(&at).map_err(|why| why.to_string())?;
    door.set_nonblocking(true).map_err(|why| why.to_string())?;
    person.say(&format!("Shared with the agent, on {}. Nothing runs without your answer; Ctrl+C ends it.", here.display()));
    while !stop.load(Ordering::SeqCst) {
        let Ok((mut stream, _)) = door.accept() else {
            thread::sleep(PAUSE);
            continue;
        };
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
        let ours = rustix::net::sockopt::socket_peercred(&stream).is_ok_and(|peer| peer.uid == getuid());
        let Some(command) = question(&mut stream).filter(|_| ours) else { continue };
        let said = handle(&command, here, home, person, stop, &|| left(&stream));
        let _ = stream.write_all(format!("{said}\n").as_bytes());
    }
    let _ = fs::remove_file(&at);
    person.say("The terminal is no longer shared.");
    Ok(())
}
