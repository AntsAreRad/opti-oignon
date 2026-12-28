//! A template run in a process of its own, which the kernel holds to its bounds.
//!
//! The meter counts what a template costs, operation by operation, and one that was forgotten is a way out: two reviews
//! found some. So the program that serves is never the one that runs a stranger's template. That one is started for one
//! conversation, takes away from itself what it does not need before it reads a word, and is stopped if it is late.
//! What the meter misses then costs a refusal, a few seconds after.
//!
//! On systems other than Linux and Android only the time is held.
use std::io::{Read, Write};
use std::ops::Range;
use std::path::PathBuf;
use std::process::{Child, Command, ExitCode, Stdio};
use std::sync::mpsc;
use std::time::Duration;

use serde_json::{json, Value as Json};

use super::{fault, Fault, Now, Rendered, Template, Value};

/// The memory it may ask for, and the seconds it may compute.
#[cfg(any(target_os = "linux", target_os = "android"))]
const BYTES: u64 = 1 << 30;
#[cfg(any(target_os = "linux", target_os = "android"))]
const SECONDS: u64 = 5;
/// How long its answer is waited for, whatever it is doing.
const WAIT: Duration = Duration::from_secs(10);
/// The most that is read of its answer: the longest text, and where its words come from.
const ANSWER: u64 = 1 << 27;

const MADE: u8 = 0;
const REFUSED: u8 = 1;

/// Whose words a name holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Whose {
    /// A conversation: each message's are of who speaks.
    Messages,
    /// The caller's: a tool's description, a document.
    Given,
    /// The program's own: whether to open an answer, the name of a token.
    Own,
}

impl Whose {
    fn name(self) -> &'static str {
        match self {
            Whose::Messages => "messages",
            Whose::Given => "given",
            Whose::Own => "own",
        }
    }

    fn read(self, json: &Json) -> Result<Value, Fault> {
        match self {
            Whose::Messages => Value::messages(json),
            Whose::Given => Value::given(json),
            Whose::Own => Value::own_json(json),
        }
    }
}

/// How the program that calls `serve` is started.
#[derive(Clone, Debug)]
pub struct Apart {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub wait: Duration,
}

/// Stopped and waited for, however its run is left.
struct Shut(Child);

impl Drop for Shut {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Apart {
    pub fn new(program: impl Into<PathBuf>) -> Apart {
        Apart { program: program.into(), args: Vec::new(), wait: WAIT }
    }

    /// What `Template::render` gives, made by the other process.
    pub fn render(&self, source: &str, names: &[(&str, Whose, &Json)], now: Now) -> Result<Rendered, Fault> {
        let names: Vec<Json> = names.iter().map(|(name, whose, value)| json!([name, whose.name(), value])).collect();
        let Now { year, month, day, hour, minute, second } = now;
        let asked = json!([source, names, [year, month, day, hour, minute, second]]).to_string();
        // Nothing of this process goes with it: no environment, no folder, no word on its errors.
        let started = Command::new(&self.program).args(&self.args).env_clear().current_dir("/")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn();
        let mut child = Shut(started.map_err(|why| Fault(format!("the program that runs templates does not start: {why}")))?);
        let (Some(mut to), Some(from)) = (child.0.stdin.take(), child.0.stdout.take()) else {
            return fault("the program that runs templates cannot be spoken to");
        };
        let (tell, told) = mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                // One that stopped before it read all is known by its answer.
                let _ = to.write_all(asked.as_bytes());
                drop(to);
                let mut answer = Vec::new();
                let read = from.take(ANSWER + 1).read_to_end(&mut answer);
                let _ = tell.send(read.map(|_| answer));
            });
            let answer = told.recv_timeout(self.wait);
            // The other end of both pipes goes with it, and the thread that waits on them.
            drop(child);
            match answer {
                Ok(Ok(answer)) => heard(&answer, source),
                Ok(Err(why)) => fault(format!("the program that runs templates was not heard: {why}")),
                Err(_) => fault("the template does not end"),
            }
        })
    }
}

/// The answer, believed no more than the template it comes from.
fn heard(answer: &[u8], source: &str) -> Result<Rendered, Fault> {
    let not_so = || Fault("the program that runs templates gave no such thing".into());
    match answer.split_first() {
        // It was stopped by one of its bounds, and had no time to say which.
        None => fault("the template takes more than it may"),
        Some((&REFUSED, why)) => fault(String::from_utf8_lossy(&why[..why.len().min(1 << 12)]).into_owned()),
        Some((&MADE, rest)) if answer.len() as u64 <= ANSWER => {
            let mut rest = rest;
            let mut take = |count: usize| {
                let (one, others) = rest.split_at_checked(count).ok_or_else(not_so)?;
                rest = others;
                Ok::<&[u8], Fault>(one)
            };
            let mut whole = || Ok::<usize, Fault>(u64::from_le_bytes(take(8)?.try_into().map_err(|_| not_so())?).min(ANSWER) as usize);
            let (letters, given, others) = (whole()?, whole()?, whole()?);
            let text = std::str::from_utf8(take(letters)?).map_err(|_| not_so())?.to_string();
            let mut marks = |count: usize| {
                let (mut out, mut last) = (Vec::<Range<usize>>::new(), 0);
                for pair in take(count.saturating_mul(16))?.chunks_exact(16) {
                    let (start, end) = pair.split_at(8);
                    let at = |raw: &[u8]| raw.try_into().ok().map(u64::from_le_bytes).and_then(|at| usize::try_from(at).ok());
                    let (start, end) = (at(start).ok_or_else(not_so)?, at(end).ok_or_else(not_so)?);
                    // In order, of whole letters, in the text: what reads them looks for a place by halves.
                    if start < last || end < start || !text.is_char_boundary(start) || !text.is_char_boundary(end) {
                        return Err(not_so());
                    }
                    last = end;
                    out.push(start..end);
                }
                Ok(out)
            };
            let (given, others) = (marks(given)?, marks(others)?);
            if !rest.is_empty() {
                return Err(not_so());
            }
            Ok(Rendered { text, given, others, source: source.into() })
        }
        Some(_) => Err(not_so()),
    }
}

/// What the other program does, from its start to its end.
pub fn serve() -> ExitCode {
    let mut answer = Vec::new();
    match shut_in().and_then(|()| asked()) {
        Ok(made) => {
            answer.push(MADE);
            [made.text.len(), made.given.len(), made.others.len()].iter().for_each(|count| answer.extend((*count as u64).to_le_bytes()));
            answer.extend(made.text.as_bytes());
            made.given.iter().chain(&made.others).for_each(|mark| {
                answer.extend((mark.start as u64).to_le_bytes());
                answer.extend((mark.end as u64).to_le_bytes());
            });
        }
        Err(why) => {
            answer.push(REFUSED);
            answer.extend(why.0.as_bytes());
        }
    }
    let mut out = std::io::stdout().lock();
    match out.write_all(&answer).and_then(|()| out.flush()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => ExitCode::FAILURE,
    }
}

/// From here on: so much memory and time, no other process, no file or socket opened or written, no trace of its memory
/// left behind, and it ends with the one who asked.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn shut_in() -> Result<(), Fault> {
    use rustix::process::{set_parent_process_death_signal, setrlimit, Resource, Rlimit, Signal};

    let bounds = [
        (Resource::As, BYTES), (Resource::Cpu, SECONDS), (Resource::Core, 0), (Resource::Fsize, 0), (Resource::Nproc, 0), (Resource::Nofile, 0),
    ];
    // What the one who asked left open would stay readable, whatever is bounded below.
    let open: Vec<_> = std::fs::read_dir("/proc/self/fd").map(|all| all.flatten().map(|one| one.path()).collect()).unwrap_or_default();
    if open.iter().any(|one| !["0", "1", "2"].iter().any(|own| one.ends_with(own)) && one.symlink_metadata().is_ok()) {
        return fault("the program that runs templates was left files open");
    }
    let held = |bound: (Resource, u64)| setrlimit(bound.0, Rlimit { current: Some(bound.1), maximum: Some(bound.1) });
    set_parent_process_death_signal(Some(Signal::KILL))
        .and_then(|()| rustix::thread::set_no_new_privs(true))
        .and_then(|()| bounds.into_iter().try_for_each(held))
        .map_err(|why| Fault(format!("the program that runs templates cannot be shut in: {why}")))
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn shut_in() -> Result<(), Fault> {
    Ok(())
}

fn asked() -> Result<Rendered, Fault> {
    let not_so = || Fault("a template is not asked for that way".into());
    let mut raw = Vec::new();
    std::io::stdin().lock().read_to_end(&mut raw).map_err(|_| not_so())?;
    let asked: Json = serde_json::from_slice(&raw).map_err(|_| not_so())?;
    drop(raw);
    let source = asked[0].as_str().ok_or_else(not_so)?;
    let mut names = Vec::new();
    for name in asked[1].as_array().ok_or_else(not_so)? {
        let whose = [Whose::Messages, Whose::Given, Whose::Own].into_iter().find(|whose| name[1] == whose.name()).ok_or_else(not_so)?;
        names.push((name[0].as_str().ok_or_else(not_so)?.to_string(), whose.read(&name[2])?));
    }
    let at = |place: usize| asked[2][place].as_i64().ok_or_else(not_so);
    let part = |place: usize| at(place).map(|part| part as u32);
    let now = Now { year: at(0)? as i32, month: part(1)?, day: part(2)?, hour: part(3)?, minute: part(4)?, second: part(5)? };
    Template::read(source)?.render(names, now)
}
