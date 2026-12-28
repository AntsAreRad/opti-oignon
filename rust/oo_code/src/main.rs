//! `oo-code [TASK] [--dir FOLDER] [--model NAME] [--check COMMAND] [--verify] [--api-url URL]`

use std::io::IsTerminal;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use oo_code::api::Http;
use oo_code::session::{Screen, Session, THINKING};
use oo_code::terminal::{self, Person};
use oo_code::{folder, show};
use rustyline::error::ReadlineError;

const USAGE: &str = "oo code [TASK] [--dir FOLDER] [--model NAME] [--check COMMAND] [--verify] [--think LEVEL] [--keep PATH] [--no-contract] [--tries N] [--all] [--api-url URL]\n\
Give the agent tasks on a copy of a folder; nothing is written back without your yes.\n\
oo code --terminal [--dir FOLDER]\n\
Share this window with the agent: each command is examined, shown and asked about here before it runs.\n";

struct Terminal {
    colour: bool,
}

impl Terminal {
    fn tint(&self, code: &str, text: &str) -> String {
        if self.colour { format!("\x1b[{code}m{text}\x1b[0m") } else { text.to_string() }
    }
}

impl Screen for Terminal {
    fn say(&mut self, text: &str) {
        let code = match text.as_bytes() {
            [b'+', ..] => "32",
            [b'-', ..] => "31",
            [b'@', b'@', ..] => "36",
            [b' ', b' ', ..] | [b'[', ..] => "2",
            _ if text.starts_with("Not observed: ") => "33",
            _ if text.starts_with("Held: ") => "32",
            _ => return println!("{text}"),
        };
        println!("{}", self.tint(code, text));
    }

    fn wrong(&mut self, text: &str) {
        eprintln!("{}", self.tint("31", text));
    }

    fn confirm(&mut self, question: &str) -> bool {
        let Ok(mut line) = rustyline::DefaultEditor::new() else { return false };
        line.readline(&format!("{question} [y/N] ")).is_ok_and(|said| matches!(said.trim(), "y" | "Y" | "yes"))
    }
}

#[derive(Default)]
struct Asked {
    task: Vec<String>,
    folder: Option<String>,
    model: String,
    check: String,
    verify: bool,
    think: String,
    whole: bool,
    terminal: bool,
    keep: Vec<String>,
    unlooked: bool,
    tries: usize,
    url: Option<String>,
}

fn asked(mut words: impl Iterator<Item = String>) -> Result<Asked, String> {
    let mut asked = Asked { tries: 1, ..Asked::default() };
    while let Some(word) = words.next() {
        if word == "--" {
            asked.task.extend(words.by_ref());
            break;
        }
        let (name, joined) = match word.split_once('=').filter(|_| word.starts_with("--")) {
            Some((name, value)) => (name.to_string(), Some(value.to_string())),
            None => (word.clone(), None),
        };
        let mut value = || joined.clone().or_else(|| words.next()).ok_or(format!("{name} wants a value"));
        match name.as_str() {
            "-d" | "--dir" => asked.folder = Some(value()?),
            "-m" | "--model" => asked.model = value()?,
            "--check" => asked.check = value()?,
            "--api-url" => asked.url = Some(value()?),
            "--verify" => asked.verify = true,
            "--think" => asked.think = Some(value()?).filter(|one| THINKING.contains(&one.as_str()))
                .ok_or(format!("--think wants one of {}", THINKING.join(", ")))?,
            "--all" => asked.whole = true,
            "--terminal" => asked.terminal = true,
            "--keep" => asked.keep.push(value()?),
            "--contract" => asked.unlooked = false,
            "--no-contract" => asked.unlooked = true,
            "--tries" => asked.tries = value()?.parse().ok().filter(|n| (1..=10).contains(n))
                .ok_or("--tries wants a number from 1 to 10")?,
            "-h" | "--help" => return Err(USAGE.to_string()),
            _ if word.starts_with('-') => return Err(format!("unknown option {}\n{USAGE}", show::line(&word))),
            _ => asked.task.push(word),
        }
    }
    Ok(asked)
}

/// The same screen, for the shared terminal.
struct Window(Terminal);

impl Person for Window {
    fn say(&mut self, text: &str) {
        self.0.say(text);
    }

    fn answer(&mut self, question: &str) -> String {
        // What was typed before the question was shown does not answer it.
        let _ = rustix::termios::tcflush(std::io::stdin(), rustix::termios::QueueSelector::IFlush);
        let Ok(mut line) = rustyline::DefaultEditor::new() else { return String::new() };
        line.readline(question).unwrap_or_default().trim().to_string()
    }
}

/// `oo-code --terminal [--dir FOLDER]`: this window, where an agent's commands are examined, asked about and run.
fn share(place: PathBuf, home: PathBuf) -> Result<(), String> {
    let colour = std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
    let stop = Arc::new(AtomicBool::new(false));
    let raised = stop.clone();
    ctrlc::set_handler(move || raised.store(true, Ordering::SeqCst)).map_err(|why| why.to_string())?;
    let run = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from).ok_or("this session has no private folder")?;
    terminal::serve(&run.join("oo"), &place, &home, &mut Window(Terminal { colour }), &stop)
}

fn start() -> Result<(), String> {
    let asked = asked(std::env::args().skip(1))?;
    // A task is held for the user's own words, and a yes for the user's own: neither is read from a pipe.
    if !std::io::stdin().is_terminal() {
        return Err("oo code asks you questions: run it in a terminal, not from a pipe.".into());
    }
    let place = PathBuf::from(asked.folder.unwrap_or_else(|| ".".into()));
    let place = place.canonicalize().map_err(|_| format!("{} is not a folder", place.display()))?;
    let home = std::env::var_os("HOME").map(PathBuf::from).and_then(|home| home.canonicalize().ok())
        .ok_or("the home folder is not known")?;
    if let Some(why) = folder::refused(&place, &home) {
        return Err(why);
    }
    if asked.terminal {
        return share(place, home);
    }
    let colour = std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
    let mut screen = Terminal { colour };
    let left_out = if asked.whole { Vec::new() } else { folder::ignored(&place) };
    let secrets = folder::secrets(&place, &left_out);
    if !secrets.is_empty() {
        screen.say("These files may hold secrets, and the agent could read them in its copy:");
        for name in &secrets {
            screen.say(&format!("  {}", show::line(&name.to_string_lossy())));
        }
        if !screen.confirm("Copy the folder anyway?") {
            return Ok(());
        }
    }
    let stop = Arc::new(AtomicBool::new(false));
    let raised = stop.clone();
    ctrlc::set_handler(move || raised.store(true, Ordering::SeqCst)).map_err(|why| why.to_string())?;
    let url = asked.url.or_else(|| std::env::var("OO_API_URL").ok()).unwrap_or("http://localhost:8001".into());
    let api = Http::new(&url, Duration::from_secs(300));
    let (mut session, files) = Session::open(api, screen, place.clone(), &left_out, asked.model, stop).map_err(|why| {
        if why.starts_with("HTTP 413") { folder::too_large(&place, &left_out, folder::WEIGHED) } else { why }
    })?;
    session.check = asked.check.trim().to_string();
    session.verify = asked.verify;
    session.think = asked.think;
    session.tries = asked.tries;
    session.kept = asked.keep.into_iter().filter(|name| !name.trim().is_empty() && !name.contains('\n'))
        .map(|name| (name, None)).collect();
    session.contract = !asked.unlooked;
    session.screen.say(&format!(
        "{files} files copied from {}. The agent works on the copy; /help lists the commands.", place.display()));
    if !left_out.is_empty() {
        session.screen.say(&format!(
            "{} file(s) or folder(s) git ignores were left out; --all copies them.", left_out.len()));
    }
    talk(&mut session, asked.task.join(" ")).map_err(|why| {
        // No one could be asked: nothing is removed on it.
        format!("{why}: {}.", session.left())
    })?;
    session.close();
    Ok(())
}

fn talk(session: &mut Session<Http, Terminal>, first: String) -> Result<(), String> {
    let mut editor = rustyline::DefaultEditor::new().map_err(|why| why.to_string())?;
    if !first.trim().is_empty() {
        session.typed(&first);
    }
    loop {
        match editor.readline("code> ") {
            Ok(line) => {
                let _ = editor.add_history_entry(&line);
                if session.typed(&line) {
                    continue;
                }
            }
            Err(ReadlineError::Interrupted) => {
                session.screen.say("/quit ends the session.");
                continue;
            }
            Err(ReadlineError::Eof) => {}
            Err(why) => return Err(why.to_string()),
        }
        if session.leave() {
            return Ok(());
        }
    }
}

fn main() -> ExitCode {
    match start() {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("{}", why.trim_end());
            ExitCode::from(2)
        }
    }
}
