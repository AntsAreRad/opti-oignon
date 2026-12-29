//! `oo-code [TASK] [--dir FOLDER] [--model NAME] [--check COMMAND] [--verify] [--api-url URL]`

use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use oo_code::api::{Api, Http};
use oo_code::live;
use oo_code::look::{self, Colours, Ink};
use oo_code::menu::{tour, Chosen, Keys, Menu};
use oo_code::session::{Allowed, Screen, Session, THINKING};
use oo_code::suggest::Suggests;
use oo_code::terminal::{self, Person};
use oo_code::{folder, show};
use nix::sys::signal::{raise, SigSet, Signal};
use nix::sys::signalfd::{SfdFlags, SignalFd};
use rustyline::error::ReadlineError;
use serde_json::Value;

const USAGE: &str = "oo code [TASK] [--dir FOLDER] [--model NAME] [--check COMMAND] [--verify] [--think LEVEL] [--keep PATH] [--no-contract] [--tries N] [--all] [--empty] [--api-url URL]\n\
Give the agent tasks on a copy of a folder; nothing is written back without your yes.\n\
Without a task it opens on a menu; --plain goes straight to the prompt.\n\
Its colours are those of the Nord theme; OO_CODE_COLOURS=terminal keeps your terminal's own, NO_COLOR shows none.\n\
oo code --terminal [--dir FOLDER]\n\
Share this window with the agent: each command is examined, shown and asked about here before it runs.\n";

struct Terminal {
    colours: Colours,
    /// Since when a run goes on, and how often that was shown.
    since: Option<Instant>,
    beat: usize,
    /// How many rows show that a run goes on, on the screen now; and whether rows can be drawn again there.
    drawn: usize,
    moves: bool,
}

impl Terminal {
    fn new() -> Terminal {
        let says = |name: &str| std::env::var(name).unwrap_or_default();
        let shown = std::io::stdout().is_terminal();
        let colours = Colours::of(shown, std::env::var_os("NO_COLOR").is_some(), &says("TERM"),
                                  &says("COLORTERM"), &says("COLORFGBG"), &says("OO_CODE_COLOURS"));
        let moves = shown && !matches!(says("TERM").as_str(), "" | "dumb");
        Terminal { colours, since: None, beat: 0, drawn: 0, moves }
    }

    /// Take away what showed that a run goes on.
    fn clear(&mut self) {
        let drawn = std::mem::take(&mut self.drawn);
        if drawn > 1 {
            print!("\x1b[{}A", drawn - 1);
        }
        if drawn > 0 {
            print!("\r\x1b[J");
            let _ = std::io::stdout().flush();
        }
    }

    fn tint(&self, ink: Ink, text: &str) -> String {
        look::ink(text, ink, self.colours)
    }
}

impl Screen for Terminal {
    fn say(&mut self, text: &str) {
        self.clear();
        let ink = match text.as_bytes() {
            [b'+', ..] => Ink::Sage,
            [b'-', ..] => Ink::Gone,
            [b'@', b'@', ..] => Ink::Mark,
            [b' ', b' ', ..] | [b'[', ..] => return println!("{}", look::dim(text, self.colours)),
            _ if text.starts_with("Not observed: ") => Ink::Warning,
            _ if text.starts_with("Held: ") => Ink::Sage,
            // A command is found again by its colour, in the list as in a sentence that begins with it.
            [b'/', ..] => {
                for row in text.lines() {
                    match row.split_once(' ').filter(|_| row.starts_with('/')) {
                        Some((word, rest)) => println!("{} {rest}", look::ink(word, Ink::Sage, self.colours)),
                        None => println!("{row}"),
                    }
                }
                return;
            }
            _ => return println!("{text}"),
        };
        println!("{}", self.tint(ink, text));
    }

    fn wrong(&mut self, text: &str) {
        self.clear();
        eprintln!("{}", self.tint(Ink::Gone, text));
    }

    fn begins(&mut self) {
        self.since = Some(Instant::now());
    }

    fn waits(&mut self, status: &Value) {
        if !self.moves {
            return;
        }
        let since = *self.since.get_or_insert_with(Instant::now);
        // One picture in two rounds: a mark that swells once in two seconds.
        self.beat += 1;
        let ((wide, high), spent) = (size(), since.elapsed().as_secs());
        // A server that does not say what it does, or a window with no room for it: that it goes on, alone.
        let rows = if status.get("live").is_some() && high >= 10 { live::rows(status, self.beat / 2, spent, wide, self.colours) }
                   else { vec![look::alive(self.beat / 2, spent, wide, self.colours)] };
        let above = if self.drawn > 1 { format!("\x1b[{}A", self.drawn - 1) } else { String::new() };
        // In one piece, each row over the one that was there: nothing blinks.
        let drawn: Vec<String> = rows.iter().map(|row| format!("\r{row}\x1b[K")).collect();
        print!("{above}{}\x1b[J", drawn.join("\n"));
        let _ = std::io::stdout().flush();
        self.drawn = rows.len();
    }

    fn calls(&mut self, tool: &str, on: &str) {
        self.clear();
        let (said, wide) = (show::line(live::doing(tool)), size().0);
        let on = show::fit(on, wide.saturating_sub(5 + said.chars().count()));
        println!("  {} {} {on}", look::ink("\u{25b8}", Ink::Mark, self.colours), look::bold(&show::fit(&said, wide.saturating_sub(5)), self.colours));
    }

    fn names(&mut self, name: &str, said: &str) {
        self.clear();
        println!("  {} {said}", look::ink(&format!("{name:<18}"), Ink::Sage, self.colours));
    }

    fn edited(&mut self, path: &str, whole: bool, (more, less, rows): (usize, usize, Vec<String>)) {
        self.clear();
        let side = |mark: &str| look::ink(mark, Ink::Mark, self.colours);
        let counted = [(more, "+", Ink::Sage), (less, "-", Ink::Gone)].iter().filter(|(count, ..)| *count > 0)
            .map(|(count, sign, ink)| format!("  {}", self.tint(*ink, &format!("{sign}{count}")))).collect::<String>();
        println!("  {} {} {}{counted}", side("\u{256d}"), if whole { "wrote" } else { "edited" }, look::bold(&show::line(path), self.colours));
        let wide = size().0.saturating_sub(4).max(8);
        for row in &rows {
            for part in show::wrapped(row, wide) {
                let part = match row.as_bytes() {
                    [b'+', ..] => self.tint(Ink::Sage, &part),
                    [b'-', ..] => self.tint(Ink::Gone, &part),
                    _ => look::dim(&part, self.colours),
                };
                println!("  {} {part}", side("\u{2502}"));
            }
        }
        println!("  {}", side("\u{2570}"));
    }

    fn confirm(&mut self, question: &str) -> bool {
        self.clear();
        let Ok(mut line) = rustyline::DefaultEditor::new() else { return false };
        line.readline(&format!("{question} [y/N] ")).is_ok_and(|said| matches!(said.trim(), "y" | "Y" | "yes"))
    }

    fn allow(&mut self, question: &str) -> Allowed {
        self.clear();
        let Ok(mut line) = rustyline::DefaultEditor::new() else { return Allowed::No };
        line.readline(&format!("{question} [y/n/a]  a: all, for this session  ")).map_or(Allowed::No, |said| Allowed::read(&said))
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
    plain: bool,
    /// The folder was made for this session, and holds nothing.
    empty: bool,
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
            "--plain" => asked.plain = true,
            "--empty" => asked.empty = true,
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
    let stop = Arc::new(AtomicBool::new(false));
    let raised = stop.clone();
    ctrlc::set_handler(move || raised.store(true, Ordering::SeqCst)).map_err(|why| why.to_string())?;
    let run = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from).ok_or("this session has no private folder")?;
    terminal::serve(&run.join("oo"), &place, &home, &mut Window(Terminal::new()), &stop)
}

/// The terminal read key by key, and as it was again once this is gone. A signal that would end the program waits
/// until then, or it would leave the terminal so.
struct Raw {
    was: rustix::termios::Termios,
    ends: SigSet,
    told: SignalFd,
}

impl Raw {
    fn new() -> Result<Raw, String> {
        let was = rustix::termios::tcgetattr(std::io::stdin()).map_err(|why| why.to_string())?;
        let mut raw = was.clone();
        raw.make_raw();
        // A reading ends after a tenth of a second without a key.
        raw.special_codes[rustix::termios::SpecialCodeIndex::VMIN] = 0;
        raw.special_codes[rustix::termios::SpecialCodeIndex::VTIME] = 1;
        let ends: SigSet = [Signal::SIGTERM, Signal::SIGHUP].into_iter().collect();
        let told = SignalFd::with_flags(&ends, SfdFlags::SFD_NONBLOCK | SfdFlags::SFD_CLOEXEC).map_err(|why| why.to_string())?;
        // Made before the terminal is changed: from here on, whatever happens gives it back.
        let made = Raw { was, ends, told };
        ends.thread_block().map_err(|why| why.to_string())?;
        rustix::termios::tcsetattr(std::io::stdin(), rustix::termios::OptionalActions::Now, &raw).map_err(|why| why.to_string())?;
        print!("\x1b[?25l");
        Ok(made)
    }

    /// Whether the program was told to end.
    fn ended(&self) -> Option<Signal> {
        let one = self.told.read_signal().ok()??;
        Signal::try_from(one.ssi_signo as i32).ok()
    }
}

impl Drop for Raw {
    fn drop(&mut self) {
        print!("\x1b[?25h");
        let _ = std::io::stdout().flush();
        let _ = rustix::termios::tcsetattr(std::io::stdin(), rustix::termios::OptionalActions::Now, &self.was);
        let _ = self.ends.thread_unblock();
    }
}

/// The columns a row may take, and the rows. A terminal that says nothing of itself is taken for a usual one.
fn size() -> (usize, usize) {
    match rustix::termios::tcgetwinsize(std::io::stdout()) {
        Ok(size) if size.ws_col > 0 && size.ws_row > 0 => (usize::from(size.ws_col) - 1, usize::from(size.ws_row)),
        _ => (79, 24),
    }
}

/// End as the signal would have, now that the terminal is as it was.
fn end(signal: Signal) -> String {
    let _ = raise(signal);
    "ended".into()
}

/// The onion grows beside its words, once: well under a second.
fn grow(words: &[String], colours: Colours) -> Result<(), String> {
    let raw = Raw::new()?;
    for picture in 0..look::PICTURES {
        let rows = look::head(picture, words, colours);
        if picture > 0 {
            print!("\x1b[{}A", rows.len());
        }
        rows.iter().for_each(|row| print!("\r\x1b[2K{row}\r\n"));
        let _ = std::io::stdout().flush();
        if let Some(signal) = raw.ended() {
            drop(raw);
            return Err(end(signal));
        }
        std::thread::sleep(Duration::from_millis(if picture < look::GROWS { 45 } else { 110 }));
    }
    Ok(())
}

/// The menu, until something is chosen; it leaves the screen as it found it.
fn choose(menu: &mut Menu, colours: Colours) -> Result<Chosen, String> {
    let raw = Raw::new()?;
    let (mut drawn, mut keys) = (0, Keys::default());
    let erase = |drawn: usize| if drawn > 0 { print!("\x1b[{drawn}A\r\x1b[J") };
    loop {
        let rows = menu.rows(size().0, colours);
        erase(drawn);
        rows.iter().for_each(|row| print!("{row}\r\n"));
        let _ = std::io::stdout().flush();
        drawn = rows.len();
        let mut sent = [0u8; 64];
        let pressed = loop {
            if let Some(signal) = raw.ended() {
                drop(raw);
                return Err(end(signal));
            }
            match rustix::io::read(std::io::stdin(), &mut sent) {
                Ok(0) if std::io::stdin().is_terminal() => match keys.silence() {
                    Some(key) => break vec![key],
                    None => continue,
                },
                Ok(0) => return Ok(Chosen::Quit),
                Ok(read) => break keys.read(&sent[..read]),
                Err(rustix::io::Errno::INTR) => continue,
                Err(why) => return Err(why.to_string()),
            }
        };
        for key in pressed {
            if let Some(chosen) = menu.press(key) {
                erase(drawn);
                return Ok(chosen);
            }
        }
    }
}

/// What `oo code` opens on without a task. What was chosen goes in `asked`; None when the person leaves.
fn welcome(asked: &mut Asked, api: &Http, place: &std::path::Path) -> Result<Option<Chosen>, String> {
    let colours = Terminal::new().colours;
    let models: Result<Vec<String>, String> = api.get("/api/models").map(|said| said.get("models").and_then(|all| all.as_array()).into_iter().flatten()
        .filter(|one| one.get("writes_text").and_then(|writes| writes.as_bool()) != Some(false))
        .filter_map(|one| one.get("name")?.as_str().map(str::to_string)).collect());
    let room = size().0.saturating_sub(17);
    let ready = match &models {
        Ok(all) => look::ink(&format!("ready, {} models", all.len()), Ink::Sage, colours),
        Err(why) if why.starts_with("Opti-Oignon is not started") => look::ink(&show::fit("not started: the command oo code starts it, or open the app", room), Ink::Mark, colours),
        Err(why) => look::ink(&show::fit(&format!("no list of models: {why}"), room), Ink::Warning, colours),
    };
    let here = show::fit(&if asked.empty { "an empty workspace, nothing of yours in it".into() } else { place.to_string_lossy() }, room);
    let words = [look::bold("opti-oignon code", colours), look::dim(&show::fit(if asked.empty { "an agent at work, from nothing" } else { "an agent at work on a copy of your folder" }, room), colours), here, ready];
    println!();
    grow(&words, colours)?;
    println!();
    let mut menu = Menu::new(models.unwrap_or_default(), asked.model.clone(), asked.think.clone(), asked.check.clone());
    let chosen = loop {
        match choose(&mut menu, colours)? {
            Chosen::Tour => println!("  {}\n", tour(size().0.saturating_sub(2)).join("\n  ")),
            Chosen::Check => {
                let mut line = rustyline::DefaultEditor::new().map_err(|why| why.to_string())?;
                if let Ok(said) = line.readline_with_initial("The command that must pass (empty for none): ", (&menu.check, "")) {
                    menu.check = said.trim().to_string();
                }
            }
            Chosen::Quit => break None,
            chosen => break Some(chosen),
        }
    };
    (asked.model, asked.think, asked.check) = (menu.model, menu.think, menu.check);
    Ok(chosen)
}

fn start() -> Result<(), String> {
    let mut asked = asked(std::env::args().skip(1))?;
    // A task is held for the user's own words, and a yes for the user's own: neither is read from a pipe.
    if !std::io::stdin().is_terminal() {
        return Err("oo code asks you questions: run it in a terminal, not from a pipe.".into());
    }
    let place = PathBuf::from(asked.folder.take().unwrap_or_else(|| ".".into()));
    let place = place.canonicalize().map_err(|_| format!("{} is not a folder", place.display()))?;
    let home = std::env::var_os("HOME").map(PathBuf::from).and_then(|home| home.canonicalize().ok())
        .ok_or("the home folder is not known")?;
    if let Some(why) = folder::refused(&place, &home) {
        return Err(why);
    }
    if asked.terminal {
        return share(place, home);
    }
    let url = asked.url.take().or_else(|| std::env::var("OO_API_URL").ok()).unwrap_or("http://localhost:8001".into());
    let mut screen = Terminal::new();
    // Where rows cannot be drawn again, or have no room, there is no menu: the prompt says the same.
    let mut plans = false;
    if asked.task.is_empty() && !asked.plain && size().0 >= 39 && size().1 >= 15 && std::io::stdout().is_terminal() && std::env::var("TERM").is_ok_and(|term| !term.is_empty() && term != "dumb") {
        match welcome(&mut asked, &Http::new(&url, Duration::from_secs(4)), &place)? {
            None => return Ok(()),
            Some(Chosen::Share) => return share(place, home),
            Some(chosen) => plans = chosen == Chosen::Plan,
        }
    }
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
    session.screen.say(&if asked.empty {
        format!("An empty workspace. /open shows what is made there in your file explorer, /apply writes it to {}; / shows the commands.", place.display())
    } else {
        format!("{files} files copied from {}. The agent works on the copy; / shows the commands.", place.display())
    });
    if !left_out.is_empty() {
        session.screen.say(&format!(
            "{} file(s) or folder(s) git ignores were left out; --all copies them.", left_out.len()));
    }
    session.learn();
    if !asked.empty {
        session.follow();
    }
    if plans {
        session.screen.say("What should it plan? Type the task; /go does it once you have read the plan.");
    }
    talk(&mut session, asked.task.join(" "), plans).map_err(|why| {
        // No one could be asked: nothing is removed on it.
        format!("{why}: {}.", session.left())
    })?;
    session.close();
    Ok(())
}

fn talk(session: &mut Session<Http, Terminal>, first: String, mut plans: bool) -> Result<(), String> {
    // Tab goes through what is offered, one after the other.
    let set = rustyline::Config::builder().completion_type(rustyline::CompletionType::Circular).build();
    let mut editor = rustyline::Editor::<Suggests, rustyline::history::DefaultHistory>::with_config(set).map_err(|why| why.to_string())?;
    if session.screen.moves {
        editor.set_helper(Some(Suggests { skills: session.skills(), colours: session.screen.colours, size, prompt: 6, under: Default::default(), turning: Default::default() }));
    }
    if !first.trim().is_empty() {
        session.typed(&first);
    }
    let prompt = format!("{} ", look::ink("code>", Ink::Sage, session.screen.colours));
    loop {
        // How the session is set, above each line that is typed.
        let set = session.about().iter().map(|(name, said)| format!("{name} {said}")).collect::<Vec<_>>().join("  \u{b7}  ");
        println!("{}", look::dim(&show::fit(&set, size().0), session.screen.colours));
        let typed = editor.readline(&prompt);
        if typed.is_err() && session.screen.moves {
            // Left in the middle of a line: it goes, and the rows under it.
            print!("\x1b[{}A\r\x1b[J", 1 + editor.helper().map_or(0, |one| one.under.get()));
        }
        match typed {
            Ok(line) => {
                let _ = editor.add_history_entry(&line);
                // The first task is planned when that was chosen; a command is still a command.
                let task = !line.trim().is_empty() && !line.trim_start().starts_with('/');
                let line = if task && std::mem::take(&mut plans) { format!("/plan {}", line.trim()) } else { line };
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

#[cfg(test)]
mod tests {
    use super::*;

    fn said(words: &[&str]) -> Result<Asked, String> {
        asked(words.iter().map(|word| word.to_string()))
    }

    #[test]
    fn mn1_an_empty_start_is_one_word_and_no_other_says_it() {
        let one = said(&["--dir=/tmp/new", "--empty", "--", "make", "--empty"]).expect("understood");
        assert!(one.empty && one.folder.as_deref() == Some("/tmp/new"));
        assert_eq!(one.task, ["make", "--empty"], "what follows -- is the task");
        assert!(!said(&["--dir=/tmp/new", "--all"]).expect("understood").empty);
        assert!(said(&["--emtpy"]).err().expect("refused").starts_with("unknown option --emtpy"));
    }
}
