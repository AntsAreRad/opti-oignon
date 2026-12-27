//! What a command would do, read before it runs on the person's own machine.
//!
//! Nothing here runs anything. The rule is closed: a command made only of known readers is plain, and every other one
//! needs the strict answer, its reasons said. What cannot be read as written is refused rather than guessed at.

use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::show;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    /// Only known readers: a yes is enough.
    Plain,
    /// Deletes, writes, reaches the network, or is not known: the strict answer.
    Strict,
    /// Never run for an agent; the person can type it themselves.
    Refused,
}

#[derive(Debug)]
pub struct Review {
    pub level: Level,
    pub reasons: Vec<String>,
    /// What it acts on, one row each: the files it would delete, the addresses it would reach.
    pub targets: Vec<String>,
}

impl Review {
    fn mark(&mut self, level: Level, reason: impl Into<String>) {
        self.level = self.level.max(level);
        let reason = reason.into();
        if !self.reasons.contains(&reason) {
            self.reasons.push(reason);
        }
    }
}

const READERS: &[&str] = &["ls", "cat", "pwd", "head", "tail", "wc", "grep", "stat", "du", "df", "whoami", "uname",
                           "echo", "printf", "true", "basename", "dirname", "realpath", "sha256sum", "cd"];
const DELETERS: &[&str] = &["rm", "rmdir", "unlink", "shred"];
const FETCHERS: &[&str] = &["curl", "wget", "aria2c", "yt-dlp", "ssh", "scp", "sftp", "rsync", "ftp", "nc", "ncat",
                            "netcat", "socat", "telnet", "git", "gh", "docker", "podman", "ollama"];
const INSTALLERS: &[&str] = &["pip", "pip3", "pipx", "uv", "conda", "npm", "npx", "yarn", "pnpm", "bun", "cargo", "go",
                              "gem", "snap", "flatpak", "make"];
const INTERPRETERS: &[&str] = &["sh", "bash", "dash", "zsh", "fish", "ksh", "python", "python3", "node", "deno", "perl",
                                "ruby", "php", "lua", "awk", "R", "Rscript"];
const PRIVILEGED: &[&str] = &["sudo", "su", "doas", "pkexec", "run0", "apt", "apt-get", "dpkg"];
const WRAPPERS: &[&str] = &["env", "xargs", "find", "parallel", "nice", "timeout", "time", "command", "stdbuf",
                            "busybox", "watch", "script"];
/// What they start can outlive the answer.
const LEAVERS: &[&str] = &["setsid", "nohup", "daemonize", "at", "batch", "crontab", "systemd-run"];
/// The readers that give a file's words, and not only its name.
const TELLERS: &[&str] = &["cat", "head", "tail", "wc", "grep", "sha256sum"];
const SYSTEM: &[&str] = &["/bin", "/usr/bin", "/sbin", "/usr/sbin"];
/// The most files looked at for one that may hold a secret.
const LOOKED: usize = 20_000;
const DISKS: &[&str] = &["dd", "fdisk", "parted", "wipefs", "mkswap", "blkdiscard"];
const WORDS_OF_SHELL: &[&str] = &["eval", "exec", "source", ".", "for", "while", "until", "if", "case", "function",
                                  "select", "alias", "trap", "!", "{", "}", "[[", "then", "do"];
const PRIVATE: &[&str] = &[".ssh", ".gnupg", ".env", ".netrc", ".aws", ".kube", ".mozilla", "id_rsa", "id_ed25519",
                           "credentials", "shadow", ".pem", ".key", "keyring", "password", "secret", "token"];

#[derive(Debug, Clone, Default)]
struct Word {
    text: String,
    /// A variable or a pattern: what it stands for is not known here.
    open: bool,
    /// Some of it stood between quotes, or after a backslash.
    quoted: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
enum Goes {
    #[default]
    Words,
    Writes,
    Reads,
}

#[derive(Debug, Default)]
struct Part {
    words: Vec<Word>,
    /// Files it is fed, by `<`: never the program, wherever they stand.
    reads: Vec<Word>,
    /// Files it writes into, by `>`.
    writes: Vec<Word>,
    /// It reads what the part before it wrote.
    piped: bool,
}

/// The parts of a command, or why it cannot be read as written.
fn parts(command: &str) -> Result<Vec<Part>, String> {
    if let Some(odd) = command.chars().find(|c| (c.is_control() && *c != '\t') || hidden(*c)) {
        return Err(format!("it holds a character that does not show ({}) or more than one line", odd.escape_unicode()));
    }
    let mut out = vec![Part::default()];
    let (mut word, mut begun, mut into) = (Word::default(), false, Goes::Words);
    let mut chars = command.chars().peekable();
    let end = |word: &mut Word, begun: &mut bool, into: &mut Goes, out: &mut Vec<Part>| {
        if std::mem::take(begun) {
            let part = out.last_mut().expect("there is always a part");
            let done = std::mem::take(word);
            match std::mem::take(into) {
                Goes::Words => part.words.push(done),
                Goes::Writes => part.writes.push(done),
                Goes::Reads => part.reads.push(done),
            }
        }
    };
    while let Some(c) = chars.next() {
        match c {
            ' ' | '\t' => end(&mut word, &mut begun, &mut into, &mut out),
            '\'' => {
                (begun, word.quoted) = (true, true);
                loop {
                    match chars.next() {
                        Some('\'') => break,
                        Some(c) => word.text.push(c),
                        None => return Err("a quote is left open".into()),
                    }
                }
            }
            '"' => {
                (begun, word.quoted) = (true, true);
                loop {
                    match chars.next() {
                        Some('"') => break,
                        Some('`') => return Err("it runs a command inside another".into()),
                        Some('$') => {
                            if chars.peek() == Some(&'(') {
                                return Err("it runs a command inside another".into());
                            }
                            word.open = true;
                            word.text.push('$');
                        }
                        Some('\\') => {
                            // Between these quotes a shell drops it before four characters only.
                            let next = chars.next().ok_or("a quote is left open")?;
                            if !matches!(next, '$' | '`' | '"' | '\\') {
                                word.text.push('\\');
                            }
                            word.text.push(next);
                        }
                        Some(c) => word.text.push(c),
                        None => return Err("a quote is left open".into()),
                    }
                }
            }
            '\\' => {
                (begun, word.quoted) = (true, true);
                word.text.push(chars.next().ok_or("it ends in the middle of a word")?);
            }
            '`' | '(' | ')' => return Err("it runs a command inside another".into()),
            '<' if matches!(chars.peek(), Some('<' | '(' | '&' | '>')) => {
                return Err("it feeds text or a command into another".into());
            }
            '<' | '>' => {
                // One digit just before it names an input or an output, and is no word of the command. Of several,
                // one shell makes a word and another a number.
                if begun && !word.quoted && word.text.chars().all(|c| c.is_ascii_digit()) {
                    if word.text.len() > 1 {
                        return Err(format!("{} before {c} is not read alike by every shell", word.text));
                    }
                    (word, begun) = (Word::default(), false);
                }
                end(&mut word, &mut begun, &mut into, &mut out);
                if into != Goes::Words {
                    return Err("it writes to a file it does not name".into());
                }
                if c == '<' {
                    into = Goes::Reads;
                    continue;
                }
                match chars.peek() {
                    Some('&') => {
                        chars.next();
                        if !matches!(chars.next(), Some('1' | '2'))
                            || chars.peek().is_some_and(|c| !" \t|;&".contains(*c)) {
                            return Err("it sends its output somewhere that cannot be read here".into());
                        }
                        continue;
                    }
                    Some('(') => return Err("it feeds text or a command into another".into()),
                    Some('>' | '|') => {
                        chars.next();
                    }
                    _ => {}
                }
                into = Goes::Writes;
            }
            ';' | '|' | '&' => {
                end(&mut word, &mut begun, &mut into, &mut out);
                if into != Goes::Words {
                    return Err("it writes to a file it does not name".into());
                }
                let twice = chars.peek() == Some(&c);
                if twice {
                    chars.next();
                } else if c == '&' {
                    return Err("it leaves something running behind it".into());
                } else if c == '|' && chars.peek() == Some(&'&') {
                    chars.next();
                }
                out.push(Part { piped: c == '|' && !twice, ..Part::default() });
            }
            '#' if !begun => return Err("part of it is a comment, which would not run".into()),
            '$' | '*' | '?' | '[' | '~' | '{' => {
                if c == '$' && matches!(chars.peek(), Some('(' | '\'' | '"')) {
                    return Err("it runs a command inside another".into());
                }
                (begun, word.open) = (true, true);
                word.text.push(c);
            }
            _ => {
                begun = true;
                word.text.push(c);
            }
        }
    }
    end(&mut word, &mut begun, &mut into, &mut out);
    if into != Goes::Words {
        return Err("it writes to a file it does not name".into());
    }
    if out.len() > 1 && out.last().is_some_and(|part| part.words.is_empty() && part.writes.is_empty()
        && part.reads.is_empty()) {
        out.pop();
    }
    if out.iter().any(|part| part.words.is_empty()) {
        return Err("part of it names no program".into());
    }
    Ok(out)
}

/// A character a screen does not show, or that turns the text around it.
fn hidden(c: char) -> bool {
    c != '\t' && show::hidden(c)
}

/// The program a word names, whatever folder it is written with; None for one that is not named plainly.
fn program(word: &Word) -> Option<&str> {
    let text = word.text.as_str();
    (!word.open).then(|| text.rsplit('/').next().unwrap_or(text)).filter(|name| !name.is_empty())
}

/// Whether the program is written with a folder that is not one of the system's.
fn foreign(word: &Word) -> bool {
    if !word.text.contains('/') {
        return false;
    }
    let mut at = PathBuf::new();
    for one in Path::new(&word.text).components() {
        match one {
            Component::ParentDir => {
                at.pop();
            }
            Component::CurDir => return true,
            one => at.push(one),
        }
    }
    !at.parent().is_some_and(|folder| SYSTEM.iter().any(|system| Path::new(system) == folder))
}

fn among(list: &[&str], name: &str) -> bool {
    // python3.13 and pip3.12 are python3 and pip3.
    let short = name.trim_end_matches(|c: char| c.is_ascii_digit() || c == '.');
    list.contains(&name) || (!short.is_empty() && list.contains(&short))
}

/// Where `text` leads from `here`; the folders above its last name are followed through links, that name is not.
fn place(text: &str, here: &Path) -> Option<PathBuf> {
    let whole = here.join(text);
    match whole.components().next_back()? {
        Component::Normal(name) => Some(fs::canonicalize(whole.parent()?).ok()?.join(name)),
        _ => fs::canonicalize(&whole).ok(),
    }
}

/// The files under `at` and their bytes, counted up to a bound; no link is followed.
fn weight(at: &Path) -> (usize, u64, bool) {
    let (mut files, mut bytes, mut left) = (0, 0, vec![at.to_path_buf()]);
    while let Some(next) = left.pop() {
        let Ok(meta) = fs::symlink_metadata(&next) else { continue };
        if meta.is_dir() {
            left.extend(fs::read_dir(&next).into_iter().flatten().flatten().map(|entry| entry.path()));
        } else {
            files += 1;
            bytes += meta.len();
        }
        if files >= 100_000 {
            return (files, bytes, true);
        }
    }
    (files, bytes, false)
}

fn deletes(part: &Part, moved: bool, here: &Path, said: &mut Review) {
    said.mark(Level::Strict, "it deletes, and nothing brings it back");
    if moved {
        said.mark(Level::Refused, "it changes folder before deleting: what it would delete cannot be told");
    }
    let (mut named, mut flags) = (0, true);
    for word in &part.words[1..] {
        if flags && word.text == "--" {
            flags = false;
            continue;
        }
        if flags && word.text.starts_with('-') && !word.open {
            continue;
        }
        named += 1;
        if word.open {
            said.mark(Level::Refused, format!("{} is a pattern or a variable: name each file to delete", word.text));
            continue;
        }
        let (Some(at), Ok(root)) = (place(&word.text, here), fs::canonicalize(here)) else {
            said.mark(Level::Refused, format!("{} cannot be found from here", word.text));
            continue;
        };
        if at == root || !at.starts_with(&root) {
            said.mark(Level::Refused, format!("{} is not inside the folder this terminal was opened on", at.display()));
            continue;
        }
        if at.strip_prefix(&root).is_ok_and(|own| own.components().any(|one| one.as_os_str() == ".git")) {
            said.mark(Level::Refused, "it deletes from .git, where the way back is kept");
        }
        let (files, bytes, more) = weight(&at);
        said.targets.push(format!("deletes {}: {}{files} file(s), {bytes} bytes", at.display(),
                                  if more { "more than " } else { "" }));
    }
    if named == 0 {
        said.mark(Level::Refused, "it does not say what it deletes");
    }
}

fn private(text: &str) -> bool {
    let low = text.to_lowercase();
    PRIVATE.iter().any(|name| low.contains(name))
}

/// What a file's words may give away, once its links are followed: said when it stands outside `here`, or when the
/// name it leads to is one a secret is kept under.
fn reads(word: &Word, moved: bool, here: &Path, said: &mut Review) {
    if word.open || moved {
        said.mark(Level::Strict, format!("which files {} reads cannot be told from here", word.text));
        return;
    }
    // One that is not there gives nothing.
    let (Ok(at), Ok(root)) = (fs::canonicalize(here.join(&word.text)), fs::canonicalize(here)) else { return };
    match at.strip_prefix(&root) {
        Err(_) => {
            said.mark(Level::Strict, "it reads outside the folder this terminal was opened on, and the model would read it");
            said.targets.push(format!("reads {}", at.display()));
        }
        Ok(own) if private(&own.to_string_lossy()) => {
            said.mark(Level::Strict, format!("{} may hold a secret, and the model would read it", own.display()));
        }
        Ok(_) => {}
    }
}

/// A file under `at` whose name is one a secret is kept under; `Err` when there are too many to look at.
fn secret_under(at: &Path) -> Result<Option<PathBuf>, ()> {
    let (mut seen, mut left) = (0, vec![at.to_path_buf()]);
    while let Some(next) = left.pop() {
        for entry in fs::read_dir(&next).into_iter().flatten().flatten() {
            seen += 1;
            if seen > LOOKED {
                return Err(());
            }
            if private(&entry.file_name().to_string_lossy()) {
                return Ok(Some(entry.path()));
            }
            if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                left.push(entry.path());
            }
        }
    }
    Ok(None)
}

/// The files a reader's words name, and those its options do.
fn tells(name: &str, part: &Part, moved: bool, here: &Path, said: &mut Review) {
    let (mut flags, mut pattern, mut under) = (true, name == "grep", false);
    let mut named = Vec::new();
    for word in &part.words[1..] {
        let text = word.text.as_str();
        if flags && text == "--" {
            flags = false;
            continue;
        }
        if flags && text.len() > 1 && text.starts_with('-') {
            let short = !text.starts_with("--");
            let grep = name == "grep";
            under |= grep && (short && text.contains('r') || text.starts_with("--r"));
            if grep && (short && text.contains('R') || text.starts_with("--d")) {
                said.mark(Level::Strict, "it follows links to files it does not name");
            }
            if word.open || text.contains('/') || text.starts_with("--f") || text.starts_with("--exclude-f")
                || (grep && short && text.contains('f')) {
                said.mark(Level::Strict, format!("{text} may name a file to read"));
            }
            // The pattern is given by the option: what follows is files.
            pattern &= !(short && text.contains(['e', 'f']) || text.starts_with("--reg") || text.starts_with("--f"));
            continue;
        }
        if std::mem::take(&mut pattern) {
            continue;
        }
        reads(word, moved, here, said);
        named.push(here.join(text));
    }
    if under {
        if named.is_empty() {
            named.push(here.to_path_buf());
        }
        for at in named {
            match secret_under(&at) {
                Ok(None) => {}
                Ok(Some(found)) => {
                    said.mark(Level::Strict, format!("{} may hold a secret, and the model would read it", found.display()));
                }
                Err(()) => said.mark(Level::Strict, "it reads more files than could be looked at"),
            }
        }
    }
}

/// What `command` would do from `here`.
pub fn review(command: &str, here: &Path) -> Review {
    let mut said = Review { level: Level::Plain, reasons: Vec::new(), targets: Vec::new() };
    let parts = match parts(command) {
        Ok(parts) => parts,
        Err(why) => {
            said.mark(Level::Refused, format!("it cannot be examined: {why}"));
            return said;
        }
    };
    let mut moved = false;
    for part in &parts {
        let first = &part.words[0];
        let rest = &part.words[1..];
        for word in part.words.iter().chain(&part.reads) {
            let low = word.text.to_lowercase();
            if low.contains("://") {
                said.targets.push(format!("address {}", word.text));
                said.mark(Level::Strict, "it names an address on the network");
            }
            if private(&low) {
                said.mark(Level::Strict, format!("{} may hold a secret, and the model would read it", word.text));
            }
            if low.contains("/dev/tcp") || low.contains("/dev/udp") {
                said.mark(Level::Refused, "it opens a connection through the shell");
            }
        }
        for file in &part.writes {
            if file.text == "/dev/null" {
                continue;
            }
            if file.open || file.text.starts_with("/dev/") {
                said.mark(Level::Refused, format!("it writes into {}, which cannot be examined", file.text));
            }
            let there = here.join(&file.text).symlink_metadata().is_ok();
            said.mark(Level::Strict, if there { "it writes over a file that is there" } else { "it writes a file" });
            said.targets.push(format!("writes {}", file.text));
        }
        for word in &part.reads {
            reads(word, moved, here, &mut said);
        }
        let Some(name) = program(first) else {
            said.mark(Level::Refused, "the program it runs is not named plainly");
            continue;
        };
        if foreign(first) {
            said.mark(Level::Strict, format!("{} is a program of its own, not examined", first.text));
        }
        let has = |list: &[&str]| rest.iter().any(|word| program(word).is_some_and(|name| among(list, name)));
        if first.text.contains('=') || WORDS_OF_SHELL.contains(&name) {
            said.mark(Level::Refused, format!("it cannot be examined: {name} changes how the rest is run"));
        } else if among(PRIVILEGED, name) {
            said.mark(Level::Refused, "it asks for the rights of the whole machine");
        } else if among(DISKS, name) || name.starts_with("mkfs") {
            said.mark(Level::Refused, "it writes to disks directly");
        } else if LEAVERS.contains(&name) {
            said.mark(Level::Refused, "it can leave something running behind it");
        } else if name == "printf" && rest.first().is_some_and(|word| word.text.starts_with("-v")) {
            said.mark(Level::Refused, "it cannot be examined: it sets a variable, whose name can run a command");
        } else if among(DELETERS, name) {
            deletes(part, moved, here, &mut said);
        } else if among(INTERPRETERS, name) {
            if part.piped {
                said.mark(Level::Refused, "it runs, as a program, text no one has read");
            }
            said.mark(Level::Strict, format!("{name} runs code, which can do anything you can"));
        } else if among(WRAPPERS, name) {
            let hides = has(DELETERS) || has(FETCHERS) || has(INSTALLERS) || has(PRIVILEGED) || has(INTERPRETERS)
                || has(DISKS) || rest.iter().any(|word| word.text.contains("-delete"));
            if hides {
                said.mark(Level::Refused, format!("{name} hides what it runs: write that command alone"));
            }
            said.mark(Level::Strict, format!("{name} can run another command"));
        } else if among(INSTALLERS, name) {
            said.mark(Level::Strict, format!("{name} can download programs and run them"));
        } else if among(FETCHERS, name) {
            said.mark(Level::Strict, format!("{name} can reach the network, change files, or run programs"));
        } else if !READERS.contains(&name) {
            said.mark(Level::Strict, format!("{name} is not a known reader: what it does was not examined"));
        }
        if TELLERS.contains(&name) {
            tells(name, part, moved, here, &mut said);
        }
        moved |= name == "cd";
    }
    said
}
