//! What is offered while a line is typed: the commands that begin so, what a command may be followed by, or an earlier
//! task. The rows stand under the line and go as soon as it is sent.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};

use rustyline::completion::{Completer, Pair};
use rustyline::highlight::Highlighter;
use rustyline::hint::{Hint, Hinter, HistoryHinter};
use rustyline::validate::Validator;
use rustyline::{Context, Helper};

use crate::look::{dim, ink, Colours, Ink};
use crate::session::{HELP, THINKING};
use crate::show;

/// What an empty line says.
pub const FIRST: &str = "a task in your own words, or / to see the commands";
/// The most rows shown under the line.
const SHOWN: usize = 9;

/// One thing the line could become.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Offer {
    /// The whole line, once it is taken.
    pub line: String,
    /// How it is named in its row, and what it does.
    pub name: String,
    pub said: String,
}

impl Offer {
    fn new(line: String, name: &str, said: &str) -> Offer {
        Offer { line, name: show::line(name), said: show::line(said) }
    }
}

/// The commands, as the list of them says: a word, what follows it in capitals, and what it does.
fn commands() -> Vec<Offer> {
    let mut all: Vec<Offer> = Vec::new();
    for row in HELP.lines() {
        if row.starts_with('/') {
            let words: Vec<&str> = row.split_whitespace().collect();
            let named = 1 + words[1..].iter().take_while(|word| word.chars().all(|one| one.is_ascii_uppercase())).count();
            let line = if named > 1 { format!("{} ", words[0]) } else { words[0].to_string() };
            all.push(Offer::new(line, &words[..named].join(" "), &words[named..].join(" ")));
        } else if let Some(last) = all.last_mut().filter(|_| row.starts_with(' ')) {
            last.said = format!("{} {}", last.said, row.trim());
        }
    }
    all
}

/// What `line` could become, the nearest to what is typed first; nothing for a task.
pub fn offers(line: &str, skills: &[(String, String)]) -> Vec<Offer> {
    if !line.starts_with('/') {
        return Vec::new();
    }
    let Some((word, rest)) = line.split_once(' ') else {
        return commands().into_iter().filter(|one| one.line.starts_with(line)).collect();
    };
    let own = |all: &[(&str, &str)]| all.iter().map(|(name, said)| (name.to_string(), said.to_string())).collect::<Vec<_>>();
    let (after, more) = match word {
        "/skill" => (skills.to_vec(), " "),
        "/think" => (THINKING.iter().zip(["it answers at once", "a short thought", "its usual thought", "a long thought, slower"])
            .map(|(name, said)| (name.to_string(), said.to_string())).collect(), ""),
        "/check" => (own(&[("off", "no command must pass any more")]), ""),
        "/keep" => (own(&[("off", "nothing must stay as it is any more")]), ""),
        "/index" => (own(&[("forget", "remove the index of this folder")]), ""),
        "/notes" => (own(&[("drop", "take back the line of this number")]), " "),
        _ => return Vec::new(),
    };
    after.into_iter().filter(|(name, _)| name.starts_with(rest) && name != rest)
        .map(|(name, said)| Offer::new(format!("{word} {name}{more}"), &name, &said)).collect()
}

/// What Tab goes through from `line`: what it could become, or what follows it where all that is missing is a space.
pub fn turns(line: &str, skills: &[(String, String)]) -> Vec<Offer> {
    let all = offers(line, skills);
    match &all[..] {
        [one] if one.line.strip_prefix(line) == Some(" ") => Some(offers(&one.line, skills)).filter(|next| !next.is_empty()).unwrap_or(all),
        _ => all,
    }
}

/// The rows under the line, each within `wide` columns and `most` rows in all.
pub fn rows(all: &[Offer], wide: usize, most: usize) -> Vec<String> {
    let most = most.min(SHOWN);
    let over = if all.len() > most { all.len() + 1 - most.max(1) } else { 0 };
    let mut rows: Vec<String> = all.iter().take(all.len() - over).map(|one| show::fit(&format!("  {:<17} {}", one.name, one.said), wide)).collect();
    if over > 0 && most > 0 {
        rows.push(show::fit(&format!("  and {over} more: type a letter, or Tab goes through them"), wide));
    }
    rows
}

/// What is shown after the line, and the part of it the right arrow takes.
pub struct Shown {
    text: String,
    takes: Option<String>,
}

impl Hint for Shown {
    fn display(&self) -> &str {
        &self.text
    }

    fn completion(&self) -> Option<&str> {
        self.takes.as_deref()
    }
}

/// The line editor's own hands: it asks these at each key.
pub struct Suggests {
    pub skills: Vec<(String, String)>,
    pub colours: Colours,
    /// The columns and rows of the window, asked again each time: it may have been drawn wider.
    pub size: fn() -> (usize, usize),
    /// The columns the prompt takes.
    pub prompt: usize,
    /// How many rows there are below the one the line begins on.
    pub under: Cell<usize>,
    /// The line Tab was typed on, and what it goes through from there.
    pub turning: RefCell<(String, Vec<Offer>)>,
}

impl Suggests {
    /// The rows of `line`: while Tab goes through a list, that list stays, whichever of it the line is on.
    fn listed(&self, line: &str) -> Vec<Offer> {
        let turning = self.turning.borrow();
        if turning.0 == line || turning.1.iter().any(|one| one.line == line) {
            return turning.1.clone();
        }
        drop(turning);
        self.turning.take();
        offers(line, &self.skills)
    }

    /// The rows below the first that `line` and what is shown after it take, a long line going on to the next.
    fn below(&self, line: &str, shown: &str) -> usize {
        let wide = (self.size)().0.max(1);
        let whole = format!("{line}{shown}");
        let last = whole.matches('\n').count();
        last + whole.split('\n').enumerate().map(|(at, row)| {
            let taken = show::wide(row) + if at == 0 { self.prompt } else { 0 };
            // The last row, once full, puts the cursor on the next one.
            if at == last { taken / wide } else { taken.saturating_sub(1) / wide }
        }).sum::<usize>()
    }

    /// What is shown after `line`: the rest of what the right arrow would take, then the rows.
    fn shown(&self, line: &str, earlier: Option<String>) -> Option<Shown> {
        let (wide, high) = (self.size)();
        // A row filled to its last column would take the next one too.
        let room = wide.saturating_sub(self.prompt + show::wide(line) + 1);
        if line.is_empty() {
            return Some(Shown { text: show::fit(FIRST, room), takes: None });
        }
        let all = self.listed(line);
        if all.is_empty() {
            // A task that was given before: on one row, or its end could not be told from what is typed.
            let rest = earlier.filter(|rest| !rest.is_empty() && show::fit(rest, room) == *rest)?;
            return Some(Shown { text: rest.clone(), takes: Some(rest) });
        }
        let rest = all[0].line.strip_prefix(line).unwrap_or("").to_string();
        // Half the window at most: what was said before stays in sight.
        let below = rows(&all, wide.saturating_sub(1), high / 2);
        Some(Shown { text: format!("{rest}\n{}", below.join("\n")), takes: Some(rest).filter(|rest| !rest.is_empty()) })
    }
}

impl Helper for Suggests {}
impl Validator for Suggests {}

impl Hinter for Suggests {
    type Hint = Shown;

    fn hint(&self, line: &str, at: usize, context: &Context<'_>) -> Option<Shown> {
        let shown = if at < line.len() { None } else { self.shown(line, HistoryHinter::new().hint(line, at, context)) };
        self.under.set(self.below(line, shown.as_ref().map_or("", |one| &one.text)));
        shown
    }
}

impl Completer for Suggests {
    type Candidate = Pair;

    fn complete(&self, line: &str, at: usize, _context: &Context<'_>) -> rustyline::Result<(usize, Vec<Pair>)> {
        let all = if at < line.len() { Vec::new() } else { turns(line, &self.skills) };
        self.turning.replace((line.to_string(), all.clone()));
        Ok((0, all.into_iter().map(|one| Pair { display: one.name, replacement: one.line }).collect()))
    }
}

impl Highlighter for Suggests {
    fn highlight_hint<'h>(&self, shown: &'h str) -> Cow<'h, str> {
        let mut parts = shown.split('\n');
        let mut said = dim(parts.next().unwrap_or(""), self.colours);
        for row in parts {
            // The name in its colour, as in the list `/help` gives.
            let cut = row.char_indices().nth(19).map_or(row.len(), |(at, _)| at);
            let (name, rest) = if row.starts_with("  and ") { ("", row) } else { row.split_at(cut) };
            said.push('\n');
            said.push_str(&format!("{}{}", if name.is_empty() { String::new() } else { ink(name, Ink::Sage, self.colours) }, dim(rest, self.colours)));
        }
        Cow::Owned(said)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn suggests(size: fn() -> (usize, usize)) -> Suggests {
        let skills = [("red-first", "a bug to fix\x1b[2J"), ("review", "a change to read")].map(|(name, said)| (name.to_string(), said.to_string()));
        Suggests { skills: skills.into(), colours: Colours::None, size, prompt: 6, under: Cell::new(0), turning: RefCell::default() }
    }

    fn lines(line: &str) -> Vec<String> {
        offers(line, &suggests(|| (80, 40)).skills).into_iter().map(|one| one.line).collect()
    }

    #[test]
    fn sg1_every_command_is_offered_and_says_what_it_does() {
        let listed: Vec<&str> = HELP.lines().filter(|row| row.starts_with('/')).filter_map(|row| row.split_whitespace().next()).collect();
        let all = offers("/", &[]);
        assert_eq!(all.iter().map(|one| one.line.trim_end()).collect::<Vec<_>>(), listed);
        assert!(all.iter().all(|one| one.said.len() > 8 && !one.said.contains("  ")), "{all:?}");
        let of = |line: &str| offers(line, &[]).remove(0);
        assert_eq!((of("/sk").line.as_str(), of("/sk").name.as_str()), ("/skill ", "/skill NAME TASK"));
        assert!(of("/con").said.ends_with("what follows it is added to the task"), "a second row is a part of the first");
        assert_eq!(lines("/th"), ["/think "]);
        assert_eq!((lines("/diff"), lines("/nothing")), (vec!["/diff".to_string()], Vec::new()));
    }

    #[test]
    fn sg2_what_may_follow_a_command_and_nothing_for_a_task() {
        assert_eq!(lines("/skill "), ["/skill red-first ", "/skill review "]);
        assert_eq!(lines("/skill rev"), ["/skill review "]);
        assert_eq!(lines("/think "), ["/think off", "/think low", "/think medium", "/think high"]);
        for none in ["/skill view", "/skill review do it", "/think high", "/check make", "/plan it", "fix / the path", " /", "", "/diff "] {
            assert!(lines(none).is_empty(), "{none:?}");
        }
    }

    #[test]
    fn sg3_what_is_shown_fits_the_window_and_hides_nothing() {
        let sizes: [fn() -> (usize, usize); 3] = [|| (39, 15), || (80, 24), || (200, 60)];
        for size in sizes {
            let one = suggests(size);
            let (wide, high) = size();
            for line in ["/", "/c", "/skill ", "/think "] {
                let shown = one.shown(line, None).expect(line);
                let rows: Vec<&str> = shown.text.split('\n').collect();
                assert!(rows.len() <= 1 + high / 2 && rows.len() <= 1 + SHOWN, "{rows:?}");
                assert!(rows.iter().all(|row| show::fit(row, wide) == *row && !row.contains('\x1b')), "{rows:?}");
                let first = &offers(line, &one.skills)[0].line;
                assert_eq!(format!("{line}{}", shown.completion().unwrap_or("")), *first, "the arrow takes the first");
            }
            let all = offers("/", &[]).len();
            let last = one.shown("/", None).expect("all").text;
            let last = last.rsplit('\n').next().expect("a row").to_string();
            let kept = SHOWN.min(high / 2) - 1;
            assert!(last.starts_with(&format!("  and {} more", all - kept)), "{last}");
        }
        assert!(suggests(|| (80, 24)).shown("/zzz", None).is_none());
    }

    #[test]
    fn sg4_an_earlier_task_is_offered_on_one_row_or_not() {
        let one = suggests(|| (40, 24));
        assert_eq!(one.shown("fix the", Some(" tests".into())).expect("it fits").completion(), Some(" tests"));
        assert!(one.shown("fix the", Some("x".repeat(60))).is_none());
        assert!(one.shown("fix the", Some("a\nb".into())).is_none());
        assert!(one.shown("fix the", None).is_none());
        let empty = one.shown("", None).expect("an empty line says what may be typed");
        assert!(empty.completion().is_none() && empty.text.chars().count() <= 34);
    }

    /// What the editor asks for at a key: the line's hint, or what Tab goes through.
    fn typed(one: &Suggests, line: &str) -> (Option<String>, Vec<String>) {
        let past = rustyline::history::DefaultHistory::new();
        let shown = one.hint(line, line.len(), &Context::new(&past));
        (shown.as_ref().and_then(|shown| shown.completion().map(String::from)),
         shown.map_or(Vec::new(), |shown| shown.text.split('\n').skip(1).map(String::from).collect()))
    }

    #[test]
    fn sg6_the_arrow_takes_the_first_and_tab_goes_through_the_rows() {
        let one = suggests(|| (80, 40));
        let past = rustyline::history::DefaultHistory::new();
        let tab = |line: &str| one.complete(line, line.len(), &Context::new(&past)).expect("a list").1
            .into_iter().map(|pair| pair.replacement).collect::<Vec<_>>();
        assert_eq!(typed(&one, "/skill").0.as_deref(), Some(" "), "a command typed whole still takes what follows it");
        assert_eq!(tab("/skill"), ["/skill red-first ", "/skill review "], "nothing else could follow");
        assert_eq!(tab("/plan"), ["/plan "]);
        let rows = typed(&one, "/").1;
        for turned in tab("/") {
            assert_eq!(typed(&one, &turned).1, rows, "the list stays while Tab goes through it: {turned}");
        }
        assert_eq!(typed(&one, "/").1, rows);
        assert_eq!(typed(&one, "/dif").1.len(), 1, "a key typed ends the round");
        assert_eq!(typed(&one, "/diff").1.len(), 1);
        assert!(one.complete("/skill", 2, &Context::new(&past)).expect("a list").1.is_empty(), "in the middle of a line");
    }

    #[test]
    fn sg7_the_rows_a_line_takes_are_counted_wrapped_ones_too() {
        let one = suggests(|| (30, 24));
        for (line, rows) in [("", 0), ("fix it", 0), (&"x".repeat(23), 0), (&"x".repeat(24), 1), (&"x".repeat(40), 1), ("/diff", 1), ("/think ", 4)] {
            typed(&one, line);
            assert_eq!(one.under.get(), rows, "{line:?}");
        }
        let past = rustyline::history::DefaultHistory::new();
        assert!(one.hint(&"x".repeat(60), 3, &Context::new(&past)).is_none());
        assert_eq!(one.under.get(), 2, "the cursor in the middle of a long line");
    }

    #[test]
    fn sg5_colours_change_no_width() {
        let one = Suggests { colours: Colours::Nord, ..suggests(|| (80, 24)) };
        let shown = one.shown("/", None).expect("all").text;
        let drawn = one.highlight_hint(&shown).into_owned();
        assert!(drawn.contains('\x1b'));
        let mut bare = String::new();
        let mut rest = drawn.as_str();
        while let Some((before, after)) = rest.split_once('\x1b') {
            bare.push_str(before);
            rest = after.split_once('m').expect("a colour ends").1;
        }
        bare.push_str(rest);
        assert_eq!(bare, shown);
    }
}
