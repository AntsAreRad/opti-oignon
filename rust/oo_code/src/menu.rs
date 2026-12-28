//! The menu `oo code` opens on when it is given no task: what may be chosen, and what each key does to it.
//!
//! It knows nothing of the terminal: keys come in, rows go out.

use crate::look::{bold, dim, ink, Colours, Ink};
use crate::session::THINKING;
use crate::show;

/// How many models are shown at once.
const SHOWN: usize = 10;

pub const TOUR: &str = "\
1. Your folder is copied to a closed workspace. The agent reads, writes and runs things there, never in your folder.
2. Say what you want in your own words. /plan TASK first has it propose, with nothing written.
3. /check COMMAND gives the test that must pass: the agent tries again while it fails.
4. /diff shows what changed. /apply writes it to your folder, after your yes. /undo takes the last task back.
5. A task that stops half-way goes on with /continue. /help lists the rest.";

/// The introduction, broken between words to fit; what goes on from a line stands under its words.
pub fn tour(wide: usize) -> Vec<String> {
    let mut rows = Vec::new();
    for line in TOUR.lines() {
        let mut row = String::new();
        for word in line.split(' ') {
            if row.chars().count() + word.chars().count() >= wide && !row.trim().is_empty() {
                rows.push(std::mem::replace(&mut row, "  ".into()));
            }
            row.push_str(if row.trim().is_empty() { "" } else { " " });
            row.push_str(word);
        }
        rows.push(row);
    }
    rows
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    Up,
    Down,
    Left,
    Right,
    Enter,
    Back,
    Quit,
    Letter(char),
}

/// The keys in what a terminal sends, a piece at a time: one that is cut waits for its end.
#[derive(Default)]
pub struct Keys {
    held: Vec<u8>,
    /// How often nothing came since.
    silent: u8,
}

impl Keys {
    /// Nothing came for a while. An escape that nothing follows is that key; the start of another is let go.
    pub fn silence(&mut self) -> Option<Key> {
        self.silent = self.silent.saturating_add(1);
        if self.silent < 3 || self.held.is_empty() {
            return None;
        }
        (std::mem::take(&mut self.held) == [0x1b]).then_some(Key::Back)
    }

    pub fn read(&mut self, sent: &[u8]) -> Vec<Key> {
        self.silent = 0;
        self.held.extend_from_slice(sent);
        let all = std::mem::take(&mut self.held);
        let (mut out, mut left) = (Vec::new(), all.as_slice());
        while let Some((&first, rest)) = left.split_first() {
            let (key, taken) = match (first, rest) {
                // Its end has not come yet. None is this long: it would be held for ever.
                (0x1b, []) => break,
                (0x1b, [b'[' | b'O', after @ ..]) => match after.iter().position(|one| (0x40..=0x7e).contains(one)) {
                    None if after.len() < 32 => break,
                    None => (None, left.len()),
                    Some(0) => (match after[0] {
                        b'A' => Some(Key::Up),
                        b'B' => Some(Key::Down),
                        b'C' => Some(Key::Right),
                        b'D' => Some(Key::Left),
                        _ => None,
                    }, 3),
                    // Another key's: all of it goes, or its end would be read as letters.
                    Some(end) => (None, end + 3),
                },
                (0x1b, _) => (Some(Key::Back), 1),
                (b'\r' | b'\n', _) => (Some(Key::Enter), 1),
                (3 | 4, _) => (Some(Key::Quit), 1),
                (b' '..=b'~', _) => (Some(Key::Letter(char::from(first))), 1),
                _ => (None, 1),
            };
            out.extend(key);
            left = &left[taken..];
        }
        self.held = left.to_vec();
        out
    }
}

/// What the person chose; the menu is gone, but for the two it comes back from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chosen {
    Work,
    Plan,
    /// The command that must pass is to be typed.
    Check,
    Share,
    Tour,
    Quit,
}

const ROWS: usize = 8;

#[derive(Clone, Debug, Default)]
pub struct Menu {
    at: usize,
    /// The models of the application, once it has answered; the one asked for, or none for the application's choice.
    models: Vec<String>,
    pub model: String,
    pub think: String,
    pub check: String,
    /// Where the choice of a model is, while it is open.
    open: Option<usize>,
}

impl Menu {
    pub fn new(models: Vec<String>, model: String, think: String, check: String) -> Menu {
        Menu { models, model, think, check, ..Menu::default() }
    }

    fn turn(&mut self, on: bool) {
        // The application's own choice comes before the levels.
        let now = THINKING.iter().position(|one| *one == self.think).map_or(0, |at| at + 1);
        let all = THINKING.len() + 1;
        let next = if on { (now + 1) % all } else { (now + all - 1) % all };
        self.think = next.checked_sub(1).map_or(String::new(), |at| THINKING[at].to_string());
    }

    pub fn press(&mut self, key: Key) -> Option<Chosen> {
        if let Some(at) = self.open {
            let all = self.models.len() + 1;
            self.open = match key {
                Key::Up | Key::Letter('k') => Some((at + all - 1) % all),
                Key::Down | Key::Letter('j') => Some((at + 1) % all),
                Key::Enter | Key::Right => {
                    self.model = at.checked_sub(1).map_or(String::new(), |at| self.models[at].clone());
                    None
                }
                Key::Back | Key::Left | Key::Letter('q') => None,
                Key::Quit => return Some(Chosen::Quit),
                Key::Letter(_) => Some(at),
            };
            return None;
        }
        match key {
            Key::Up | Key::Letter('k') => self.at = (self.at + ROWS - 1) % ROWS,
            Key::Down | Key::Letter('j') => self.at = (self.at + 1) % ROWS,
            Key::Letter(digit @ '1'..='8') => {
                self.at = digit as usize - '1' as usize;
                return self.enter();
            }
            Key::Left if self.at == 3 => self.turn(false),
            Key::Right if self.at == 3 => self.turn(true),
            Key::Enter => return self.enter(),
            Key::Quit | Key::Letter('q') => return Some(Chosen::Quit),
            _ => {}
        }
        None
    }

    fn enter(&mut self) -> Option<Chosen> {
        match self.at {
            0 => return Some(Chosen::Work),
            1 => return Some(Chosen::Plan),
            2 => self.open = Some(self.models.iter().position(|one| *one == self.model).map_or(0, |at| at + 1)),
            3 => self.turn(true),
            4 => return Some(Chosen::Check),
            5 => return Some(Chosen::Share),
            6 => return Some(Chosen::Tour),
            _ => return Some(Chosen::Quit),
        }
        None
    }

    /// The rows as they are now, none longer than the terminal is wide.
    pub fn rows(&self, wide: usize, colours: Colours) -> Vec<String> {
        let cut = show::fit;
        let row = |chosen: bool, name: &str, said: &str| {
            let said = cut(said, wide.saturating_sub(26));
            let name = format!("{name:<20}");
            let mark = if chosen { ink("\u{203a}", Ink::Mark, colours) } else { " ".into() };
            format!("  {mark} {}{}", if chosen { bold(&name, colours) } else { name }, dim(&said, colours)).trim_end().to_string()
        };
        let own = "the application's choice";
        if let Some(at) = self.open {
            let from = at.saturating_sub(SHOWN / 2).min((self.models.len() + 1).saturating_sub(SHOWN));
            let mut rows = vec![format!("  {}", ink("Which model works", Ink::Sage, colours))];
            rows.extend([own].into_iter().chain(self.models.iter().map(String::as_str)).enumerate().skip(from).take(SHOWN).map(|(here, name)| {
                let name = cut(name, wide.saturating_sub(6));
                if here == at { format!("  {} {}", ink("\u{203a}", Ink::Mark, colours), bold(&name, colours)) } else { format!("    {name}") }
            }));
            rows.push(dim(&cut("  Enter takes it, Esc goes back", wide), colours));
            return rows;
        }
        let or = |said: &str, none: &str| if said.is_empty() { none.to_string() } else { said.to_string() };
        let mut rows: Vec<String> = [
            ("Work here", "give it tasks, on a copy of this folder".to_string()),
            ("Plan first", "it reads and proposes, nothing is written".into()),
            ("Model", or(&self.model, own)),
            ("Thinking", format!("< {} >", or(&self.think, own))),
            ("Check", or(&self.check, "no command must pass yet")),
            ("Share this window", "let the agent ask to run commands here".into()),
            ("How it works", "five lines".into()),
            ("Quit", String::new()),
        ].iter().enumerate().map(|(here, (name, said))| row(here == self.at, &format!("{} {name}", here + 1), said)).collect();
        rows.push(dim(&cut("  Arrows or a number, Enter to choose", wide), colours));
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn menu() -> Menu {
        Menu::new(["a:1", "b\x1b[2J:2", "c:3"].map(String::from).into(), String::new(), String::new(), String::new())
    }

    #[test]
    fn mn1_keys_are_read_however_they_come() {
        let read = |sent: &[u8]| Keys::default().read(sent);
        assert_eq!(read(b"\x1b[A\x1bOB\x1b[C\x1b[D\r"), [Key::Up, Key::Down, Key::Right, Key::Left, Key::Enter]);
        // Delete, a function key, a pasted text's marks: none is a letter or a way back.
        assert_eq!(read(b"\x1b[3~\x1b[15~\x1b[1;5A\x1b[200~2"), [Key::Letter('2')]);
        assert_eq!(read(b"\x03\xc3\xa9q\x04"), [Key::Quit, Key::Letter('q'), Key::Quit]);
        // Cut anywhere, with a wait between, a key is the same key.
        let sent = b"\x1b[B\x1b[3~\x1b[B1";
        for cut in 0..sent.len() {
            let mut keys = Keys::default();
            let mut said = keys.read(&sent[..cut]);
            said.extend(keys.silence());
            said.extend(keys.read(&sent[cut..]));
            assert_eq!(said, [Key::Down, Key::Down, Key::Letter('1')], "{cut}");
        }
        let mut keys = Keys::default();
        assert_eq!(keys.read(b"\x1b"), []);
        assert_eq!([keys.silence(), keys.silence(), keys.silence(), keys.silence()], [None, None, Some(Key::Back), None]);
        keys.read(&[b"\x1b[".as_slice(), &[b'1'; 5000]].concat());
        assert!(keys.held.len() < 40);
    }

    #[test]
    fn mn2_each_row_does_what_it_says() {
        let due = [Some(Chosen::Work), Some(Chosen::Plan), None, None, Some(Chosen::Check), Some(Chosen::Share), Some(Chosen::Tour), Some(Chosen::Quit)];
        for (at, due) in due.into_iter().enumerate() {
            let mut one = menu();
            (0..at).for_each(|_| assert_eq!(one.press(Key::Down), None));
            assert!(one.rows(80, Colours::None)[at].contains('\u{203a}'));
            assert_eq!(one.press(Key::Enter), due, "{at}");
            assert_eq!(menu().press(Key::Letter(char::from(b'1' + at as u8))), due, "{at}");
        }
        for key in [Key::Quit, Key::Letter('q')] {
            assert_eq!(menu().press(key), Some(Chosen::Quit));
        }
        // An escape is a way back, and there is nowhere to go back to: it never ends the program.
        assert_eq!([menu().press(Key::Letter('9')), menu().press(Key::Back)], [None, None]);
    }

    #[test]
    fn mn3_a_model_and_a_level_are_chosen() {
        let mut one = menu();
        one.press(Key::Letter('3'));
        assert!(one.rows(80, Colours::None)[1].contains("the application's choice"));
        [Key::Down, Key::Down, Key::Down].into_iter().for_each(|key| { one.press(key); });
        assert_eq!((one.press(Key::Enter), one.model.as_str()), (None, "c:3"));
        // Gone back from, it stays; the first is the application's own again.
        [Key::Enter, Key::Up, Key::Back].into_iter().for_each(|key| { one.press(key); });
        assert_eq!(one.model, "c:3");
        [Key::Enter, Key::Down, Key::Enter].into_iter().for_each(|key| { one.press(key); });
        assert_eq!(one.model, "");
        one.press(Key::Down);
        let said: Vec<String> = (0..5).map(|_| { one.press(Key::Right); one.think.clone() }).collect();
        assert_eq!(said, ["off", "low", "medium", "high", ""]);
        one.press(Key::Left);
        assert_eq!(one.think, "high");
    }

    #[test]
    fn mn5_the_introduction_fits_and_loses_no_word() {
        let words = |text: &str| text.split_whitespace().map(String::from).collect::<Vec<_>>();
        for wide in [30, 60, 200] {
            let rows = tour(wide);
            assert!(rows.iter().all(|row| row.chars().count() <= wide), "{rows:?}");
            assert_eq!(words(&rows.join(" ")), words(TOUR));
        }
    }

    #[test]
    fn mn4_its_rows_fit_and_hide_nothing() {
        let mut one = Menu::new((0..40).map(|at| format!("model-{at}\x1b[2J{}", "\u{6a21}x".repeat(200))).collect(), "m\x1b[H".into(), String::new(), "z".repeat(300));
        for open in [false, true] {
            if open {
                one.press(Key::Letter('3'));
                (0..25).for_each(|_| { one.press(Key::Down); });
            }
            for wide in [30, 80] {
                let rows = one.rows(wide, Colours::None);
                assert!(rows.len() <= 12 && rows.iter().all(|row| show::fit(row, wide) == *row && !row.contains('\x1b')), "{rows:?}");
            }
        }
        assert!(one.rows(80, Colours::None).iter().any(|row| row.contains('\u{203a}') && row.contains("model-24")));
    }
}
