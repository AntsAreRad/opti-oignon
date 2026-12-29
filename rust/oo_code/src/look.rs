//! What `oo code` looks like: an onion in pixels, as in the application, its colours, and nothing where they cannot show.

use crate::show;

/// The onion, one character a pixel: `s` its sprout, `o` its skin, `h` where the light falls, `r` its roots.
const ONION: [&str; 12] = [
    "...s...s...",
    "....s.s....",
    ".....s.....",
    "....ooo....",
    "...hoooo...",
    "..hoooooo..",
    ".hhooooooo.",
    "ohhoooooooo",
    "ohooooooooo",
    ".ooooooooo.",
    "...ooooo...",
    "....r.r....",
];
/// The columns of its skin lines on rows 3 to 10, for each quarter of its turn; it comes to rest on the first.
const LINES: [[&[usize]; 8]; 4] = [
    [&[5], &[4, 6], &[4, 7], &[3, 7], &[3, 7], &[3, 7], &[4, 7], &[5]],
    [&[5], &[5], &[3, 6], &[2, 6], &[2, 6], &[2, 6], &[3, 6], &[5]],
    [&[5], &[4, 6], &[2, 5, 8], &[1, 5, 9], &[1, 5, 9], &[1, 5, 9], &[2, 5, 8], &[4, 6]],
    [&[5], &[5], &[4, 7], &[4, 8], &[4, 8], &[4, 8], &[4, 7], &[5]],
];
/// The pictures of the beginning: it grows from its roots, then turns once.
pub const GROWS: usize = 6;
pub const PICTURES: usize = GROWS + LINES.len();

/// The colours `oo code` wears: those of the Nord theme, the same for everyone, as finely as the terminal shows them; or
/// the terminal's own eight, by their names, whatever theme it wears.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Colours {
    None,
    Own,
    /// The nearest of the 256 every such terminal has.
    Near,
    Nord,
}

impl Colours {
    /// As the terminal says of itself: `term` its TERM, `deep` its COLORTERM, `ground` its COLORFGBG; and as the person
    /// asked by OO_CODE_COLOURS, where `terminal` keeps the terminal's own.
    pub fn of(shown: bool, refused: bool, term: &str, deep: &str, ground: &str, asked: &str) -> Colours {
        if !shown || refused || term.is_empty() || term == "dumb" {
            return Colours::None;
        }
        // Nord is made for a dark ground: on a light one its yellow and its white could not be read.
        let light = matches!(ground.rsplit(';').next(), Some("7" | "15"));
        if asked == "terminal" || (light && asked != "nord") {
            Colours::Own
        } else if matches!(deep, "truecolor" | "24bit") {
            Colours::Nord
        } else if term.contains("256color") {
            Colours::Near
        } else {
            Colours::Own
        }
    }
}

/// What a colour is for: the parts of the onion, what may be typed or goes well, what marks a place, what warns, what is
/// taken away or fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ink {
    Skin,
    Light,
    Line,
    Sage,
    Root,
    Mark,
    Warning,
    Gone,
}

impl Ink {
    /// Its colour, for the letters or for the ground under them.
    fn code(self, ground: bool, colours: Colours) -> String {
        // Its name among the eight, its place among the 256, and Nord's own.
        let (name, near, (red, green, blue)) = match self {
            Ink::Line | Ink::Gone => (1, 131, (0xbf, 0x61, 0x6a)),
            Ink::Sage => (2, 108, (0xa3, 0xbe, 0x8c)),
            Ink::Root | Ink::Warning => (3, 222, (0xeb, 0xcb, 0x8b)),
            Ink::Skin => (5, 139, (0xb4, 0x8e, 0xad)),
            Ink::Mark => (6, 110, (0x88, 0xc0, 0xd0)),
            Ink::Light => (7, 254, (0xe5, 0xe9, 0xf0)),
        };
        let at = if ground { 40 } else { 30 };
        match colours {
            Colours::Nord => format!("{};2;{red};{green};{blue}", at + 8),
            Colours::Near => format!("{};5;{near}", at + 8),
            _ => (at + name).to_string(),
        }
    }
}

pub fn ink(text: &str, ink: Ink, colours: Colours) -> String {
    if colours == Colours::None { text.to_string() } else { format!("\x1b[{}m{text}\x1b[0m", ink.code(false, colours)) }
}

pub fn bold(text: &str, colours: Colours) -> String {
    if colours == Colours::None { text.to_string() } else { format!("\x1b[1m{text}\x1b[0m") }
}

pub fn dim(text: &str, colours: Colours) -> String {
    if colours == Colours::None { text.to_string() } else { format!("\x1b[2m{text}\x1b[0m") }
}

fn pixel(picture: usize, across: usize, down: usize) -> Option<Ink> {
    // Two rows more at each picture, from the roots up.
    if picture < GROWS && down + 2 * (picture + 1) < ONION.len() {
        return None;
    }
    let turn = (picture + 1).saturating_sub(GROWS) % LINES.len();
    match ONION[down].as_bytes()[across] {
        b's' => Some(Ink::Sage),
        b'r' => Some(Ink::Root),
        b'o' | b'h' if (3..11).contains(&down) && LINES[turn][down - 3].contains(&across) => Some(Ink::Line),
        b'o' => Some(Ink::Skin),
        b'h' => Some(Ink::Light),
        _ => None,
    }
}

/// One picture of the onion, two of its rows in one of the terminal's: six rows, eleven wide.
pub fn onion(picture: usize, colours: Colours) -> Vec<String> {
    (0..ONION.len() / 2).map(|row| (0..11).map(|across| {
        let (over, under) = (pixel(picture, across, 2 * row), pixel(picture, across, 2 * row + 1));
        match (over, under) {
            (None, None) => " ".to_string(),
            _ if colours == Colours::None => "\u{2588}".into(),
            (Some(over), None) => format!("\x1b[{}m\u{2580}\x1b[0m", over.code(false, colours)),
            (None, Some(under)) => format!("\x1b[{}m\u{2584}\x1b[0m", under.code(false, colours)),
            (Some(over), Some(under)) => format!("\x1b[{};{}m\u{2580}\x1b[0m", over.code(false, colours), under.code(true, colours)),
        }
    }).collect()).collect()
}

/// The onion with words at its side, from its second row.
pub fn head(picture: usize, words: &[String], colours: Colours) -> Vec<String> {
    onion(picture, colours).into_iter().enumerate().map(|(row, drawn)| {
        let said = row.checked_sub(1).and_then(|at| words.get(at)).map_or("", String::as_str);
        format!("  {drawn}   {said}").trim_end().to_string()
    }).collect()
}

/// What shows that a run goes on: a mark that swells, and the time it has taken.
pub fn alive(beat: usize, seconds: u64, wide: usize, colours: Colours) -> String {
    let mark = ["\u{b7}", "\u{2022}", "\u{25cf}", "\u{2022}"][beat % 4];
    let took = crate::live::took(seconds);
    format!("  {} {}", ink(mark, Ink::Sage, colours), dim(&show::fit(&format!("at work, {took}; Ctrl+C stops it"), wide.saturating_sub(4)), colours))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row as it is seen: without its colours.
    fn seen(row: &str) -> String {
        let mut out = String::new();
        let mut rest = row;
        while let Some((before, after)) = rest.split_once('\x1b') {
            out.push_str(before);
            rest = after.split_once('m').map_or("", |(_, after)| after);
        }
        out + rest
    }

    #[test]
    fn lk1_the_onion_grows_and_keeps_its_place() {
        for colours in [Colours::None, Colours::Own, Colours::Nord] {
            let drawn = (0..6).map(|row| (0..11).filter(|at| [2 * row, 2 * row + 1].iter().any(|down| ONION[*down].as_bytes()[*at] != b'.')).count()).sum::<usize>();
            let mut filled = 0;
            for picture in 0..PICTURES {
                let rows = onion(picture, colours);
                assert!(rows.len() == 6 && rows.iter().all(|row| seen(row).chars().count() == 11), "{picture}");
                let now = rows.iter().flat_map(|row| seen(row).chars().collect::<Vec<_>>()).filter(|one| *one != ' ').count();
                assert!(now >= filled && (picture + 1 >= GROWS) == (now == drawn), "{picture}: {now}");
                filled = now;
            }
        }
        assert_ne!(onion(GROWS, Colours::Own), onion(GROWS + 1, Colours::Own), "it does not turn");
    }

    #[test]
    fn lk2_no_colour_where_none_is_shown() {
        for (shown, refused, term) in [(true, true, "xterm"), (false, false, "xterm"), (true, false, "dumb"), (true, false, "")] {
            for asked in ["", "nord", "terminal"] {
                assert_eq!(Colours::of(shown, refused, term, "truecolor", "", asked), Colours::None, "{term}");
            }
        }
        let words = [bold("a", Colours::None), ink("b", Ink::Mark, Colours::None), dim("c", Colours::None)];
        assert!(!head(PICTURES - 1, &words, Colours::None).concat().contains('\x1b') && !alive(1, 5, 80, Colours::None).contains('\x1b'));
        assert!(alive(0, 125, 80, Colours::None).contains("2 min 05 s"));
        assert!([5, 12, 30].iter().all(|wide| alive(0, 125, *wide, Colours::None).chars().count() <= *wide));
    }

    /// Every colour drawn, as the terminal is told it.
    fn drawn(colours: Colours) -> Vec<String> {
        let all = [Ink::Skin, Ink::Light, Ink::Line, Ink::Sage, Ink::Root, Ink::Mark, Ink::Warning, Ink::Gone];
        let words = all.map(|one| ink("x", one, colours));
        let whole = (0..PICTURES).flat_map(|picture| onion(picture, colours)).chain(words).chain([alive(0, 5, 80, colours)]).collect::<String>();
        whole.split("\x1b[").skip(1).filter_map(|rest| rest.split_once('m')).map(|(codes, _)| codes.to_string()).collect()
    }

    #[test]
    fn lk3_the_terminal_keeps_its_own_when_asked() {
        for code in drawn(Colours::Own).iter().flat_map(|codes| codes.split(';')) {
            // Named ones alone: a number of a colour's own would stay as it is under another theme. Neither black, which is
            // the ground of many.
            let code: u8 = code.parse().unwrap();
            assert!(matches!(code, 0..=2 | 31..=37 | 41..=47), "{code}");
        }
        assert_eq!(Colours::of(true, false, "xterm-256color", "truecolor", "", "terminal"), Colours::Own);
    }

    #[test]
    fn lk4_the_colours_are_nord_for_everyone() {
        for (term, deep, ground, asked, due) in [
            ("alacritty", "truecolor", "", "", Colours::Nord), ("xterm-256color", "24bit", "15;0", "", Colours::Nord),
            ("xterm-256color", "", "", "", Colours::Near), ("linux", "", "", "", Colours::Own),
            // A light ground, where Nord would not be read, unless it is asked for.
            ("xterm-256color", "truecolor", "0;15", "", Colours::Own), ("xterm-256color", "truecolor", "0;default;7", "", Colours::Own),
            ("xterm-256color", "truecolor", "0;15", "nord", Colours::Nord),
        ] {
            assert_eq!(Colours::of(true, false, term, deep, ground, asked), due, "{term} {deep} {ground} {asked}");
        }
        // The theme's own six, letters and grounds; nothing named, which another theme would change.
        let theme = ["191;97;106", "163;190;140", "235;203;139", "180;142;173", "136;192;208", "229;233;240"];
        for code in drawn(Colours::Nord).iter().filter(|code| !matches!(code.as_str(), "0" | "1" | "2")) {
            let left = theme.iter().fold(code.clone(), |left, one| left.replace(one, "*"));
            assert!(matches!(left.as_str(), "38;2;*" | "48;2;*" | "38;2;*;48;2;*"), "{code}");
        }
        assert_eq!(ink("x", Ink::Sage, Colours::Nord), "\x1b[38;2;163;190;140mx\x1b[0m");
        assert_eq!(ink("x", Ink::Gone, Colours::Near), "\x1b[38;5;131mx\x1b[0m");
        assert!(drawn(Colours::Near).iter().all(|code| matches!(code.as_str(), "0" | "2") || code.starts_with("38;5;") || code.starts_with("48;5;")));
    }
}
