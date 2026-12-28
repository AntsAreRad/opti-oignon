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

/// Whether the terminal shows colours. They are its own, by their names: whatever theme it wears, `oo code` wears it too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Colours {
    None,
    Own,
}

impl Colours {
    /// As the terminal says of itself.
    pub fn of(shown: bool, refused: bool, term: &str) -> Colours {
        if !shown || refused || term.is_empty() || term == "dumb" { Colours::None } else { Colours::Own }
    }
}

/// What a colour is for: the parts of the onion, what may be typed or goes well, what marks a place, what warns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ink {
    Skin,
    Light,
    Line,
    Sage,
    Root,
    Mark,
    Warning,
}

impl Ink {
    /// One of the eight colours a theme names, for the letters or for the ground under them.
    fn code(self, ground: bool) -> u8 {
        let colour = match self {
            Ink::Line => 1,
            Ink::Sage => 2,
            Ink::Root | Ink::Warning => 3,
            Ink::Skin => 5,
            Ink::Mark => 6,
            Ink::Light => 7,
        };
        if ground { 40 + colour } else { 30 + colour }
    }
}

pub fn ink(text: &str, ink: Ink, colours: Colours) -> String {
    if colours == Colours::None { text.to_string() } else { format!("\x1b[{}m{text}\x1b[0m", ink.code(false)) }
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
            (Some(over), None) => format!("\x1b[{}m\u{2580}\x1b[0m", over.code(false)),
            (None, Some(under)) => format!("\x1b[{}m\u{2584}\x1b[0m", under.code(false)),
            (Some(over), Some(under)) => format!("\x1b[{};{}m\u{2580}\x1b[0m", over.code(false), under.code(true)),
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
        for colours in [Colours::None, Colours::Own] {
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
        for (shown, refused, term, due) in [
            (true, false, "xterm-256color", Colours::Own), (true, false, "alacritty", Colours::Own), (true, true, "xterm", Colours::None),
            (false, false, "xterm", Colours::None), (true, false, "dumb", Colours::None), (true, false, "", Colours::None),
        ] {
            assert_eq!(Colours::of(shown, refused, term), due, "{term}");
        }
        let words = [bold("a", Colours::None), ink("b", Ink::Mark, Colours::None), dim("c", Colours::None)];
        assert!(!head(PICTURES - 1, &words, Colours::None).concat().contains('\x1b') && !alive(1, 5, 80, Colours::None).contains('\x1b'));
        assert!(alive(0, 125, 80, Colours::None).contains("2 min 05 s"));
        assert!([5, 12, 30].iter().all(|wide| alive(0, 125, *wide, Colours::None).chars().count() <= *wide));
    }

    #[test]
    fn lk3_the_colours_are_those_of_the_terminal() {
        let all = [Ink::Skin, Ink::Light, Ink::Line, Ink::Sage, Ink::Root, Ink::Mark, Ink::Warning];
        let words = all.map(|one| ink("x", one, Colours::Own));
        let drawn = (0..PICTURES).flat_map(|picture| onion(picture, Colours::Own)).chain(words).chain([alive(0, 5, 80, Colours::Own)]).collect::<String>();
        for code in drawn.split("\x1b[").skip(1).filter_map(|rest| rest.split_once('m')).flat_map(|(codes, _)| codes.split(';')) {
            // Named ones alone: a number of a colour's own would stay as it is under another theme. Neither black, which is
            // the ground of many.
            let code: u8 = code.parse().unwrap();
            assert!(matches!(code, 0..=2 | 31..=37 | 41..=47), "{code}");
        }
    }
}
