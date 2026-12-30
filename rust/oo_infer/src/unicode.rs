//! What a character is, in the version of Unicode the tokenizers were made with.
use crate::unicode_tables::{CASES, FIRST, KINDS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Unassigned,
    Letter,
    /// A mark that takes no room: an accent.
    Mark,
    /// A mark that takes room of its own.
    WideMark,
    Number,
    Punctuation,
    /// Control, format, private use.
    Control,
    /// A symbol or a space.
    Other,
}

pub fn kind(given: char) -> Kind {
    let at = KINDS.partition_point(|run| run >> 3 <= u32::from(given));
    match KINDS[at - 1] & 7 {
        1 => Kind::Letter,
        2 => Kind::Mark,
        3 => Kind::Number,
        4 => Kind::Punctuation,
        5 => Kind::Control,
        6 => Kind::Other,
        7 => Kind::WideMark,
        _ => Kind::Unassigned,
    }
}

/// Whether `given` is a small letter, a capital, or neither: a letter of no case, a mark, anything else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Case {
    Small,
    Capital,
    Neither,
}

pub fn case(given: char) -> Case {
    let at = CASES.partition_point(|run| run >> 3 <= u32::from(given));
    match CASES[at - 1] & 7 {
        1 => Case::Small,
        2 => Case::Capital,
        _ => Case::Neither,
    }
}

/// The lowercase of `given` where it is one character, itself otherwise.
pub fn lower(given: char) -> char {
    if given == '\u{130}' {
        return 'i';
    }
    let mut small = given.to_lowercase();
    match (small.next(), small.next()) {
        // A letter given a small form by a later version has none here.
        (Some(one), None) if kind(one) != Kind::Unassigned && kind(given) != Kind::Unassigned => one,
        _ => given,
    }
}

/// `given` without its accents: the first character it decomposes to, or all the letters of a syllable of Hangul.
pub fn bare(given: char) -> impl Iterator<Item = char> {
    let syllable = u32::from(given).wrapping_sub(0xAC00);
    let letters = if syllable < 11_172 {
        let last = syllable % 28;
        [0x1100 + syllable / 588, 0x1161 + syllable % 588 / 28, if last == 0 { 0 } else { 0x11A7 + last }]
    } else {
        [u32::from(first(given)), 0, 0]
    };
    letters.into_iter().enumerate().filter(|&(at, letter)| at == 0 || letter != 0).filter_map(|(_, letter)| char::from_u32(letter))
}

fn first(given: char) -> char {
    let point = u32::from(given);
    match FIRST.binary_search_by_key(&point, |pair| pair.0) {
        Ok(at) => char::from_u32(FIRST[at].1).unwrap_or(given),
        Err(_) => given,
    }
}
