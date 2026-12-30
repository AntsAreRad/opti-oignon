//! How a text is cut into words before a vocabulary is looked in.
use crate::unicode::{bare, case, kind, lower, Case, Kind};

/// The lines of `text` and the runs of line ends between them.
pub fn cut_lines(text: &str) -> impl Iterator<Item = &str> {
    let mut rest = text;
    std::iter::from_fn(move || {
        let ends = rest.starts_with('\n');
        let at = rest.find(|one| (one == '\n') != ends).unwrap_or(rest.len());
        let (line, after) = rest.split_at(at);
        rest = after;
        Some(line).filter(|line| !line.is_empty())
    })
}

/// `text` cut as the tokenizers of Qwen and Llama 3 cut it.
///
/// `'s 't 'm 'd 're 've 'll`, whatever their case; letters, after at most one character that is no digit and no line
/// end; digits; signs, after at most one space and with the line ends that follow; spaces up to a line end; spaces but
/// the last one, which goes with what follows; spaces.
pub fn cut_words(text: &str, digits: usize, marks: bool) -> Vec<&str> {
    cut(text, digits, marks, false)
}

/// `text` cut as the tokenizers of GPT-4o and Llama 4 cut it.
///
/// Letters and marks, after at most one character that is no letter, no digit and no line end, up to the first capital
/// that comes after a small letter, with the `'s 't 'm 'd 're 've 'll` that follows; three digits at most; signs, with
/// the line ends and the bars that follow; spaces as above.
pub fn cut_cased(text: &str) -> Vec<&str> {
    cut(text, 3, false, true)
}

fn cut(text: &str, digits: usize, marks: bool, cased: bool) -> Vec<&str> {
    let letters: Vec<(usize, char, Kind)> = text.char_indices().map(|(at, one)| (at, one, kind(one))).collect();
    let count = letters.len();
    let char_at = |at: usize| letters.get(at).map(|one| one.1);
    let is_letter = |at: usize| letters.get(at).is_some_and(|one| one.2 == Kind::Letter || marks && matches!(one.2, Kind::Mark | Kind::WideMark));
    let is_number = |at: usize| letters.get(at).is_some_and(|one| one.2 == Kind::Number);
    let is_space = |at: usize| letters.get(at).is_some_and(|one| one.1.is_whitespace());
    let is_sign = |at: usize| at < count && !is_space(at) && !is_letter(at) && !is_number(at);
    let is_line = |at: usize| matches!(char_at(at), Some('\r' | '\n'));
    let run = |mut at: usize, is: &dyn Fn(usize) -> bool| {
        while is(at) {
            at += 1;
        }
        at
    };
    let short = |at: usize| -> Option<usize> {
        if char_at(at)? != '\'' {
            return None;
        }
        match (lower(char_at(at + 1)?), char_at(at + 2).map(lower)) {
            ('s' | 't' | 'm' | 'd', _) => Some(at + 2),
            ('r' | 'v', Some('e')) | ('l', Some('l')) => Some(at + 3),
            _ => None,
        }
    };
    let is_word = |at: usize, not: Case| {
        letters.get(at).is_some_and(|one| matches!(one.2, Kind::Letter | Kind::Mark | Kind::WideMark) && case(one.1) != not)
    };
    let word = |at: usize| -> Option<usize> {
        // One that opens it, if it may; then without, for a mark may be either.
        let from = [(at < count && !is_line(at) && !is_number(at) && !is_letter(at)).then_some(at + 1), Some(at)];
        let from = from.into_iter().flatten();
        let ends = from.clone().find_map(|from| {
            let large = run(from, &|at| is_word(at, Case::Small));
            let small = run(large, &|at| is_word(at, Case::Capital));
            // With no small letter after them, it ends with the last that is no capital.
            if small > large { Some(small) } else { (from..large).rev().find(|&at| is_word(at, Case::Capital)).map(|at| at + 1) }
        });
        // All capitals.
        let ends = ends.or_else(|| from.map(|from| (from, run(from, &|at| is_word(at, Case::Small)))).find(|(from, end)| end > from).map(|(_, end)| end))?;
        Some(short(ends).unwrap_or(ends))
    };
    let next = |at: usize| -> usize {
        if cased {
            if let Some(end) = word(at) {
                return end;
            }
        } else if let Some(end) = short(at) {
            return end;
        } else if !is_line(at) && !is_number(at) && (is_letter(at) || is_letter(at + 1)) {
            return run(at + 1, &is_letter);
        }
        if is_number(at) {
            return run(at, &|to| to < at + digits && is_number(to));
        }
        let signs = at + usize::from(char_at(at) == Some(' '));
        if is_sign(signs) {
            return run(run(signs, &is_sign), &|at| is_line(at) || cased && char_at(at) == Some('/'));
        }
        let end = run(at, &is_space);
        if let Some(last) = (at..end).rev().find(|&one| is_line(one)) {
            return last + 1;
        }
        if end - at > 1 && end < count {
            return end - 1;
        }
        end
    };
    let mut words = Vec::new();
    let mut at = 0;
    while at < count {
        let end = next(at).max(at + 1);
        words.push(&text[letters[at].0..letters.get(end).map_or(text.len(), |one| one.0)]);
        at = end;
    }
    words
}

/// The words of `text` as BERT reads them: no control character, each sign and each Chinese character alone.
pub fn plain_words(text: &str, lowers: bool, strips: bool) -> Vec<String> {
    let mut words = vec![String::new()];
    let finish = |words: &mut Vec<String>| {
        if words.last().is_some_and(|word| !word.is_empty()) {
            words.push(String::new());
        }
    };
    let letters = text.chars().flat_map(|one| {
        let (bare, whole) = if strips { (Some(bare(one)), None) } else { (None, Some(one)) };
        bare.into_iter().flatten().chain(whole)
    });
    for one in letters {
        let what = kind(one);
        let gone = what == Kind::Control && !matches!(one, '\t' | '\n' | '\r');
        if gone || one == '\u{fffd}' || strips && what == Kind::Mark {
            continue;
        }
        if one.is_whitespace() {
            finish(&mut words);
            continue;
        }
        let alone = what == Kind::Punctuation || one.is_ascii_punctuation() || is_chinese(one);
        if alone {
            finish(&mut words);
        }
        if let Some(word) = words.last_mut() {
            word.push(if lowers { lower(one) } else { one });
        }
        if alone {
            finish(&mut words);
        }
    }
    words.retain(|word| !word.is_empty());
    words
}

fn is_chinese(one: char) -> bool {
    matches!(u32::from(one), 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F | 0x2B740..=0x2B81F
        | 0x2B920..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}
