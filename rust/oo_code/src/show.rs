//! What the terminal prints: nothing a model or a file wrote can hide or move a row of it.

use serde_json::Value;
use similar::TextDiff;
use unicode_general_category::{get_general_category, GeneralCategory as G};
use unicode_width::UnicodeWidthChar;

/// The longest an observation, and a file's diff, is printed: the rest is counted.
pub const OBSERVED: usize = 6;
pub const DIFF_LINES: usize = 400;

/// Characters a terminal draws as nothing though their category does not say so.
const IGNORABLE: &[(u32, u32)] = &[
    (0x00AD, 0x00AD), (0x034F, 0x034F), (0x061C, 0x061C), (0x115F, 0x1160), (0x17B4, 0x17B5), (0x180B, 0x180F),
    (0x200B, 0x200F), (0x202A, 0x202E), (0x2060, 0x206F), (0x2800, 0x2800), (0x3164, 0x3164), (0xFE00, 0xFE0F),
    (0xFEFF, 0xFEFF), (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8), (0x16FE4, 0x16FE4), (0x1BCA0, 0x1BCA3),
    (0x1D159, 0x1D159), (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF),
];

pub fn hidden(ch: char) -> bool {
    if ch == '\n' {
        return false;
    }
    let point = ch as u32;
    match get_general_category(ch) {
        G::Control | G::Format | G::Surrogate | G::PrivateUse | G::Unassigned | G::LineSeparator
        | G::ParagraphSeparator => true,
        G::SpaceSeparator => ch != ' ',
        _ => IGNORABLE.iter().any(|&(low, high)| (low..=high).contains(&point)),
    }
}

/// `text` as a terminal prints it as itself: each character that would hide or move what follows as its escape.
pub fn plain(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if !hidden(ch) {
            out.push(ch);
            continue;
        }
        match (ch, ch as u32) {
            ('\t', _) => out.push_str("\\t"),
            ('\r', _) => out.push_str("\\r"),
            (_, point) if point <= 0xFF => out.push_str(&format!("\\x{point:02x}")),
            (_, point) if point <= 0xFFFF => out.push_str(&format!("\\u{point:04x}")),
            (_, point) => out.push_str(&format!("\\U{point:08x}")),
        }
    }
    out
}

/// `text` printed as itself on one row.
pub fn line(text: &str) -> String {
    plain(text).replace('\n', "\\n")
}

/// The columns `text` takes.
pub fn wide(text: &str) -> usize {
    text.chars().map(|one| one.width().unwrap_or(0)).sum()
}

/// As much of `text`, on one row, as so many columns of a terminal show: some letters take two.
pub fn fit(text: &str, columns: usize) -> String {
    let mut left = columns;
    line(text).chars().take_while(|one| {
        let takes = one.width().unwrap_or(0);
        let fits = takes <= left;
        left = left.saturating_sub(takes);
        fits
    }).collect()
}

/// `text`, a row already made plain, over as many rows of so many columns as it takes: nothing of it is lost.
pub fn wrapped(text: &str, columns: usize) -> Vec<String> {
    let (mut rows, mut left) = (vec![String::new()], columns);
    for one in text.chars() {
        let takes = one.width().unwrap_or(0);
        if takes > left && left < columns {
            rows.push(String::new());
            left = columns;
        }
        if let Some(row) = rows.last_mut() {
            row.push(one);
        }
        left = left.saturating_sub(takes);
    }
    rows
}

fn cut(text: &str, longest: usize) -> String {
    text.chars().take(longest).collect()
}

fn words<'a>(value: &'a Value, key: &str) -> &'a str {
    value.get(key).and_then(Value::as_str).unwrap_or("")
}

/// One tool result as rows: the tool and whether it ran, then the first lines of what it gave.
pub fn call(result: &Value) -> Vec<String> {
    let ran = result.get("executed").and_then(Value::as_bool).unwrap_or(false);
    let mut head = format!("  {}  {}", if ran { "ran" } else { "not run" }, line(words(result, "tool_name")));
    if !ran && !words(result, "reason").is_empty() {
        head.push_str(&format!(": {}", line(words(result, "reason"))));
    }
    let given = plain(words(result, "observation"));
    let lines: Vec<&str> = given.trim().lines().collect();
    let mut rows = vec![head];
    rows.extend(lines.iter().take(OBSERVED).map(|row| format!("    | {}", cut(row, 200))));
    if lines.len() > OBSERVED {
        rows.push(format!("    ({} more lines)", lines.len() - OBSERVED));
    }
    rows
}

/// A held call: its tool, then each argument with who wrote it, every line of a value behind a bar.
pub fn held(call: &Value) -> Vec<String> {
    let mut rows = vec![format!("Tool call waiting for your answer: {}", line(words(call, "tool_name")))];
    if let Some(arguments) = call.get("arguments").and_then(Value::as_object) {
        for (index, (name, value)) in arguments.iter().enumerate() {
            let own = name.len() <= 64
                && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                && name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_');
            let shown = if own { name.clone() } else { format!("argument {}", index + 1) };
            let from = match call.pointer("/labels").and_then(|l| l.get(name)).and_then(Value::as_str) {
                Some("typed") => "typed by you",
                Some("default") => "the tool's own default",
                _ => "chosen by the model",
            };
            rows.push(format!("  {shown}   [{from}]"));
            if !own {
                rows.push(format!("    name | {}", line(name)));
            }
            let text = value.as_str().map_or_else(|| value.to_string(), str::to_owned);
            rows.extend(plain(&text).split('\n').map(|row| format!("    | {row}")));
        }
    }
    rows
}

/// A call that runs without being asked about, in one row.
pub fn allowed(call: &Value) -> String {
    let given = call.get("arguments").and_then(Value::as_object).map_or_else(String::new, |all| {
        all.iter().map(|(name, value)| format!("{name}={}", value.as_str().map_or_else(|| value.to_string(), str::to_owned))).collect::<Vec<_>>().join(", ")
    });
    let shown = line(&given);
    let cut: String = shown.chars().take(160).collect();
    format!("  allowed: {} {cut}{}", line(words(call, "tool_name")), if cut.len() < shown.len() { "..." } else { "" })
}

/// The most rows of an edit shown as it is made: /diff shows the whole.
pub const EDITED: usize = 24;

/// An edit as it was asked for: how many lines it adds and takes away, and its rows, without the places, which are
/// those of the text it was given and not of the file.
pub fn edit(old: &str, new: &str) -> (usize, usize, Vec<String>) {
    let diff = TextDiff::from_lines(old, new);
    let mut rows: Vec<String> = diff.unified_diff().context_radius(2).missing_newline_hint(false).to_string().lines()
        .filter(|row| !row.starts_with("@@")).map(plain).collect();
    let count = |sign: char| rows.iter().filter(|row| row.starts_with(sign)).count();
    let (more, less) = (count('+'), count('-'));
    if rows.len() > EDITED {
        let over = rows.len() - EDITED;
        rows.truncate(EDITED);
        rows.push(format!(" ({over} more lines: /diff shows them)"));
    }
    (more, less, rows)
}

/// The change from `old` to `new` as the rows of a unified diff, without its two file rows.
pub fn change(old: &str, new: &str) -> Vec<String> {
    let diff = TextDiff::from_lines(old, new);
    let text = diff.unified_diff().context_radius(3).missing_newline_hint(false).to_string();
    let mut rows: Vec<String> = text.lines().map(plain).collect();
    if rows.len() > DIFF_LINES {
        let more = rows.len() - DIFF_LINES;
        rows.truncate(DIFF_LINES);
        rows.push(format!("    ({more} more lines of this change are not shown)"));
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn nothing_moves_the_terminal() {
        let evil = "ok\x1b[2K\u{202e}\u{e0001}\u{a0}e\u{301}";
        assert_eq!(plain(evil), "ok\\x1b[2K\\u202e\\U000e0001\\xa0e\u{301}");
        assert_eq!(line("a\nb"), "a\\nb");
        for row in call(&json!({"executed": true, "tool_name": evil, "observation": evil})) {
            assert!(!row.contains('\x1b') && !row.contains('\u{202e}'), "{row}");
        }
    }

    #[test]
    fn a_held_call_says_who_wrote_each_argument() {
        let rows = held(&json!({"tool_name": "web_search", "labels": {"query": "typed"},
                                "arguments": {"query": "a\nb", "x\ny": 1}}));
        assert!(rows.contains(&"  query   [typed by you]".to_string()), "{rows:?}");
        assert!(rows.contains(&"    | b".to_string()));
        assert!(rows.iter().any(|row| row == "    name | x\\ny"), "{rows:?}");
        assert!(rows.iter().any(|row| row.ends_with("[chosen by the model]")));
    }

    #[test]
    fn a_row_is_measured_in_columns() {
        assert_eq!(wrapped("a\u{6a21}bcd", 3), ["a\u{6a21}", "bcd"]);
        assert_eq!((wrapped("", 3), wrapped("ab", 0).concat()), (vec![String::new()], "ab".to_string()));
        assert_eq!([fit("\u{6a21}\u{578b}ab", 5), fit("\u{6a21}\u{578b}", 3), fit("a\x1b", 9)], ["\u{6a21}\u{578b}a", "\u{6a21}", "a\\x1b"]);
    }

    #[test]
    fn an_edit_is_counted_and_shown() {
        assert_eq!(edit("a\nold\n", "a\nnew\nmore\n"), (2, 1, vec![" a".into(), "-old".into(), "+new".into(), "+more".into()]));
        let long: String = (0..100).map(|n| format!("{n}\x1b\n")).collect();
        let (more, less, rows) = edit("", &long);
        assert!((more, less, rows.len()) == (100, 0, EDITED + 1) && !rows.concat().contains('\x1b'), "{more} {less}");
        assert_eq!(edit("same", "same"), (0, 0, vec![]));
    }

    #[test]
    fn a_change_is_a_diff() {
        assert_eq!(change("a\nold\n", "a\nnew\n"), ["@@ -1,2 +1,2 @@", " a", "-old", "+new"]);
        let long: String = (0..1000).map(|n| format!("{n}\n")).collect();
        assert_eq!(change("", &long).len(), DIFF_LINES + 1);
    }
}
